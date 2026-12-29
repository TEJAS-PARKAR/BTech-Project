"""
Assembly Fit Risk Prediction – Interactive Streamlit Dashboard
================================================================
Interactive 3D CAD & point-cloud inspection and fit-risk prediction UI.

Supports:
  • Workflow A: Single assembled CAD file (STEP, IGES, STL, OBJ, PLY, 3MF, GLB)
  • Workflow B: Two separate CAD files + user-supplied relative pose
  • Prepared 7D point cloud upload (.npy)
  • Parametric shaft-in-hole synthetic CAD sample generation
  • Clear separation of Model Predictions vs. Direct Geometric Measurements
"""

import os
import sys
import tempfile
import numpy as np
import torch
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cad.cad_loader import (
    CADInputError,
    RelativePose,
    experimental_auto_fit_pose,
    load_single_cad_assembly,
    load_two_cad_parts,
)
from cad.point_sampler import assembly_to_point_cloud
from data.cad_synthetic_generator import (
    SyntheticNoiseConfig,
    _apply_measurement_variations,
    build_shaft_hole_cad_assembly,
)
from data.geometric_labels import ShaftHoleGeometryParams, compute_shaft_hole_labels
from models.predictor_pipeline import (
    compute_direct_geometric_measurements,
    load_trained_model,
    predict_from_point_cloud,
)
from visualizer.plot_utils import (
    compute_per_point_risk,
    create_risk_gauge,
    plot_point_cloud_by_part,
    plot_point_cloud_with_normals,
    plot_risk_heatmap,
)


st.set_page_config(
    page_title="CAD Assembly Fit Risk Predictor (PointNet++)",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%); }
    .hero-title {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(90deg, #00d2ff 0%, #7b2ff7 50%, #ff6b6b 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        font-size: 1.0rem; color: #8892b0; text-align: center; margin-bottom: 1.5rem;
    }
    .risk-badge {
        display: inline-block; padding: 0.55rem 1.6rem; border-radius: 50px;
        font-size: 1.2rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.12em; text-align: center; margin: 0.4rem auto;
    }
    .risk-low { background: linear-gradient(135deg, #2ecc71, #27ae60); color: white; }
    .risk-medium { background: linear-gradient(135deg, #f39c12, #e67e22); color: white; }
    .risk-high { background: linear-gradient(135deg, #e74c3c, #c0392b); color: white; }
    .metric-card {
        background: rgba(255, 255, 255, 0.05); border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px; padding: 1rem; text-align: center;
    }
    .metric-label { font-size: 0.8rem; color: #8892b0; text-transform: uppercase; letter-spacing: 0.08em; }
    .metric-value { font-size: 1.7rem; font-weight: 700; color: #ccd6f6; }
    .recommendation {
        background: rgba(255, 255, 255, 0.05); border-left: 4px solid #7b2ff7;
        border-radius: 8px; padding: 0.9rem 1.1rem; margin: 0.4rem 0; color: #ccd6f6;
    }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%); }
</style>
""", unsafe_allow_html=True)


def _save_upload_to_temp(uploaded_file) -> str:
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


CAD_EXTENSIONS = ["step", "stp", "iges", "igs", "stl", "obj", "ply", "off", "3mf", "glb", "gltf"]

if "point_cloud" not in st.session_state:
    st.session_state.point_cloud = None
    st.session_state.gt_labels = None
    st.session_state.warnings = []
    st.session_state.pc_meta = {}


with st.sidebar:
    st.markdown("## ⚙️ Controls")
    input_mode = st.radio(
        "Input Workflow",
        [
            "Single Assembled CAD (Workflow A)",
            "Two Separate CAD Files (Workflow B)",
            "Generate Synthetic CAD Sample",
            "Upload Point Cloud (.npy)",
        ],
        index=2,
    )

    points_per_part = st.slider("Points per Component", 512, 4096, 2048, 256)

    if input_mode == "Single Assembled CAD (Workflow A)":
        cad_file = st.file_uploader("Upload Assembled CAD", type=CAD_EXTENSIONS)
        if cad_file is not None and st.button("Load Assembled CAD", use_container_width=True, type="primary"):
            tmp_path = _save_upload_to_temp(cad_file)
            try:
                asm = load_single_cad_assembly(tmp_path)
                pc, meta = assembly_to_point_cloud(asm, points_per_part=points_per_part, seed=42)
                st.session_state.point_cloud = pc
                st.session_state.gt_labels = None
                st.session_state.warnings = meta.get("warnings", [])
                st.session_state.pc_meta = meta
            except CADInputError as exc:
                st.error(f"CAD Error: {exc}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    elif input_mode == "Two Separate CAD Files (Workflow B)":
        file_a = st.file_uploader("Part A (e.g., Shaft)", type=CAD_EXTENSIONS, key="cad_a")
        file_b = st.file_uploader("Part B (e.g., Hole Housing)", type=CAD_EXTENSIONS, key="cad_b")
        st.markdown("#### Relative Pose for Part B")
        tx = st.number_input("Translation X (mm)", value=0.0, step=0.1, format="%.3f")
        ty = st.number_input("Translation Y (mm)", value=0.0, step=0.1, format="%.3f")
        tz = st.number_input("Translation Z (mm)", value=0.0, step=0.1, format="%.3f")
        rx = st.number_input("Rotation X (deg)", value=0.0, step=0.5, format="%.2f")
        ry = st.number_input("Rotation Y (deg)", value=0.0, step=0.5, format="%.2f")
        rz = st.number_input("Rotation Z (deg)", value=0.0, step=0.5, format="%.2f")
        use_exp_autofit = st.checkbox(
            "Experimental: Suggest centroid alignment (approximate only)",
            value=False,
        )

        if file_a is not None and file_b is not None and st.button("Load & Combine Parts", use_container_width=True, type="primary"):
            tmp_a = _save_upload_to_temp(file_a)
            tmp_b = _save_upload_to_temp(file_b)
            try:
                pose = RelativePose(translation=(tx, ty, tz), rotation_deg=(rx, ry, rz))
                asm = load_two_cad_parts(tmp_a, tmp_b, relative_pose=pose)
                warnings = list(asm.warnings)
                if use_exp_autofit:
                    suggested = experimental_auto_fit_pose(asm.part_a, asm.part_b)
                    warnings.append(
                        f"Experimental centroid suggestion (not applied automatically): "
                        f"translation={tuple(round(v, 3) for v in suggested.translation)} mm"
                    )
                pc, meta = assembly_to_point_cloud(asm, points_per_part=points_per_part, seed=42)
                st.session_state.point_cloud = pc
                st.session_state.gt_labels = None
                st.session_state.warnings = warnings
                st.session_state.pc_meta = meta
            except CADInputError as exc:
                st.error(f"CAD Error: {exc}")
            finally:
                for p in (tmp_a, tmp_b):
                    if os.path.exists(p):
                        os.remove(p)

    elif input_mode == "Generate Synthetic CAD Sample":
        st.markdown("### 📐 Shaft-in-Hole Parameters (mm / deg)")
        hole_d = st.slider("Hole Diameter (mm)", 10.0, 50.0, 20.0, 0.5)
        clearance_delta = st.slider("Diametral Clearance (D_hole - D_shaft, mm)", -0.60, 0.80, 0.05, 0.02)
        shaft_d = hole_d - clearance_delta
        shaft_len = st.slider("Shaft Length (mm)", 20.0, 70.0, 40.0, 1.0)
        hole_depth = st.slider("Hole Depth (mm)", 15.0, 50.0, 25.0, 1.0)
        eng_depth = st.slider("Engagement Depth (mm)", 5.0, float(hole_depth), min(20.0, float(hole_depth)), 1.0)
        offset_mm = st.slider("Lateral Offset (mm)", 0.0, 1.0, 0.05, 0.02)
        tilt_deg = st.slider("Angular Misalignment (deg)", 0.0, 6.0, 0.5, 0.1)
        noise_mm = st.slider("Coordinate Noise σ (mm)", 0.0, 0.05, 0.01, 0.005)

        if st.button("🚀 Generate CAD Assembly", use_container_width=True, type="primary"):
            params = ShaftHoleGeometryParams(
                shaft_diameter_mm=shaft_d,
                hole_diameter_mm=hole_d,
                shaft_length_mm=shaft_len,
                hole_depth_mm=hole_depth,
                housing_outer_diameter_mm=hole_d * 2.0,
                lateral_offset_mm=offset_mm,
                angular_misalignment_deg=tilt_deg,
                engagement_depth_mm=eng_depth,
            )
            asm = build_shaft_hole_cad_assembly(params)
            pc, meta = assembly_to_point_cloud(asm, points_per_part=points_per_part, seed=42)
            pc = _apply_measurement_variations(
                pc,
                SyntheticNoiseConfig(coord_noise_std_mm=noise_mm, normal_noise_std=0.01),
                np.random.default_rng(42),
            )
            st.session_state.point_cloud = pc
            st.session_state.gt_labels = compute_shaft_hole_labels(params)
            st.session_state.warnings = meta.get("warnings", [])
            st.session_state.pc_meta = meta

    else:
        uploaded_npy = st.file_uploader("Upload Point Cloud (.npy)", type=["npy"])
        if uploaded_npy is not None:
            pc = np.load(uploaded_npy).astype(np.float32)
            if pc.ndim != 2 or pc.shape[1] != 7:
                st.error(f"Expected shape (N, 7), got {pc.shape}")
            else:
                st.session_state.point_cloud = pc
                st.session_state.gt_labels = None
                st.session_state.warnings = []
                st.session_state.pc_meta = {"total_points": len(pc)}

    st.markdown("---")
    st.markdown("### 🎨 Visualization")
    view_mode = st.selectbox("View Mode", ["Part ID Coloring", "Surface Normals", "Risk Heatmap"])
    point_size = st.slider("Point Size", 1, 8, 3)

    st.markdown("---")
    st.markdown("### 🧠 PointNet++ Model")
    model_path = st.text_input("Checkpoint Path", "checkpoints/best_model.pth")
    use_model = st.checkbox("Run Model Inference", value=True)


st.markdown('<div class="hero-title">🔧 CAD Assembly Fit-Risk Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">PointNet++ & Assembly Relationship Reasoning for Mechanical Joint Fit Assessment</div>',
    unsafe_allow_html=True,
)

point_cloud = st.session_state.point_cloud
gt_labels = st.session_state.gt_labels

if point_cloud is not None:
    for w in st.session_state.warnings:
        st.warning(w)

    direct_meas = compute_direct_geometric_measurements(point_cloud)

    model_preds = None
    full_ckpt = os.path.join(ROOT, model_path)
    if use_model:
        if os.path.exists(full_ckpt):
            try:
                model, cfg = load_trained_model(full_ckpt)
                coord_scale = cfg.get("data", {}).get("coord_scale", 100.0)
                model_preds = predict_from_point_cloud(point_cloud, model, coord_scale=coord_scale)
            except Exception as exc:
                st.warning(f"Model inference failed: {exc}")
        else:
            st.info(f"Checkpoint not found at `{model_path}`. Showing direct geometric measurements / ground truth.")

    col_viz, col_risk = st.columns([3, 1])

    with col_viz:
        if view_mode == "Part ID Coloring":
            fig = plot_point_cloud_by_part(point_cloud, point_size)
        elif view_mode == "Surface Normals":
            fig = plot_point_cloud_with_normals(point_cloud, normal_scale=0.5, point_size=point_size)
        else:
            fig = plot_risk_heatmap(point_cloud, compute_per_point_risk(point_cloud), point_size)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### 📏 Direct Point-Cloud Geometric Measurements (Exact Geometry)")
        m_cols = st.columns(4)
        m_cols[0].metric("Min Surface Sep (mm)", f"{direct_meas['min_surface_separation_mm']:.3f}")
        m_cols[1].metric("Mean Interface Dist (mm)", f"{direct_meas['mean_interface_distance_mm']:.3f}")
        m_cols[2].metric("XY Centroid Offset (mm)", f"{direct_meas['centroid_offset_xy_mm']:.3f}")
        m_cols[3].metric("BBox Diagonal (mm)", f"{direct_meas['bbox_diag_mm']:.2f}")

    with col_risk:
        if model_preds is not None:
            display_preds = model_preds
            st.markdown("#### 🧠 Model Prediction (PointNet++)")
        elif gt_labels is not None:
            display_preds = gt_labels
            st.markdown("#### 📐 Ground-Truth CAD Labels")
        else:
            display_preds = {
                "interference_risk": 0.0,
                "clearance_risk": 0.0,
                "alignment_risk": 0.0,
                "overall_risk_score": 0.0,
                "risk_level": 0,
            }
            st.markdown("#### ⚠️ No Model Checkpoint Loaded")

        risk_level = int(display_preds.get("risk_level", 0))
        risk_names = {0: "Low", 1: "Medium", 2: "High"}
        risk_css = {0: "risk-low", 1: "risk-medium", 2: "risk-high"}
        st.markdown(
            f'<div style="text-align:center;"><div class="risk-badge {risk_css.get(risk_level, "")}">'
            f'{risk_names.get(risk_level, "Unknown")} Risk</div></div>',
            unsafe_allow_html=True,
        )

        st.plotly_chart(create_risk_gauge(display_preds["interference_risk"], "Interference Risk"), use_container_width=True, key="g_i")
        st.plotly_chart(create_risk_gauge(display_preds["clearance_risk"], "Clearance Risk"), use_container_width=True, key="g_c")
        st.plotly_chart(create_risk_gauge(display_preds["alignment_risk"], "Alignment Risk"), use_container_width=True, key="g_a")

        overall_score = display_preds.get("overall_risk_score", display_preds.get("failure_prob", 0.0))
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Overall Fit-Risk Score (Uncalibrated)</div>'
            f'<div class="metric-value">{overall_score:.3f}</div></div>',
            unsafe_allow_html=True,
        )

    if gt_labels is not None and model_preds is not None:
        st.markdown("---")
        st.markdown("#### 🔍 Model Prediction vs. Exact CAD Ground Truth")
        cmp_cols = st.columns(4)
        cmp_cols[0].metric("Interference (Pred / GT)", f"{model_preds['interference_risk']:.3f} / {gt_labels['interference_risk']:.3f}")
        cmp_cols[1].metric("Clearance (Pred / GT)", f"{model_preds['clearance_risk']:.3f} / {gt_labels['clearance_risk']:.3f}")
        cmp_cols[2].metric("Alignment (Pred / GT)", f"{model_preds['alignment_risk']:.3f} / {gt_labels['alignment_risk']:.3f}")
        cmp_cols[3].metric("Category (Pred / GT)", f"{risk_names[model_preds['risk_level']]} / {risk_names[gt_labels['risk_level']]}")

else:
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">🔩</div>
        <h3 style="color: #ccd6f6;">Load a CAD Assembly or Generate a Sample</h3>
        <p style="color: #8892b0; max-width: 560px; margin: 0 auto;">
            Use the sidebar to upload a single assembled CAD file (Workflow A),
            combine two separate CAD files with an explicit relative pose (Workflow B),
            or generate a parametric shaft-in-hole assembly.
        </p>
    </div>
    """, unsafe_allow_html=True)
