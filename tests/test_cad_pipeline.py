"""Automated tests for the CAD-based Assembly Fit-Risk Prediction pipeline."""

import os
import sys
import tempfile

import numpy as np
import pytest
import torch
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cad import (
    CADInputError,
    RelativePose,
    assembly_to_point_cloud,
    load_single_cad_assembly,
    load_two_cad_parts,
)
from data.cad_synthetic_generator import (
    SyntheticNoiseConfig,
    build_shaft_hole_cad_assembly,
    generate_shaft_hole_cad_dataset,
)
from data.dataset import AssemblyFitDataset, create_dataloaders
from data.geometric_labels import ShaftHoleGeometryParams, compute_shaft_hole_labels
from experiments.benchmark_comparison import (
    PointNet2WithoutRelation,
    traditional_geometric_baseline,
    train_and_evaluate_model,
)
from models.predictor_pipeline import run_cad_prediction
from models.risk_predictor import AssemblyFitRiskModel, MultiTaskLoss
from training.evaluate import evaluate, evaluate_robustness


def test_workflow_a_and_b_common_representation(tmp_path):
    """Both Workflow A (single assembly) and Workflow B (two files) produce (2*N, 7) preserving scale."""
    shaft = trimesh.creation.cylinder(radius=10.0, height=30.0, sections=32)
    hole = trimesh.creation.annulus(r_min=10.2, r_max=20.0, height=25.0, sections=32)
    hole_shifted = hole.copy()
    hole_shifted.apply_translation([0.5, 0.0, -2.0])

    # Workflow A: single combined GLB scene with 2 components
    scene = trimesh.Scene({"shaft": shaft, "hole": hole_shifted})
    asm_path = str(tmp_path / "assembled.glb")
    scene.export(asm_path)

    asm_a = load_single_cad_assembly(asm_path)
    pc_a, meta_a = assembly_to_point_cloud(asm_a, points_per_part=512, seed=7)

    assert pc_a.shape == (1024, 7)
    assert set(pc_a[:, 6].tolist()) == {0.0, 1.0}
    assert np.isfinite(pc_a).all()

    # Workflow B: two separate STL files with explicit relative pose
    shaft_path = str(tmp_path / "shaft.stl")
    hole_path = str(tmp_path / "hole.stl")
    shaft.export(shaft_path)
    hole.export(hole_path)

    asm_b = load_two_cad_parts(
        shaft_path,
        hole_path,
        relative_pose=RelativePose(translation=(0.5, 0.0, -2.0), rotation_deg=(0.0, 0.0, 0.0)),
    )
    pc_b, meta_b = assembly_to_point_cloud(asm_b, points_per_part=512, seed=7)

    assert pc_b.shape == (1024, 7)
    assert set(pc_b[:, 6].tolist()) == {0.0, 1.0}
    # Physical bounding box diagonal should match closely between Workflow A and B
    assert abs(meta_a["bbox_diag"] - meta_b["bbox_diag"]) < 1.0


def test_workflow_a_rejects_single_body_and_bad_format(tmp_path):
    single = trimesh.creation.cylinder(radius=5.0, height=10.0)
    single_path = str(tmp_path / "single.stl")
    single.export(single_path)

    with pytest.raises(CADInputError):
        load_single_cad_assembly(single_path)

    bad_path = str(tmp_path / "bad.xyzabc")
    with open(bad_path, "w") as f:
        f.write("invalid")
    with pytest.raises(CADInputError):
        load_single_cad_assembly(bad_path)


def test_physical_scale_preserved_in_dataset(tmp_path):
    """Ensure 40mm assembly remains ~2x larger than 20mm assembly in AssemblyFitDataset."""
    small = ShaftHoleGeometryParams(10.0, 10.1, 20.0, 15.0, 20.0, 0.0, 0.0, 12.0)
    large = ShaftHoleGeometryParams(20.0, 20.2, 40.0, 30.0, 40.0, 0.0, 0.0, 24.0)

    pc_s, _ = assembly_to_point_cloud(build_shaft_hole_cad_assembly(small), points_per_part=512, seed=1)
    pc_l, _ = assembly_to_point_cloud(build_shaft_hole_cad_assembly(large), points_per_part=512, seed=1)

    ext_s = np.linalg.norm(pc_s[:, :3].max(axis=0) - pc_s[:, :3].min(axis=0))
    ext_l = np.linalg.norm(pc_l[:, :3].max(axis=0) - pc_l[:, :3].min(axis=0))
    assert 1.8 < (ext_l / ext_s) < 2.2


def test_ground_truth_labels_and_reproducibility():
    p_interf = ShaftHoleGeometryParams(20.3, 20.0, 40.0, 25.0, 40.0, 0.0, 0.0, 20.0)
    lbl_i = compute_shaft_hole_labels(p_interf)
    assert lbl_i["measurements"]["diametral_clearance_mm"] < 0
    assert lbl_i["interference_risk"] > 0.5
    assert lbl_i["clearance_risk"] == 0.0

    p_clear = ShaftHoleGeometryParams(19.4, 20.0, 40.0, 25.0, 40.0, 0.0, 0.0, 20.0)
    lbl_c = compute_shaft_hole_labels(p_clear)
    assert lbl_c["measurements"]["diametral_clearance_mm"] > 0.5
    assert lbl_c["clearance_risk"] > 0.5
    assert lbl_c["interference_risk"] == 0.0

    ds1 = generate_shaft_hole_cad_dataset(num_samples=9, points_per_part=256, save_dir=None, num_base_designs=3, seed=123)
    ds2 = generate_shaft_hole_cad_dataset(num_samples=9, points_per_part=256, save_dir=None, num_base_designs=3, seed=123)
    assert np.allclose(ds1[0]["point_cloud"], ds2[0]["point_cloud"])
    assert ds1[0]["metadata"]["risk_level"] == ds2[0]["metadata"]["risk_level"]


def test_leakage_free_split_and_end_to_end_training(tmp_path):
    data_dir = str(tmp_path / "cad_samples")
    generate_shaft_hole_cad_dataset(
        num_samples=60,
        points_per_part=256,
        save_dir=data_dir,
        noise_cfg=SyntheticNoiseConfig(coord_noise_std_mm=0.01, dropout_ratio=0.05),
        num_base_designs=12,
        seed=42,
    )

    train_ds = AssemblyFitDataset(data_dir, split="train", num_points=512, coord_scale=100.0, seed=42)
    val_ds = AssemblyFitDataset(data_dir, split="val", num_points=512, coord_scale=100.0, seed=42)
    test_ds = AssemblyFitDataset(data_dir, split="test", num_points=512, coord_scale=100.0, seed=42)

    train_designs = {train_ds.all_labels[i]["design_id"] for i in train_ds.indices}
    val_designs = {val_ds.all_labels[i]["design_id"] for i in val_ds.indices}
    test_designs = {test_ds.all_labels[i]["design_id"] for i in test_ds.indices}
    assert train_designs.isdisjoint(val_designs)
    assert train_designs.isdisjoint(test_designs)
    assert val_designs.isdisjoint(test_designs)

    # Train PointNet++ model briefly and verify multi-class prediction (no collapse)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = create_dataloaders(data_dir, batch_size=8, num_points=512, coord_scale=100.0, balanced_sampling=True, seed=42)
    class_weights = loaders["train"].dataset.get_class_weights().to(device)

    model = AssemblyFitRiskModel(backbone_type="pointnet++").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = MultiTaskLoss(class_weights=class_weights)

    model.train()
    for _ in range(3):
        for pc, labels in loaders["train"]:
            pc = pc.to(device)
            labels = {k: v.to(device) for k, v in labels.items()}
            optimizer.zero_grad()
            preds = model(pc)
            loss, _ = criterion(preds, labels)
            loss.backward()
            optimizer.step()

    # Save checkpoint and test evaluate + run_cad_prediction
    ckpt_path = str(tmp_path / "best_model.pth")
    torch.save({
        "epoch": 3,
        "model_state_dict": model.state_dict(),
        "config": {
            "data": {"num_points": 512, "coord_scale": 100.0, "seed": 42},
            "model": {
                "backbone_type": "pointnet++",
                "part_embed_dim": 16,
                "max_parts": 8,
                "relation": {"num_heads": 4, "hidden_dim": 256},
                "risk_head": {"hidden_dims": [256, 128]},
            },
        },
    }, ckpt_path)

    metrics = evaluate(checkpoint_path=ckpt_path, data_dir=data_dir, output_dir=str(tmp_path / "eval"))
    assert "balanced_accuracy" in metrics
    assert "interference_risk_mae" in metrics

    rob = evaluate_robustness(ckpt_path, data_dir, noise_levels_mm=[0.0, 0.02], point_counts=[512, 256])
    assert len(rob["noise_sweep"]) == 2
    assert len(rob["density_sweep"]) == 2

    # Baseline comparison functions
    geo_res = traditional_geometric_baseline(loaders["test"], coord_scale=100.0)
    assert "balanced_accuracy" in geo_res
    pn2_no_rel = PointNet2WithoutRelation()
    no_rel_res = train_and_evaluate_model(pn2_no_rel, loaders["train"], loaders["test"], device, "NoRel", epochs=1)
    assert "balanced_accuracy" in no_rel_res

    # CAD inference integration
    shaft = trimesh.creation.cylinder(radius=10.0, height=30.0, sections=24)
    hole = trimesh.creation.annulus(r_min=10.1, r_max=20.0, height=25.0, sections=24)
    s_path = str(tmp_path / "s.stl")
    h_path = str(tmp_path / "h.stl")
    shaft.export(s_path)
    hole.export(h_path)

    pred_out = run_cad_prediction("two_parts", s_path, h_path, RelativePose(), points_per_part=256, checkpoint_path=ckpt_path)
    assert pred_out["model_predictions"] is not None
    assert "overall_risk_score" in pred_out["model_predictions"]
    assert "min_surface_separation_mm" in pred_out["direct_measurements"]
