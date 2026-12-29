"""
Unified CAD-to-Risk Prediction Pipeline
========================================
Integrates:
  - Workflow A: Single assembled CAD file
  - Workflow B: Two separate CAD files + explicit RelativePose
  - Direct 7D point cloud input

Separates:
  1. Model predictions (PointNet++ / PointNet + Assembly Relationship Module)
  2. Direct geometric measurements (surface proximity, bounding extents, normal alignment)
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

from cad.cad_loader import (
    LoadedAssembly,
    RelativePose,
    load_single_cad_assembly,
    load_two_cad_parts,
)
from cad.point_sampler import assembly_to_point_cloud
from models.risk_predictor import AssemblyFitRiskModel, RISK_LABELS


def compute_direct_geometric_measurements(point_cloud: np.ndarray) -> Dict[str, float]:
    """
    Compute direct geometric indicators from a 7D point cloud (in mm)
    without any learned model. Clearly distinct from model predictions.
    """
    xyz = point_cloud[:, :3]
    normals = point_cloud[:, 3:6]
    part_ids = point_cloud[:, 6].astype(int)

    mask_a = part_ids == 0
    mask_b = part_ids != 0
    if not mask_a.any() or not mask_b.any():
        return {
            "min_surface_separation_mm": float("nan"),
            "mean_interface_distance_mm": float("nan"),
            "centroid_offset_xy_mm": float("nan"),
            "bbox_diag_mm": float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0))),
            "normal_opposing_ratio": float("nan"),
        }

    xyz_a = xyz[mask_a]
    xyz_b = xyz[mask_b]
    nrm_a = normals[mask_a]
    nrm_b = normals[mask_b]

    tree_b = cKDTree(xyz_b)
    dists_a, nn_idx_b = tree_b.query(xyz_a, k=1)

    min_sep = float(dists_a.min())
    # Points within 5mm of the opposing part
    iface_mask = dists_a < 5.0
    mean_iface = float(dists_a[iface_mask].mean()) if iface_mask.any() else float(dists_a.mean())

    centroid_a = xyz_a.mean(axis=0)
    centroid_b = xyz_b.mean(axis=0)
    centroid_offset_xy = float(np.linalg.norm(centroid_a[:2] - centroid_b[:2]))

    # Facing normals at interface (opposing normals have dot product < 0)
    dots = np.sum(nrm_a * nrm_b[nn_idx_b], axis=-1)
    if iface_mask.any():
        opposing_ratio = float((dots[iface_mask] < -0.5).mean())
    else:
        opposing_ratio = float((dots < -0.5).mean())

    bbox_diag = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))

    return {
        "min_surface_separation_mm": min_sep,
        "mean_interface_distance_mm": mean_iface,
        "centroid_offset_xy_mm": centroid_offset_xy,
        "bbox_diag_mm": bbox_diag,
        "normal_opposing_ratio": opposing_ratio,
    }


def load_trained_model(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> Tuple[AssemblyFitRiskModel, Dict]:
    """Load a trained AssemblyFitRiskModel from a checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model_cfg = config["model"]
    pn_cfg = model_cfg.get("pointnet", {})

    model = AssemblyFitRiskModel(
        backbone_type=model_cfg.get("backbone_type", "pointnet++"),
        part_embed_dim=model_cfg.get("part_embed_dim", 16),
        max_parts=model_cfg.get("max_parts", 8),
        point_feat_dim=pn_cfg.get("point_feat_dim", 256),
        global_feat_dim=pn_cfg.get("global_feat_dim", 1024),
        use_tnet_input=pn_cfg.get("use_tnet_input", True),
        use_tnet_feature=pn_cfg.get("use_tnet_feature", True),
        num_heads=model_cfg["relation"]["num_heads"],
        relation_hidden_dim=model_cfg["relation"]["hidden_dim"],
        risk_hidden_dims=model_cfg["risk_head"]["hidden_dims"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config


@torch.no_grad()
def predict_from_point_cloud(
    point_cloud: np.ndarray,
    model: AssemblyFitRiskModel,
    coord_scale: float = 100.0,
    device: Optional[torch.device] = None,
) -> Dict:
    """Run model inference on a 7D point cloud while preserving physical scale."""
    if device is None:
        device = next(model.parameters()).device

    pc = point_cloud.astype(np.float32).copy()
    pc[:, :3] -= pc[:, :3].mean(axis=0)
    pc[:, :3] /= float(coord_scale) if coord_scale > 0 else 1.0

    tensor = torch.from_numpy(pc).unsqueeze(0).to(device)
    out = model(tensor)

    risk_level = int(out["risk_level"].item())
    overall_score = float(out.get("overall_risk_score", out["failure_prob"]).item())

    return {
        "interference_risk": float(out["interference_risk"].item()),
        "clearance_risk": float(out["clearance_risk"].item()),
        "alignment_risk": float(out["alignment_risk"].item()),
        "overall_risk_score": overall_score,
        "risk_level": risk_level,
        "risk_category": RISK_LABELS.get(risk_level, "Unknown"),
        "trans_input": out["trans_input"].cpu().numpy().squeeze() if out.get("trans_input") is not None else None,
        "trans_feat": out["trans_feat"].cpu().numpy().squeeze() if out.get("trans_feat") is not None else None,
    }


def run_cad_prediction(
    workflow: str,
    file_a: str,
    file_b: Optional[str] = None,
    relative_pose: Optional[RelativePose] = None,
    pose_metadata_path: Optional[str] = None,
    points_per_part: int = 2048,
    checkpoint_path: Optional[str] = None,
    seed: int = 42,
) -> Dict:
    """
    End-to-end prediction from CAD files:
      workflow='single_assembly' -> uses file_a
      workflow='two_parts'       -> uses file_a, file_b, and relative_pose
    """
    if workflow == "single_assembly":
        assembly: LoadedAssembly = load_single_cad_assembly(file_a)
    elif workflow == "two_parts":
        if file_b is None:
            raise ValueError("file_b is required for 'two_parts' workflow.")
        assembly = load_two_cad_parts(
            file_a,
            file_b,
            relative_pose=relative_pose,
            pose_metadata_path=pose_metadata_path,
        )
    else:
        raise ValueError(f"Unknown workflow '{workflow}'.")

    point_cloud, pc_meta = assembly_to_point_cloud(
        assembly,
        points_per_part=points_per_part,
        center_assembly=True,
        seed=seed,
    )
    direct_measurements = compute_direct_geometric_measurements(point_cloud)

    model_predictions = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        model, config = load_trained_model(checkpoint_path)
        coord_scale = config.get("data", {}).get("coord_scale", 100.0)
        model_predictions = predict_from_point_cloud(point_cloud, model, coord_scale=coord_scale)

    return {
        "point_cloud": point_cloud,
        "point_cloud_meta": pc_meta,
        "direct_measurements": direct_measurements,
        "model_predictions": model_predictions,
        "warnings": pc_meta.get("warnings", []),
    }
