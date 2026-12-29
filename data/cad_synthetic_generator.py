"""
CAD-Driven Synthetic Shaft-in-Hole Dataset Generator
=====================================================
Generates parametric CAD meshes (Part A: cylindrical shaft, Part B: cylindrical hole
housing), applies controlled dimensional and pose variations, computes exact
geometric ground-truth labels, samples 7D point clouds (x, y, z, nx, ny, nz, part_id),
and optionally simulates measurement noise, dropout, and partial visibility.

Preserves physical units (millimeters) and records design_id for leakage-free splitting.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from cad.cad_loader import LoadedAssembly
from cad.point_sampler import assembly_to_point_cloud
from data.geometric_labels import (
    ShaftHoleGeometryParams,
    ShaftHoleThresholds,
    compute_shaft_hole_labels,
)


@dataclass
class SyntheticNoiseConfig:
    """Configurable synthetic measurement variations."""
    coord_noise_std_mm: float = 0.01
    normal_noise_std: float = 0.01
    dropout_ratio: float = 0.0
    partial_visibility_prob: float = 0.0
    partial_visibility_keep_ratio: float = 0.75


def build_shaft_hole_cad_assembly(
    params: ShaftHoleGeometryParams,
    sections: int = 48,
) -> LoadedAssembly:
    """
    Build parametric 3D CAD meshes for a shaft-in-hole joint in millimeters.

    Coordinate convention:
      - Hole (Part B, part_id=1) is centered at origin along Z axis:
        z in [-hole_depth_mm / 2, +hole_depth_mm / 2].
      - Shaft (Part A, part_id=0) is inserted into the hole from +Z by
        `engagement_depth_mm`, then shifted by `lateral_offset_mm` (along +X
        or rotated) and tilted by `angular_misalignment_deg` around X.
    """
    # Part A: Cylindrical shaft
    shaft_mesh = trimesh.creation.cylinder(
        radius=params.shaft_diameter_mm / 2.0,
        height=params.shaft_length_mm,
        sections=sections,
    )

    # Position shaft so its bottom face sits at (hole_depth/2 - engagement_depth)
    hole_top_z = params.hole_depth_mm / 2.0
    shaft_center_z = hole_top_z - params.engagement_depth_mm + (params.shaft_length_mm / 2.0)
    shaft_mesh.apply_translation([0.0, 0.0, shaft_center_z])

    # Apply angular misalignment around the engagement midpoint
    if abs(params.angular_misalignment_deg) > 1e-8:
        pivot_z = hole_top_z - params.engagement_depth_mm / 2.0
        rot = trimesh.transformations.rotation_matrix(
            np.radians(params.angular_misalignment_deg),
            direction=[1.0, 0.0, 0.0],
            point=[0.0, 0.0, pivot_z],
        )
        shaft_mesh.apply_transform(rot)

    # Apply lateral offset
    if abs(params.lateral_offset_mm) > 1e-8:
        shaft_mesh.apply_translation([params.lateral_offset_mm, 0.0, 0.0])

    # Part B: Cylindrical housing with bore
    hole_mesh = trimesh.creation.annulus(
        r_min=params.hole_diameter_mm / 2.0,
        r_max=params.housing_outer_diameter_mm / 2.0,
        height=params.hole_depth_mm,
        sections=sections,
    )

    shaft_mesh.fix_normals()
    hole_mesh.fix_normals()

    return LoadedAssembly(
        part_a=shaft_mesh,
        part_b=hole_mesh,
        workflow="synthetic_cad",
        source_paths=[],
        part_names=("Shaft", "HoleHousing"),
        metadata={"geometry_params": asdict(params)},
    )


def _apply_measurement_variations(
    point_cloud: np.ndarray,
    noise_cfg: SyntheticNoiseConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply coordinate noise, normal noise, dropout, and optional partial visibility."""
    pc = point_cloud.copy()
    n = len(pc)

    # Optional partial visibility (simulate single-camera occlusion along a random half-space)
    if noise_cfg.partial_visibility_prob > 0.0 and rng.random() < noise_cfg.partial_visibility_prob:
        view_dir = rng.normal(0.0, 1.0, size=3)
        view_dir /= max(np.linalg.norm(view_dir), 1e-8)
        proj = pc[:, :3] @ view_dir
        k_keep = max(int(n * noise_cfg.partial_visibility_keep_ratio), 16)
        keep_idx = np.argsort(proj)[-k_keep:]
        # Resample back to n so tensor shapes remain consistent
        resample_idx = rng.choice(keep_idx, size=n, replace=True)
        pc = pc[resample_idx]

    # Point dropout (replace dropped points with remaining points to preserve count)
    if noise_cfg.dropout_ratio > 0.0:
        n_drop = int(n * min(max(noise_cfg.dropout_ratio, 0.0), 0.5))
        if n_drop > 0:
            drop_idx = rng.choice(n, size=n_drop, replace=False)
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[drop_idx] = False
            keep_pool = np.where(keep_mask)[0]
            repl_idx = rng.choice(keep_pool, size=n_drop, replace=True)
            pc[drop_idx] = pc[repl_idx]

    # Coordinate and normal noise
    if noise_cfg.coord_noise_std_mm > 0.0:
        pc[:, :3] += rng.normal(0.0, noise_cfg.coord_noise_std_mm, size=(n, 3)).astype(np.float32)

    if noise_cfg.normal_noise_std > 0.0:
        pc[:, 3:6] += rng.normal(0.0, noise_cfg.normal_noise_std, size=(n, 3)).astype(np.float32)
        norms = np.linalg.norm(pc[:, 3:6], axis=-1, keepdims=True)
        pc[:, 3:6] = pc[:, 3:6] / np.clip(norms, 1e-8, None)

    return pc


def _sample_regime_params(
    nominal_diameter_mm: float,
    shaft_length_mm: float,
    hole_depth_mm: float,
    housing_ratio: float,
    regime: str,
    rng: np.random.Generator,
) -> ShaftHoleGeometryParams:
    """
    Sample controlled geometric variations for a target defect regime:
      - 'low':      nominal clearance, low offset & tilt -> Low risk
      - 'medium':   moderate clearance, offset, tilt, or mild interference -> Medium risk
      - 'high':     strong interference, excessive clearance, severe misalignment, or multi-defect -> High risk
    """
    hole_d = nominal_diameter_mm + float(rng.uniform(0.01, 0.06))
    housing_d = hole_d * housing_ratio

    if regime == "low":
        # Good fit: small positive clearance, minimal offset/tilt, good engagement
        clearance = float(rng.uniform(0.01, 0.08))
        shaft_d = hole_d - clearance
        offset = float(rng.uniform(0.0, 0.05))
        tilt = float(rng.uniform(0.0, 0.5))
        eng = float(rng.uniform(0.65, 0.95) * hole_depth_mm)
    elif regime == "medium":
        mode = rng.choice(["clearance", "alignment", "mild_interference", "combined"])
        if mode == "clearance":
            clearance = float(rng.uniform(0.22, 0.34))
            shaft_d = hole_d - clearance
            offset = float(rng.uniform(0.02, 0.10))
            tilt = float(rng.uniform(0.2, 0.8))
        elif mode == "alignment":
            clearance = float(rng.uniform(0.02, 0.08))
            shaft_d = hole_d - clearance
            offset = float(rng.uniform(0.14, 0.26))
            tilt = float(rng.uniform(0.9, 1.7))
        elif mode == "mild_interference":
            interference = float(rng.uniform(0.08, 0.14))
            shaft_d = hole_d + interference
            offset = float(rng.uniform(0.0, 0.05))
            tilt = float(rng.uniform(0.0, 0.5))
        else:
            clearance = float(rng.uniform(0.14, 0.24))
            shaft_d = hole_d - clearance
            offset = float(rng.uniform(0.10, 0.18))
            tilt = float(rng.uniform(0.7, 1.3))
        eng = float(rng.uniform(0.50, 0.90) * hole_depth_mm)
    else:  # 'high'
        mode = rng.choice(["interference", "excess_clearance", "misaligned", "multi_defect"])
        if mode == "interference":
            interference = float(rng.uniform(0.20, 0.55))
            shaft_d = hole_d + interference
            offset = float(rng.uniform(0.0, 0.20))
            tilt = float(rng.uniform(0.0, 1.5))
        elif mode == "excess_clearance":
            clearance = float(rng.uniform(0.45, 0.90))
            shaft_d = hole_d - clearance
            offset = float(rng.uniform(0.05, 0.25))
            tilt = float(rng.uniform(0.5, 2.0))
        elif mode == "misaligned":
            clearance = float(rng.uniform(0.02, 0.12))
            shaft_d = hole_d - clearance
            offset = float(rng.uniform(0.40, 0.85))
            tilt = float(rng.uniform(2.5, 5.5))
        else:
            # Combined multi-defect
            delta = float(rng.choice([-1, 1]) * rng.uniform(0.20, 0.45))
            shaft_d = hole_d + delta
            offset = float(rng.uniform(0.30, 0.70))
            tilt = float(rng.uniform(2.0, 5.0))
        eng = float(rng.uniform(0.25, 0.85) * hole_depth_mm)

    return ShaftHoleGeometryParams(
        shaft_diameter_mm=max(2.0, shaft_d),
        hole_diameter_mm=max(2.0, hole_d),
        shaft_length_mm=shaft_length_mm,
        hole_depth_mm=hole_depth_mm,
        housing_outer_diameter_mm=housing_d,
        lateral_offset_mm=offset,
        angular_misalignment_deg=tilt,
        engagement_depth_mm=eng,
    )


def generate_shaft_hole_cad_dataset(
    num_samples: int = 1000,
    points_per_part: int = 2048,
    save_dir: Optional[str] = "data/cad_samples",
    noise_cfg: Optional[SyntheticNoiseConfig] = None,
    thresholds: Optional[ShaftHoleThresholds] = None,
    num_base_designs: int = 40,
    seed: int = 42,
) -> List[Dict]:
    """
    Generate a reproducible CAD-driven synthetic shaft-in-hole dataset.
    Each sample is associated with a `design_id` so train/val/test splits
    can be grouped by base design to prevent data leakage.
    """
    if noise_cfg is None:
        noise_cfg = SyntheticNoiseConfig()
    if thresholds is None:
        thresholds = ShaftHoleThresholds()

    rng = np.random.default_rng(seed)

    # Create distinct base CAD designs (nominal dimensions)
    base_designs = []
    for d_idx in range(num_base_designs):
        base_designs.append({
            "design_id": d_idx,
            "nominal_diameter_mm": float(rng.uniform(10.0, 45.0)),
            "shaft_length_mm": float(rng.uniform(25.0, 65.0)),
            "hole_depth_mm": float(rng.uniform(18.0, 45.0)),
            "housing_ratio": float(rng.uniform(1.7, 2.4)),
        })

    regimes = ["low", "medium", "high"]
    dataset: List[Dict] = []

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    labels_list: List[Dict] = []

    for idx in range(num_samples):
        design = base_designs[idx % num_base_designs]
        regime = regimes[idx % len(regimes)]

        params = _sample_regime_params(
            nominal_diameter_mm=design["nominal_diameter_mm"],
            shaft_length_mm=design["shaft_length_mm"],
            hole_depth_mm=design["hole_depth_mm"],
            housing_ratio=design["housing_ratio"],
            regime=regime,
            rng=rng,
        )

        assembly = build_shaft_hole_cad_assembly(params)
        pc, pc_meta = assembly_to_point_cloud(
            assembly,
            points_per_part=points_per_part,
            center_assembly=True,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        pc = _apply_measurement_variations(pc, noise_cfg, rng)

        label_info = compute_shaft_hole_labels(params, thresholds=thresholds)

        sample_meta = {
            "index": idx,
            "design_id": design["design_id"],
            "assembly_type": "shaft_hole",
            "target_regime": regime,
            "interference_risk": label_info["interference_risk"],
            "clearance_risk": label_info["clearance_risk"],
            "alignment_risk": label_info["alignment_risk"],
            "overall_risk_score": label_info["overall_risk_score"],
            "failure_prob": label_info["failure_prob"],
            "risk_level": label_info["risk_level"],
            "measurements": label_info["measurements"],
            "bbox_diag_mm": pc_meta["bbox_diag"],
        }

        if save_dir is not None:
            np.save(os.path.join(save_dir, f"assembly_{idx:05d}.npy"), pc)
            labels_list.append(sample_meta)
        else:
            dataset.append({"point_cloud": pc, "metadata": sample_meta})

    if save_dir is not None:
        with open(os.path.join(save_dir, "labels.json"), "w") as f:
            json.dump(labels_list, f, indent=2)
        print(f"[CADGenerator] Saved {num_samples} CAD-driven samples to {save_dir}")

    return dataset if save_dir is None else labels_list


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate CAD-driven shaft-in-hole dataset")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--points_per_part", type=int, default=2048)
    parser.add_argument("--save_dir", type=str, default="data/cad_samples")
    parser.add_argument("--num_base_designs", type=int, default=50)
    parser.add_argument("--coord_noise_std_mm", type=float, default=0.01)
    parser.add_argument("--dropout_ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    noise = SyntheticNoiseConfig(
        coord_noise_std_mm=args.coord_noise_std_mm,
        dropout_ratio=args.dropout_ratio,
    )
    generate_shaft_hole_cad_dataset(
        num_samples=args.num_samples,
        points_per_part=args.points_per_part,
        save_dir=args.save_dir,
        noise_cfg=noise,
        num_base_designs=args.num_base_designs,
        seed=args.seed,
    )
