"""
Common Point-Cloud Representation & Mesh Sampling
=================================================
Converts a LoadedAssembly (two Trimesh components in a shared coordinate frame)
into the common 7D point-cloud representation:

    (x, y, z, nx, ny, nz, part_id)

Preserves original physical dimensions and units (e.g. millimeters).
Samples Part A and Part B separately before combining.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import trimesh

from cad.cad_loader import LoadedAssembly, CADInputError


def sample_mesh_with_normals(
    mesh: trimesh.Trimesh,
    n_points: int,
    part_id: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sample `n_points` uniformly over the surface of `mesh`, returning (n_points, 7)
    array with columns [x, y, z, nx, ny, nz, part_id].
    """
    if n_points <= 0:
        raise ValueError(f"n_points must be positive, got {n_points}")

    if rng is None:
        rng = np.random.default_rng()

    seed = int(rng.integers(0, 2**31 - 1))
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
    normals = mesh.face_normals[face_idx].copy()

    # Guard against degenerate zero normals
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    bad = (norms[:, 0] < 1e-8) | (~np.isfinite(norms[:, 0]))
    if bad.any():
        normals[bad] = np.array([0.0, 0.0, 1.0])
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.clip(norms, 1e-8, None)

    pids = np.full((n_points, 1), float(part_id), dtype=np.float32)
    pc = np.concatenate([pts.astype(np.float32), normals.astype(np.float32), pids], axis=-1)
    return pc


def assembly_to_point_cloud(
    assembly: LoadedAssembly,
    points_per_part: int = 2048,
    center_assembly: bool = True,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Convert a LoadedAssembly into the common 7D point-cloud representation.

    Args:
        assembly:        LoadedAssembly containing part_a and part_b in the same frame.
        points_per_part: Number of surface points sampled per component (default 2048).
        center_assembly: If True, translate the combined assembly centroid to (0, 0, 0)
                         WITHOUT rescaling (preserves physical dimensions and units).
        seed:            Optional random seed for reproducible sampling.

    Returns:
        point_cloud: (2 * points_per_part, 7) float32 array [x, y, z, nx, ny, nz, part_id]
        meta:        dict with assembly scale, centroid, bounds, and warnings
    """
    rng = np.random.default_rng(seed)

    pc_a = sample_mesh_with_normals(assembly.part_a, points_per_part, part_id=0, rng=rng)
    pc_b = sample_mesh_with_normals(assembly.part_b, points_per_part, part_id=1, rng=rng)

    point_cloud = np.concatenate([pc_a, pc_b], axis=0)

    if not np.isfinite(point_cloud).all():
        raise CADInputError("Generated point cloud contains non-finite values.")

    centroid = point_cloud[:, :3].mean(axis=0).copy()
    if center_assembly:
        point_cloud[:, :3] -= centroid

    # Compute physical bounding extents (preserved, never divided away)
    xyz = point_cloud[:, :3]
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))

    meta = {
        "workflow": assembly.workflow,
        "part_names": assembly.part_names,
        "points_per_part": points_per_part,
        "total_points": len(point_cloud),
        "centroid": centroid.tolist(),
        "bbox_diag": bbox_diag,
        "bbox_extents": (bbox_max - bbox_min).tolist(),
        "warnings": list(assembly.warnings),
    }
    return point_cloud, meta
