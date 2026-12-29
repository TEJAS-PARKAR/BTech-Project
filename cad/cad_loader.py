"""
CAD Input & Conversion Module
==============================
Supports two CAD workflows for two-component mechanical assemblies:
  - Workflow A: Single CAD assembly file containing two components in their
    assembled positions (STEP, IGES, STL, OBJ, PLY, 3MF, GLB/GLTF).
  - Workflow B: Two separate CAD files (Part A and Part B) combined using
    an explicit user-supplied relative transformation (translation + rotation)
    or assembly metadata.

Uses trimesh + cascadio (OpenCascade) for CAD loading and tessellation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import trimesh


SUPPORTED_CAD_EXTENSIONS = {
    ".step", ".stp", ".iges", ".igs",
    ".stl", ".obj", ".ply", ".off", ".3mf", ".glb", ".gltf",
}


class CADInputError(ValueError):
    """Raised when a CAD file is missing, invalid, or lacks two components."""


@dataclass
class RelativePose:
    """Rigid transformation applied to Part B relative to Part A."""
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # XYZ Euler (degrees)
    matrix: Optional[np.ndarray] = None  # Optional explicit 4x4 homogeneous matrix

    def to_matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous transformation matrix."""
        if self.matrix is not None:
            mat = np.asarray(self.matrix, dtype=np.float64)
            if mat.shape != (4, 4):
                raise CADInputError(f"Expected 4x4 transform matrix, got {mat.shape}")
            return mat

        rx, ry, rz = np.radians(self.rotation_deg)
        rot = trimesh.transformations.euler_matrix(rx, ry, rz, axes="sxyz")
        trans = trimesh.transformations.translation_matrix(self.translation)
        return trans @ rot


@dataclass
class LoadedAssembly:
    """Container for two validated Trimesh components in a shared coordinate frame."""
    part_a: trimesh.Trimesh
    part_b: trimesh.Trimesh
    workflow: str  # "single_assembly" or "two_parts"
    source_paths: List[str]
    part_names: Tuple[str, str] = ("Part A", "Part B")
    warnings: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


def _validate_mesh(mesh: trimesh.Trimesh, name: str) -> List[str]:
    """Validate mesh geometry and return non-fatal warnings."""
    if not isinstance(mesh, trimesh.Trimesh):
        raise CADInputError(f"{name} did not produce a valid triangle mesh.")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise CADInputError(f"{name} has empty geometry (0 vertices or 0 faces).")
    if not np.isfinite(mesh.vertices).all():
        raise CADInputError(f"{name} contains NaN or Inf vertex coordinates.")
    if mesh.area <= 1e-12:
        raise CADInputError(f"{name} has near-zero surface area ({mesh.area:.3e}).")

    warnings: List[str] = []
    if not mesh.is_watertight:
        warnings.append(f"{name} is not watertight; volume-based checks may be approximate.")
    # Ensure consistent normals
    mesh.fix_normals()
    return warnings


def _load_raw_geometries(file_path: str) -> List[Tuple[str, trimesh.Trimesh]]:
    """
    Load a CAD or mesh file into a list of (name, Trimesh) in world coordinates.
    Supports STEP/IGES via cascadio (OpenCascade) and standard mesh formats.
    """
    if not os.path.exists(file_path):
        raise CADInputError(f"CAD file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_CAD_EXTENSIONS:
        raise CADInputError(
            f"Unsupported CAD format '{ext}'. Supported: {sorted(SUPPORTED_CAD_EXTENSIONS)}"
        )

    try:
        loaded = trimesh.load(file_path, process=False)
    except Exception as exc:
        raise CADInputError(f"Failed to load CAD file '{file_path}': {exc}") from exc

    parts: List[Tuple[str, trimesh.Trimesh]] = []

    if isinstance(loaded, trimesh.Scene):
        # Dump scene nodes with world transforms applied
        dumped = loaded.dump(concatenate=False)
        for idx, geom in enumerate(dumped):
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                name = str(geom.metadata.get("name", f"component_{idx}"))
                parts.append((name, geom))
    elif isinstance(loaded, trimesh.Trimesh):
        # Merge duplicate vertices (common in STL) before checking connected components
        loaded.merge_vertices()
        split_meshes = loaded.split(only_watertight=False)
        if len(split_meshes) > 1:
            for idx, m in enumerate(split_meshes):
                if len(m.faces) > 0:
                    parts.append((f"component_{idx}", m))
        else:
            parts.append((os.path.basename(file_path), loaded))
    else:
        raise CADInputError(
            f"Unsupported loaded geometry type {type(loaded).__name__} from '{file_path}'."
        )

    if not parts:
        raise CADInputError(f"No valid 3D mesh geometry found in '{file_path}'.")

    return parts


def load_single_cad_assembly(file_path: str) -> LoadedAssembly:
    """
    Workflow A: Load a single CAD assembly file containing two components
    in their assembled relative positions.
    """
    parts = _load_raw_geometries(file_path)
    warnings: List[str] = []

    if len(parts) < 2:
        raise CADInputError(
            f"Workflow A requires 2 distinct components in '{file_path}', "
            f"but found {len(parts)}. Use Workflow B for two separate CAD files."
        )

    if len(parts) > 2:
        # Sort by face count / volume and keep the two largest components with a warning
        parts = sorted(parts, key=lambda item: item[1].area, reverse=True)
        warnings.append(
            f"Found {len(parts)} bodies in '{os.path.basename(file_path)}'; "
            f"using the two largest components ('{parts[0][0]}', '{parts[1][0]}')."
        )
        parts = parts[:2]

    (name_a, mesh_a), (name_b, mesh_b) = parts[0], parts[1]
    warnings.extend(_validate_mesh(mesh_a, name_a))
    warnings.extend(_validate_mesh(mesh_b, name_b))

    return LoadedAssembly(
        part_a=mesh_a,
        part_b=mesh_b,
        workflow="single_assembly",
        source_paths=[file_path],
        part_names=(name_a, name_b),
        warnings=warnings,
        metadata={
            "part_a_bounds": mesh_a.bounds.tolist(),
            "part_b_bounds": mesh_b.bounds.tolist(),
        },
    )


def load_two_cad_parts(
    part_a_path: str,
    part_b_path: str,
    relative_pose: Optional[RelativePose] = None,
    pose_metadata_path: Optional[str] = None,
) -> LoadedAssembly:
    """
    Workflow B: Load two separate CAD files (Part A and Part B) and place Part B
    using an explicit relative transformation or assembly metadata.
    Never silently guesses an alignment.
    """
    parts_a = _load_raw_geometries(part_a_path)
    parts_b = _load_raw_geometries(part_b_path)
    warnings: List[str] = []

    if len(parts_a) > 1:
        mesh_a = trimesh.util.concatenate([m for _, m in parts_a])
        warnings.append(f"Part A had {len(parts_a)} sub-bodies; concatenated into Part A.")
    else:
        mesh_a = parts_a[0][1]

    if len(parts_b) > 1:
        mesh_b = trimesh.util.concatenate([m for _, m in parts_b])
        warnings.append(f"Part B had {len(parts_b)} sub-bodies; concatenated into Part B.")
    else:
        mesh_b = parts_b[0][1]

    mesh_a = mesh_a.copy()
    mesh_b = mesh_b.copy()

    # Resolve relative pose from metadata if requested, otherwise explicit pose
    if relative_pose is None and pose_metadata_path is not None:
        import json
        with open(pose_metadata_path, "r") as f:
            meta = json.load(f)
        relative_pose = RelativePose(
            translation=tuple(meta.get("translation", (0.0, 0.0, 0.0))),
            rotation_deg=tuple(meta.get("rotation_deg", (0.0, 0.0, 0.0))),
            matrix=meta.get("matrix"),
        )

    if relative_pose is None:
        relative_pose = RelativePose()
        warnings.append(
            "No relative pose supplied for Part B; using identity transform (0,0,0)."
        )

    transform = relative_pose.to_matrix()
    mesh_b.apply_transform(transform)

    name_a = os.path.basename(part_a_path)
    name_b = os.path.basename(part_b_path)
    warnings.extend(_validate_mesh(mesh_a, name_a))
    warnings.extend(_validate_mesh(mesh_b, name_b))

    return LoadedAssembly(
        part_a=mesh_a,
        part_b=mesh_b,
        workflow="two_parts",
        source_paths=[part_a_path, part_b_path],
        part_names=(name_a, name_b),
        warnings=warnings,
        metadata={
            "relative_transform": transform.tolist(),
            "part_a_bounds": mesh_a.bounds.tolist(),
            "part_b_bounds": mesh_b.bounds.tolist(),
        },
    )


def experimental_auto_fit_pose(part_a: trimesh.Trimesh, part_b: trimesh.Trimesh) -> RelativePose:
    """
    EXPERIMENTAL PLACEMENT SUGGESTION ONLY.
    Aligns Part B's centroid to Part A's centroid as a rough starting point.
    Must NOT be used as the default source of the intended assembly pose.
    """
    delta = part_a.centroid - part_b.centroid
    return RelativePose(translation=(float(delta[0]), float(delta[1]), float(delta[2])))
