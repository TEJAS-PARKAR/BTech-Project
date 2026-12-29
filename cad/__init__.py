"""CAD Input, Conversion, and Point-Cloud Sampling Package."""

from cad.cad_loader import (
    CADInputError,
    LoadedAssembly,
    RelativePose,
    SUPPORTED_CAD_EXTENSIONS,
    experimental_auto_fit_pose,
    load_single_cad_assembly,
    load_two_cad_parts,
)
from cad.point_sampler import (
    assembly_to_point_cloud,
    sample_mesh_with_normals,
)

__all__ = [
    "CADInputError",
    "LoadedAssembly",
    "RelativePose",
    "SUPPORTED_CAD_EXTENSIONS",
    "experimental_auto_fit_pose",
    "load_single_cad_assembly",
    "load_two_cad_parts",
    "assembly_to_point_cloud",
    "sample_mesh_with_normals",
]
