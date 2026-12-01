"""Geometry, conformal UV parameterization, and bidirectional grid sampling utilities."""

from .mask_ops import (
    convert_mask,
    denormalize_mask,
    grid_npy_to_obj,
    mask_extend,
    mask_quad,
    mask_tri,
    normalize_mask,
    obj_to_grid_npy,
    optimized_generate_mask,
    save_quad_obj,
)
from .mesh_utils import (
    add_gaussian_noise_to_mesh,
    compute_vertex_angle_deficits,
    extract_seams_from_split_mesh,
    identify_boundary_vertices,
    load_mesh_preserve_topology,
    save_obj_with_uv,
    split_mesh_by_seams,
    split_mesh_connected_components,
)
from .sampling import (
    UVGridMapping,
    barycentric_coordinates,
    build_uv_grid_mapping,
    forward_deform_to_grid,
    inverse_sample_to_mesh,
)
from .uv import compute_lscm_uv, parameterize_patch

__all__ = [
    "normalize_mask",
    "denormalize_mask",
    "convert_mask",
    "mask_extend",
    "optimized_generate_mask",
    "mask_quad",
    "mask_tri",
    "save_quad_obj",
    "grid_npy_to_obj",
    "obj_to_grid_npy",
    "compute_lscm_uv",
    "parameterize_patch",
    "UVGridMapping",
    "barycentric_coordinates",
    "build_uv_grid_mapping",
    "forward_deform_to_grid",
    "inverse_sample_to_mesh",
    "load_mesh_preserve_topology",
    "save_obj_with_uv",
    "identify_boundary_vertices",
    "compute_vertex_angle_deficits",
    "split_mesh_by_seams",
    "split_mesh_connected_components",
    "extract_seams_from_split_mesh",
    "add_gaussian_noise_to_mesh",
]
