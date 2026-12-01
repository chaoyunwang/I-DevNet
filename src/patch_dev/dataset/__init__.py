"""Surface patch dataset generation tools (Section 3.3)."""

from .bezier_surface import (
    bernstein_poly,
    bezier_grid_to_trimesh_arrays,
    discrete_grid_gaussian_stats,
    edge_length_variance,
    evaluate_bezier_surface,
    generate_bezier_dataset,
    generate_single_bezier_patch,
    normalize_grid_unit_ball,
    select_uv_segment,
)
from .generator import (
    add_masks_to_bezier_grids,
    extract_near_developable_patches,
    filter_low_coverage_samples,
    generate_bezier_mask,
    inspect_dataset_dir,
    sample_multiresolution_patches,
)

__all__ = [
    "bernstein_poly",
    "evaluate_bezier_surface",
    "select_uv_segment",
    "normalize_grid_unit_ball",
    "edge_length_variance",
    "discrete_grid_gaussian_stats",
    "generate_single_bezier_patch",
    "bezier_grid_to_trimesh_arrays",
    "generate_bezier_dataset",
    "generate_bezier_mask",
    "add_masks_to_bezier_grids",
    "extract_near_developable_patches",
    "sample_multiresolution_patches",
    "filter_low_coverage_samples",
    "inspect_dataset_dir",
]
