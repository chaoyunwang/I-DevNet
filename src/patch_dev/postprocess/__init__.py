"""Two-stage numerical post-processing (Section 3.5 & Algorithm 1) and patch merging."""

from .interior_opt import (
    local_remesh_around_vertex,
    optimize_mesh_interiors,
    optimize_patch_interior,
)
from .patch_merge import (
    find_mergeable_patch_pairs,
    merge_patches_by_seam_edges,
)
from .slit_boundary import (
    angle_deficit_loss_and_grad,
    group_seam_chains,
    optimize_slit_boundary,
)

__all__ = [
    "angle_deficit_loss_and_grad",
    "group_seam_chains",
    "optimize_slit_boundary",
    "local_remesh_around_vertex",
    "optimize_patch_interior",
    "optimize_mesh_interiors",
    "find_mergeable_patch_pairs",
    "merge_patches_by_seam_edges",
]
