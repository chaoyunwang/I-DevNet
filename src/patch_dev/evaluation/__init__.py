"""Evaluation metrics (Section 3.4) and publication visualization helpers."""

from .metrics import (
    compute_developability_metrics,
    compute_hausdorff_metrics,
    evaluate_mesh_pair,
)
from .visualize import (
    plot_curvature_histogram,
    plot_hausdorff_histogram,
    plot_optimization_stages,
    render_mesh_comparison_png,
)

__all__ = [
    "compute_hausdorff_metrics",
    "compute_developability_metrics",
    "evaluate_mesh_pair",
    "plot_optimization_stages",
    "plot_curvature_histogram",
    "plot_hausdorff_histogram",
    "render_mesh_comparison_png",
]
