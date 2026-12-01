"""Matplotlib plotting and headless mesh preview rendering utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from ..geometry.mesh_utils import compute_vertex_angle_deficits


DEFAULT_STAGE_DATA: Dict[str, Dict[str, List[float]]] = {
    "stages": ["(a)", "(b)", "(c)", "(d)", "(e)"],
    "K_mean": {
        "Bunny": [0.04440, 0.00646, 0.00296, 0.00007, 0.00007],
        "Dog": [0.06109, 0.01546, 0.00694, 0.00008, 0.00008],
        "Kitten": [0.01173, 0.00488, 0.00218, 0.00010, 0.00010],
    },
    "d_Ha": {
        "Bunny": [0.0, 0.317, 0.335, 0.378, 0.382],
        "Dog": [0.0, 0.323, 0.404, 0.484, 0.485],
        "Kitten": [0.0, 0.240, 0.265, 0.316, 0.323],
    },
}


def plot_optimization_stages(
    stage_data: Optional[Dict] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Reproduce Fig. 11: K_mean and d_{H-a} across stages (a)-(e)."""
    data = stage_data or DEFAULT_STAGE_DATA
    x = data["stages"]

    fig, ax1 = plt.subplots(figsize=(10, 7))
    if "(c)" in x:
        ax1.axvline(x=x.index("(c)"), color="black", linestyle=(0, (5, 2)), linewidth=2.0)

    for name, vals in data["K_mean"].items():
        ax1.plot(x, vals, label=f"$K_{{mean}}$_{name}", marker="o", markersize=8, linewidth=2.2)

    ax1.set_xlabel("Optimization stage", fontsize=14)
    ax1.set_ylabel("$K_{mean}$ (rad)", fontsize=14)

    ax2 = ax1.twinx()
    for name, vals in data["d_Ha"].items():
        ax2.plot(x, vals, label=f"$d_{{H-a}}$_{name}", marker="s", markersize=8, linestyle="--", linewidth=2.2)

    ax2.set_ylabel("$d_{H-a}$ (%)", fontsize=14)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))

    ax1.grid(True, linewidth=0.8, alpha=0.5)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.78), fontsize=10)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.22), fontsize=10)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out), dpi=200)
    return fig


def plot_curvature_histogram(
    defects: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Interior Vertex Angle Defect Distribution",
) -> plt.Figure:
    """Plot log10 histogram of absolute interior angle deficits."""
    vals = np.log10(np.abs(np.asarray(defects, dtype=np.float64)) + 1e-9)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vals, bins=50, color="skyblue", edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel("Angle Defect (radians)")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"$10^{{{int(val)}}}$"))
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out), dpi=180)
    return fig


def plot_hausdorff_histogram(
    d_ours_pct: Sequence[float],
    d_compare_pct: Optional[Sequence[float]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot Hausdorff error distribution histogram for one or two methods."""
    n_rows = 2 if d_compare_pct is not None else 1
    fig, axs = plt.subplots(n_rows, 1, sharex=True, figsize=(8, 4 * n_rows))
    if n_rows == 1:
        axs = [axs]

    mean1 = float(np.mean(d_ours_pct))
    axs[0].hist(d_ours_pct, bins=50, color="steelblue", alpha=0.8, label="Ours")
    axs[0].axvline(mean1, color="k", linestyle="--", linewidth=1.8, label=f"Mean: {mean1:.3f}%")
    axs[0].set_title("Ours")
    axs[0].legend()
    axs[0].grid(True, alpha=0.4)
    axs[0].set_ylabel("Frequency")

    if d_compare_pct is not None:
        mean2 = float(np.mean(d_compare_pct))
        axs[1].hist(d_compare_pct, bins=50, color="indianred", alpha=0.8, label="Baseline")
        axs[1].axvline(mean2, color="k", linestyle="--", linewidth=1.8, label=f"Mean: {mean2:.3f}%")
        axs[1].set_title("Baseline")
        axs[1].legend()
        axs[1].grid(True, alpha=0.4)
        axs[1].set_ylabel("Frequency")

    axs[-1].set_xlabel("Vertex-to-Surface Distance (% of bbox diagonal)")
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out), dpi=180)
    return fig


def render_mesh_comparison_png(
    verts_in: np.ndarray,
    faces_in: np.ndarray,
    verts_opt: np.ndarray,
    faces_opt: np.ndarray,
    save_path: Union[str, Path],
    title_in: str = "Input",
    title_opt: str = "Optimized",
) -> plt.Figure:
    """Render side-by-side 3D previews colored by discrete Gaussian curvature."""
    fig = plt.figure(figsize=(10, 5))
    for col, (v, f, ttl) in enumerate([(verts_in, faces_in, title_in), (verts_opt, faces_opt, title_opt)], start=1):
        ax = fig.add_subplot(1, 2, col, projection="3d")
        defects, _ = compute_vertex_angle_deficits(v, f)
        face_vals = np.mean(np.abs(defects[f]), axis=1)
        norm_vals = np.clip(face_vals / max(float(np.percentile(face_vals, 95)), 1e-4), 0.0, 1.0)
        colors = plt.cm.coolwarm(0.5 + 0.5 * norm_vals)
        poly = Poly3DCollection(v[f], facecolors=colors, edgecolor=(0.2, 0.2, 0.2, 0.15), linewidth=0.2)
        ax.add_collection3d(poly)
        mins = v.min(axis=0)
        maxs = v.max(axis=0)
        center = 0.5 * (mins + maxs)
        half = 0.55 * float(np.max(maxs - mins))
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_title(ttl)
        ax.set_axis_off()

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=180)
    return fig
