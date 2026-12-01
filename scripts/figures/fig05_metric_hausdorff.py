"""Reproduce Fig. 5 (metric_hausdorff.jpg): Comparing d_H, d_{H-99}, and d_{H-a} on Input vs Smooth vs Zhao2023."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.metrics import compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from render_utils import (
    compute_hausdorff_vertex_colors,
    compute_vertex_distances_pct,
    export_vertex_colored_ply,
    render_mesh_preview,
    save_hausdorff_colorbar,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Fig. 5 bilateral Hausdorff metric comparison.")
    parser.add_argument("--input", type=str, default=str(REPO_ROOT / "examples" / "models" / "bunny" / "input.obj"))
    parser.add_argument("--smooth", type=str, default=str(REPO_ROOT / "examples" / "models" / "bunny" / "smooth_input.obj"))
    parser.add_argument("--zhao", type=str, default=str(REPO_ROOT / "examples" / "models" / "bunny" / "zhao2023.obj"))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "outputs" / "fig05"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    m_in = load_mesh_preserve_topology(args.input)
    m_sm = load_mesh_preserve_topology(args.smooth)
    m_zh = load_mesh_preserve_topology(args.zhao)

    v_in, f_in = np.asarray(m_in.vertices), np.asarray(m_in.faces)
    v_sm, f_sm = np.asarray(m_sm.vertices), np.asarray(m_sm.faces)
    v_zh, f_zh = np.asarray(m_zh.vertices), np.asarray(m_zh.faces)

    diag = max(float(np.linalg.norm(v_in.max(axis=0) - v_in.min(axis=0))), 1e-12)
    metrics_smooth = compute_hausdorff_metrics(v_in, v_sm)
    metrics_zhao = compute_hausdorff_metrics(v_in, v_zh)

    d_sm_pct = compute_vertex_distances_pct(v_sm, v_in, diag=diag)
    d_zh_pct = compute_vertex_distances_pct(v_zh, v_in, diag=diag)
    vmax = float(np.percentile(np.concatenate([d_sm_pct, d_zh_pct]), 98.0))

    col_sm = compute_hausdorff_vertex_colors(d_sm_pct, vmin=0.0, vmax=vmax)
    col_zh = compute_hausdorff_vertex_colors(d_zh_pct, vmin=0.0, vmax=vmax)

    export_vertex_colored_ply(out_dir / "smooth_hausdorff.ply", v_sm, f_sm, col_sm)
    export_vertex_colored_ply(out_dir / "zhao2023_hausdorff.ply", v_zh, f_zh, col_zh)
    save_hausdorff_colorbar(out_dir / "colorbar_hausdorff.png")

    summary = {"smooth": metrics_smooth, "zhao2023": metrics_zhao}
    (out_dir / "fig05_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(14.5, 4.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    render_mesh_preview(ax1, v_in, f_in, elev=15, azim=-75, title="Input Bunny")

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    render_mesh_preview(
        ax2, v_sm, f_sm, vertex_rgba=col_sm, elev=15, azim=-75,
        title=f"(a) Smooth\nd_H={metrics_smooth['d_H']:.3f}% | d_H99={metrics_smooth['d_H99']:.3f}% | d_Ha={metrics_smooth['d_Ha']:.3f}%",
    )

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    render_mesh_preview(
        ax3, v_zh, f_zh, vertex_rgba=col_zh, elev=15, azim=-75,
        title=f"(b) Zhao et al. (2023)\nd_H={metrics_zhao['d_H']:.3f}% | d_H99={metrics_zhao['d_H99']:.3f}% | d_Ha={metrics_zhao['d_Ha']:.3f}%",
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(str(out_dir / "fig05_metric_hausdorff.png"), dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("Fig. 5 metrics:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
