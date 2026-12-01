"""Reproduce Appendix Fig. 19 (sample_resolution.jpg): Sampling error analysis at 32x32, 64x64, 128x128."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.metrics import compute_hausdorff_metrics
from patch_dev.geometry.mask_ops import mask_tri
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.geometry.sampling import build_uv_grid_mapping, inverse_sample_to_mesh
from patch_dev.geometry.uv import parameterize_patch
from render_utils import (
    compute_gaussian_vertex_colors,
    compute_hausdorff_vertex_colors,
    compute_vertex_distances_pct,
    export_vertex_colored_ply,
    grid_to_mask_quad_obj,
    render_mesh_preview,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Appendix Fig. 19 sampling error vs resolution.")
    parser.add_argument("--mesh", type=str, default=str(REPO_ROOT / "examples" / "patches" / "patch_811v.obj"))
    parser.add_argument("--resolutions", type=str, default="32,64,128")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "outputs" / "fig19"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_list = [int(x.strip()) for x in args.resolutions.split(",") if x.strip()]

    mesh = load_mesh_preserve_topology(args.mesh)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64) if (hasattr(mesh.visual, "uv") and mesh.visual.uv is not None) else parameterize_patch(verts, faces)
    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-12)

    g_rgba = compute_gaussian_vertex_colors(verts, faces)
    export_vertex_colored_ply(out_dir / "input_gaussian.ply", verts, faces, g_rgba)

    recons = []
    all_pct = []
    stats: List[Dict[str, float]] = []

    for n in res_list:
        grid, mapping = build_uv_grid_mapping(verts, faces, uvs, sample_n=n)
        v_rec = inverse_sample_to_mesh(mapping, grid)
        hm = compute_hausdorff_metrics(verts, v_rec, weld_vertices=False)
        d_pct = compute_vertex_distances_pct(v_rec, verts, diag=diag)
        all_pct.append(d_pct)
        recons.append((n, grid, v_rec, d_pct, hm))
        grid_to_mask_quad_obj(out_dir / f"ori_{n}_uvgrid.obj", grid[:, :, :3], grid[:, :, 3])
        stats.append({"sample_n": n, **hm})

    vmax = float(np.percentile(np.concatenate(all_pct), 98.0)) if all_pct else 0.1

    cols = 1 + len(res_list)
    fig = plt.figure(figsize=(4.2 * cols, 7.6))

    ax_tl = fig.add_subplot(2, cols, 1, projection="3d")
    render_mesh_preview(ax_tl, verts, faces, title=f"Input Patch\n(v={len(verts)}, f={len(faces)})", edge_color="#222222", linewidth=0.2)
    ax_bl = fig.add_subplot(2, cols, cols + 1, projection="3d")
    render_mesh_preview(ax_bl, verts, faces, vertex_rgba=g_rgba, title="Input Gaussian Curvature")

    for i, (n, grid, v_rec, d_pct, hm) in enumerate(recons):
        q_tris = mask_tri(grid[:, :, 3].astype(np.uint8))
        ax_t = fig.add_subplot(2, cols, 2 + i, projection="3d")
        render_mesh_preview(ax_t, grid[:, :, :3].reshape(-1, 3), q_tris, title=f"{n}x{n} UV Grid")

        h_rgba = compute_hausdorff_vertex_colors(d_pct, vmin=0.0, vmax=vmax)
        export_vertex_colored_ply(out_dir / f"ori_{n}_hausdorff.ply", v_rec, faces, h_rgba)
        ax_b = fig.add_subplot(2, cols, cols + 2 + i, projection="3d")
        render_mesh_preview(
            ax_b, v_rec, faces, vertex_rgba=h_rgba,
            title=f"{n}x{n} Recon Error\nd_Ha={hm['d_Ha']:.4f}%, d_H={hm['d_H']:.4f}%",
        )

    fig.tight_layout()
    fig.savefig(str(out_dir / "fig19_sample_resolution.png"), dpi=200)
    plt.close(fig)
    (out_dir / "fig19_resolution_metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Sampling error stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
