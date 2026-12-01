"""Reproduce Figs. 15-17 & Appendix Figs. 20-24: Model optimization heatmaps & method comparisons."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.evaluation.visualize import plot_optimization_stages
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from render_utils import (
    compute_gaussian_vertex_colors,
    compute_hausdorff_vertex_colors,
    compute_vertex_distances_pct,
    export_vertex_colored_ply,
    render_mesh_preview,
    save_gaussian_colorbar,
    save_hausdorff_colorbar,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export model comparison PLYs, colorbars, and preview sheets.")
    parser.add_argument("--models-dir", type=str, default=str(REPO_ROOT / "examples" / "models"))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "outputs" / "fig15_17"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_root = Path(args.models_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_hausdorff_colorbar(out_dir / "colorbar_hausdorff.png")
    save_gaussian_colorbar(out_dir / "colorbar_gaussian.png")
    plot_optimization_stages(save_path=out_dir / "fig16_plot_opt_process.png")

    models = ["bunny", "dog", "kitten"]
    method_files = [("input", "input.obj"), ("ours_before_merge", "ours_before_merge.obj"), ("ours_final", "ours_final.obj"), ("zhao2023", "zhao2023.obj")]
    table: Dict[str, Dict[str, Dict[str, float]]] = {}

    # Fig. 17 visual grid (models x methods)
    fig17 = plt.figure(figsize=(16, 11.5))

    for row_idx, mname in enumerate(models):
        mdir = models_root / mname
        sub_out = out_dir / mname
        sub_out.mkdir(parents=True, exist_ok=True)
        table[mname] = {}

        m_in = load_mesh_preserve_topology(mdir / "input.obj")
        v_in, f_in = np.asarray(m_in.vertices), np.asarray(m_in.faces)
        diag = max(float(np.linalg.norm(v_in.max(axis=0) - v_in.min(axis=0))), 1e-12)

        # Collect bilateral distances across compared methods for consistent per-model colorbar scale
        loaded = {}
        all_pct = []
        for key, fn in method_files:
            fp = mdir / fn
            if not fp.exists():
                continue
            m = load_mesh_preserve_topology(fp)
            v, f = np.asarray(m.vertices), np.asarray(m.faces)
            loaded[key] = (v, f)
            g_rgba = compute_gaussian_vertex_colors(v, f)
            export_vertex_colored_ply(sub_out / f"{key}_gaussian.ply", v, f, g_rgba)

            if key != "input":
                d_fwd = compute_vertex_distances_pct(v_in, v, diag=diag)
                d_bwd = compute_vertex_distances_pct(v, v_in, diag=diag)
                all_pct.append(np.concatenate([d_fwd, d_bwd]))
                table[mname][key] = {**compute_hausdorff_metrics(v_in, v), **compute_developability_metrics(v, f)}
            else:
                table[mname][key] = compute_developability_metrics(v, f)

        vmax = float(np.percentile(np.concatenate(all_pct), 96.0)) if all_pct else 1.0

        # Render appendix bilateral Hausdorff sheet per model (Figs. 22-24)
        comp_keys = [k for k in ("ours_final", "zhao2023") if k in loaded]
        if comp_keys:
            fig_h = plt.figure(figsize=(4.5 * len(comp_keys), 7.5))
            for ci, key in enumerate(comp_keys):
                v_m, f_m = loaded[key]
                d_fwd = compute_vertex_distances_pct(v_in, v_m, diag=diag)
                d_bwd = compute_vertex_distances_pct(v_m, v_in, diag=diag)
                rgba_fwd = compute_hausdorff_vertex_colors(d_fwd, vmin=0.0, vmax=vmax)
                rgba_bwd = compute_hausdorff_vertex_colors(d_bwd, vmin=0.0, vmax=vmax)
                export_vertex_colored_ply(sub_out / f"in_to_{key}_hausdorff.ply", v_in, f_in, rgba_fwd)
                export_vertex_colored_ply(sub_out / f"{key}_to_in_hausdorff.ply", v_m, f_m, rgba_bwd)

                ax_t = fig_h.add_subplot(2, len(comp_keys), ci + 1, projection="3d")
                render_mesh_preview(ax_t, v_in, f_in, vertex_rgba=rgba_fwd, elev=15, azim=-75, title=f"Input -> {key}")
                ax_b = fig_h.add_subplot(2, len(comp_keys), len(comp_keys) + ci + 1, projection="3d")
                render_mesh_preview(
                    ax_b, v_m, f_m, vertex_rgba=rgba_bwd, elev=15, azim=-75,
                    title=f"{key} -> Input (d_Ha={table[mname][key]['d_Ha']:.3f}%)",
                )
            fig_h.suptitle(f"{mname.capitalize()} Bilateral Hausdorff Heatmaps (Appendix)", fontsize=12, fontweight="bold")
            fig_h.tight_layout()
            fig_h.savefig(str(out_dir / f"fig_appendix_{mname}_hausdorff.png"), dpi=190)
            plt.close(fig_h)

        # Add row to Fig. 17 sheet
        for col_idx, (key, _) in enumerate(method_files):
            if key not in loaded:
                continue
            v_m, f_m = loaded[key]
            mstats = table[mname][key]
            ax = fig17.add_subplot(len(models), len(method_files), row_idx * len(method_files) + col_idx + 1, projection="3d")
            subtitle = f"{mname} / {key}\nN_P={mstats['N_P']}, |K|={mstats['K_mean']:.4f}"
            if "d_Ha" in mstats:
                subtitle += f"\nd_Ha={mstats['d_Ha']:.3f}%"
            render_mesh_preview(ax, v_m, f_m, elev=15, azim=-75, title=subtitle)

    fig17.tight_layout()
    fig17.savefig(str(out_dir / "fig17_compare_methods.png"), dpi=190)
    plt.close(fig17)
    (out_dir / "comparison_metrics.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"Saved model comparisons, PLYs, and metrics to {out_dir}")


if __name__ == "__main__":
    main()
