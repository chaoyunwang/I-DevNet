"""Reproduce Fig. 7 (drag_patch.jpg): Real-time developable patch optimization during progressive dragging."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from render_utils import compute_gaussian_vertex_colors, export_tri_obj, export_vertex_colored_ply, render_mesh_preview


def _apply_gaussian_drag(
    base_verts: np.ndarray,
    handle_idx: int,
    displacement: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Smooth proportional-editing Gaussian displacement around `handle_idx`."""
    d2 = np.sum((base_verts - base_verts[handle_idx]) ** 2, axis=1)
    weights = np.exp(-d2 / (2.0 * max(radius, 1e-6) ** 2))
    return base_verts + weights[:, None] * displacement[None, :]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Fig. 7 progressive drag-and-drop patch optimization.")
    parser.add_argument("--mesh", type=str, default=str(REPO_ROOT / "examples" / "patches" / "patch_811v.obj"))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "outputs" / "fig07"))
    parser.add_argument("--opt-iters", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = load_mesh_preserve_topology(args.mesh)
    v0 = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64) if (hasattr(mesh.visual, "uv") and mesh.visual.uv is not None) else None

    diag = float(np.linalg.norm(v0.max(axis=0) - v0.min(axis=0)))
    # Choose peak vertex near center-top as drag handle
    centroid = v0.mean(axis=0)
    handle_idx = int(np.argmin(np.linalg.norm(v0[:, :2] - centroid[:2], axis=1)))
    drag_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    opt = PatchDevelopableOptimizer(DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH)
    _, mapping = opt.prepare_patch(v0, faces, uv_coords=uvs, sample_n=64)

    scales = [0.0, 0.08, 0.16, 0.24, 0.32]
    labels = ["Input", "(a) Stage 1", "(b) Stage 2", "(c) Stage 3", "(d) Stage 4"]
    records: List[Dict[str, float]] = []

    fig = plt.figure(figsize=(18, 7.2))
    for col, (sc, lbl) in enumerate(zip(scales, labels)):
        v_drag = _apply_gaussian_drag(v0, handle_idx, drag_dir * (sc * diag), radius=0.28 * diag)
        t0 = time.perf_counter()
        v_opt = opt.update_deformed_patch(mapping, v_drag, faces, opt_iters=args.opt_iters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        m_in = compute_developability_metrics(v_drag, faces)
        m_out = compute_developability_metrics(v_opt, faces)
        records.append({
            "stage": lbl,
            "drag_scale": sc,
            "infer_ms": round(elapsed_ms, 2),
            "K_mean_in": m_in["K_mean"],
            "K_mean_opt": m_out["K_mean"],
        })

        export_tri_obj(out_dir / f"stage{col}_input.obj", v_drag, faces)
        export_tri_obj(out_dir / f"stage{col}_opt.obj", v_opt, faces)
        col_opt = compute_gaussian_vertex_colors(v_opt, faces)
        export_vertex_colored_ply(out_dir / f"stage{col}_opt_gauss.ply", v_opt, faces, col_opt)

        ax_top = fig.add_subplot(2, 5, col + 1, projection="3d")
        render_mesh_preview(ax_top, v_drag, faces, title=f"{lbl}\n|K|={m_in['K_mean']:.4f}")
        ax_bot = fig.add_subplot(2, 5, col + 6, projection="3d")
        render_mesh_preview(
            ax_bot, v_opt, faces, vertex_rgba=col_opt,
            title=f"Optimized ({elapsed_ms:.1f} ms)\n|K|={m_out['K_mean']:.5f}",
        )

    (out_dir / "fig07_drag_metrics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    fig.tight_layout()
    fig.savefig(str(out_dir / "fig07_drag_patch.png"), dpi=200)
    plt.close(fig)
    print(f"Saved Fig. 7 drag-and-drop sequence to {out_dir}")


if __name__ == "__main__":
    main()
