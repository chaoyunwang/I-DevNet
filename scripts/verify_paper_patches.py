"""Experiment 3: Benchmark all 25 exact Section 4.2 patches from `examples/paper_patches/`."""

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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology, save_obj_with_uv
from patch_dev.inference.optimizer import PatchDevelopableOptimizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark all 25 paper patches vs original _opt references.")
    p.add_argument("--patches-dir", default=str(REPO_ROOT / "examples" / "paper_patches"))
    p.add_argument("--output-dir", default=str(REPO_ROOT / "experiments" / "paper_patches_eval"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pdir = Path(args.patches_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    opt = PatchDevelopableOptimizer(DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH)

    rows: List[Dict[str, object]] = []
    group_avgs: Dict[str, Dict[str, float]] = {}

    for gname, cases in manifest.items():
        g_rows = []
        for c in cases:
            m_in = load_mesh_preserve_topology(pdir / c["input"])
            m_ref = load_mesh_preserve_topology(pdir / c["ref_opt"])
            v_in, f_in = np.asarray(m_in.vertices, dtype=np.float64), np.asarray(m_in.faces, dtype=np.int64)
            v_ref, f_ref = np.asarray(m_ref.vertices, dtype=np.float64), np.asarray(m_ref.faces, dtype=np.int64)

            t0 = time.perf_counter()
            res = opt.optimize_patch(v_in, f_in, opt_iters=2, sample_n=64)
            v_ours = res["vertices_opt"]
            total_ms = (time.perf_counter() - t0) * 1000.0

            d_in = compute_developability_metrics(v_in, f_in)
            d_ours = compute_developability_metrics(v_ours, f_in)
            d_ref = compute_developability_metrics(v_ref, f_ref)
            h_in = compute_hausdorff_metrics(v_in, v_ours)
            h_ref = compute_hausdorff_metrics(v_ref, v_ours)
            red = (d_in["K_mean"] - d_ours["K_mean"]) / max(d_in["K_mean"], 1e-12) * 100.0

            save_obj_with_uv(out_dir / gname / f"{c['name']}_ours.obj", v_ours, f_in)
            row = {
                "group": gname,
                "name": c["name"],
                "verts": len(v_in),
                "faces": len(f_in),
                "K_mean_input": round(d_in["K_mean"], 6),
                "K_mean_ours": round(d_ours["K_mean"], 6),
                "K_mean_ref_opt": round(d_ref["K_mean"], 6),
                "K_reduction_pct": round(red, 2),
                "d_Ha_vs_input_pct": round(h_in["d_Ha"], 4),
                "d_Ha_vs_ref_pct": round(h_ref["d_Ha"], 4),
                "infer_ms": round(res["timing"]["inference_s"] * 1000.0, 2),
                "total_ms": round(total_ms, 2),
            }
            rows.append(row)
            g_rows.append(row)

        group_avgs[gname] = {
            "count": len(g_rows),
            "avg_K_in": float(np.mean([r["K_mean_input"] for r in g_rows])),
            "avg_K_ours": float(np.mean([r["K_mean_ours"] for r in g_rows])),
            "avg_K_ref": float(np.mean([r["K_mean_ref_opt"] for r in g_rows])),
            "avg_reduction_pct": float(np.mean([r["K_reduction_pct"] for r in g_rows])),
            "avg_d_Ha_vs_ref_pct": float(np.mean([r["d_Ha_vs_ref_pct"] for r in g_rows])),
        }

    report = {"summary_by_group": group_avgs, "cases": rows}
    (out_dir / "patch_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot summary comparison bar chart
    groups = list(group_avgs.keys())
    x = np.arange(len(groups))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w, [group_avgs[g]["avg_K_in"] for g in groups], width=w, label="Input |K|_mean", color="#8E9BAE")
    ax.bar(x, [group_avgs[g]["avg_K_ours"] for g in groups], width=w, label="Ours Repro |K|_mean", color="#4A90E2")
    ax.bar(x + w, [group_avgs[g]["avg_K_ref"] for g in groups], width=w, label="Paper Ref _opt |K|_mean", color="#50C878")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=15, ha="right")
    ax.set_ylabel("Mean |Gaussian Curvature| (rad)")
    ax.set_title("Section 4.2 Exact Paper Patches Benchmark (25 Cases from patch_noise.blend)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(out_dir / "patch_benchmark_summary.png"), dpi=200)
    plt.close(fig)

    print(json.dumps(group_avgs, indent=2))


if __name__ == "__main__":
    main()
