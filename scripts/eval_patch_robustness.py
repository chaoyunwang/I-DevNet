"""Reproduce Section 4.2 patch experiments: smooth, hole, sampled, and Gaussian-noise robustness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import (
    add_gaussian_noise_to_mesh,
    load_mesh_preserve_topology,
    save_obj_with_uv,
)
from patch_dev.inference.optimizer import PatchDevelopableOptimizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate neural patch optimization across smooth, hole, and noisy patches.")
    parser.add_argument("--patches-dir", type=str, default=str(REPO_ROOT / "examples" / "patches"))
    parser.add_argument("--coarse-model", type=str, default=str(DEFAULT_COARSE_PTH))
    parser.add_argument("--fine-model", type=str, default=str(DEFAULT_FINE_PTH))
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default=None, help="Optional directory to save optimized patches")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdir = Path(args.patches_dir)
    opt = PatchDevelopableOptimizer(args.coarse_model, args.fine_model)

    experiments = [
        ("cad_patch.obj", "Fair/CAD Patch (Fig. 6)", 0.0),
        ("cad_hole.obj", "Hole Patch (Fig. 9)", 0.0),
        ("patch_811v.obj", "Sampled Patch 811v (Fig. 7)", 0.0),
        ("patch_239v.obj", "Sampled Patch 239v (Fig. 7)", 0.0),
        ("cad_patch.obj", "Noise N(0.5) (Fig. 10)", 0.5),
        ("cad_patch.obj", "Noise N(1.0) (Fig. 10)", 1.0),
        ("cad_patch.obj", "Noise N(2.0) (Fig. 10)", 2.0),
    ]

    print("| Experiment | V | K_mean (in -> opt) | K_red (%) | d_{H-a} (%) | Time (s) |")
    print("| --- | ---: | --- | ---: | ---: | ---: |")

    for fname, label, noise_pct in experiments:
        fpath = pdir / fname
        if not fpath.exists():
            continue
        mesh = load_mesh_preserve_topology(fpath)
        verts_base = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        verts_in = add_gaussian_noise_to_mesh(verts_base, noise_pct, seed=42)
        uv_in = getattr(mesh.visual, "uv", None)

        res = opt.optimize_patch(verts_in, faces, uv_coords=uv_in, opt_iters=args.iters)
        verts_out = res["vertices_opt"]

        dev_in = compute_developability_metrics(verts_in, faces)
        dev_out = compute_developability_metrics(verts_out, faces)
        haus = compute_hausdorff_metrics(verts_in, verts_out, weld_vertices=False)
        k_red = ((dev_in["K_mean"] - dev_out["K_mean"]) / dev_in["K_mean"] * 100.0) if dev_in["K_mean"] > 1e-12 else 0.0

        print(
            f"| {label} | {len(verts_in)} | {dev_in['K_mean']:.5f} -> {dev_out['K_mean']:.5f} | "
            f"{k_red:.1f}% | {haus['d_Ha']:.3f}% | {res['timing']['total_s']:.3f} |"
        )

        if args.output_dir:
            out_name = f"{fpath.stem}_noise{noise_pct}.obj" if noise_pct > 0 else f"{fpath.stem}_opt.obj"
            save_obj_with_uv(Path(args.output_dir) / out_name, verts_out, faces, uv=res["mapping"].uv_coords)


if __name__ == "__main__":
    main()
