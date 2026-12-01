"""Optimize a single triangular patch (.obj) or masked grid (.npy) for developability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from scipy.spatial import cKDTree

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.evaluation.visualize import render_mesh_comparison_png
from patch_dev.geometry.mask_ops import mask_quad, save_quad_obj
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology, save_obj_with_uv
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from patch_dev.postprocess.interior_opt import optimize_patch_interior


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize a single patch (.obj or .npy) for developability.")
    parser.add_argument("--input", type=str, required=True, help="Input triangular .obj or (64,64,4) .npy file")
    parser.add_argument("--output", type=str, required=True, help="Output .obj path")
    parser.add_argument("--coarse-model", type=str, default=str(DEFAULT_COARSE_PTH))
    parser.add_argument("--fine-model", type=str, default=str(DEFAULT_FINE_PTH))
    parser.add_argument("--iters", type=int, default=2, help="Coarse-to-fine neural passes (0, 1, or 2+)")
    parser.add_argument("--sample-n", type=int, default=64, help="UV grid sampling resolution")
    parser.add_argument("--uv-method", type=str, default="auto", choices=["auto", "lscm", "igl"])
    parser.add_argument("--postprocess", action="store_true", help="Run Stage 2 L-BFGS-B interior refinement")
    parser.add_argument("--kappa-th", type=float, default=5e-4, help="Gaussian curvature threshold for Stage 2")
    parser.add_argument("--preview-png", type=str, default=None, help="Optional side-by-side PNG render path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    opt = PatchDevelopableOptimizer(args.coarse_model, args.fine_model)

    if in_path.suffix.lower() == ".npy":
        arr = np.load(str(in_path))
        grid_opt = opt.optimize_grid(arr, opt_iters=args.iters)
        mask = grid_opt[:, :, 3]
        quads = mask_quad(mask)
        save_quad_obj(args.output, grid_opt[:, :, :3].reshape(-1, 3), quads)
        print(f"Optimized grid .npy -> {args.output}")
        return

    mesh = load_mesh_preserve_topology(in_path)
    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    faces_in = np.asarray(mesh.faces, dtype=np.int64)
    uv_in = getattr(mesh.visual, "uv", None)

    res = opt.optimize_patch(
        verts_in,
        faces_in,
        uv_coords=uv_in,
        opt_iters=args.iters,
        sample_n=args.sample_n,
        uv_method=args.uv_method,
    )
    verts_out = res["vertices_opt"]
    faces_out = faces_in.copy()

    if args.postprocess:
        mesh.fix_normals()
        v_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        pp = optimize_patch_interior(
            patch_vertices=verts_out,
            patch_faces=faces_out,
            ref_kdtree=cKDTree(verts_in),
            ref_vertices=verts_in,
            ref_normals=v_normals,
            kappa_th=args.kappa_th,
        )
        verts_out = pp["vertices"]
        faces_out = pp["faces"]

    save_obj_with_uv(args.output, verts_out, faces_out, uv=res["mapping"].uv_coords if len(verts_out) == len(verts_in) else None)

    dev_in = compute_developability_metrics(verts_in, faces_in, kappa_th=args.kappa_th)
    dev_out = compute_developability_metrics(verts_out, faces_out, kappa_th=args.kappa_th)
    haus = compute_hausdorff_metrics(verts_in, verts_out)
    t = res["timing"]

    print(f"Optimized patch saved to {args.output}")
    print(f"  Timing (neural): sampling={t['sampling_s']:.3f}s, inference={t['inference_s']:.4f}s, inverse={t['inverse_s']:.4f}s")
    print(f"  K_mean: {dev_in['K_mean']:.6f} -> {dev_out['K_mean']:.6f} | K_max: {dev_in['K_max']:.6f} -> {dev_out['K_max']:.6f}")
    print(f"  d_H={haus['d_H']:.3f}%, d_H99={haus['d_H99']:.3f}%, d_Ha={haus['d_Ha']:.3f}%")

    if args.preview_png:
        render_mesh_comparison_png(verts_in, faces_in, verts_out, faces_out, args.preview_png)
        print(f"  Preview saved to {args.preview_png}")


if __name__ == "__main__":
    main()
