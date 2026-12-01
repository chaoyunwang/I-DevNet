"""Optimize a segmented multi-patch mesh through neural inference and two-stage post-processing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import (
    extract_seams_from_split_mesh,
    load_mesh_preserve_topology,
    save_obj_with_uv,
)
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from patch_dev.postprocess.interior_opt import optimize_mesh_interiors
from patch_dev.postprocess.slit_boundary import optimize_slit_boundary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize a segmented mesh (Neural + Stage 1 Slit + Stage 2 Interior).")
    parser.add_argument("--input", type=str, required=True, help="Segmented input .obj (split patches or welded + --seams)")
    parser.add_argument("--output", type=str, required=True, help="Output optimized .obj path")
    parser.add_argument("--seams", type=str, default=None, help="Optional JSON file listing [[v0, v1], ...] seam edges")
    parser.add_argument("--coarse-model", type=str, default=str(DEFAULT_COARSE_PTH))
    parser.add_argument("--fine-model", type=str, default=str(DEFAULT_FINE_PTH))
    parser.add_argument("--iters", type=int, default=2, help="Coarse-to-fine neural passes")
    parser.add_argument("--sample-n", type=int, default=64)
    parser.add_argument("--slit-postprocess", action="store_true", help="Run Stage 1 slit boundary optimization")
    parser.add_argument("--interior-postprocess", action="store_true", help="Run Stage 2 interior L-BFGS-B optimization")
    parser.add_argument("--kappa-th", type=float, default=5e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mesh = load_mesh_preserve_topology(args.input)
    raw_verts = np.asarray(mesh.vertices, dtype=np.float64)
    raw_faces = np.asarray(mesh.faces, dtype=np.int64)

    if args.seams:
        seam_payload = json.loads(Path(args.seams).read_text(encoding="utf-8"))
        raw_seams = seam_payload["seams"] if isinstance(seam_payload, dict) else seam_payload
        seam_edges = [tuple(e) for e in raw_seams]
        verts, faces = raw_verts, raw_faces
    else:
        verts, faces, seam_edges = extract_seams_from_split_mesh(raw_verts, raw_faces)

    opt = PatchDevelopableOptimizer(args.coarse_model, args.fine_model)
    neural_res = opt.optimize_segmented_mesh(
        verts,
        faces,
        seam_edges=seam_edges if seam_edges else None,
        opt_iters=args.iters,
        sample_n=args.sample_n,
    )
    verts_cur = neural_res["vertices_opt"]
    faces_cur = faces

    # Reference vertex normals for tangent-plane energy
    mesh.fix_normals()
    import trimesh

    ref_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    ref_normals = np.asarray(ref_mesh.vertex_normals, dtype=np.float64)

    if args.slit_postprocess and seam_edges:
        s1 = optimize_slit_boundary(
            opt_vertices=verts_cur,
            faces=faces_cur,
            seam_edges=seam_edges,
            ref_vertices=verts,
            ref_normals=ref_normals,
        )
        verts_cur = s1["vertices_opt"]
        print(f"Stage 1 slit boundary: 1-ring loss {s1['slit_1ring_loss_before']:.5f} -> {s1['slit_1ring_loss_after']:.5f}")

    if args.interior_postprocess:
        s2 = optimize_mesh_interiors(
            opt_vertices=verts_cur,
            faces=faces_cur,
            ref_vertices=verts,
            ref_normals=ref_normals,
            seam_edges=seam_edges if seam_edges else None,
            kappa_th=args.kappa_th,
        )
        verts_cur = s2["vertices_opt"]
        faces_cur = s2["faces_opt"]
        print(
            f"Stage 2 interior ({s2['num_patches']} patches): "
            f"K_max {s2['angle_max_before']:.5f} -> {s2['angle_max_after']:.5f} | converged={s2['all_converged']}"
        )

    save_obj_with_uv(args.output, verts_cur, faces_cur)
    haus = compute_hausdorff_metrics(verts, verts_cur)
    dev = compute_developability_metrics(verts_cur, faces_cur, kappa_th=args.kappa_th)
    print(f"Saved optimized mesh -> {args.output}")
    print(f"  N_P={dev['N_P']}, K_mean={dev['K_mean']:.6f}, K_max={dev['K_max']:.6f}, d_Ha={haus['d_Ha']:.3f}%, d_H={haus['d_H']:.3f}%")


if __name__ == "__main__":
    main()
