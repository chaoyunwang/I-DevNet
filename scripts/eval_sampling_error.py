"""Reproduce Appendix Fig. 14: UV forward/inverse sampling error at 32x32, 64x64, 128x128."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from patch_dev.evaluation.metrics import compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.geometry.sampling import build_uv_grid_mapping, inverse_sample_to_mesh
from patch_dev.geometry.uv import parameterize_patch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate UV grid sampling & inverse reconstruction error (Fig. 14).")
    parser.add_argument("--input", type=str, default=str(REPO_ROOT / "examples" / "patches" / "patch_811v.obj"))
    parser.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mesh = load_mesh_preserve_topology(args.input)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = parameterize_patch(verts, faces, uv_coords=getattr(mesh.visual, "uv", None), method="auto")

    print(f"Mesh: {args.input} (V={len(verts)}, F={len(faces)})")
    print("| Resolution | Valid Pixels | d_{H-a} (%) | d_{H-99} (%) | d_H (%) | Mean Vertex Error (%) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-12)
    for n in args.resolutions:
        grid, mapping = build_uv_grid_mapping(verts, faces, uvs, sample_n=n)
        recon = inverse_sample_to_mesh(mapping, grid)
        haus = compute_hausdorff_metrics(verts, recon, weld_vertices=False)
        v_err = float(np.mean(np.linalg.norm(verts - recon, axis=1)) / diag * 100.0)
        valid_px = int(np.sum(grid[:, :, 3] > 0))
        print(f"| {n}x{n} | {valid_px} | {haus['d_Ha']:.4f}% | {haus['d_H99']:.4f}% | {haus['d_H']:.4f}% | {v_err:.4f}% |")


if __name__ == "__main__":
    main()
