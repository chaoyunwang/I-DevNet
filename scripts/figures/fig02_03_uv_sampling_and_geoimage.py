"""Reproduce Fig. 2 (patch_process.jpg) & Fig. 3 (sample_inverse.jpg): UV sampling, geometric image & inverse plot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.collections as mc
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.geometry.mask_ops import mask_tri, normalize_mask
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.geometry.sampling import build_uv_grid_mapping, inverse_sample_to_mesh
from patch_dev.geometry.uv import parameterize_patch
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from render_utils import export_tri_obj, grid_to_mask_quad_obj, render_mesh_preview


def _save_geo_image_and_mask(grid_coords: np.ndarray, mask: np.ndarray, out_dir: Path, pixel_scale: int = 15) -> None:
    """Export normalized RGB geometric coordinate image & binary mask (from `paper-plot_uv_inverse_sampling.py`)."""
    pc_norm, _, _ = normalize_mask(grid_coords, mask[:, :, None])
    zero_mask = mask == 0
    rgb = np.clip((pc_norm + 1.0) * (255.0 / 2.0), 0.0, 255.0).astype(np.uint8)
    rgb[zero_mask] = 0
    rgb_scaled = np.repeat(np.repeat(rgb, pixel_scale, axis=0), pixel_scale, axis=1)
    Image.fromarray(rgb_scaled, "RGB").save(str(out_dir / "output_image_large.png"))

    mask_u8 = (mask > 0).astype(np.uint8) * 255
    mask_scaled = np.repeat(np.repeat(mask_u8, pixel_scale, axis=0), pixel_scale, axis=1)
    Image.fromarray(mask_scaled, "L").save(str(out_dir / "output_image_large_mask.png"))


def _plot_uv_forward_sampling(
    faces: np.ndarray,
    uvs: np.ndarray,
    quad_2dvert: np.ndarray,
    ori_mask: np.ndarray,
    extend_mask: np.ndarray,
    no_sample_mask: np.ndarray,
    out_dir: Path,
) -> None:
    triang = mtri.Triangulation(uvs[:, 0], uvs[:, 1], faces)
    ori_dots = quad_2dvert[np.where(ori_mask.reshape(-1))[0]]
    ext_dots = quad_2dvert[np.where(extend_mask.reshape(-1))[0]]
    out_dots = quad_2dvert[np.where(no_sample_mask.reshape(-1))[0]]

    for name, xlim, ylim, ms_pt in [
        ("sample.png", [quad_2dvert[:, 0].min() - 0.01, quad_2dvert[:, 0].max() + 0.01],
         [quad_2dvert[:, 1].min() - 0.01, quad_2dvert[:, 1].max() + 0.01], 14),
        ("sample_patch.png", [0.42, 0.52], [0.42, 0.52], 45),
    ]:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.triplot(triang, "go-", alpha=0.85, ms=3.0 if ms_pt < 20 else 5.5, lw=0.8, label="Trimesh")
        if len(ori_dots):
            ax.scatter(ori_dots[:, 0], ori_dots[:, 1], c="red", s=ms_pt, label="Inner sample")
        if len(ext_dots):
            ax.scatter(ext_dots[:, 0], ext_dots[:, 1], c="blue", s=ms_pt, label="Extended boundary")
        if len(out_dots):
            ax.scatter(out_dots[:, 0], out_dots[:, 1], c="black", s=max(4, ms_pt // 3), label="Masked out")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.invert_yaxis()
        ax.set_xlabel("U")
        ax.set_ylabel("V")
        fig.tight_layout()
        fig.savefig(str(out_dir / name), dpi=220)
        plt.close(fig)


def _plot_uv_inverse_sampling(
    uvs: np.ndarray,
    now_mask: np.ndarray,
    ori_mask: np.ndarray,
    extend_mask: np.ndarray,
    no_sample_mask: np.ndarray,
    quad_2dvert: np.ndarray,
    out_dir: Path,
) -> None:
    quad_faces = []
    h, w = now_mask.shape
    for i in range(h - 1):
        for j in range(w - 1):
            if now_mask[i, j] and now_mask[i + 1, j] and now_mask[i + 1, j + 1] and now_mask[i, j + 1]:
                a = i * w + j
                b = (i + 1) * w + j
                c = (i + 1) * w + j + 1
                d = i * w + j + 1
                quad_faces.append([a, b, c, d])
    quads = [quad_2dvert[q] for q in quad_faces]

    ori_dots = quad_2dvert[np.where(ori_mask.reshape(-1))[0]]
    ext_dots = quad_2dvert[np.where(extend_mask.reshape(-1))[0]]
    out_dots = quad_2dvert[np.where(no_sample_mask.reshape(-1))[0]]

    for name, xlim, ylim, ms_pt in [
        ("invers_sample.png", [quad_2dvert[:, 0].min() - 0.01, quad_2dvert[:, 0].max() + 0.01],
         [quad_2dvert[:, 1].min() - 0.01, quad_2dvert[:, 1].max() + 0.01], 14),
        ("invers_sample_patch.png", [0.42, 0.52], [0.42, 0.52], 45),
    ]:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.add_collection(mc.PolyCollection(quads, edgecolors="red", facecolors="none", linewidths=0.7))
        if len(ori_dots):
            ax.scatter(ori_dots[:, 0], ori_dots[:, 1], c="red", s=ms_pt)
        if len(ext_dots):
            ax.scatter(ext_dots[:, 0], ext_dots[:, 1], c="blue", s=ms_pt)
        if len(out_dots):
            ax.scatter(out_dots[:, 0], out_dots[:, 1], c="black", s=max(4, ms_pt // 3))
        ax.scatter(uvs[:, 0], uvs[:, 1], c="green", s=ms_pt * 1.4, label="Inverse-sampled verts")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.invert_yaxis()
        ax.set_xlabel("U")
        ax.set_ylabel("V")
        fig.tight_layout()
        fig.savefig(str(out_dir / name), dpi=220)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Fig. 2 & Fig. 3 UV sampling and geometric image assets.")
    parser.add_argument("--mesh", type=str, default=str(REPO_ROOT / "examples" / "patches" / "patch_simplif.obj"))
    parser.add_argument("--sample-n", type=int, default=32, help="Grid resolution N (32 matches clear Fig. 3 dots; 64 matches network)")
    parser.add_argument("--net-n", type=int, default=64, help="Network grid resolution for Fig. 2 optimization")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "outputs" / "fig02_03"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import trimesh
    mesh = trimesh.load(args.mesh, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64) if (hasattr(mesh.visual, "uv") and mesh.visual.uv is not None) else parameterize_patch(verts, faces)

    # Fig. 3: N x N UV forward & inverse sampling plots (N=32 by default matching sample.png)
    grid_vis, map_vis = build_uv_grid_mapping(verts, faces, uvs, sample_n=args.sample_n)
    now_mask = map_vis.mask.astype(np.uint8)
    # Recompute strictly-inside vs extended boundary masks for exact color distinction
    u_min, v_min = np.min(uvs, axis=0) - 1e-6
    u_max, v_max = np.max(uvs, axis=0) + 1e-6
    U, V = np.meshgrid(np.linspace(u_min, u_max, args.sample_n), np.linspace(v_min, v_max, args.sample_n))
    quad_2dvert = np.stack([U.ravel(), V.ravel()], axis=-1)

    tri_u = uvs[faces]
    ori_mask = np.zeros_like(now_mask)
    for vi in range(args.sample_n):
        for ui in range(args.sample_n):
            p = quad_2dvert[vi * args.sample_n + ui]
            a, b, c = tri_u[:, 0], tri_u[:, 1], tri_u[:, 2]
            v0, v1, v2 = b - a, c - a, p - a
            d00 = np.sum(v0 * v0, axis=1)
            d01 = np.sum(v0 * v1, axis=1)
            d11 = np.sum(v1 * v1, axis=1)
            d20 = np.sum(v2 * v0, axis=1)
            d21 = np.sum(v2 * v1, axis=1)
            den = d00 * d11 - d01 * d01
            valid = np.abs(den) > 1e-12
            v = np.where(valid, (d11 * d20 - d01 * d21) / np.where(valid, den, 1.0), -1.0)
            w = np.where(valid, (d00 * d21 - d01 * d20) / np.where(valid, den, 1.0), -1.0)
            u = 1.0 - v - w
            if np.any(valid & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)):
                ori_mask[vi, ui] = 1
    extend_mask = np.clip(now_mask.astype(int) - ori_mask.astype(int), 0, 1)
    no_sample_mask = 1 - now_mask

    _plot_uv_forward_sampling(faces, uvs, quad_2dvert, ori_mask, extend_mask, no_sample_mask, out_dir)
    _plot_uv_inverse_sampling(uvs, now_mask, ori_mask, extend_mask, no_sample_mask, quad_2dvert, out_dir)

    # Combine Fig. 3 into 2x2 sheet
    fig3, axes3 = plt.subplots(2, 2, figsize=(10, 10))
    for ax, fname, title in zip(
        axes3.ravel(),
        ["sample.png", "sample_patch.png", "invers_sample.png", "invers_sample_patch.png"],
        ["(a) Forward UV Sampling", "(b) Forward Zoom [0.42, 0.52]", "(c) Inverse Sampling", "(d) Inverse Zoom [0.42, 0.52]"],
    ):
        ax.imshow(Image.open(str(out_dir / fname)))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig3.tight_layout()
    fig3.savefig(str(out_dir / "fig03_uv_sampling_and_inverse.png"), dpi=200)
    plt.close(fig3)

    # Fig. 2: 64 x 64 geometric image, mask, quad grids, neural optimization & inverse mesh
    grid_64, map_64 = build_uv_grid_mapping(verts, faces, uvs, sample_n=args.net_n)
    coords_in = grid_64[:, :, :3].astype(np.float32)
    mask_64 = grid_64[:, :, 3]
    _save_geo_image_and_mask(coords_in, mask_64, out_dir, pixel_scale=15)
    grid_to_mask_quad_obj(out_dir / "2-uv_grid.obj", coords_in, mask_64)

    opt = PatchDevelopableOptimizer(DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH)
    grid_opt = opt.optimize_grid(grid_64, opt_iters=2)
    coords_opt = grid_opt[:, :, :3]
    grid_to_mask_quad_obj(out_dir / "3-opt_uv_grid.obj", coords_opt, mask_64)

    inv_verts = inverse_sample_to_mesh(map_64, grid_opt)
    export_tri_obj(out_dir / "4-opt_tri.obj", inv_verts, faces)

    # Composite Fig. 2 overview sheet
    fig2 = plt.figure(figsize=(18, 4.0))
    ax1 = fig2.add_subplot(1, 5, 1, projection="3d")
    render_mesh_preview(ax1, verts, faces, title="1. Input Patch", edge_color="#222222", linewidth=0.2)
    ax2 = fig2.add_subplot(1, 5, 2)
    ax2.imshow(Image.open(str(out_dir / "output_image_large.png")))
    ax2.set_title("2a. Geo Image RGB", fontsize=10)
    ax2.axis("off")
    ax3 = fig2.add_subplot(1, 5, 3)
    ax3.imshow(Image.open(str(out_dir / "output_image_large_mask.png")), cmap="gray")
    ax3.set_title("2b. Mask Grid", fontsize=10)
    ax3.axis("off")
    ax4 = fig2.add_subplot(1, 5, 4, projection="3d")
    q_tris = mask_tri(mask_64.astype(np.uint8))
    render_mesh_preview(ax4, coords_opt.reshape(-1, 3), q_tris, title="3. Optimized 64x64 Grid")
    ax5 = fig2.add_subplot(1, 5, 5, projection="3d")
    render_mesh_preview(ax5, inv_verts, faces, title="4. Inverse-Sampled Output")
    fig2.tight_layout()
    fig2.savefig(str(out_dir / "fig02_pipeline_overview.png"), dpi=200)
    plt.close(fig2)
    print(f"Saved Fig. 2 & Fig. 3 assets to {out_dir}")


if __name__ == "__main__":
    main()
