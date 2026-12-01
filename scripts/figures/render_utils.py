"""Shared figure rendering utilities: colorbars, union-bbox RGBA auto-crop, vertex heatmaps, PLY/OBJ export."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.geometry.mesh_utils import compute_vertex_angle_deficits


def save_hausdorff_colorbar(
    out_path: Union[str, Path],
    width: float = 1.6,
    height: float = 8.0,
    dpi: int = 300,
) -> Path:
    """Save tickless vertical white-to-red Hausdorff distance colorbar (ported from color_bar.py)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmap = LinearSegmentedColormap.from_list("white_red", [(1.0, 1.0, 1.0), (1.0, 0.0, 0.0)])
    norm = plt.Normalize(0.0, 1.0)
    fig, ax = plt.subplots(figsize=(width, height))
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="vertical")
    cb.set_label("")
    cb.set_ticks([])
    fig.tight_layout()
    fig.savefig(str(out), dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def save_gaussian_colorbar(
    out_path: Union[str, Path],
    width: float = 1.6,
    height: float = 8.0,
    dpi: int = 300,
) -> Path:
    """Save tickless vertical `bwr` Gaussian curvature colorbar (ported from color_bar.py)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("bwr")
    norm = plt.Normalize(-1.0, 1.0)
    fig, ax = plt.subplots(figsize=(width, height))
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="vertical")
    cb.set_label("")
    cb.set_ticks([])
    fig.tight_layout()
    fig.savefig(str(out), dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def auto_crop_rgba_folder(
    input_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    suffix: str = "_cropped",
) -> Tuple[Tuple[int, int, int, int], List[Path]]:
    """Batch-crop transparent PNGs using their shared union alpha bounding box (`auto_crop_image_rgba.py`)."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir) if output_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pngs = sorted(p for p in in_dir.glob("*.png") if not p.stem.endswith(suffix))
    if not pngs:
        raise FileNotFoundError(f"No .png files found in {in_dir}")

    bboxes = []
    for p in pngs:
        im = Image.open(str(p)).convert("RGBA")
        bb = im.split()[-1].getbbox()
        if bb is not None:
            bboxes.append(bb)
    if not bboxes:
        raise RuntimeError(f"All .png images in {in_dir} are completely transparent.")

    union_box = (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )

    written: List[Path] = []
    for p in pngs:
        im = Image.open(str(p)).convert("RGBA").crop(union_box)
        dst = out_dir / f"{p.stem}{suffix}.png"
        im.save(str(dst))
        written.append(dst)
    return union_box, written


def compute_gaussian_vertex_colors(
    vertices: np.ndarray,
    faces: np.ndarray,
    lo_pct: float = 10.0,
    hi_pct: float = 90.0,
) -> np.ndarray:
    """Compute per-vertex RGBA colors (`bwr` style) from discrete angle deficits matching `op_visualization.py`."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    defects, interior_mask = compute_vertex_angle_deficits(verts, tris)
    curvs = np.where(interior_mask, defects, 0.0)

    abs_vals = np.abs(curvs)
    lo_v = float(np.percentile(abs_vals, lo_pct))
    hi_v = float(np.percentile(abs_vals, hi_pct))
    denom = max(hi_v - lo_v, 1e-12)

    rgba = np.ones((len(verts), 4), dtype=np.float32)
    for i, c in enumerate(curvs):
        ac = max(min(abs(float(c)), hi_v), lo_v)
        val = (ac - lo_v) / denom
        k = val if c >= 0 else -val
        k = max(min(k, 1.0), -1.0)
        if k < 0:
            t = k + 1.0
            rgba[i] = (t, t, 1.0, 1.0)
        else:
            rgba[i] = (1.0, 1.0 - k, 1.0 - k, 1.0)
    return rgba


def compute_vertex_distances_pct(
    src_vertices: np.ndarray,
    ref_vertices: np.ndarray,
    diag: Optional[float] = None,
) -> np.ndarray:
    """Nearest vertex-to-vertex distances expressed as percentage of reference bounding-box diagonal."""
    v1 = np.asarray(src_vertices, dtype=np.float64)
    v2 = np.asarray(ref_vertices, dtype=np.float64)
    if diag is None:
        diag = max(float(np.linalg.norm(v1.max(axis=0) - v1.min(axis=0))), 1e-12)
    dists, _ = cKDTree(v2).query(v1)
    return dists / diag * 100.0


def compute_hausdorff_vertex_colors(
    dists_pct: np.ndarray,
    lo_pct: float = 10.0,
    hi_pct: float = 95.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Map distance percentages to white-to-red RGBA `[0, 1]` colors."""
    lo = float(np.percentile(dists_pct, lo_pct)) if vmin is None else float(vmin)
    hi = float(np.percentile(dists_pct, hi_pct)) if vmax is None else float(vmax)
    denom = max(hi - lo, 1e-12)
    t = np.clip((dists_pct - lo) / denom, 0.0, 1.0).astype(np.float32)
    rgba = np.ones((len(dists_pct), 4), dtype=np.float32)
    rgba[:, 1] = 1.0 - t
    rgba[:, 2] = 1.0 - t
    return rgba


def export_vertex_colored_ply(
    path: Union[str, Path],
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_rgba: np.ndarray,
) -> Path:
    """Export an ASCII PLY mesh with per-vertex RGBA colors importable by Blender/MeshLab."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    cols = np.clip(np.round(np.asarray(vertex_rgba) * 255.0), 0, 255).astype(np.uint8)
    if cols.shape[1] == 3:
        alpha = np.full((len(cols), 1), 255, dtype=np.uint8)
        cols = np.concatenate([cols, alpha], axis=1)

    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
        f"element face {len(tris)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    with open(out, "w", encoding="utf-8") as f:
        f.write(header)
        for v, c in zip(verts, cols):
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])} {int(c[3])}\n")
        for tri in tris:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")
    return out


def grid_to_mask_quad_obj(
    path: Union[str, Path],
    grid_coords: np.ndarray,
    mask: np.ndarray,
) -> Path:
    """Export valid quads of a sampled grid (`mask_quad` port from `figure_generate_mask_grid.py`) to OBJ."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = mask.shape
    verts = np.asarray(grid_coords, dtype=np.float64).reshape(-1, 3)

    quads: List[Tuple[int, int, int, int]] = []
    for i in range(h - 1):
        for j in range(w - 1):
            if mask[i, j] and mask[i + 1, j] and mask[i + 1, j + 1] and mask[i, j + 1]:
                a = i * w + j + 1
                b = (i + 1) * w + j + 1
                c = (i + 1) * w + (j + 1) + 1
                d = i * w + (j + 1) + 1
                quads.append((a, b, c, d))

    with open(out, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for a, b, c, d in quads:
            f.write(f"f {a} {b} {c} {d}\n")
    return out


def export_tri_obj(path: Union[str, Path], vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Write a simple triangle mesh `.obj` preserving exact vertex indices."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    with open(out, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in tris:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")
    return out


def render_mesh_preview(
    ax: plt.Axes,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_rgba: Optional[np.ndarray] = None,
    elev: float = 24.0,
    azim: float = -58.0,
    title: str = "",
    base_rgb: Tuple[float, float, float] = (0.498, 0.671, 0.820),
    edge_color: str = "none",
    linewidth: float = 0.15,
    max_faces_plot: int = 12000,
) -> None:
    """Headless shaded 3D mesh preview on a Matplotlib 3D Axes with equal aspect ratio."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) > max_faces_plot:
        step = max(1, len(tris) // max_faces_plot)
        tris_draw = tris[::step]
    else:
        tris_draw = tris

    tri_pts = verts[tris_draw]
    v0 = tri_pts[:, 1] - tri_pts[:, 0]
    v1 = tri_pts[:, 2] - tri_pts[:, 0]
    normals = np.cross(v0, v1)
    norms = np.clip(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12, None)
    normals = normals / norms

    # Directional studio-like key light + ambient fill
    light_dir = np.array([0.45, -0.55, 0.70], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    shade = np.clip(0.42 + 0.58 * np.abs(normals @ light_dir), 0.25, 1.0)

    if vertex_rgba is not None:
        face_rgb = np.mean(np.asarray(vertex_rgba)[tris_draw][:, :, :3], axis=1)
        # Keep pure heatmap clarity with gentle shading
        face_rgb = np.clip(face_rgb * (0.78 + 0.22 * shade[:, None]), 0.0, 1.0)
    else:
        face_rgb = np.clip(np.asarray(base_rgb)[None, :] * shade[:, None], 0.0, 1.0)

    poly = Poly3DCollection(tri_pts, facecolors=face_rgb, edgecolors=edge_color, linewidths=linewidth)
    ax.add_collection3d(poly)

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    half = max(float(np.max(bmax - bmin)) * 0.55, 1e-4)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10, pad=4)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Figure rendering utilities CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cb = sub.add_parser("colorbar", help="Export tickless Hausdorff and Gaussian colorbars")
    p_cb.add_argument("--output-dir", required=True)

    p_ac = sub.add_parser("autocrop", help="Union-bbox crop all RGBA PNGs in a directory")
    p_ac.add_argument("--input-dir", required=True)
    p_ac.add_argument("--output-dir", default=None)
    p_ac.add_argument("--suffix", default="_cropped")

    args = parser.parse_args()
    if args.cmd == "colorbar":
        out = Path(args.output_dir)
        p1 = save_hausdorff_colorbar(out / "colorbar_hausdorff.png")
        p2 = save_gaussian_colorbar(out / "colorbar_gaussian.png")
        print(f"Saved colorbars: {p1}, {p2}")
    elif args.cmd == "autocrop":
        box, files = auto_crop_rgba_folder(args.input_dir, args.output_dir, suffix=args.suffix)
        print(f"Cropped {len(files)} PNGs to shared bbox {box}")


if __name__ == "__main__":
    _cli()
