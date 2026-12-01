"""Standalone papercraft unfolding & A4 PDF layout generator (no Blender required)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon as MplPolygon
import numpy as np

from ..geometry.mesh_utils import load_mesh_preserve_topology, split_mesh_connected_components
from ..geometry.uv import compute_lscm_uv

try:
    from rectpack import PackingBin, newPacker  # type: ignore
except ImportError:
    newPacker = None
    PackingBin = None


PALETTE = [
    "#7FABD1", "#91CCC0", "#E3BBED", "#E8DF92", "#B5CE4E",
    "#EFBC91", "#F58F7A", "#BED0F9", "#D4E6BC", "#B58C9A",
]


def _triangle_areas_3d(verts: np.ndarray, faces: np.ndarray) -> float:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(0.5 * np.sum(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)))


def _triangle_areas_2d(uv: np.ndarray, faces: np.ndarray) -> float:
    u0, u1, u2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    e1, e2 = u1 - u0, u2 - u0
    return float(0.5 * np.sum(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])))


def _ordered_boundary_loops_2d(faces: np.ndarray) -> List[List[int]]:
    edge_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    adj: Dict[int, List[int]] = defaultdict(list)
    for f in faces:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            edge_counts[(min(a, b), max(a, b))] += 1
    for f in faces:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            if edge_counts[(min(a, b), max(a, b))] == 1:
                adj[a].append(b)
    visited = set()
    loops: List[List[int]] = []
    for s, nxts in adj.items():
        for nxt in nxts:
            if (s, nxt) in visited:
                continue
            loop = [s]
            c, n = s, nxt
            while True:
                visited.add((c, n))
                if n == s:
                    break
                loop.append(n)
                cands = [v for v in adj.get(n, []) if (n, v) not in visited]
                if not cands:
                    break
                c, n = n, cands[0]
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def _shelf_pack(
    rects: List[Tuple[int, float, float]],
    bin_w: float,
    bin_h: float,
) -> List[List[Tuple[int, float, float, float, float, bool]]]:
    """Simple shelf-packing fallback when ``rectpack`` is not installed."""
    sorted_r = sorted(rects, key=lambda r: max(r[1], r[2]), reverse=True)
    pages: List[List[Tuple[int, float, float, float, float, bool]]] = [[]]
    cur_x, cur_y, row_h = 0.0, 0.0, 0.0

    for rid, w, h in sorted_r:
        rot = False
        if w > bin_w and h <= bin_w:
            w, h, rot = h, w, True
        if cur_x + w > bin_w:
            cur_x = 0.0
            cur_y += row_h
            row_h = 0.0
        if cur_y + h > bin_h:
            pages.append([])
            cur_x, cur_y, row_h = 0.0, 0.0, 0.0
        pages[-1].append((rid, cur_x, cur_y, w, h, rot))
        cur_x += w
        row_h = max(row_h, h)
    return [p for p in pages if p]


def export_papercraft_pdf(
    mesh_path: Union[str, Path],
    output_pdf: Union[str, Path],
    paper_width_mm: float = 210.0,
    paper_height_mm: float = 297.0,
    margin_mm: float = 5.0,
) -> Dict[str, object]:
    """Unfold each developable patch into 2D, pack onto A4 pages, and save a printable PDF."""
    mesh = load_mesh_preserve_topology(mesh_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    patches = split_mesh_connected_components(verts, faces)

    unfolded: List[Dict] = []
    for idx, p in enumerate(patches, start=1):
        pv, pf = p["vertices"], p["faces"]
        uv = compute_lscm_uv(pv, pf)
        a3 = _triangle_areas_3d(pv, pf)
        a2 = max(_triangle_areas_2d(uv, pf), 1e-12)
        uv_iso = uv * np.sqrt(a3 / a2)
        uv_iso -= uv_iso.min(axis=0)

        loops = _ordered_boundary_loops_2d(pf)
        outer = max(loops, key=len) if loops else list(range(len(pv)))
        poly_2d = uv_iso[outer]
        span = uv_iso.max(axis=0)
        unfolded.append(
            {
                "id": idx,
                "uv": uv_iso,
                "faces": pf,
                "poly": poly_2d,
                "w": float(span[0]),
                "h": float(span[1]),
                "color": PALETTE[(idx - 1) % len(PALETTE)],
            }
        )

    avail_w = paper_width_mm - 2.0 * margin_mm
    avail_h = paper_height_mm - 2.0 * margin_mm
    max_patch_dim = max(max(u["w"], u["h"]) for u in unfolded)
    scale = (0.85 * min(avail_w, avail_h)) / max(max_patch_dim, 1e-8)

    pad = 4.0
    rects = [(u["id"], u["w"] * scale + pad, u["h"] * scale + pad) for u in unfolded]
    by_id = {u["id"]: u for u in unfolded}

    packed_pages: List[List[Tuple[int, float, float, float, float, bool]]] = []
    if newPacker is not None:
        packer = newPacker(rotation=True, bin_algo=PackingBin.Global)
        for rid, rw, rh in rects:
            packer.add_rect(rw, rh, rid=rid)
        packer.add_bin(avail_w, avail_h, count=len(rects) + 1)
        packer.pack()
        for abin in packer:
            page_items = []
            for rect in abin:
                u = by_id[rect.rid]
                orig_w = u["w"] * scale + pad
                rot = abs(rect.width - orig_w) > 1e-3
                page_items.append((rect.rid, rect.x, rect.y, rect.width, rect.height, rot))
            if page_items:
                packed_pages.append(page_items)
    else:
        packed_pages = _shelf_pack(rects, avail_w, avail_h)

    out_path = Path(output_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(out_path)) as pdf:
        for page_idx, items in enumerate(packed_pages, start=1):
            fig, ax = plt.subplots(figsize=(paper_width_mm / 25.4, paper_height_mm / 25.4))
            ax.set_xlim(0.0, paper_width_mm)
            ax.set_ylim(0.0, paper_height_mm)
            ax.set_aspect("equal")
            ax.axis("off")

            for rid, rx, ry, _, _, rot in items:
                u = by_id[rid]
                poly = u["poly"] * scale
                if rot:
                    # 90-degree clockwise rotation inside bounding box
                    poly = np.column_stack([poly[:, 1], u["w"] * scale - poly[:, 0]])
                poly = poly + np.array([margin_mm + rx + pad * 0.5, margin_mm + ry + pad * 0.5])
                patch = MplPolygon(poly, closed=True, facecolor=u["color"], edgecolor="black", linewidth=0.6, alpha=0.85)
                ax.add_patch(patch)
                cx, cy = poly.mean(axis=0)
                ax.text(cx, cy, f"P{rid}", ha="center", va="center", fontsize=11, fontweight="bold")

            ax.set_title(f"Papercraft Pattern - Page {page_idx}/{len(packed_pages)}", fontsize=10)
            fig.tight_layout(pad=0.2)
            pdf.savefig(fig)
            plt.close(fig)

    return {
        "output_pdf": str(out_path),
        "num_patches": len(unfolded),
        "num_pages": len(packed_pages),
        "scale_mm_per_unit": scale,
    }
