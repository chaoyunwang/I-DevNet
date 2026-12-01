"""In-Blender UV unfolding, A4 packing, glue-tab generation, and papercraft PDF export."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import bpy
import bmesh
import numpy as np
from bpy.props import StringProperty

try:
    from rectpack import PackingBin, newPacker  # type: ignore
except ImportError:
    newPacker = None
    PackingBin = None


def _render_pages_pdf(out_pdf: Path, pages, a4_w: float, a4_h: float, margin: float, pad: float, scale: float) -> None:
    """Export A4 papercraft pages using matplotlib PdfPages or Pillow PDF fallback."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.patches import Polygon as MplPolygon

        with PdfPages(str(out_pdf)) as pdf:
            for page_items in pages:
                if not page_items:
                    continue
                fig, ax = plt.subplots(figsize=(8.27, 11.69))
                ax.set_xlim(0, a4_w)
                ax.set_ylim(0, a4_h)
                ax.set_aspect("equal")
                ax.axis("off")
                for p, rx, ry in page_items:
                    poly = p["poly"] * scale + np.array([margin + rx + 0.5 * pad, margin + ry + 0.5 * pad])
                    ax.add_patch(
                        MplPolygon(poly, closed=True, facecolor=p["color"], edgecolor="black", linewidth=0.5, alpha=0.85)
                    )
                    center = poly.mean(axis=0)
                    ax.text(center[0], center[1], f"P{p['id']}", ha="center", va="center", fontsize=11)
                fig.tight_layout(pad=0.2)
                pdf.savefig(fig)
                plt.close(fig)
    except ImportError:
        from PIL import Image, ImageDraw

        px_per_mm = 7.2
        w_px = int(round(a4_w * px_per_mm))
        h_px = int(round(a4_h * px_per_mm))
        pil_pages = []
        for page_items in pages:
            if not page_items:
                continue
            img = Image.new("RGB", (w_px, h_px), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            for p, rx, ry in page_items:
                poly = p["poly"] * scale + np.array([margin + rx + 0.5 * pad, margin + ry + 0.5 * pad])
                pts_px = [(float(x * px_per_mm), float(h_px - y * px_per_mm)) for x, y in poly]
                fill_rgb = tuple(int(max(0, min(255, round(c * 255)))) for c in p["color"])
                draw.polygon(pts_px, fill=fill_rgb, outline=(0, 0, 0))
                cx = float(poly[:, 0].mean() * px_per_mm)
                cy = float(h_px - poly[:, 1].mean() * px_per_mm)
                draw.text((cx, cy), f"P{p['id']}", fill=(0, 0, 0))
            pil_pages.append(img)
        if pil_pages:
            pil_pages[0].save(str(out_pdf), "PDF", resolution=180.0, save_all=True, append_images=pil_pages[1:])


def _flood_fill_faces(start_face):
    visited = set()
    queue = [start_face]
    while queue:
        f = queue.pop(0)
        if f not in visited:
            visited.add(f)
            for e in f.edges:
                if not e.seam and not e.is_boundary:
                    for lp in e.link_loops:
                        if lp.face not in visited:
                            queue.append(lp.face)
    return visited


def _load_font(size: int = 36):
    from PIL import ImageFont  # type: ignore

    for cand in (r"C:\Windows\Fonts\Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


class PATCHDEV_OT_ExportPapercraftPDF(bpy.types.Operator):
    """Unfold active mesh along seams and export an A4 papercraft pattern PDF"""

    bl_idname = "patchdev.export_papercraft_pdf"
    bl_label = "Export Papercraft PDF"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH", default="papercraft.pdf")
    filename_ext = ".pdf"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        obj = context.active_object
        out_pdf = Path(self.filepath)
        if out_pdf.suffix.lower() != ".pdf":
            out_pdf = out_pdf.with_suffix(".pdf")
        out_pdf.parent.mkdir(parents=True, exist_ok=True)

        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        if len(obj.data.uv_layers) == 0:
            bpy.ops.uv.unwrap(method="ANGLE_BASED")
        bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.verify()

        visited = set()
        patches = []
        p_idx = 1
        while len(visited) < len(bm.faces):
            for f in bm.faces:
                if f not in visited:
                    comp = _flood_fill_faces(f)
                    visited.update(comp)
                    mat = obj.data.materials[f.material_index] if f.material_index < len(obj.data.materials) else None
                    color = tuple(mat.diffuse_color[:3]) if mat else (0.5, 0.7, 0.85)
                    # Collect boundary loop UVs
                    edge_cnt = defaultdict(int)
                    for cf in comp:
                        for e in cf.edges:
                            edge_cnt[e] += 1
                    bnd_edges = [e for e, c in edge_cnt.items() if c == 1]
                    adj = defaultdict(list)
                    uv_by_v = {}
                    for cf in comp:
                        for lp in cf.loops:
                            uv_by_v[lp.vert.index] = (lp[uv_layer].uv.x, lp[uv_layer].uv.y)
                    for e in bnd_edges:
                        a, b = e.verts[0].index, e.verts[1].index
                        adj[a].append(b)
                        adj[b].append(a)
                    poly = []
                    if bnd_edges:
                        start_v = bnd_edges[0].verts[0].index
                        cur, prev = start_v, None
                        for _ in range(len(bnd_edges) + 1):
                            poly.append(uv_by_v[cur])
                            nxts = [v for v in adj[cur] if v != prev]
                            if not nxts or nxts[0] == start_v:
                                break
                            prev, cur = cur, nxts[0]
                    if len(poly) >= 3:
                        pts = np.asarray(poly, dtype=np.float64)
                        pts -= pts.min(axis=0)
                        span = pts.max(axis=0)
                        patches.append({"id": p_idx, "poly": pts, "w": float(span[0]), "h": float(span[1]), "color": color})
                        p_idx += 1
        bm.free()

        if not patches:
            self.report({"ERROR"}, "No valid unfolded polygons found")
            return {"CANCELLED"}

        a4_w, a4_h = 210.0, 297.0
        margin = 6.0
        max_dim = max(max(p["w"], p["h"]) for p in patches)
        scale = (0.85 * min(a4_w - 2 * margin, a4_h - 2 * margin)) / max(max_dim, 1e-8)

        pages = [[]]
        cx, cy, rh = 0.0, 0.0, 0.0
        pad = 4.0
        for p in sorted(patches, key=lambda x: max(x["w"], x["h"]), reverse=True):
            pw, ph = p["w"] * scale + pad, p["h"] * scale + pad
            if cx + pw > (a4_w - 2 * margin):
                cx, cy, rh = 0.0, cy + rh, 0.0
            if cy + ph > (a4_h - 2 * margin):
                pages.append([])
                cx, cy, rh = 0.0, 0.0, 0.0
            pages[-1].append((p, cx, cy))
            cx += pw
            rh = max(rh, ph)

        _render_pages_pdf(out_pdf, pages, a4_w, a4_h, margin, pad, scale)

        self.report({"INFO"}, f"Saved papercraft PDF ({len(patches)} patches) to {out_pdf}")
        return {"FINISHED"}


class PATCHDEV_PT_PapercraftPanel(bpy.types.Panel):
    bl_label = "5. Papercraft Export"
    bl_idname = "PATCHDEV_PT_papercraft"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PatchDev"

    def draw(self, context):
        layout = self.layout
        layout.operator("patchdev.export_papercraft_pdf", icon="EXPORT")


def register():
    bpy.utils.register_class(PATCHDEV_OT_ExportPapercraftPDF)
    bpy.utils.register_class(PATCHDEV_PT_PapercraftPanel)


def unregister():
    bpy.utils.unregister_class(PATCHDEV_PT_PapercraftPanel)
    bpy.utils.unregister_class(PATCHDEV_OT_ExportPapercraftPDF)
