"""In-Blender Gaussian curvature heatmaps, Hausdorff distance heatmaps, block coloring, paper render helpers, and viewport sync."""

from __future__ import annotations

import math
import random

import bpy
import bmesh
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from mathutils import Matrix
from scipy.spatial import cKDTree

from .compat import get_or_create_color_layer, hex_to_rgb
from .core_sampling import mask_quad, sample_uv_inversion

PALETTE = [
    "#7FABD1", "#91CCC0", "#E3BBED", "#E8DF92", "#B5CE4E",
    "#EFBC91", "#F58F7A", "#BED0F9", "#D4E6BC", "#B58C9A",
]


def _apply_vertex_colors(obj, normalized_vals, color_fn, mat_name: str):
    mesh = obj.data
    layer = get_or_create_color_layer(mesh, name="Col")
    bpy.ops.object.mode_set(mode="OBJECT")
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v_idx = mesh.loops[loop_idx].vertex_index
            layer.data[loop_idx].color = color_fn(normalized_vals[v_idx])

    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    if mat.name not in mesh.materials:
        mesh.materials.append(mat)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    out = nodes.new(type="ShaderNodeOutputMaterial")
    mat.node_tree.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def _curvature_color(k: float):
    k = max(min(k, 1.0), -1.0)
    if k < 0:
        t = k + 1.0
        return (t, t, 1.0, 1.0)
    return (1.0, 1.0 - k, 1.0 - k, 1.0)


def _hausdorff_color(t: float):
    t = max(min(t, 1.0), 0.0)
    return (1.0, 1.0 - t, 1.0 - t, 1.0)


def _extract_uv_coords(obj) -> np.ndarray:
    mesh = obj.data
    if not mesh.uv_layers:
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED")
        bpy.ops.object.mode_set(mode="OBJECT")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.active
    uvs = np.zeros((len(bm.verts), 2), dtype=np.float64)
    for face in bm.faces:
        for loop in face.loops:
            uvs[loop.vert.index] = loop[uv_layer].uv[:]
    bm.free()
    return uvs


def _build_spheres_object(name: str, positions: np.ndarray, radius: float, rgba) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=6, radius=radius, matrix=Matrix.Translation((0, 0, 0)))
    base_verts = list(bm.verts)
    base_faces = list(bm.faces)
    bm_out = bmesh.new()
    for pos in positions:
        vmap = {v: bm_out.verts.new(tuple(pos + np.array(v.co))) for v in base_verts}
        for f in base_faces:
            bm_out.faces.new([vmap[v] for v in f.verts])
    bm.free()
    mesh = bpy.data.meshes.new(name)
    bm_out.to_mesh(mesh)
    bm_out.free()
    sp_obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(sp_obj)
    mat = bpy.data.materials.get(f"PatchDev_{name}_Mat") or bpy.data.materials.new(f"PatchDev_{name}_Mat")
    mat.diffuse_color = rgba
    sp_obj.data.materials.append(mat)
    return sp_obj


class PATCHDEV_OT_GaussianHeatmap(bpy.types.Operator):
    """Color active mesh vertices by discrete Gaussian curvature (angle deficit)"""

    bl_idname = "patchdev.gaussian_heatmap"
    bl_label = "Gaussian Curvature Heatmap"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        s = context.scene
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        bm.verts.ensure_lookup_table()

        seam_v = set()
        if not s.patchdev_vis_include_seam:
            for e in bm.edges:
                if e.seam:
                    seam_v.update(e.verts)

        curvs = []
        for v in bm.verts:
            if v.is_boundary or v in seam_v:
                curvs.append(0.0)
                continue
            ang_sum = sum(
                (lp.link_loop_prev.vert.co - lp.vert.co).angle(lp.link_loop_next.vert.co - lp.vert.co)
                for lp in v.link_loops
            )
            curvs.append(2.0 * math.pi - ang_sum)
        bm.free()

        sorted_abs = sorted(abs(c) for c in curvs)
        lo_i = max(0, min(int(len(sorted_abs) * s.patchdev_vis_lo / 100.0), len(sorted_abs) - 1))
        hi_i = max(0, min(int(len(sorted_abs) * s.patchdev_vis_hi / 100.0), len(sorted_abs) - 1))
        lo_v, hi_v = sorted_abs[lo_i], sorted_abs[hi_i]
        denom = max(hi_v - lo_v, 1e-12)
        norm = []
        for c in curvs:
            ac = max(min(abs(c), hi_v), lo_v)
            val = (ac - lo_v) / denom
            norm.append(val if c >= 0 else -val)

        _apply_vertex_colors(obj, norm, _curvature_color, "PatchDev_GaussianMap")
        self.report({"INFO"}, f"K_mean={np.mean(np.abs(curvs)):.5f} rad, K_max={np.max(np.abs(curvs)):.5f} rad")
        return {"FINISHED"}


class PATCHDEV_OT_HausdorffHeatmap(bpy.types.Operator):
    """Compute bilateral Hausdorff metrics and vertex distance heatmaps between two meshes"""

    bl_idname = "patchdev.hausdorff_heatmap"
    bl_label = "Hausdorff Distance Heatmap"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene
        m1, m2 = s.patchdev_vis_mesh1, s.patchdev_vis_mesh2
        if not (m1 and m2) or m1.type != "MESH" or m2.type != "MESH":
            self.report({"ERROR"}, "Select valid Mesh 1 and Mesh 2")
            return {"CANCELLED"}

        u = np.array([m1.matrix_world @ v.co for v in m1.data.vertices])
        v = np.array([m2.matrix_world @ v.co for v in m2.data.vertices])
        d_fwd, _ = cKDTree(v).query(u)
        d_bwd, _ = cKDTree(u).query(v)
        diag = max(float(np.linalg.norm(u.max(axis=0) - u.min(axis=0))), 1e-12)
        f_pct = d_fwd / diag * 100.0
        b_pct = d_bwd / diag * 100.0

        all_pct = np.concatenate([f_pct, b_pct])
        lo = float(np.percentile(all_pct, s.patchdev_vis_lo))
        hi = float(np.percentile(all_pct, s.patchdev_vis_hi))
        denom = max(hi - lo, 1e-12)
        nf = np.clip((f_pct - lo) / denom, 0.0, 1.0)
        nb = np.clip((b_pct - lo) / denom, 0.0, 1.0)

        _apply_vertex_colors(m1, nf, _hausdorff_color, "PatchDev_HausdorffMap")
        _apply_vertex_colors(m2, nb, _hausdorff_color, "PatchDev_HausdorffMap")
        self.report({"INFO"}, f"d_Ha={np.mean(all_pct):.3f}%, d_H={np.max(all_pct):.3f}%")
        return {"FINISHED"}


class PATCHDEV_OT_ColorBlocks(bpy.types.Operator):
    """Assign distinct pastel materials to seam-bounded patch components"""

    bl_idname = "patchdev.color_blocks"
    bl_label = "Color Patch Blocks"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        while obj.data.materials:
            obj.data.materials.pop(index=0)

        random.seed(context.scene.patchdev_color_seed)
        all_faces = set(bm.faces)
        visited = set()
        idx = 1
        while visited != all_faces:
            start = random.choice(list(all_faces - visited))
            comp = set()
            q = [start]
            while q:
                f = q.pop(0)
                if f not in comp:
                    comp.add(f)
                    for e in f.edges:
                        if not e.seam and not e.is_boundary:
                            for lp in e.link_loops:
                                if lp.face not in comp:
                                    q.append(lp.face)
            visited.update(comp)
            rgb = hex_to_rgb(PALETTE[(idx - 1) % len(PALETTE)])
            lin = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
            mat = bpy.data.materials.new(name=f"Block_{idx}")
            mat.diffuse_color = (*lin, 1.0)
            mat.metallic = 0.3
            mat.roughness = 0.1
            obj.data.materials.append(mat)
            m_idx = len(obj.data.materials) - 1
            for f in comp:
                f.material_index = m_idx
            idx += 1
        bpy.ops.object.mode_set(mode="OBJECT")
        self.report({"INFO"}, f"Colored {idx - 1} patches")
        return {"FINISHED"}


class PATCHDEV_OT_CreateSeamCylinders(bpy.types.Operator):
    """Create black cylindrical tubes along seam/boundary/all edges for paper figure rendering"""

    bl_idname = "patchdev.create_seam_cylinders"
    bl_label = "Create Seam Cylinders"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene
        obj = context.active_object
        if not obj or obj.type != "MESH":
            self.report({"ERROR"}, "Active object is not a mesh.")
            return {"CANCELLED"}

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        bm_cyl = bmesh.new()
        mode = s.patchdev_cyl_mode
        diam = s.patchdev_cyl_diameter

        for e in bm.edges:
            take = (mode == "ALL") or (mode == "SEAM" and e.seam) or (mode == "BOUNDARY" and e.is_boundary) or (
                mode == "SEAM_AND_BOUNDARY" and (e.seam or e.is_boundary)
            )
            if not take:
                continue
            p1 = obj.matrix_world @ e.verts[0].co
            p2 = obj.matrix_world @ e.verts[1].co
            length = (p2 - p1).length
            if length < 1e-8:
                continue
            rot = (p2 - p1).normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            trans = Matrix.Translation((p1 + p2) * 0.5)
            bmesh.ops.create_cone(
                bm_cyl, cap_ends=True, segments=8, radius1=diam * 0.5, radius2=diam * 0.5, depth=length, matrix=trans @ rot
            )

        mesh_data = bpy.data.meshes.new(obj.name + "_SeamCylinders")
        bm_cyl.to_mesh(mesh_data)
        bm_cyl.free()
        bm.free()

        cyl_obj = bpy.data.objects.new(mesh_data.name, mesh_data)
        context.collection.objects.link(cyl_obj)
        mat = bpy.data.materials.get("Black_seam_edge") or bpy.data.materials.new("Black_seam_edge")
        mat.diffuse_color = (0.0, 0.0, 0.0, 1.0)
        cyl_obj.data.materials.append(mat)
        self.report({"INFO"}, f"Created {cyl_obj.name}")
        return {"FINISHED"}


class PATCHDEV_OT_GenerateSampleSpheres(bpy.types.Operator):
    """Create 3D spheres at mesh vertices and UV grid inner/extended sample points (Fig. 3)"""

    bl_idname = "patchdev.generate_sample_spheres"
    bl_label = "Generate UV Sample Spheres"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        s = context.scene
        uvs = _extract_uv_coords(obj)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        verts = np.array([obj.matrix_world @ v.co for v in bm.verts], dtype=np.float64)
        faces = np.array([[lp.vert.index for lp in f.loops] for f in bm.faces], dtype=np.int64)
        bm.free()

        _, grid_idx, _, grid_mask = sample_uv_inversion(verts, faces, uvs, sample_n=s.patchdev_vis_sample_n)
        inner_mask = grid_idx[:, :, 4] > 0
        ext_mask = (grid_mask[:, :, 3] > 0) & (~inner_mask)
        coords = grid_mask[:, :, :3]
        r = s.patchdev_sphere_radius

        _build_spheres_object(f"{obj.name}_vertices_spheres", verts, r * 1.15, (0.1, 0.75, 0.25, 1.0))
        if np.any(inner_mask):
            _build_spheres_object(f"{obj.name}_sample_spheres_inner", coords[inner_mask], r, (0.9, 0.15, 0.15, 1.0))
        if np.any(ext_mask):
            _build_spheres_object(f"{obj.name}_sample_spheres_extend", coords[ext_mask], r, (0.15, 0.35, 0.95, 1.0))
        self.report({"INFO"}, "Generated vertex & UV sample spheres")
        return {"FINISHED"}


class PATCHDEV_OT_GenerateMaskGrid(bpy.types.Operator):
    """Create a 3D masked UV quad grid mesh (`2-uv_grid`) at N x N resolution (Fig. 2 & App. Fig. 19)"""

    bl_idname = "patchdev.generate_mask_grid"
    bl_label = "Generate Mask Quad Grid"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        n = context.scene.patchdev_vis_sample_n
        uvs = _extract_uv_coords(obj)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        verts = np.array([obj.matrix_world @ v.co for v in bm.verts], dtype=np.float64)
        faces = np.array([[lp.vert.index for lp in f.loops] for f in bm.faces], dtype=np.int64)
        bm.free()

        _, _, _, grid_mask = sample_uv_inversion(verts, faces, uvs, sample_n=n)
        quads = mask_quad(grid_mask[:, :, 3]).tolist()
        gverts = np.reshape(grid_mask[:, :, :3], (-1, 3)).tolist()

        mesh = bpy.data.meshes.new(f"2-uv_grid_{n}")
        mesh.from_pydata(gverts, [], quads)
        mesh.update()
        grid_obj = bpy.data.objects.new(mesh.name, mesh)
        context.collection.objects.link(grid_obj)
        self.report({"INFO"}, f"Generated {grid_obj.name} ({len(quads)} quads)")
        return {"FINISHED"}


class PATCHDEV_OT_SetupPaperWorkbench(bpy.types.Operator):
    """Apply paper Workbench render & color-management preset (Model: Filmic/High Contrast; Patch: Standard/Med-High)"""

    bl_idname = "patchdev.setup_paper_workbench"
    bl_label = "Setup Paper Workbench"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        name="Preset",
        items=[
            ("MODEL", "3D Model (Filmic / High Contrast)", "Bunny, Dog, Kitten style"),
            ("PATCH", "Patch (Standard / Med-High)", "Single patch style"),
        ],
        default="PATCH",
    )

    def execute(self, context):
        s = context.scene
        s.render.engine = "BLENDER_WORKBENCH"
        s.render.resolution_x = 3000
        s.render.resolution_y = 3000
        s.render.film_transparent = True
        s.display.render_aa = "FXAA"
        s.display.shading.light = "STUDIO"
        try:
            s.display.shading.studio_light = "paint.sl"
        except Exception:
            pass
        s.display.shading.show_specular_highlight = True
        s.display.shading.show_shadows = False
        s.display.shading.show_cavity = False

        if self.preset == "MODEL":
            try:
                s.view_settings.view_transform = "Filmic"
            except Exception:
                pass
            for lk in ("High Contrast", "Filmic - High Contrast", "None"):
                try:
                    s.view_settings.look = lk
                    break
                except Exception:
                    continue
        else:
            try:
                s.view_settings.view_transform = "Standard"
            except Exception:
                pass
            for lk in ("Medium High Contrast", "Filmic - Medium High Contrast", "None"):
                try:
                    s.view_settings.look = lk
                    break
                except Exception:
                    continue
        self.report({"INFO"}, f"Applied Paper Workbench {self.preset} preset (3000x3000)")
        return {"FINISHED"}


_SYNC_ACTIVE = False


class PATCHDEV_OT_SyncViews(bpy.types.Operator):
    """Synchronize camera rotation, location, and distance across all 3D viewports"""

    bl_idname = "patchdev.sync_views"
    bl_label = "Toggle Sync 3D Views"

    _timer = None
    _last_params = None

    def execute(self, context):
        global _SYNC_ACTIVE
        if not _SYNC_ACTIVE:
            self._last_params = {}
            self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
            context.window_manager.modal_handler_add(self)
            _SYNC_ACTIVE = True
            return {"RUNNING_MODAL"}
        self.cancel(context)
        return {"CANCELLED"}

    def modal(self, context, event):
        if not _SYNC_ACTIVE:
            return {"CANCELLED"}
        if event.type == "TIMER":
            spaces = [a.spaces.active for a in context.screen.areas if a.type == "VIEW_3D"]
            for idx, sp in enumerate(spaces):
                params = (sp.region_3d.view_rotation.copy(), sp.region_3d.view_location.copy(), sp.region_3d.view_distance)
                if idx not in self._last_params:
                    self._last_params[idx] = params
                elif self._last_params[idx] != params:
                    for j, osp in enumerate(spaces):
                        if j != idx:
                            osp.region_3d.view_rotation = params[0]
                            osp.region_3d.view_location = params[1]
                            osp.region_3d.view_distance = params[2]
                        self._last_params[j] = params
                    break
        return {"PASS_THROUGH"}

    def cancel(self, context):
        global _SYNC_ACTIVE
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        _SYNC_ACTIVE = False
        return {"CANCELLED"}


class PATCHDEV_PT_VisualizationPanel(bpy.types.Panel):
    bl_label = "4. Visualization & Views"
    bl_idname = "PATCHDEV_PT_visualization"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PatchDev"

    def draw(self, context):
        layout = self.layout
        s = context.scene
        layout.operator("patchdev.sync_views", text="Stop Sync Views" if _SYNC_ACTIVE else "Start Sync Views", icon="VIEW_CAMERA")
        layout.prop(s, "patchdev_color_seed")
        layout.operator("patchdev.color_blocks")

        box = layout.box()
        box.label(text="Heatmaps")
        box.prop(s, "patchdev_vis_lo")
        box.prop(s, "patchdev_vis_hi")
        box.prop(s, "patchdev_vis_include_seam")
        box.operator("patchdev.gaussian_heatmap")
        box.prop(s, "patchdev_vis_mesh1")
        box.prop(s, "patchdev_vis_mesh2")
        box.operator("patchdev.hausdorff_heatmap")

        fbox = layout.box()
        fbox.label(text="Figure & Render Tools")
        fbox.prop(s, "patchdev_cyl_mode")
        fbox.prop(s, "patchdev_cyl_diameter")
        fbox.operator("patchdev.create_seam_cylinders")
        fbox.prop(s, "patchdev_vis_sample_n")
        fbox.prop(s, "patchdev_sphere_radius")
        fbox.operator("patchdev.generate_sample_spheres")
        fbox.operator("patchdev.generate_mask_grid")
        row = fbox.row(align=True)
        row.operator("patchdev.setup_paper_workbench", text="Model Preset").preset = "MODEL"
        row.operator("patchdev.setup_paper_workbench", text="Patch Preset").preset = "PATCH"


_CLASSES = (
    PATCHDEV_OT_GaussianHeatmap,
    PATCHDEV_OT_HausdorffHeatmap,
    PATCHDEV_OT_ColorBlocks,
    PATCHDEV_OT_CreateSeamCylinders,
    PATCHDEV_OT_GenerateSampleSpheres,
    PATCHDEV_OT_GenerateMaskGrid,
    PATCHDEV_OT_SetupPaperWorkbench,
    PATCHDEV_OT_SyncViews,
    PATCHDEV_PT_VisualizationPanel,
)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.patchdev_vis_lo = FloatProperty(name="Lower %", default=10.0, min=0.0, max=100.0)
    bpy.types.Scene.patchdev_vis_hi = FloatProperty(name="Upper %", default=90.0, min=0.0, max=100.0)
    bpy.types.Scene.patchdev_vis_include_seam = BoolProperty(name="Include Seam Verts", default=False)
    bpy.types.Scene.patchdev_vis_mesh1 = PointerProperty(type=bpy.types.Object, name="Input Mesh")
    bpy.types.Scene.patchdev_vis_mesh2 = PointerProperty(type=bpy.types.Object, name="Output Mesh")
    bpy.types.Scene.patchdev_color_seed = IntProperty(name="Color Seed", default=0)
    bpy.types.Scene.patchdev_cyl_mode = EnumProperty(
        name="Edge Mode",
        items=[
            ("SEAM", "Seam", "Marked UV/patch seams"),
            ("BOUNDARY", "Boundary", "Open boundary edges"),
            ("SEAM_AND_BOUNDARY", "Seam + Boundary", "Seams and open boundaries"),
            ("ALL", "All Edges", "Full wireframe"),
        ],
        default="SEAM",
    )
    bpy.types.Scene.patchdev_cyl_diameter = FloatProperty(name="Cylinder Diameter", default=0.03, min=0.0001, max=1.0)
    bpy.types.Scene.patchdev_vis_sample_n = IntProperty(name="Grid N", default=32, min=8, max=256)
    bpy.types.Scene.patchdev_sphere_radius = FloatProperty(name="Sphere Radius", default=0.008, min=0.0001, max=0.5)


def unregister():
    for c in reversed(_CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.patchdev_vis_lo
    del bpy.types.Scene.patchdev_vis_hi
    del bpy.types.Scene.patchdev_vis_include_seam
    del bpy.types.Scene.patchdev_vis_mesh1
    del bpy.types.Scene.patchdev_vis_mesh2
    del bpy.types.Scene.patchdev_color_seed
    del bpy.types.Scene.patchdev_cyl_mode
    del bpy.types.Scene.patchdev_cyl_diameter
    del bpy.types.Scene.patchdev_vis_sample_n
    del bpy.types.Scene.patchdev_sphere_radius
