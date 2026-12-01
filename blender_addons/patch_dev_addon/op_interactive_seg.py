"""Interactive piecewise developable approximation and seam editing tools (Application 2)."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time

import bpy
import bmesh
import numpy as np
from bpy.props import FloatProperty, IntProperty, PointerProperty
from scipy.spatial import cKDTree

try:
    from joblib import Parallel, delayed  # type: ignore
except ImportError:
    Parallel = None
    delayed = None

from .compat import exit_all_local_views, find_sorted_3d_views, hex_to_rgb, localview_toggle, remove_objects_by_name
from .core_sampling import (
    SAMPLE_N,
    deform_quad_to_tri,
    resolve_model_paths,
    run_onnx_grid_inference,
    sample_uv_inversion,
)

PALETTE = [
    "#7FABD1", "#91CCC0", "#E3BBED", "#E8DF92", "#B5CE4E",
    "#EFBC91", "#F58F7A", "#BED0F9", "#D4E6BC", "#B58C9A",
]


class _InteractiveSegState:
    running = False
    instance = None


_SEG_STATE = _InteractiveSegState()


def _flood_fill_faces(start_face):
    visited = set()
    queue = [start_face]
    while queue:
        face = queue.pop(0)
        if face not in visited:
            visited.add(face)
            for edge in face.edges:
                if not edge.seam and not edge.is_boundary:
                    for loop in edge.link_loops:
                        nb = loop.face
                        if nb not in visited:
                            queue.append(nb)
    return visited


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _create_block_material(index: int):
    rgb = hex_to_rgb(PALETTE[(index - 1) % len(PALETTE)])
    lin = tuple(_srgb_to_linear(c) for c in rgb)
    mat = bpy.data.materials.new(name=f"PatchDev_Block_{index}")
    mat.diffuse_color = (*lin, 1.0)
    mat.metallic = 0.3
    mat.roughness = 0.1
    return mat, rgb


def _extract_cut_uv(bm, uv_layer, faces_indices):
    vertex_mapping = defaultdict(list)
    vertex_uv_mapping = defaultdict(list)
    new_vertices = []
    uv_coords = []
    extracted_faces = []
    new_vertex_index = 0
    add_vert = 0
    uv_mapping = {}
    mark_face_vert = []
    mark_vert_mapping = defaultdict(list)

    for f_idx in faces_indices:
        face = bm.faces[f_idx]
        face_v_idx = []
        for loop in face.loops:
            v = loop.vert
            vi = v.index
            uv = loop[uv_layer].uv.copy()
            uv_key = f"{uv.x:.6f},{uv.y:.6f}"
            if vi not in vertex_mapping:
                vertex_uv_mapping[vi].append(uv_key)
                vertex_mapping[vi].append(new_vertex_index)
                uv_coords.insert(new_vertex_index, uv)
                new_vertices.insert(new_vertex_index, v.co.copy())
                uv_mapping[uv_key] = new_vertex_index
                new_vertex_index += 1
                mark_vert_mapping[vi].append(0)
            elif uv_key not in vertex_uv_mapping[vi]:
                vertex_uv_mapping[vi].append(uv_key)
                vertex_mapping[vi].append(add_vert)
                uv_coords.append(uv)
                new_vertices.append(v.co.copy())
                uv_mapping[uv_key] = add_vert
                add_vert += 1
                mark_vert_mapping[vi].append(1)

            mark_face_vert.append(0 if vertex_uv_mapping[vi].index(uv_key) == 0 else 1)
            face_v_idx.append(uv_mapping[uv_key])
        extracted_faces.append(face_v_idx)

    flat = np.array(extracted_faces, dtype=np.int64).flatten()
    for i, mark in enumerate(mark_face_vert):
        if mark == 1:
            flat[i] += new_vertex_index
    for vi, local_list in vertex_mapping.items():
        for k in range(len(local_list)):
            if mark_vert_mapping[vi][k] == 1:
                vertex_mapping[vi][k] += new_vertex_index
    return flat.reshape(-1, 3), new_vertices, uv_coords, vertex_mapping


def _process_patch_job(block_index, new_vertices, extracted_faces, uv_coords):
    return sample_uv_inversion(new_vertices, extracted_faces, uv_coords, SAMPLE_N)


class PATCHDEV_OT_StartInteractiveSeg(bpy.types.Operator):
    """Initialize interactive seam-segmentation optimization session"""

    bl_idname = "patchdev.start_interactive_seg"
    bl_label = "Start/Stop Interactive Seg"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if _SEG_STATE.running:
            return True
        return len(context.selected_objects) == 1 and context.selected_objects[0].type == "MESH"

    def invoke(self, context, event):
        if _SEG_STATE.running:
            self.cancel(context)
            return {"CANCELLED"}

        import onnxruntime as ort  # type: ignore

        c_path, f_path = resolve_model_paths(context)
        try:
            self.ort_coarse = ort.InferenceSession(str(c_path), providers=["CPUExecutionProvider"])
            self.ort_fine = ort.InferenceSession(str(f_path), providers=["CPUExecutionProvider"])
        except Exception:
            self.ort_coarse = ort.InferenceSession(str(c_path))
            self.ort_fine = ort.InferenceSession(str(f_path))

        views = find_sorted_3d_views(context)
        if not views:
            self.report({"ERROR"}, "No 3D Viewport found")
            return {"CANCELLED"}

        _SEG_STATE.running = True
        _SEG_STATE.instance = self
        self.latest_block_info = {}
        self.latest_seam = None
        self.latest_iters = None
        self.connected_domains = {}
        self.global_to_block = defaultdict(list)

        ori = context.active_object
        remove_objects_by_name(["0-mark_seam", "2-opt_fusion"])
        exit_all_local_views(context)

        self.mark_seam = ori.copy()
        self.mark_seam.data = ori.data.copy()
        self.mark_seam.name = "0-mark_seam"
        self.mark_seam.data.name = "0-mark_seam"
        context.collection.objects.link(self.mark_seam)

        self.opt_fusion = ori.copy()
        self.opt_fusion.data = ori.data.copy()
        self.opt_fusion.name = "2-opt_fusion"
        self.opt_fusion.data.name = "2-opt_fusion"
        context.collection.objects.link(self.opt_fusion)

        bpy.ops.object.mode_set(mode="OBJECT")
        for idx, obj_t in enumerate([self.mark_seam, self.opt_fusion]):
            if idx < len(views):
                bpy.ops.object.select_all(action="DESELECT")
                obj_t.select_set(True)
                localview_toggle(context, views[idx], frame_selected=True)
                obj_t.select_set(False)

        context.view_layer.objects.active = self.mark_seam
        bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}

    def cancel(self, context):
        _SEG_STATE.running = False
        _SEG_STATE.instance = None
        remove_objects_by_name(["0-mark_seam", "2-opt_fusion"])
        exit_all_local_views(context)
        return {"CANCELLED"}


class PATCHDEV_OT_UpdateInteractiveSeg(bpy.types.Operator):
    """Run incremental patch optimization for newly segmented patches and fuse seams"""

    bl_idname = "patchdev.update_interactive_seg"
    bl_label = "Seg-Block & Opt-Fusion"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _SEG_STATE.running and _SEG_STATE.instance is not None

    def execute(self, context):
        inst = _SEG_STATE.instance
        mark_seam = inst.mark_seam
        opt_fusion = inst.opt_fusion

        context.view_layer.objects.active = mark_seam
        bpy.ops.object.mode_set(mode="EDIT")
        bm_in = bmesh.from_edit_mesh(mark_seam.data)
        new_seam = {e.index for e in bm_in.edges if e.seam}

        context.view_layer.objects.active = opt_fusion
        bpy.ops.object.mode_set(mode="EDIT")
        bm_out = bmesh.from_edit_mesh(opt_fusion.data)

        update_iter = context.scene.patchdev_seg_iters != inst.latest_iters
        inst.latest_iters = context.scene.patchdev_seg_iters
        update_seam = False

        if new_seam != inst.latest_seam:
            inst.latest_seam = new_seam
            update_seam = True
        else:
            out_seam = {e.index for e in bm_out.edges if e.seam}
            if out_seam != inst.latest_seam:
                inst.latest_seam = out_seam
                for e in bm_in.edges:
                    e.seam = e.index in out_seam
                update_seam = True

        context.view_layer.objects.active = mark_seam
        bmesh.update_edit_mesh(mark_seam.data)
        bpy.ops.object.mode_set(mode="OBJECT")

        if not (update_seam or update_iter):
            return {"FINISHED"}

        context.view_layer.objects.active = opt_fusion
        bpy.ops.object.mode_set(mode="OBJECT")
        opt_fusion.data.materials.clear()
        opt_fusion.data = mark_seam.data.copy()
        for se, te in zip(mark_seam.data.edges, opt_fusion.data.edges):
            te.use_seam = se.use_seam
        opt_fusion.data.update()

        context.view_layer.objects.active = mark_seam
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")

        context.view_layer.objects.active = opt_fusion
        bpy.ops.object.mode_set(mode="EDIT")
        bm_opt = bmesh.from_edit_mesh(opt_fusion.data)
        bm_opt.faces.ensure_lookup_table()
        inst.connected_domains = {}
        visited = set()
        b_idx = 1
        while len(visited) < len(bm_opt.faces):
            for f in bm_opt.faces:
                if f not in visited:
                    comp = _flood_fill_faces(f)
                    visited.update(comp)
                    mat, _ = _create_block_material(b_idx)
                    opt_fusion.data.materials.append(mat)
                    m_idx = len(opt_fusion.data.materials) - 1
                    for cf in comp:
                        cf.material_index = m_idx
                    inst.connected_domains[b_idx] = [cf.index for cf in comp]
                    b_idx += 1
        bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(mark_seam.data)
        uv_layer = bm.loops.layers.uv.verify()
        bm.faces.ensure_lookup_table()

        inst.global_to_block = defaultdict(list)
        new_info = {}
        reused = {}
        for block_idx, face_indices in inst.connected_domains.items():
            b_seams = {loop.edge.index for fi in face_indices for loop in bm.faces[fi].loops if loop.edge.seam}
            matched = False
            for old_idx, info in inst.latest_block_info.items():
                if set(face_indices) == set(info["faces_indices"]) and b_seams == set(info["block_seam_edges"]):
                    new_info[block_idx] = dict(info)
                    reused[block_idx] = old_idx
                    matched = True
                    break
            if not matched:
                ef, nv, uvc, vmap = _extract_cut_uv(bm, uv_layer, face_indices)
                new_info[block_idx] = {
                    "faces_indices": face_indices,
                    "extracted_faces": ef,
                    "new_vertices": nv,
                    "uv_coords": uvc,
                    "vertex_mapping": vmap,
                    "block_seam_edges": list(b_seams),
                }
            for gv, lv_list in new_info[block_idx]["vertex_mapping"].items():
                inst.global_to_block[gv].append((block_idx, lv_list))
        bm.free()

        to_opt = list(new_info.keys()) if update_iter else [k for k in new_info if k not in reused]
        if to_opt:
            t0 = time.perf_counter()
            if Parallel is not None and delayed is not None:
                sampled = Parallel(n_jobs=-1, prefer="threads")(
                    delayed(_process_patch_job)(
                        k,
                        np.array([[v.x, v.y, v.z] for v in new_info[k]["new_vertices"]]),
                        np.array(new_info[k]["extracted_faces"]),
                        np.array([[u.x, u.y] for u in new_info[k]["uv_coords"]]),
                    )
                    for k in to_opt
                )
            else:
                with ThreadPoolExecutor() as pool:
                    sampled = list(
                        pool.map(
                            lambda k: _process_patch_job(
                                k,
                                np.array([[v.x, v.y, v.z] for v in new_info[k]["new_vertices"]]),
                                np.array(new_info[k]["extracted_faces"]),
                                np.array([[u.x, u.y] for u in new_info[k]["uv_coords"]]),
                            ),
                            to_opt,
                        )
                    )
            iters = context.scene.patchdev_seg_iters
            for k, (_, _, inv_idx, grid_mask) in zip(to_opt, sampled):
                if iters <= 0:
                    g_opt = grid_mask
                else:
                    g_opt = run_onnx_grid_inference(grid_mask, inst.ort_coarse)
                    for _ in range(iters - 1):
                        g_opt = run_onnx_grid_inference(g_opt, inst.ort_fine)
                new_info[k]["opt_vertices"] = deform_quad_to_tri(inv_idx, g_opt)
            print(f"[PatchDev] Updated patches {to_opt} in {time.perf_counter() - t0:.3f}s")

        inst.latest_block_info = new_info

        context.view_layer.objects.active = opt_fusion
        bpy.ops.object.mode_set(mode="EDIT")
        bm_f = bmesh.from_edit_mesh(opt_fusion.data)
        for i, vert in enumerate(bm_f.verts):
            entries = inst.global_to_block[i]
            if not entries:
                continue
            acc = np.zeros(3, dtype=np.float64)
            cnt = 0
            for b_id, loc_indices in entries:
                acc += np.sum(new_info[b_id]["opt_vertices"][loc_indices], axis=0)
                cnt += len(loc_indices)
            vert.co = acc / max(cnt, 1)

        seam_v = {v for e in bm_f.edges if e.seam for v in e.verts}
        nbr_v = {e.other_vert(v) for v in seam_v for e in v.link_edges if e.other_vert(v) not in seam_v}
        smooth_verts = [v for v in bm_f.verts if v in seam_v or v in nbr_v]
        if smooth_verts:
            bmesh.ops.smooth_vert(bm_f, verts=smooth_verts, factor=0.2, use_axis_x=True, use_axis_y=True, use_axis_z=True)

        bmesh.update_edit_mesh(opt_fusion.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.objects.active = mark_seam
        bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class PATCHDEV_OT_SplitSeams(bpy.types.Operator):
    """Split mesh edges along marked seams"""

    bl_idname = "patchdev.split_seams"
    bl_label = "Split Seams"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        for e in bm.edges:
            e.select = e.seam
        bpy.ops.mesh.edge_split()
        bmesh.update_edit_mesh(obj.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        return {"FINISHED"}


class PATCHDEV_OT_MergeSeams(bpy.types.Operator):
    """Weld duplicate vertices and restore seam marks"""

    bl_idname = "patchdev.merge_seams"
    bl_label = "Merge & Mark Seams"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        edge_map = defaultdict(list)
        for e in bm.edges:
            key = tuple(sorted((tuple(round(x, 6) for x in e.verts[0].co), tuple(round(x, 6) for x in e.verts[1].co))))
            edge_map[key].append(e.index)
        bm.edges.ensure_lookup_table()
        for idxs in edge_map.values():
            if len(idxs) == 2:
                bm.edges[idxs[0]].seam = True
                bm.edges[idxs[1]].seam = True
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.update_edit_mesh(obj.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        return {"FINISHED"}


class PATCHDEV_OT_SmoothSeamVerts(bpy.types.Operator):
    """Laplacian smooth vertices along seam edges"""

    bl_idname = "patchdev.smooth_seam_verts"
    bl_label = "Smooth Seam Verts"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        seam_v = [v for v in bm.verts if any(e.seam for e in v.link_edges)]
        for _ in range(context.scene.patchdev_smooth_iters):
            bmesh.ops.smooth_vert(bm, verts=seam_v, factor=context.scene.patchdev_smooth_factor, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bmesh.update_edit_mesh(obj.data)
        return {"FINISHED"}


class PATCHDEV_OT_TransferSeams(bpy.types.Operator):
    """Transfer seam flags from Source Mesh to Target Mesh (identical topology)"""

    bl_idname = "patchdev.transfer_seams"
    bl_label = "Transfer Seams"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        m1 = context.scene.patchdev_seam_src
        m2 = context.scene.patchdev_seam_dst
        if not (m1 and m2) or m1.type != "MESH" or m2.type != "MESH":
            self.report({"ERROR"}, "Select valid source and target meshes")
            return {"CANCELLED"}
        if len(m1.data.edges) != len(m2.data.edges):
            self.report({"ERROR"}, "Meshes must share identical topology")
            return {"CANCELLED"}
        bm1, bm2 = bmesh.new(), bmesh.new()
        bm1.from_mesh(m1.data)
        bm2.from_mesh(m2.data)
        seam_idx = {e.index for e in bm1.edges if e.seam}
        for e in bm2.edges:
            e.seam = e.index in seam_idx
        bm2.to_mesh(m2.data)
        bm1.free()
        bm2.free()
        return {"FINISHED"}


class PATCHDEV_OT_PencilToSeam(bpy.types.Operator):
    """Convert Grease Pencil / Annotate strokes into nearest mesh seam edges"""

    bl_idname = "patchdev.pencil_to_seam"
    bl_label = "Annotate Stroke to Seam"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        gp = getattr(context.scene, "grease_pencil", None) or getattr(context, "annotation_data", None)
        if not obj or obj.type != "MESH" or not gp:
            self.report({"ERROR"}, "Active mesh and Grease Pencil annotation required")
            return {"CANCELLED"}
        inv_mat = obj.matrix_world.inverted()
        pts = [inv_mat @ p.co for l in gp.layers for fr in l.frames for st in fr.strokes for p in st.points]
        if len(pts) < 2:
            return {"CANCELLED"}
        verts_co = np.array([v.co for v in obj.data.vertices])
        _, nearest = cKDTree(verts_co).query(np.array(pts))
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        for i in range(len(nearest) - 1):
            v1, v2 = int(nearest[i]), int(nearest[i + 1])
            if v1 != v2:
                for e in bm.verts[v1].link_edges:
                    if e.other_vert(bm.verts[v1]).index == v2:
                        e.seam = True
        bmesh.update_edit_mesh(obj.data)
        return {"FINISHED"}


class PATCHDEV_PT_InteractiveSegPanel(bpy.types.Panel):
    bl_label = "2. Interactive Segmentation"
    bl_idname = "PATCHDEV_PT_interactive_seg"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PatchDev"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if _SEG_STATE.running:
            layout.operator("patchdev.start_interactive_seg", text="Stop Interactive Seg", icon="PAUSE")
        else:
            layout.operator("patchdev.start_interactive_seg", text="Start Interactive Seg", icon="PLAY")
        layout.operator("patchdev.update_interactive_seg", icon="MOD_SMOOTH")
        layout.prop(scene, "patchdev_seg_iters")

        box = layout.box()
        box.label(text="Seam Utilities")
        row = box.row(align=True)
        row.operator("patchdev.split_seams")
        row.operator("patchdev.merge_seams")
        box.operator("patchdev.pencil_to_seam")
        box.prop(scene, "patchdev_smooth_iters")
        box.prop(scene, "patchdev_smooth_factor")
        box.operator("patchdev.smooth_seam_verts")
        box.prop(scene, "patchdev_seam_src")
        box.prop(scene, "patchdev_seam_dst")
        box.operator("patchdev.transfer_seams")


_CLASSES = (
    PATCHDEV_OT_StartInteractiveSeg,
    PATCHDEV_OT_UpdateInteractiveSeg,
    PATCHDEV_OT_SplitSeams,
    PATCHDEV_OT_MergeSeams,
    PATCHDEV_OT_SmoothSeamVerts,
    PATCHDEV_OT_TransferSeams,
    PATCHDEV_OT_PencilToSeam,
    PATCHDEV_PT_InteractiveSegPanel,
)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.patchdev_seg_iters = IntProperty(name="Neural Iterations", default=2, min=0, max=5)
    bpy.types.Scene.patchdev_smooth_iters = IntProperty(name="Smooth Iters", default=1, min=1, max=10)
    bpy.types.Scene.patchdev_smooth_factor = FloatProperty(name="Smooth Factor", default=0.5, min=0.0, max=1.0)
    bpy.types.Scene.patchdev_seam_src = PointerProperty(type=bpy.types.Object, name="Seam Source")
    bpy.types.Scene.patchdev_seam_dst = PointerProperty(type=bpy.types.Object, name="Seam Target")


def unregister():
    for c in reversed(_CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.patchdev_seg_iters
    del bpy.types.Scene.patchdev_smooth_iters
    del bpy.types.Scene.patchdev_smooth_factor
    del bpy.types.Scene.patchdev_seam_src
    del bpy.types.Scene.patchdev_seam_dst
