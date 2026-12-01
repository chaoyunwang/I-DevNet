"""Real-time interactive drag-and-drop developable patch design (Application 1)."""

from __future__ import annotations

import bpy
import bmesh
import numpy as np
from bpy.props import BoolProperty, IntProperty
from mathutils import Vector

from .compat import exit_all_local_views, find_sorted_3d_views, localview_toggle, remove_objects_by_name
from .core_sampling import (
    SAMPLE_N,
    deform_quad_to_tri,
    deform_tri_to_quad,
    mask_quad,
    resolve_model_paths,
    run_onnx_grid_inference,
    sample_uv_inversion,
)


class _DragState:
    running = False


_STATE = _DragState()


def _get_deformed_vertices(obj) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(dg)
    mesh = obj_eval.to_mesh()
    verts = np.array([v.co for v in mesh.vertices], dtype=np.float64)
    obj_eval.to_mesh_clear()
    return verts


def _get_uv_coords(obj) -> np.ndarray:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED")
    bpy.ops.object.mode_set(mode="OBJECT")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.verify()
    uvs = [
        vert.link_loops[0][uv_layer].uv.copy() if vert.link_loops else Vector((0.0, 0.0))
        for vert in bm.verts
    ]
    bm.free()
    return np.array(uvs, dtype=np.float64)


def _update_obj_vertices(obj, new_vertices: np.ndarray) -> None:
    for i, vert in enumerate(obj.data.vertices):
        vert.co = new_vertices[i]
    obj.data.update()


def _get_bbox_world(obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    min_co = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    max_co = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return min_co, max_co


def _create_ort_session(model_path: str):
    import onnxruntime as ort  # type: ignore

    try:
        return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    except Exception:
        return ort.InferenceSession(model_path)


def _update_apply_lattice(self, context):
    obj = (
        bpy.data.objects.get("1-ori_tri")
        or context.active_object
        or (context.selected_objects[0] if context.selected_objects else None)
    )
    if not obj or obj.type != "MESH":
        return
    if self.patchdev_apply_lattice:
        if "LATTICE" not in [m.type for m in obj.modifiers]:
            lat_data = bpy.data.lattices.new(name=f"Lattice_{obj.name}")
            lat_obj = bpy.data.objects.new(f"Lattice_{obj.name}", lat_data)
            context.collection.objects.link(lat_obj)
            min_co, max_co = _get_bbox_world(obj)
            sz = max_co - min_co
            lat_obj.location = (min_co + max_co) / 2.0
            lat_obj.scale = Vector((max(sz.x * 1.05, 0.05), max(sz.y * 1.05, 0.05), max(sz.z * 1.05, 0.05)))
            mod = obj.modifiers.new(name="Lattice", type="LATTICE")
            mod.object = lat_obj
    else:
        for mod in [m for m in obj.modifiers if m.type == "LATTICE"]:
            if mod.object:
                bpy.data.objects.remove(mod.object, do_unlink=True)
            obj.modifiers.remove(mod)


class PATCHDEV_OT_DragDesign(bpy.types.Operator):
    """Start or stop real-time ONNX optimization during lattice/vertex dragging"""

    bl_idname = "patchdev.drag_design"
    bl_label = "Real-Time Drag Design"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if _STATE.running:
            return True
        return len(context.selected_objects) == 1 and context.selected_objects[0].type == "MESH"

    def invoke(self, context, event):
        if _STATE.running:
            self.cancel(context)
            return {"CANCELLED"}

        c_path, f_path = resolve_model_paths(context)
        self.ort_coarse = _create_ort_session(str(c_path))
        self.ort_fine = _create_ort_session(str(f_path))

        views = find_sorted_3d_views(context)
        if not views:
            self.report({"ERROR"}, "No 3D Viewport found")
            return {"CANCELLED"}

        _STATE.running = True
        self.ori_object = context.active_object
        remove_objects_by_name(["1-ori_tri", "2-uv_grid", "3-opt_uv_grid", "4-opt_tri"])
        exit_all_local_views(context)

        self.ori_tri = self.ori_object.copy()
        self.ori_tri.data = self.ori_object.data.copy()
        self.ori_tri.name = "1-ori_tri"
        self.ori_tri.data.name = "1-ori_tri"
        context.collection.objects.link(self.ori_tri)

        bm = bmesh.new()
        bm.from_mesh(self.ori_tri.data)
        tri_verts = _get_deformed_vertices(self.ori_tri)
        self.tri_faces = np.array([[loop.vert.index for loop in face.loops] for face in bm.faces], dtype=np.int64)
        bm.free()

        uvs = _get_uv_coords(self.ori_tri)
        _, self.fwd_map, self.inv_map, grid_mask = sample_uv_inversion(tri_verts, self.tri_faces, uvs, SAMPLE_N)

        mesh = bpy.data.meshes.new(name="2-uv_grid")
        mesh.from_pydata(np.reshape(grid_mask[:, :, :3], (-1, 3)), [], mask_quad(grid_mask[:, :, 3]))
        mesh.update()
        self.uv_grid = bpy.data.objects.new("2-uv_grid", mesh)
        self.uv_grid.location = self.ori_tri.location
        self.uv_grid.rotation_euler = self.ori_tri.rotation_euler
        context.collection.objects.link(self.uv_grid)

        self.opt_uv_grid = self.uv_grid.copy()
        self.opt_uv_grid.data = self.uv_grid.data.copy()
        self.opt_uv_grid.name = "3-opt_uv_grid"
        self.opt_uv_grid.data.name = "3-opt_uv_grid"
        context.collection.objects.link(self.opt_uv_grid)

        self.opt_tri = self.ori_tri.copy()
        self.opt_tri.data = self.ori_tri.data.copy()
        self.opt_tri.name = "4-opt_tri"
        self.opt_tri.data.name = "4-opt_tri"
        context.collection.objects.link(self.opt_tri)

        targets = [self.ori_tri, self.uv_grid, self.opt_tri, self.opt_uv_grid]
        for idx, obj_t in enumerate(targets):
            if idx < len(views):
                bpy.ops.object.select_all(action="DESELECT")
                obj_t.select_set(True)
                localview_toggle(context, views[idx], frame_selected=True)
                obj_t.select_set(False)

        self.initial_vertices = None
        self.latest_iters = context.scene.patchdev_drag_iters
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if not _STATE.running:
            return {"CANCELLED"}
        if (event.type == "LEFTMOUSE" and event.value == "RELEASE") or (
            event.type == "RET" and event.value == "PRESS"
        ):
            cur_verts = _get_deformed_vertices(self.ori_tri)
            iters = context.scene.patchdev_drag_iters
            if self.initial_vertices is None or not np.array_equal(self.initial_vertices, cur_verts) or iters != self.latest_iters:
                self.latest_iters = iters
                grid_in = deform_tri_to_quad(self.fwd_map, cur_verts[self.tri_faces], SAMPLE_N)
                if iters <= 0:
                    grid_opt = grid_in
                else:
                    grid_opt = run_onnx_grid_inference(grid_in, self.ort_coarse)
                    for _ in range(iters - 1):
                        grid_opt = run_onnx_grid_inference(grid_opt, self.ort_fine)
                opt_tri_v = deform_quad_to_tri(self.inv_map, grid_opt)
                _update_obj_vertices(self.uv_grid, np.reshape(grid_in[:, :, :3], (-1, 3)))
                _update_obj_vertices(self.opt_uv_grid, np.reshape(grid_opt[:, :, :3], (-1, 3)))
                _update_obj_vertices(self.opt_tri, opt_tri_v)
                self.initial_vertices = cur_verts
        return {"PASS_THROUGH"}

    def cancel(self, context):
        _STATE.running = False
        remove_objects_by_name(["1-ori_tri", "2-uv_grid", "3-opt_uv_grid", "4-opt_tri"])
        exit_all_local_views(context)
        return {"CANCELLED"}


class PATCHDEV_PT_DragPanel(bpy.types.Panel):
    bl_label = "1. Drag Surface Design"
    bl_idname = "PATCHDEV_PT_drag_design"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PatchDev"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if _STATE.running:
            layout.operator("patchdev.drag_design", text="Stop Drag Optimization", icon="PAUSE")
        else:
            layout.operator("patchdev.drag_design", text="Start Drag Optimization", icon="PLAY")
        layout.prop(scene, "patchdev_apply_lattice")
        layout.prop(scene, "patchdev_drag_iters")


def register():
    bpy.utils.register_class(PATCHDEV_OT_DragDesign)
    bpy.utils.register_class(PATCHDEV_PT_DragPanel)
    bpy.types.Scene.patchdev_apply_lattice = BoolProperty(
        name="Apply Lattice",
        default=False,
        update=_update_apply_lattice,
    )
    bpy.types.Scene.patchdev_drag_iters = IntProperty(
        name="Neural Iterations",
        default=2,
        min=0,
        max=5,
    )


def unregister():
    bpy.utils.unregister_class(PATCHDEV_PT_DragPanel)
    bpy.utils.unregister_class(PATCHDEV_OT_DragDesign)
    del bpy.types.Scene.patchdev_apply_lattice
    del bpy.types.Scene.patchdev_drag_iters
