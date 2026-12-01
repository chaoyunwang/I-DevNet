"""In-Blender two-stage numerical post-processing (slit boundary + interior Algorithm 1 + boundary-aligned remesh)."""

from __future__ import annotations

from collections import defaultdict
from math import pi

import bpy
import bmesh
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree as BlenderKDTree
from scipy.optimize import minimize
from scipy.spatial import cKDTree


def _group_seam_chains(seam_edges, slit_map):
    """Group seam edges into ordered chains of local slit indices for smoothness regularization."""
    seam_set = {tuple(sorted((int(a), int(b)))) for a, b in seam_edges}
    if not seam_set:
        return []
    adj = defaultdict(list)
    for a, b in seam_set:
        adj[a].append(b)
        adj[b].append(a)
    visited = set()
    chains = []

    def _walk(sv, nxt0):
        chain = [sv]
        curr, nxt = sv, nxt0
        while True:
            key = (curr, nxt) if curr < nxt else (nxt, curr)
            if key in visited:
                break
            visited.add(key)
            chain.append(nxt)
            if len(adj[nxt]) != 2:
                break
            nbs = [v for v in adj[nxt] if v != curr]
            if not nbs:
                break
            curr, nxt = nxt, nbs[0]
            if nxt == sv:
                visited.add((curr, nxt) if curr < nxt else (nxt, curr))
                chain.append(nxt)
                break
        return chain

    for v, nbs in adj.items():
        if len(nbs) != 2:
            for nb in nbs:
                if tuple(sorted((v, nb))) not in visited:
                    chains.append(_walk(v, nb))
    for a, b in sorted(seam_set):
        if (a, b) not in visited:
            chains.append(_walk(a, b))
    return [np.asarray([slit_map[v] for v in ch], dtype=np.int64) for ch in chains if len(ch) >= 3]


def _angle_deficit_loss_and_grad(opt_pos, fix_pos, tri_arr, max_t):
    n_opt = len(opt_pos)
    comb = np.vstack([opt_pos, fix_pos]) if len(fix_pos) > 0 else opt_pos
    n_grp = len(tri_arr) // max_t
    if n_grp == 0:
        return 0.0, np.zeros_like(opt_pos), np.zeros(0, dtype=np.float64)

    valid = tri_arr[:, 0] >= 0
    vt = np.where(valid[:, None], tri_arr, 0)
    i1, iu, i2 = vt[:, 0], vt[:, 1], vt[:, 2]
    v1, unv, v2 = comb[i1], comb[iu], comb[i2]
    vec1, vec2 = v1 - unv, v2 - unv
    n1 = np.maximum(np.linalg.norm(vec1, axis=1), 1e-12)
    n2 = np.maximum(np.linalg.norm(vec2, axis=1), 1e-12)
    u1, u2 = vec1 / n1[:, None], vec2 / n2[:, None]
    cos_r = np.sum(u1 * u2, axis=1)
    in_b = (cos_r > -1.0 + 1e-12) & (cos_r < 1.0 - 1e-12)
    cos_c = np.clip(cos_r, -1.0 + 1e-12, 1.0 - 1e-12)
    angles = np.arccos(cos_c) * valid
    sums = np.add.reduceat(angles, np.arange(0, len(angles), max_t))
    dev = sums - 2.0 * pi
    loss = float(np.sum(dev ** 2))

    dloss_dtheta = np.repeat(2.0 * dev, max_t) * valid
    sin_t = np.sqrt(np.maximum(1.0 - cos_c ** 2, 1e-24))
    scale = np.where(valid & in_b, -dloss_dtheta / sin_t, 0.0)
    g1 = scale[:, None] * ((u2 - cos_c[:, None] * u1) / n1[:, None])
    g2 = scale[:, None] * ((u1 - cos_c[:, None] * u2) / n2[:, None])
    grad_all = np.zeros_like(comb)
    np.add.at(grad_all, i1, g1)
    np.add.at(grad_all, i2, g2)
    np.add.at(grad_all, iu, -(g1 + g2))
    return loss, grad_all[:n_opt], dev


class PATCHDEV_OT_BoundaryAlignedRemesh(bpy.types.Operator):
    """Boundary-aligned isotropic remesher (supports Edit Mode local region)"""

    bl_idname = "patchdev.boundary_aligned_remesh"
    bl_label = "Boundary Aligned Remesh"
    bl_options = {"REGISTER", "UNDO"}

    iterations: IntProperty(name="Iterations", min=1, default=20)
    auto_resolution: BoolProperty(name="Auto Resolution", default=True)
    resolution: FloatProperty(name="Resolution", min=1.0, default=30.0)

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}
        mode = obj.mode
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode=mode)

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        if self.auto_resolution and len(bm.edges) > 0:
            edge_len = sum(e.calc_length() for e in bm.edges) / len(bm.edges) * 0.8
        else:
            size = max(d / max(s, 1e-6) for d, s in zip(obj.dimensions, obj.scale))
            edge_len = size / self.resolution

        bvh = BVHTree.FromBMesh(bm)
        bnd_data = [
            (0.5 * (e.verts[0].co + e.verts[1].co), (e.verts[0].co - e.verts[1].co).normalized())
            for e in bm.edges
            if e.is_boundary
        ]
        kd = BlenderKDTree(len(bnd_data))
        for i, (c, _) in enumerate(bnd_data):
            kd.insert(c, i)
        kd.balance()

        for _ in range(self.iterations):
            upper, lower = edge_len * 1.333, edge_len * 0.667
            sub = [e for e in bm.edges if e.calc_length() > upper]
            if sub:
                bmesh.ops.subdivide_edges(bm, edges=sub, cuts=1)
                bmesh.ops.triangulate(bm, faces=bm.faces)
            lock = {v for v in bm.verts if v.is_boundary}
            col = []
            for e in bm.edges:
                if not e.is_boundary and e.calc_length() < lower:
                    vs = set(e.verts)
                    if not (vs & lock):
                        col.append(e)
                        lock |= vs
            if col:
                bmesh.ops.collapse(bm, edges=col)
                bmesh.ops.beautify_fill(bm, faces=bm.faces, method="ANGLE")
            if bnd_data:
                for v in bm.verts:
                    if not v.is_boundary and len(v.link_edges) >= 4:
                        _, idx, _ = kd.find(v.co)
                        vec = bnd_data[idx][1]
                        nbs = sorted([e.other_vert(v).co for e in v.link_edges], key=lambda p: abs((p - v.co).normalized().dot(vec)))
                        co = (v.co + sum((nbs[k % len(nbs)] for k in range(4)), v.co * 0.0)) / 5.0
                        delta = co - v.co
                        delta -= delta.dot(v.normal) * v.normal
                        v.co += delta
            for v in bm.verts:
                if not v.is_boundary:
                    loc, _, _, _ = bvh.find_nearest(v.co)
                    if loc:
                        v.co = loc

        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        return {"FINISHED"}


class PATCHDEV_OT_SlitBoundaryOpt(bpy.types.Operator):
    """Stage 1 post-processing: optimize slit boundary smoothness & 1-ring developability"""

    bl_idname = "patchdev.slit_boundary_opt"
    bl_label = "Stage 1: Optimize Slit Boundary"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        s = context.scene
        return s.patchdev_ref_model is not None and s.patchdev_opt_model is not None

    def execute(self, context):
        s = context.scene
        ref_obj, opt_obj = s.patchdev_ref_model, s.patchdev_opt_model

        bm_ref = bmesh.new()
        bm_ref.from_mesh(ref_obj.data)
        ref_v = np.array([v.co for v in bm_ref.verts], dtype=np.float64)
        ref_n = np.array([v.normal for v in bm_ref.verts], dtype=np.float64)
        bm_ref.free()
        ref_tree = cKDTree(ref_v)

        bm = bmesh.new()
        bm.from_mesh(opt_obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        seam_edge_pairs = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.seam]
        seam_verts = sorted({v for pair in seam_edge_pairs for v in pair})
        if not seam_verts:
            bm.free()
            self.report({"WARNING"}, "No seam edges found on opt model")
            return {"CANCELLED"}

        seam_set = set(seam_verts)
        one_ring = sorted({e.other_vert(bm.verts[vi]).index for vi in seam_verts for e in bm.verts[vi].link_edges if e.other_vert(bm.verts[vi]).index not in seam_set and not e.other_vert(bm.verts[vi]).is_boundary})
        slit_map = {v: i for i, v in enumerate(seam_verts)}
        chains_local = _group_seam_chains(seam_edge_pairs, slit_map)
        fixed_set = {lv.index for ov in one_ring for f in bm.verts[ov].link_faces for lv in f.verts if lv.index not in slit_map}
        fixed_verts = sorted(fixed_set)
        fix_map = {v: len(seam_verts) + i for i, v in enumerate(fixed_verts)}

        tris_list = []
        max_t = 1
        grouped = []
        for ov in one_ring:
            tl = []
            for f in bm.verts[ov].link_faces:
                if len(f.verts) == 3:
                    vs = [v.index for v in f.verts if v.index != ov]
                    if len(vs) == 2:
                        tl.append([slit_map.get(vs[0], fix_map.get(vs[0], 0)), fix_map[ov], slit_map.get(vs[1], fix_map.get(vs[1], 0))])
            if tl:
                max_t = max(max_t, len(tl))
                grouped.append(tl)
        for tl in grouped:
            tris_list.extend(tl + [[-1, -1, -1]] * (max_t - len(tl)))
        tri_arr = np.asarray(tris_list, dtype=np.int64) if tris_list else np.zeros((0, 3), dtype=np.int64)

        x0 = np.array([bm.verts[v].co for v in seam_verts], dtype=np.float64)
        fix_pos = np.array([bm.verts[v].co for v in fixed_verts], dtype=np.float64) if fixed_verts else np.zeros((0, 3))
        w_p, w_s = s.patchdev_slit_wp, s.patchdev_slit_ws

        def _obj(xf):
            pos = xf.reshape(-1, 3)
            l_d, g_d, _ = _angle_deficit_loss_and_grad(pos, fix_pos, tri_arr, max_t)
            total = l_d
            grad = g_d.copy()
            if chains_local and w_s != 0.0:
                l_s = 0.0
                for seg in chains_local:
                    res_s = pos[seg[:-2]] + pos[seg[2:]] - 2.0 * pos[seg[1:-1]]
                    l_s += float(np.sum(res_s * res_s))
                    np.add.at(grad, seg[:-2], w_s * 2.0 * res_s)
                    np.add.at(grad, seg[2:], w_s * 2.0 * res_s)
                    np.add.at(grad, seg[1:-1], w_s * (-4.0) * res_s)
                total += w_s * l_s
            _, idx = ref_tree.query(pos)
            np_pts, np_nrm = ref_v[idx], ref_n[idx]
            sd = np.sum((pos - np_pts) * np_nrm, axis=1)
            l_p = float(np.sum(sd ** 2))
            grad += w_p * (2.0 * sd[:, None] * np_nrm)
            return total + w_p * l_p, grad.ravel()

        res = minimize(_obj, x0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": s.patchdev_slit_iters, "gtol": 1e-3})
        opt_pos = res.x.reshape(-1, 3)
        for i, vi in enumerate(seam_verts):
            bm.verts[vi].co = opt_pos[i]
        bm.to_mesh(opt_obj.data)
        bm.free()
        opt_obj.data.update()
        self.report({"INFO"}, f"Slit boundary optimized ({len(seam_verts)} vertices)")
        return {"FINISHED"}


class PATCHDEV_OT_InteriorGaussOpt(bpy.types.Operator):
    """Stage 2 post-processing: Algorithm 1 interior vertex developability optimization"""

    bl_idname = "patchdev.interior_gauss_opt"
    bl_label = "Stage 2: Optimize Patch Interiors"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        s = context.scene
        return s.patchdev_ref_model is not None and s.patchdev_opt_model is not None

    def execute(self, context):
        s = context.scene
        ref_obj, opt_obj = s.patchdev_ref_model, s.patchdev_opt_model

        bm_ref = bmesh.new()
        bm_ref.from_mesh(ref_obj.data)
        ref_v = np.array([v.co for v in bm_ref.verts], dtype=np.float64)
        ref_n = np.array([v.normal for v in bm_ref.verts], dtype=np.float64)
        bm_ref.free()
        ref_tree = cKDTree(ref_v)

        bm = bmesh.new()
        bm.from_mesh(opt_obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        seam_v = {v.index for e in bm.edges if e.seam for v in e.verts}
        inter = sorted(v.index for v in bm.verts if not v.is_boundary and v.index not in seam_v)
        if not inter:
            bm.free()
            return {"FINISHED"}

        opt_map = {v: i for i, v in enumerate(inter)}
        fixed = sorted({lv.index for iv in inter for f in bm.verts[iv].link_faces for lv in f.verts if lv.index not in opt_map})
        fix_map = {v: len(inter) + i for i, v in enumerate(fixed)}
        grouped, max_t = [], 1
        for iv in inter:
            tl = []
            for f in bm.verts[iv].link_faces:
                if len(f.verts) == 3:
                    vs = [v.index for v in f.verts if v.index != iv]
                    if len(vs) == 2:
                        idx0 = opt_map[vs[0]] if vs[0] in opt_map else fix_map[vs[0]]
                        idx1 = opt_map[vs[1]] if vs[1] in opt_map else fix_map[vs[1]]
                        tl.append([idx0, opt_map[iv], idx1])
            if tl:
                max_t = max(max_t, len(tl))
                grouped.append(tl)
        tri_arr = np.asarray([x for tl in grouped for x in (tl + [[-1, -1, -1]] * (max_t - len(tl)))], dtype=np.int64)

        x0 = np.array([bm.verts[v].co for v in inter], dtype=np.float64)
        fix_pos = np.array([bm.verts[v].co for v in fixed], dtype=np.float64) if fixed else np.zeros((0, 3))
        w_p = s.patchdev_inter_wp

        def _obj(xf):
            pos = xf.reshape(-1, 3)
            l_k, g_k, _ = _angle_deficit_loss_and_grad(pos, fix_pos, tri_arr, max_t)
            _, idx = ref_tree.query(pos)
            np_pts, np_nrm = ref_v[idx], ref_n[idx]
            sd = np.sum((pos - np_pts) * np_nrm, axis=1)
            return l_k + w_p * float(np.sum(sd ** 2)), (g_k + w_p * (2.0 * sd[:, None] * np_nrm)).ravel()

        res = minimize(_obj, x0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": s.patchdev_inter_iters, "gtol": 1e-7})
        opt_pos = res.x.reshape(-1, 3)
        for i, vi in enumerate(inter):
            bm.verts[vi].co = opt_pos[i]
        _, _, dev = _angle_deficit_loss_and_grad(opt_pos, fix_pos, tri_arr, max_t)
        bm.to_mesh(opt_obj.data)
        bm.free()
        opt_obj.data.update()
        self.report({"INFO"}, f"Interior K_max={np.max(np.abs(dev)):.6f} rad")
        return {"FINISHED"}


class PATCHDEV_PT_PostProcessPanel(bpy.types.Panel):
    bl_label = "3. Post-Processing"
    bl_idname = "PATCHDEV_PT_postprocess"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PatchDev"

    def draw(self, context):
        layout = self.layout
        s = context.scene
        layout.prop(s, "patchdev_ref_model")
        layout.prop(s, "patchdev_opt_model")

        b1 = layout.box()
        b1.label(text="Stage 1: Slit Boundary")
        b1.prop(s, "patchdev_slit_wp")
        b1.prop(s, "patchdev_slit_ws")
        b1.prop(s, "patchdev_slit_iters")
        b1.operator("patchdev.slit_boundary_opt")

        b2 = layout.box()
        b2.label(text="Stage 2: Patch Interiors")
        b2.prop(s, "patchdev_inter_wp")
        b2.prop(s, "patchdev_inter_iters")
        b2.operator("patchdev.interior_gauss_opt")
        b2.operator("patchdev.boundary_aligned_remesh")


_CLASSES = (
    PATCHDEV_OT_BoundaryAlignedRemesh,
    PATCHDEV_OT_SlitBoundaryOpt,
    PATCHDEV_OT_InteriorGaussOpt,
    PATCHDEV_PT_PostProcessPanel,
)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.patchdev_ref_model = PointerProperty(type=bpy.types.Object, name="Reference Mesh")
    bpy.types.Scene.patchdev_opt_model = PointerProperty(type=bpy.types.Object, name="Optimized Mesh")
    bpy.types.Scene.patchdev_slit_wp = FloatProperty(name="Distance Weight", default=0.01, precision=4, min=0.0)
    bpy.types.Scene.patchdev_slit_ws = FloatProperty(name="Smooth Weight", default=0.01, precision=4, min=0.0)
    bpy.types.Scene.patchdev_slit_iters = IntProperty(name="Slit Iters", default=30, min=1, max=200)
    bpy.types.Scene.patchdev_inter_wp = FloatProperty(name="Distance Weight", default=1e-5, precision=6, min=0.0)
    bpy.types.Scene.patchdev_inter_iters = IntProperty(name="Interior Iters", default=100, min=1, max=500)


def unregister():
    for c in reversed(_CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.patchdev_ref_model
    del bpy.types.Scene.patchdev_opt_model
    del bpy.types.Scene.patchdev_slit_wp
    del bpy.types.Scene.patchdev_slit_ws
    del bpy.types.Scene.patchdev_slit_iters
    del bpy.types.Scene.patchdev_inter_wp
    del bpy.types.Scene.patchdev_inter_iters
