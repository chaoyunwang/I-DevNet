"""Stage 2 post-processing: hybrid global/local interior developability refinement (Algorithm 1)."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from ..geometry.mesh_utils import identify_boundary_vertices, split_mesh_by_seams
from .slit_boundary import _pad_vertex_triangles, angle_deficit_loss_and_grad


def _build_interior_problem(
    faces: np.ndarray,
    opt_verts_list: List[int],
    eval_verts_list: Optional[List[int]] = None,
) -> Tuple[np.ndarray, int, List[int]]:
    """Build padded triangle table for interior curvature optimization."""
    if eval_verts_list is None:
        eval_verts_list = opt_verts_list

    opt_map = {v: i for i, v in enumerate(opt_verts_list)}
    offset = len(opt_verts_list)

    vert_faces: Dict[int, List[int]] = defaultdict(list)
    for fi, f in enumerate(faces):
        for v in f:
            vert_faces[int(v)].append(fi)

    fixed_set: Set[int] = set()
    for cv in eval_verts_list:
        for fi in vert_faces[cv]:
            for v in faces[fi]:
                iv = int(v)
                if iv not in opt_map:
                    fixed_set.add(iv)
    fixed_list = sorted(fixed_set)
    fixed_map = {v: offset + i for i, v in enumerate(fixed_list)}

    center_to_tris: Dict[int, List[List[int]]] = {}
    for cv in eval_verts_list:
        t_list: List[List[int]] = []
        for fi in vert_faces[cv]:
            f = [int(x) for x in faces[fi]]
            if cv in f:
                others = [x for x in f if x != cv]
                if len(others) == 2:
                    v1, v2 = others
                    i1 = opt_map[v1] if v1 in opt_map else fixed_map[v1]
                    iu = opt_map[cv] if cv in opt_map else fixed_map[cv]
                    i2 = opt_map[v2] if v2 in opt_map else fixed_map[v2]
                    t_list.append([i1, iu, i2])
        if t_list:
            center_to_tris[cv] = t_list

    triangles_array, max_triangles = _pad_vertex_triangles(center_to_tris)
    return triangles_array, max_triangles, fixed_list


def _k_ring_vertices(faces: np.ndarray, seed: int, k: int) -> Set[int]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    visited = {int(seed)}
    q = deque([(int(seed), 0)])
    while q:
        cur, dist = q.popleft()
        if dist >= k:
            continue
        for nb in adj[cur]:
            if nb not in visited:
                visited.add(nb)
                q.append((nb, dist + 1))
    return visited


def _min_tri_angle_cos_max(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return max cosine among the 3 angles (smaller means better shaped triangle; > 0.999 is degenerate)."""
    pairs = [(b - a, c - a), (a - b, c - b), (a - c, b - c)]
    best = -1.0
    for u, v in pairs:
        nu = np.linalg.norm(u)
        nv = np.linalg.norm(v)
        if nu < 1e-12 or nv < 1e-12:
            return 1.0
        best = max(best, float(np.dot(u, v) / (nu * nv)))
    return best


def local_remesh_around_vertex(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_vert: int,
    fixed_verts: Set[int],
    ring_k: int = 3,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Pure-NumPy local remeshing (edge flip + longest interior edge split) around stalled vertex."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    tris = np.asarray(faces, dtype=np.int64).copy()
    local_region = _k_ring_vertices(tris, target_vert, k=ring_k)

    # 1. Edge-flip pass on interior edges in local_region to improve triangle quality
    edge_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, f in enumerate(tris):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            edge_faces[key].append(fi)

    flipped = False
    for (a, b), flist in edge_faces.items():
        if len(flist) != 2:
            continue
        if a not in local_region or b not in local_region:
            continue
        if a in fixed_verts or b in fixed_verts:
            continue
        f1, f2 = flist[0], flist[1]
        t1, t2 = tris[f1], tris[f2]
        opp1 = [int(v) for v in t1 if int(v) not in (a, b)]
        opp2 = [int(v) for v in t2 if int(v) not in (a, b)]
        if len(opp1) != 1 or len(opp2) != 1 or opp1[0] == opp2[0]:
            continue
        c, d = opp1[0], opp2[0]
        # Skip if edge (c, d) already exists
        cd_key = (c, d) if c < d else (d, c)
        if cd_key in edge_faces:
            continue

        cur_worst = max(
            _min_tri_angle_cos_max(verts[t1[0]], verts[t1[1]], verts[t1[2]]),
            _min_tri_angle_cos_max(verts[t2[0]], verts[t2[1]], verts[t2[2]]),
        )
        # Preserve consistent orientation when flipping (a, b) -> (c, d)
        idx_a = int(np.where(t1 == a)[0][0])
        nxt_a = int(t1[(idx_a + 1) % 3])
        if nxt_a == b:
            # t1 has oriented edge a -> b -> c; t2 has b -> a -> d
            new_t1 = np.array([c, a, d], dtype=np.int64)
            new_t2 = np.array([c, d, b], dtype=np.int64)
        else:
            # t1 has b -> a -> c; t2 has a -> b -> d
            new_t1 = np.array([c, b, d], dtype=np.int64)
            new_t2 = np.array([c, d, a], dtype=np.int64)

        new_worst = max(
            _min_tri_angle_cos_max(verts[new_t1[0]], verts[new_t1[1]], verts[new_t1[2]]),
            _min_tri_angle_cos_max(verts[new_t2[0]], verts[new_t2[1]], verts[new_t2[2]]),
        )
        # Require both reasonable shape and dihedral-angle compatibility
        n1_old = np.cross(verts[t1[1]] - verts[t1[0]], verts[t1[2]] - verts[t1[0]])
        n2_old = np.cross(verts[t2[1]] - verts[t2[0]], verts[t2[2]] - verts[t2[0]])
        n1_new = np.cross(verts[new_t1[1]] - verts[new_t1[0]], verts[new_t1[2]] - verts[new_t1[0]])
        n2_new = np.cross(verts[new_t2[1]] - verts[new_t2[0]], verts[new_t2[2]] - verts[new_t2[0]])
        if new_worst < cur_worst - 1e-3 and np.dot(n1_new, n2_new) > 0 and np.dot(n1_old, n2_old) > 0:
            tris[f1] = new_t1
            tris[f2] = new_t2
            flipped = True
            break

    # 2. Also split the longest interior edge incident to target_vert to add DOFs
    edge_faces_2: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, f in enumerate(tris):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            edge_faces_2[key].append(fi)

    best_edge = None
    best_len = -1.0
    for (a, b), flist in edge_faces_2.items():
        if len(flist) != 2:
            continue
        if target_vert not in (a, b):
            continue
        length = float(np.linalg.norm(verts[a] - verts[b]))
        if length > best_len:
            best_len = length
            best_edge = (a, b, flist[0], flist[1])

    if best_edge is not None:
        a, b, f1, f2 = best_edge
        new_v_idx = len(verts)
        mid = 0.5 * (verts[a] + verts[b])
        verts = np.vstack([verts, mid[None, :]])

        t1 = tris[f1]
        t2 = tris[f2]
        c = [int(v) for v in t1 if int(v) not in (a, b)][0]
        d = [int(v) for v in t2 if int(v) not in (a, b)][0]

        idx_a1 = int(np.where(t1 == a)[0][0])
        if int(t1[(idx_a1 + 1) % 3]) == b:
            rep1 = np.array([a, new_v_idx, c], dtype=np.int64)
            add1 = np.array([new_v_idx, b, c], dtype=np.int64)
        else:
            rep1 = np.array([b, new_v_idx, c], dtype=np.int64)
            add1 = np.array([new_v_idx, a, c], dtype=np.int64)

        idx_a2 = int(np.where(t2 == a)[0][0])
        if int(t2[(idx_a2 + 1) % 3]) == b:
            rep2 = np.array([a, new_v_idx, d], dtype=np.int64)
            add2 = np.array([new_v_idx, b, d], dtype=np.int64)
        else:
            rep2 = np.array([b, new_v_idx, d], dtype=np.int64)
            add2 = np.array([new_v_idx, a, d], dtype=np.int64)

        tris[f1] = rep1
        tris[f2] = rep2
        tris = np.vstack([tris, add1[None, :], add2[None, :]])
        return verts, tris, True

    return verts, tris, flipped


def optimize_patch_interior(
    patch_vertices: np.ndarray,
    patch_faces: np.ndarray,
    ref_kdtree: cKDTree,
    ref_vertices: np.ndarray,
    ref_normals: np.ndarray,
    kappa_th: float = 5e-4,
    max_epochs: int = 50,
    lbfgs_iters: int = 20,
    w_p: float = 1e-5,
    stall_ratio: float = 0.99,
    stall_patience: int = 2,
    allow_remesh: bool = True,
) -> Dict[str, object]:
    """Optimize interior vertices of a single patch using Algorithm 1."""
    verts = np.asarray(patch_vertices, dtype=np.float64).copy()
    tris = np.asarray(patch_faces, dtype=np.int64).copy()

    def _refresh_global():
        bnd = set(int(v) for v in identify_boundary_vertices(tris))
        inter = sorted(v for v in range(len(verts)) if v not in bnd)
        if not inter:
            return bnd, inter, np.zeros((0, 3), dtype=np.int64), 1, []
        tri_arr, max_t, fixed = _build_interior_problem(tris, inter, inter)
        return bnd, inter, tri_arr, max_t, fixed

    bnd_set, inter_verts, tri_global, max_t_global, fixed_global = _refresh_global()
    if not inter_verts or len(tri_global) == 0:
        return {
            "vertices": verts,
            "faces": tris,
            "angle_max_before": 0.0,
            "angle_max_after": 0.0,
            "epochs_run": 0,
            "converged": True,
        }

    def _eval_global():
        pos = verts[inter_verts]
        fix = verts[fixed_global] if fixed_global else np.zeros((0, 3), dtype=np.float64)
        _, _, dev = angle_deficit_loss_and_grad(pos, fix, tri_global, max_t_global)
        abs_dev = np.abs(dev)
        max_val = float(np.max(abs_dev))
        max_local = int(np.argmax(abs_dev))
        sat_ratio = float(np.mean(abs_dev <= kappa_th))
        return max_val, inter_verts[max_local], sat_ratio

    angle_max_before, max_global_v, sat_ratio = _eval_global()
    mode = "local" if sat_ratio >= 0.8 else "global"
    angle_history = [angle_max_before]
    not_improve = 0
    epochs_run = 0

    for epoch in range(max_epochs):
        cur_max, target_v, _ = _eval_global()
        if cur_max <= kappa_th:
            break

        if epoch > 0:
            improved = cur_max < angle_history[-2] * stall_ratio
            if improved:
                not_improve = 0
            else:
                if mode == "global":
                    mode = "local"
                    not_improve = 0
                else:
                    not_improve += 1
                    if allow_remesh and not_improve >= stall_patience:
                        not_improve = 0
                        verts, tris, remeshed = local_remesh_around_vertex(verts, tris, target_v, bnd_set, ring_k=3)
                        if remeshed:
                            bnd_set, inter_verts, tri_global, max_t_global, fixed_global = _refresh_global()
                            cur_max, target_v, _ = _eval_global()

        if mode == "local":
            region_verts = _k_ring_vertices(tris, target_v, k=6)
            opt_list = sorted(v for v in region_verts if v not in bnd_set)
            # 1-ring around opt_list that are also interior act as curvature evaluation vertices
            eval_set = set(opt_list)
            for f in tris:
                f_set = {int(x) for x in f}
                if f_set & set(opt_list):
                    for v in f_set:
                        if v not in bnd_set:
                            eval_set.add(v)
            eval_list = sorted(eval_set)
            tri_arr, max_t, fixed_list = _build_interior_problem(tris, opt_list, eval_list)
            cur_iters = max(lbfgs_iters, 80)
            cur_gtol = 1e-10
        else:
            opt_list = inter_verts
            tri_arr, max_t, fixed_list = tri_global, max_t_global, fixed_global
            cur_iters = lbfgs_iters
            cur_gtol = 1e-6

        if not opt_list or len(tri_arr) == 0:
            break

        x0 = verts[opt_list].copy()
        fix_pos = verts[fixed_list] if fixed_list else np.zeros((0, 3), dtype=np.float64)

        def _obj_and_grad(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            pos = x_flat.reshape(-1, 3)
            loss_k, grad_k, _ = angle_deficit_loss_and_grad(pos, fix_pos, tri_arr, max_t)
            if w_p != 0.0:
                _, idx = ref_kdtree.query(pos)
                n_pts = ref_vertices[idx]
                n_nrm = ref_normals[idx]
                signed_d = np.sum((pos - n_pts) * n_nrm, axis=1)
                loss_p = float(np.sum(signed_d ** 2))
                grad_k = grad_k + w_p * (2.0 * signed_d[:, None] * n_nrm)
                loss_k += w_p * loss_p
            return loss_k, grad_k.ravel()

        res = minimize(
            _obj_and_grad,
            x0.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(cur_iters), "maxfun": 1500000, "gtol": float(cur_gtol)},
        )
        verts[opt_list] = res.x.reshape(-1, 3)

        new_max, _, _ = _eval_global()
        angle_history.append(new_max)
        epochs_run = epoch + 1
        if new_max <= kappa_th:
            break

    angle_max_after, _, _ = _eval_global()
    return {
        "vertices": verts,
        "faces": tris,
        "angle_max_before": angle_max_before,
        "angle_max_after": angle_max_after,
        "epochs_run": epochs_run,
        "converged": angle_max_after <= kappa_th,
    }


def optimize_mesh_interiors(
    opt_vertices: np.ndarray,
    faces: np.ndarray,
    ref_vertices: np.ndarray,
    ref_normals: np.ndarray,
    seam_edges: Optional[Iterable[Tuple[int, int]]] = None,
    kappa_th: float = 5e-4,
    max_epochs: int = 50,
    lbfgs_iters: int = 20,
    w_p: float = 1e-5,
    stall_ratio: float = 0.99,
    stall_patience: int = 2,
    allow_remesh: bool = True,
    n_jobs: int = -1,
) -> Dict[str, object]:
    """Split mesh into independent patches and optimize interiors in parallel (Algorithm 1)."""
    verts = np.asarray(opt_vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    ref_v = np.asarray(ref_vertices, dtype=np.float64)
    ref_n = np.asarray(ref_normals, dtype=np.float64)
    ref_tree = cKDTree(ref_v)

    patches = split_mesh_by_seams(verts, tris, seam_edges=seam_edges)

    def _opt_one(p: Dict) -> Dict[str, object]:
        return optimize_patch_interior(
            patch_vertices=p["vertices"],
            patch_faces=p["faces"],
            ref_kdtree=ref_tree,
            ref_vertices=ref_v,
            ref_normals=ref_n,
            kappa_th=kappa_th,
            max_epochs=max_epochs,
            lbfgs_iters=lbfgs_iters,
            w_p=w_p,
            stall_ratio=stall_ratio,
            stall_patience=stall_patience,
            allow_remesh=allow_remesh,
        )

    if len(patches) > 1 and n_jobs != 1:
        results = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_opt_one)(p) for p in patches)
    else:
        results = [_opt_one(p) for p in patches]

    # Assemble combined split mesh (preserves any locally remeshed vertices per patch)
    all_verts: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    v_offset = 0
    for r in results:
        pv = np.asarray(r["vertices"], dtype=np.float64)
        pf = np.asarray(r["faces"], dtype=np.int64)
        all_verts.append(pv)
        all_faces.append(pf + v_offset)
        v_offset += len(pv)

    combined_verts = np.vstack(all_verts) if all_verts else np.zeros((0, 3), dtype=np.float64)
    combined_faces = np.vstack(all_faces) if all_faces else np.zeros((0, 3), dtype=np.int64)

    return {
        "vertices_opt": combined_verts,
        "faces_opt": combined_faces,
        "num_patches": len(patches),
        "patch_results": results,
        "angle_max_before": max((float(r["angle_max_before"]) for r in results), default=0.0),
        "angle_max_after": max((float(r["angle_max_after"]) for r in results), default=0.0),
        "all_converged": all(bool(r["converged"]) for r in results),
    }
