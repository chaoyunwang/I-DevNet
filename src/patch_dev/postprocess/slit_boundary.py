"""Stage 1 post-processing: slit boundary smoothing and 1-ring developability (Section 3.5.1)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree


def angle_deficit_loss_and_grad(
    opt_positions: np.ndarray,
    fixed_positions: np.ndarray,
    triangles_array: np.ndarray,
    max_triangles: int,
    target_angle: float = 2.0 * np.pi,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute sum_g (sum_t theta_{g,t} - 2pi)^2 and exact gradient wrt ``opt_positions``.

    Args:
        opt_positions: ``(N_opt, 3)`` optimizable vertex coordinates.
        fixed_positions: ``(N_fix, 3)`` fixed neighbor vertex coordinates.
        triangles_array: ``(G * max_triangles, 3)`` padded local indices ``[v1, center, v2]``
                         where ``-1`` marks padding.
        max_triangles: Padding stride per vertex group.
        target_angle: Target surrounding angle sum (``2 * pi``).

    Returns:
        loss: Scalar squared angle-deficit sum.
        grad: ``(N_opt, 3)`` analytical gradient.
        angle_deviation: ``(G,)`` signed ``sum(theta) - 2pi`` per vertex group.
    """
    n_opt = len(opt_positions)
    if len(fixed_positions) > 0:
        combined = np.vstack([opt_positions, fixed_positions])
    else:
        combined = opt_positions

    n_groups = len(triangles_array) // max_triangles
    if n_groups == 0:
        return 0.0, np.zeros_like(opt_positions), np.zeros(0, dtype=np.float64)

    valid_mask = triangles_array[:, 0] >= 0
    valid_tris = np.where(valid_mask[:, None], triangles_array, 0)

    i1 = valid_tris[:, 0]
    iu = valid_tris[:, 1]
    i2 = valid_tris[:, 2]

    v1 = combined[i1]
    unv = combined[iu]
    v2 = combined[i2]

    vec1 = v1 - unv
    vec2 = v2 - unv
    n1 = np.maximum(np.linalg.norm(vec1, axis=1), 1e-12)
    n2 = np.maximum(np.linalg.norm(vec2, axis=1), 1e-12)

    u1 = vec1 / n1[:, None]
    u2 = vec2 / n2[:, None]

    cos_raw = np.sum(u1 * u2, axis=1)
    eps_c = 1e-12
    in_bounds = (cos_raw > -1.0 + eps_c) & (cos_raw < 1.0 - eps_c)
    cos_clamped = np.clip(cos_raw, -1.0 + eps_c, 1.0 - eps_c)

    angles = np.arccos(cos_clamped) * valid_mask
    angle_sums = np.add.reduceat(angles, np.arange(0, len(angles), max_triangles))
    angle_deviation = angle_sums - target_angle

    loss = float(np.sum(angle_deviation ** 2))

    # Analytical gradient wrt vertex coordinates
    dloss_dtheta = np.repeat(2.0 * angle_deviation, max_triangles) * valid_mask
    sin_theta = np.sqrt(np.maximum(1.0 - cos_clamped ** 2, 1e-24))
    scale = np.where(valid_mask & in_bounds, -dloss_dtheta / sin_theta, 0.0)

    dtheta_dvec1 = (u2 - cos_clamped[:, None] * u1) / n1[:, None]
    dtheta_dvec2 = (u1 - cos_clamped[:, None] * u2) / n2[:, None]

    g1 = scale[:, None] * dtheta_dvec1
    g2 = scale[:, None] * dtheta_dvec2
    gu = -(g1 + g2)

    grad_all = np.zeros_like(combined)
    np.add.at(grad_all, i1, g1)
    np.add.at(grad_all, i2, g2)
    np.add.at(grad_all, iu, gu)
    return loss, grad_all[:n_opt], angle_deviation


def _pad_vertex_triangles(
    center_to_tris: Dict[int, List[List[int]]],
) -> Tuple[np.ndarray, int]:
    if not center_to_tris:
        return np.zeros((0, 3), dtype=np.int64), 1
    max_t = max(len(t) for t in center_to_tris.values())
    max_t = max(max_t, 1)
    all_tris: List[List[int]] = []
    for tris in center_to_tris.values():
        padded = list(tris) + [[-1, -1, -1]] * (max_t - len(tris))
        all_tris.extend(padded)
    return np.asarray(all_tris, dtype=np.int64), max_t


def group_seam_chains(
    faces: np.ndarray,
    seam_edges: Iterable[Tuple[int, int]],
) -> List[List[int]]:
    """Order seam edges into contiguous vertex chains for smoothness regularization."""
    seam_set: Set[Tuple[int, int]] = set()
    for a, b in seam_edges:
        ia, ib = int(a), int(b)
        seam_set.add((ia, ib) if ia < ib else (ib, ia))
    if not seam_set:
        return []

    adj: Dict[int, List[int]] = defaultdict(list)
    for a, b in seam_set:
        adj[a].append(b)
        adj[b].append(a)

    visited_edges: Set[Tuple[int, int]] = set()
    chains: List[List[int]] = []

    def _walk(start_v: int, first_next: int) -> List[int]:
        chain = [start_v]
        curr, nxt = start_v, first_next
        while True:
            key = (curr, nxt) if curr < nxt else (nxt, curr)
            if key in visited_edges:
                break
            visited_edges.add(key)
            chain.append(nxt)
            if len(adj[nxt]) != 2:
                break
            nbs = [v for v in adj[nxt] if v != curr]
            if not nbs:
                break
            curr, nxt = nxt, nbs[0]
            if nxt == start_v:
                key_close = (curr, nxt) if curr < nxt else (nxt, curr)
                visited_edges.add(key_close)
                chain.append(nxt)
                break
        return chain

    # Start from non-degree-2 junctions first
    for v, nbs in adj.items():
        if len(nbs) != 2:
            for nb in nbs:
                key = (v, nb) if v < nb else (nb, v)
                if key not in visited_edges:
                    chains.append(_walk(v, nb))

    # Remaining closed loops of degree-2 vertices
    for a, b in sorted(seam_set):
        if (a, b) not in visited_edges:
            chains.append(_walk(a, b))

    return [c for c in chains if len(c) >= 3]


def optimize_slit_boundary(
    opt_vertices: np.ndarray,
    faces: np.ndarray,
    seam_edges: Iterable[Tuple[int, int]],
    ref_vertices: np.ndarray,
    ref_normals: np.ndarray,
    w_d: float = 1.0,
    w_p: float = 0.01,
    w_s: float = 0.01,
    maxiter: int = 30,
    gtol: float = 1e-3,
) -> Dict[str, object]:
    """Optimize slit/seam boundary vertices with analytical-gradient L-BFGS-B.

    Minimizes ``E_slit = w_d * E_d + w_p * E_p + w_s * E_s`` (Eq. 8 in paper).
    """
    verts = np.asarray(opt_vertices, dtype=np.float64).copy()
    tris = np.asarray(faces, dtype=np.int64)
    seam_list = [(int(a), int(b)) for a, b in seam_edges]

    if not seam_list:
        return {
            "vertices_opt": verts,
            "num_slit_verts": 0,
            "slit_1ring_loss_before": 0.0,
            "slit_1ring_loss_after": 0.0,
        }

    # Build vertex -> faces and boundary vertices
    vert_faces: Dict[int, List[int]] = defaultdict(list)
    edge_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    vert_neighbors: Dict[int, Set[int]] = defaultdict(set)

    for fi, f in enumerate(tris):
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        for v in (a, b, c):
            vert_faces[v].append(fi)
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            edge_counts[key] += 1
            vert_neighbors[u].add(w)
            vert_neighbors[w].add(u)

    boundary_verts = {v for (a, b), cnt in edge_counts.items() if cnt == 1 for v in (a, b)}
    slit_verts_set = {v for e in seam_list for v in e}
    slit_verts = sorted(slit_verts_set)
    slit_to_local = {v: i for i, v in enumerate(slit_verts)}

    # 1-ring interior neighbors of slit vertices (exclude boundary and slit vertices)
    one_ring_set: Set[int] = set()
    for sv in slit_verts:
        for nb in vert_neighbors[sv]:
            if nb not in slit_verts_set and nb not in boundary_verts:
                one_ring_set.add(nb)
    one_ring_verts = sorted(one_ring_set)

    # Collect fixed vertices appearing in triangles around one_ring_verts
    fixed_set: Set[int] = set()
    for ov in one_ring_verts:
        for fi in vert_faces[ov]:
            for v in tris[fi]:
                iv = int(v)
                if iv not in slit_to_local:
                    fixed_set.add(iv)
    fixed_verts = sorted(fixed_set)
    offset = len(slit_verts)
    fixed_to_local = {v: offset + i for i, v in enumerate(fixed_verts)}

    center_to_tris: Dict[int, List[List[int]]] = {}
    for ov in one_ring_verts:
        t_list: List[List[int]] = []
        for fi in vert_faces[ov]:
            f = [int(x) for x in tris[fi]]
            if ov in f:
                others = [x for x in f if x != ov]
                if len(others) == 2:
                    v1, v2 = others
                    t_list.append(
                        [
                            slit_to_local[v1] if v1 in slit_to_local else fixed_to_local[v1],
                            fixed_to_local[ov],
                            slit_to_local[v2] if v2 in slit_to_local else fixed_to_local[v2],
                        ]
                    )
        if t_list:
            center_to_tris[ov] = t_list

    triangles_array, max_triangles = _pad_vertex_triangles(center_to_tris)

    chains_global = group_seam_chains(tris, seam_list)
    chains_local = [np.asarray([slit_to_local[v] for v in ch], dtype=np.int64) for ch in chains_global if len(ch) >= 3]

    ref_verts_np = np.asarray(ref_vertices, dtype=np.float64)
    ref_norms_np = np.asarray(ref_normals, dtype=np.float64)
    ref_kdtree = cKDTree(ref_verts_np)

    x0 = verts[slit_verts].copy()
    fixed_pos = verts[fixed_verts].copy() if fixed_verts else np.zeros((0, 3), dtype=np.float64)

    _, _, dev_before = angle_deficit_loss_and_grad(x0, fixed_pos, triangles_array, max_triangles)
    loss_before = float(np.sum(np.abs(dev_before)))

    def _obj_and_grad(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
        pos = x_flat.reshape(-1, 3)
        grad = np.zeros_like(pos)
        total = 0.0

        if len(triangles_array) > 0 and w_d != 0.0:
            l_d, g_d, _ = angle_deficit_loss_and_grad(pos, fixed_pos, triangles_array, max_triangles)
            total += w_d * l_d
            grad += w_d * g_d

        if chains_local and w_s != 0.0:
            l_s = 0.0
            for seg in chains_local:
                res = pos[seg[:-2]] + pos[seg[2:]] - 2.0 * pos[seg[1:-1]]
                l_s += float(np.sum(res * res))
                np.add.at(grad, seg[:-2], w_s * 2.0 * res)
                np.add.at(grad, seg[2:], w_s * 2.0 * res)
                np.add.at(grad, seg[1:-1], w_s * (-4.0) * res)
            total += w_s * l_s

        if w_p != 0.0:
            _, indices = ref_kdtree.query(pos)
            nearest_pts = ref_verts_np[indices]
            nearest_nrm = ref_norms_np[indices]
            signed_d = np.sum((pos - nearest_pts) * nearest_nrm, axis=1)
            l_p = float(np.sum(signed_d ** 2))
            grad += w_p * (2.0 * signed_d[:, None] * nearest_nrm)
            total += w_p * l_p

        return total, grad.ravel()

    res = minimize(
        _obj_and_grad,
        x0.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "maxfun": 1500000, "gtol": float(gtol)},
    )

    x_opt = res.x.reshape(-1, 3)
    verts[slit_verts] = x_opt
    _, _, dev_after = angle_deficit_loss_and_grad(x_opt, fixed_pos, triangles_array, max_triangles)
    loss_after = float(np.sum(np.abs(dev_after)))

    return {
        "vertices_opt": verts,
        "num_slit_verts": len(slit_verts),
        "slit_1ring_loss_before": loss_before,
        "slit_1ring_loss_after": loss_after,
        "lbfgs_nit": int(res.nit),
    }
