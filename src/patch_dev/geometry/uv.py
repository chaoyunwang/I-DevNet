"""Pure-SciPy Least Squares Conformal Maps (LSCM) angle-preserving UV parameterization."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _extract_boundary_loops(faces: np.ndarray) -> List[List[int]]:
    """Trace closed boundary loops from a triangle mesh's boundary edges."""
    edge_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    directed_boundary: Dict[int, List[int]] = defaultdict(list)

    for f in faces:
        for i in range(3):
            a = int(f[i])
            b = int(f[(i + 1) % 3])
            key = (a, b) if a < b else (b, a)
            edge_counts[key] += 1

    for f in faces:
        for i in range(3):
            a = int(f[i])
            b = int(f[(i + 1) % 3])
            key = (a, b) if a < b else (b, a)
            if edge_counts[key] == 1:
                directed_boundary[a].append(b)

    visited_edges = set()
    loops: List[List[int]] = []
    for start_v, nexts in directed_boundary.items():
        for nxt in nexts:
            if (start_v, nxt) in visited_edges:
                continue
            loop = [start_v]
            curr = start_v
            next_v = nxt
            while True:
                visited_edges.add((curr, next_v))
                if next_v == start_v:
                    break
                loop.append(next_v)
                candidates = [v for v in directed_boundary.get(next_v, []) if (next_v, v) not in visited_edges]
                if not candidates:
                    break
                curr = next_v
                next_v = candidates[0]
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def _select_pin_vertices(vertices: np.ndarray, faces: np.ndarray) -> Tuple[int, int]:
    """Select two maximally separated vertices on the longest outer boundary loop."""
    loops = _extract_boundary_loops(faces)
    if loops:
        outer_loop = max(loops, key=len)
        candidates = np.asarray(outer_loop, dtype=np.int64)
    else:
        candidates = np.unique(faces.ravel())

    pts = vertices[candidates]
    if len(candidates) <= 2000:
        diffs = pts[:, None, :] - pts[None, :, :]
        dist2 = np.sum(diffs * diffs, axis=-1)
        i_idx, j_idx = np.unravel_index(np.argmax(dist2), dist2.shape)
        p0, p1 = int(candidates[i_idx]), int(candidates[j_idx])
    else:
        # 2-pass farthest point heuristic for very large boundary loops
        d0 = np.sum((pts - pts[0]) ** 2, axis=1)
        idx_a = int(np.argmax(d0))
        d1 = np.sum((pts - pts[idx_a]) ** 2, axis=1)
        idx_b = int(np.argmax(d1))
        p0, p1 = int(candidates[idx_a]), int(candidates[idx_b])

    if p0 == p1:
        unique_v = np.unique(faces.ravel())
        p0, p1 = int(unique_v[0]), int(unique_v[-1])
    return p0, p1


def compute_lscm_uv(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute angle-preserving Least Squares Conformal Maps (LSCM) UV coordinates.

    Implements Lévy et al. (2002) using only NumPy and SciPy, with automatic
    outer-boundary pinning so patches with interior holes parameterize cleanly.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n_verts = len(verts)
    if n_verts == 0 or len(tris) == 0:
        return np.zeros((n_verts, 2), dtype=np.float64)

    # Remap to referenced vertices in case the patch has unreferenced vertices
    used_verts, inverse_tris = np.unique(tris.ravel(), return_inverse=True)
    local_tris = inverse_tris.reshape(-1, 3)
    local_verts = verts[used_verts]
    n_local = len(local_verts)

    p0_global, p1_global = _select_pin_vertices(verts, tris)
    p0 = int(np.searchsorted(used_verts, p0_global))
    p1 = int(np.searchsorted(used_verts, p1_global))

    v0 = local_verts[local_tris[:, 0]]
    v1 = local_verts[local_tris[:, 1]]
    v2 = local_verts[local_tris[:, 2]]

    e01 = v1 - v0
    e02 = v2 - v0
    len01 = np.linalg.norm(e01, axis=1)
    valid = len01 > 1e-12

    e1 = np.zeros_like(e01)
    e1[valid] = e01[valid] / len01[valid, None]

    normal = np.cross(e01, e02)
    area2 = np.linalg.norm(normal, axis=1)
    valid &= area2 > 1e-12

    n_hat = np.zeros_like(normal)
    n_hat[valid] = normal[valid] / area2[valid, None]
    e2 = np.cross(n_hat, e1)

    # Local 2D triangle coordinates: (0,0), (x1, 0), (x2, y2)
    x1 = len01[valid]
    x2 = np.sum(e02[valid] * e1[valid], axis=1)
    y2 = np.sum(e02[valid] * e2[valid], axis=1)
    tri_valid = local_tris[valid]
    scale = 1.0 / np.sqrt(np.maximum(area2[valid], 1e-12))

    # Real and imaginary parts of complex edge coefficients:
    # (u + i v) conformal gradient:
    # Row 2*t:   Re: W_re * u - W_im * v = 0
    # Row 2*t+1: Im: W_im * u + W_re * v = 0
    w_re_0 = (x2 - x1) * scale
    w_re_1 = (-x2) * scale
    w_re_2 = x1 * scale

    w_im_0 = y2 * scale
    w_im_1 = (-y2) * scale
    w_im_2 = np.zeros_like(y2)

    m = len(tri_valid)
    row_even = 2 * np.arange(m, dtype=np.int64)
    row_odd = row_even + 1

    i0, i1, i2 = tri_valid[:, 0], tri_valid[:, 1], tri_valid[:, 2]

    rows = np.concatenate([
        row_even, row_even, row_even, row_even, row_even, row_even,
        row_odd, row_odd, row_odd, row_odd, row_odd, row_odd,
    ])
    cols = np.concatenate([
        i0, i1, i2, n_local + i0, n_local + i1, n_local + i2,
        i0, i1, i2, n_local + i0, n_local + i1, n_local + i2,
    ])
    vals = np.concatenate([
        w_re_0, w_re_1, w_re_2, -w_im_0, -w_im_1, -w_im_2,
        w_im_0, w_im_1, w_im_2, w_re_0, w_re_1, w_re_2,
    ])

    a_mat = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * m, 2 * n_local))

    fixed_cols = np.array([p0, p1, n_local + p0, n_local + p1], dtype=np.int64)
    fixed_vals = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    all_cols = np.arange(2 * n_local, dtype=np.int64)
    free_mask = np.ones(2 * n_local, dtype=bool)
    free_mask[fixed_cols] = False
    free_cols = all_cols[free_mask]

    a_free = a_mat[:, free_cols]
    a_fixed = a_mat[:, fixed_cols]

    rhs = -a_free.T @ (a_fixed @ fixed_vals)
    lhs = a_free.T @ a_free + 1e-12 * sparse.eye(len(free_cols), format="csr")
    sol_free = spsolve(lhs, rhs)

    x_full = np.zeros(2 * n_local, dtype=np.float64)
    x_full[free_cols] = sol_free
    x_full[fixed_cols] = fixed_vals

    uv_local = np.column_stack([x_full[:n_local], x_full[n_local:]])

    # Ensure positive orientation in UV space
    uv_t = uv_local[local_tris]
    e_a = uv_t[:, 1] - uv_t[:, 0]
    e_b = uv_t[:, 2] - uv_t[:, 0]
    signed_area = 0.5 * np.sum(e_a[:, 0] * e_b[:, 1] - e_a[:, 1] * e_b[:, 0])
    if signed_area < 0:
        uv_local[:, 1] = -uv_local[:, 1]

    # Shift to non-negative [0, 1] box preserving aspect ratio
    uv_min = uv_local.min(axis=0)
    uv_local = uv_local - uv_min
    uv_span = float(np.max(uv_local.max(axis=0)))
    if uv_span > 1e-12:
        uv_local = uv_local / uv_span

    uv_out = np.zeros((n_verts, 2), dtype=np.float64)
    uv_out[used_verts] = uv_local
    return uv_out


def _has_valid_uv(uv: Optional[np.ndarray], n_verts: int, faces: np.ndarray) -> bool:
    if uv is None:
        return False
    uv_arr = np.asarray(uv, dtype=np.float64)
    if uv_arr.shape != (n_verts, 2):
        return False
    if not np.all(np.isfinite(uv_arr)):
        return False
    span = uv_arr.max(axis=0) - uv_arr.min(axis=0)
    if np.min(span) < 1e-8:
        return False
    uv_t = uv_arr[faces]
    e1 = uv_t[:, 1] - uv_t[:, 0]
    e2 = uv_t[:, 2] - uv_t[:, 0]
    areas = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    return float(np.mean(areas > 1e-12)) > 0.95


def parameterize_patch(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_coords: Optional[np.ndarray] = None,
    method: str = "auto",
) -> np.ndarray:
    """Return 2D UV coordinates for a triangular patch.

    Args:
        vertices: ``(V, 3)`` mesh vertices.
        faces: ``(F, 3)`` triangle face indices.
        uv_coords: Optional existing ``(V, 2)`` UVs.
        method: ``'auto'`` (reuse valid UVs else LSCM), ``'lscm'``, or ``'igl'``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if method == "auto" and _has_valid_uv(uv_coords, len(verts), tris):
        return np.asarray(uv_coords, dtype=np.float64)

    if method == "igl":
        try:
            import igl  # type: ignore

            bnd = igl.boundary_loop(tris)
            if len(bnd) >= 2:
                b = np.array([bnd[0], bnd[len(bnd) // 2]], dtype=np.int64)
                bc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
                _, uv = igl.lscm(verts, tris, b, bc)
                if _has_valid_uv(uv, len(verts), tris):
                    return np.asarray(uv, dtype=np.float64)
        except Exception:
            pass

    return compute_lscm_uv(verts, tris)
