"""Shared UV grid sampling, inverse sampling, and ONNX inference inside Blender."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree

try:
    from rtree import index as rtree_index_mod  # type: ignore
except ImportError:
    rtree_index_mod = None

SAMPLE_N = 64


def resolve_model_paths(context) -> Tuple[Path, Path]:
    """Resolve coarse & fine ONNX paths from addon preferences or default repo checkpoints."""
    from .compat import get_addon_prefs

    prefs = get_addon_prefs(context)
    if prefs is not None:
        c_path = Path(bpy_abspath(prefs.coarse_model_path))
        f_path = Path(bpy_abspath(prefs.fine_model_path))
        if c_path.exists():
            return c_path, (f_path if f_path.exists() else c_path)

    addon_dir = Path(__file__).resolve().parent
    for base in (addon_dir.parent.parent, addon_dir):
        c_cand = base / "checkpoints" / "coarse_model.onnx"
        f_cand = base / "checkpoints" / "fine_model.onnx"
        if c_cand.exists():
            return c_cand, (f_cand if f_cand.exists() else c_cand)

    raise FileNotFoundError(
        "Could not locate coarse_model.onnx. Please set model paths in Edit > Preferences > Add-ons > PatchDev."
    )


def bpy_abspath(path_str: str) -> str:
    try:
        import bpy

        return bpy.path.abspath(path_str)
    except Exception:
        return path_str


def barycentric_coordinates(p: np.ndarray, tri: np.ndarray, eps: float = 1e-6):
    a, b, c = tri[0], tri[1], tri[2]
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = float(v0[0] * v0[0] + v0[1] * v0[1])
    d01 = float(v0[0] * v1[0] + v0[1] * v1[1])
    d11 = float(v1[0] * v1[0] + v1[1] * v1[1])
    d20 = float(v2[0] * v0[0] + v2[1] * v0[1])
    d21 = float(v2[0] * v1[0] + v2[1] * v1[1])
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, False
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    inside = (-eps <= u <= 1.0 + eps) and (-eps <= v <= 1.0 + eps) and (-eps <= w <= 1.0 + eps)
    return u, v, w, inside


def mask_extend(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask) > 0
    combined = m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]
    indices = np.argwhere(combined)
    if len(indices) == 0:
        return m.copy()
    out = m.copy()
    corners = np.vstack(
        (
            indices,
            np.stack((indices[:, 0], indices[:, 1] + 1), axis=-1),
            np.stack((indices[:, 0] + 1, indices[:, 1] + 1), axis=-1),
            np.stack((indices[:, 0] + 1, indices[:, 1]), axis=-1),
        )
    )
    out[corners[:, 0], corners[:, 1]] = True
    return out


def optimized_generate_mask(uv_coords: np.ndarray, u_values: np.ndarray, v_values: np.ndarray) -> np.ndarray:
    nu, nv = len(u_values), len(v_values)
    u_idx = np.clip(np.searchsorted(u_values, uv_coords[:, 0]) - 1, 0, nu - 2)
    v_idx = np.clip(np.searchsorted(v_values, uv_coords[:, 1]) - 1, 0, nv - 2)
    cover = np.zeros((nv, nu), dtype=bool)
    cover[v_idx, u_idx] = True
    cover[v_idx + 1, u_idx + 1] = True
    cover[v_idx, u_idx + 1] = True
    cover[v_idx + 1, u_idx] = True
    return cover


def mask_quad(mask: np.ndarray) -> np.ndarray:
    m = np.squeeze(mask) > 0
    n = m.shape[1]
    combined = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    idx = np.argwhere(combined)
    if len(idx) == 0:
        return np.zeros((0, 4), dtype=np.int64)
    a = idx[:, 0] * n + idx[:, 1]
    return np.stack((a, a + 1, a + 1 + n, a + n), axis=-1)


def mask_tri(mask: np.ndarray) -> np.ndarray:
    m = np.squeeze(mask) > 0
    n = m.shape[1]
    combined = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    idx = np.argwhere(combined)
    if len(idx) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    a = idx[:, 0] * n + idx[:, 1]
    b, c, d = a + 1, a + 1 + n, a + n
    return np.stack((a, b, d, b, c, d), axis=-1).reshape(-1, 3)


class _SpatialIndex2D:
    def __init__(self, tris_2d: np.ndarray) -> None:
        self.min_c = np.min(tris_2d, axis=1)
        self.max_c = np.max(tris_2d, axis=1)
        self._rtree = None
        if rtree_index_mod is not None and len(tris_2d) > 0:
            prop = rtree_index_mod.Property()
            prop.dimension = 2
            num = len(tris_2d)
            bounds = list(zip(range(num), np.hstack((self.min_c, self.max_c)), [None] * num))
            self._rtree = rtree_index_mod.Index(bounds, properties=prop)

    def query(self, u: float, v: float) -> np.ndarray:
        if self._rtree is not None:
            return np.asarray(list(self._rtree.intersection((u, v, u, v))), dtype=np.int64)
        m = (
            (self.min_c[:, 0] - 1e-7 <= u)
            & (u <= self.max_c[:, 0] + 1e-7)
            & (self.min_c[:, 1] - 1e-7 <= v)
            & (v <= self.max_c[:, 1] + 1e-7)
        )
        return np.flatnonzero(m)


def sample_uv_inversion(tri_vertices, tri_uv_faces, uv_coords, sample_n: int = SAMPLE_N):
    tri_vertices = np.asarray(tri_vertices, dtype=np.float64)
    tri_uv_faces = np.asarray(tri_uv_faces, dtype=np.int64)
    uv_coords = np.asarray(uv_coords, dtype=np.float64)

    tri_triangles = tri_vertices[tri_uv_faces]
    uv_triangles = uv_coords[tri_uv_faces]
    uv_centers = np.mean(uv_triangles, axis=1)
    result_coords_mask = np.zeros((sample_n, sample_n, 4), dtype=np.float32)

    u_min, v_min = np.min(uv_coords, axis=0) - 1e-6
    u_max, v_max = np.max(uv_coords, axis=0) + 1e-6
    u_values = np.linspace(u_min, u_max, sample_n)
    v_values = np.linspace(v_min, v_max, sample_n)

    sp_fwd = _SpatialIndex2D(uv_triangles)
    tree_fwd = cKDTree(uv_centers)

    U, V = np.meshgrid(u_values, v_values)
    points = np.stack([U.ravel(), V.ravel()], axis=-1)
    v_idx, u_idx = np.meshgrid(range(sample_n), range(sample_n), indexing="ij")
    idx_arr = np.stack([v_idx.ravel(), u_idx.ravel()], axis=-1)

    result_coords_mask_index = np.zeros((sample_n, sample_n, 5), dtype=np.float64)
    for (u_val, v_val), (vi, ui) in zip(points, idx_arr):
        found = False
        for t_idx in sp_fwd.query(u_val, v_val):
            a, b, g, inside = barycentric_coordinates(np.array([u_val, v_val]), uv_triangles[t_idx])
            if inside:
                mt = tri_triangles[t_idx]
                result_coords_mask[vi, ui, :3] = a * mt[0] + b * mt[1] + g * mt[2]
                result_coords_mask[vi, ui, 3] = 1.0
                result_coords_mask_index[vi, ui] = [a, b, g, t_idx, 1.0]
                found = True
                break
        if not found:
            _, nt_idx = tree_fwd.query([u_val, v_val])
            a, b, g, _ = barycentric_coordinates(np.array([u_val, v_val]), uv_triangles[nt_idx])
            mt = tri_triangles[nt_idx]
            result_coords_mask[vi, ui, :3] = a * mt[0] + b * mt[1] + g * mt[2]
            result_coords_mask_index[vi, ui] = [a, b, g, nt_idx, 0.0]

    cover = optimized_generate_mask(uv_coords, u_values, v_values)
    extend_mask = mask_extend(result_coords_mask[:, :, 3]) | cover
    result_coords_mask[:, :, 3] = extend_mask.astype(np.float32)
    result_coords_mask_index[:, :, 4] = extend_mask.astype(np.float64)

    quad_tri_faces = mask_tri(extend_mask)
    quad_3dvert = np.reshape(result_coords_mask[:, :, :3], (-1, 3))
    quad_2d_tris = points[quad_tri_faces]
    quad_3d_tris = quad_3dvert[quad_tri_faces]
    sp_inv = _SpatialIndex2D(quad_2d_tris)
    tree_inv = cKDTree(np.mean(quad_2d_tris, axis=1))

    inv_3dvert = tri_vertices.copy()
    inverse_sample_index = np.zeros((len(uv_coords), 3, 2), dtype=np.float64)
    for i, (u_val, v_val) in enumerate(uv_coords):
        found = False
        for t_idx in sp_inv.query(u_val, v_val):
            a, b, g, inside = barycentric_coordinates(np.array([u_val, v_val]), quad_2d_tris[t_idx])
            if inside:
                mt = quad_3d_tris[t_idx]
                inv_3dvert[i] = a * mt[0] + b * mt[1] + g * mt[2]
                inverse_sample_index[i, :, 0] = [a, b, g]
                inverse_sample_index[i, :, 1] = quad_tri_faces[t_idx]
                found = True
                break
        if not found:
            _, nt_idx = tree_inv.query([u_val, v_val])
            a, b, g, _ = barycentric_coordinates(np.array([u_val, v_val]), quad_2d_tris[nt_idx])
            mt = quad_3d_tris[nt_idx]
            inv_3dvert[i] = a * mt[0] + b * mt[1] + g * mt[2]
            inverse_sample_index[i, :, 0] = [a, b, g]
            inverse_sample_index[i, :, 1] = quad_tri_faces[nt_idx]

    return inv_3dvert, result_coords_mask_index, inverse_sample_index, result_coords_mask


def normalize_mask(pc: np.ndarray, mask: np.ndarray, eps: float = 1e-8):
    m_bool = np.asarray(mask) > 0
    pc_m = np.asarray(pc, dtype=np.float64) * m_bool
    cnt = max(float(np.sum(m_bool)), 1.0)
    centroid = np.sum(pc_m, axis=(0, 1)) / cnt
    centered = (pc_m - centroid) * m_bool
    m = max(float(np.max(np.linalg.norm(centered, axis=2))), eps)
    return (centered / m) * m_bool, m, centroid


def run_onnx_grid_inference(result_coords_mask: np.ndarray, ort_session) -> np.ndarray:
    mask = result_coords_mask[:, :, 3:4]
    noisy = result_coords_mask[:, :, :3]
    x_norm, m, cen = normalize_mask(noisy, mask)
    x_in = np.expand_dims(x_norm.astype(np.float32).transpose((2, 0, 1)), axis=0)
    out = ort_session.run(None, {ort_session.get_inputs()[0].name: x_in})[0][0].transpose((1, 2, 0))
    pred = (out * m + cen) * (mask > 0)
    return np.concatenate([pred.astype(np.float32), mask.astype(np.float32)], axis=-1)


def deform_tri_to_quad(uv_index_file_npy: np.ndarray, tri_triangles: np.ndarray, sample_n: int = SAMPLE_N) -> np.ndarray:
    bary = uv_index_file_npy[:, :, :3]
    tri_idx = uv_index_file_npy[:, :, 3].astype(int)
    inside_flags = uv_index_file_npy[:, :, 4]
    pt_3d = np.einsum("ijkl,ijk->ijl", tri_triangles[tri_idx], bary)
    out = np.zeros((sample_n, sample_n, 4), dtype=np.float32)
    out[:, :, :3] = pt_3d
    out[:, :, 3] = inside_flags
    return out


def deform_quad_to_tri(inverse_sample_index: np.ndarray, result_coords_mask: np.ndarray) -> np.ndarray:
    quad_3dvert = np.reshape(result_coords_mask[:, :, :3], (-1, 3))
    bary = inverse_sample_index[:, :, 0]
    tri_idx = inverse_sample_index[:, :, 1].astype(int)
    return np.einsum("ijk,ij->ik", quad_3dvert[tri_idx], bary)
