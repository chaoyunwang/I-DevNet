"""Bidirectional UV plane sampling and inverse sampling between triangular patches and 2D masked grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .mask_ops import mask_extend, mask_tri, optimized_generate_mask

try:
    from rtree import index as rtree_index_mod  # type: ignore
except ImportError:
    rtree_index_mod = None


@dataclass
class UVGridMapping:
    """Cached topology-dependent bidirectional mapping between a patch and an N x N grid."""

    sample_n: int
    forward_bary: np.ndarray      # (N, N, 3)
    forward_tri_idx: np.ndarray   # (N, N) int64
    mask: np.ndarray              # (N, N) bool
    inverse_bary: np.ndarray      # (V, 3)
    inverse_grid_tri: np.ndarray  # (V, 3) int64
    uv_coords: np.ndarray         # (V, 2)


def barycentric_coordinates(
    p: np.ndarray,
    tri: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[float, float, float, bool]:
    """Compute barycentric coordinates of 2D point ``p`` in triangle ``tri`` safely."""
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


class _SpatialTriangleIndex:
    """2D bounding-box lookup using ``rtree`` when installed, else vectorized NumPy fallback."""

    def __init__(self, triangles_2d: np.ndarray) -> None:
        self.min_coords = np.min(triangles_2d, axis=1)
        self.max_coords = np.max(triangles_2d, axis=1)
        self._rtree = None
        if rtree_index_mod is not None and len(triangles_2d) > 0:
            prop = rtree_index_mod.Property()
            prop.dimension = 2
            num = len(triangles_2d)
            bounds = list(zip(range(num), np.hstack((self.min_coords, self.max_coords)), [None] * num))
            self._rtree = rtree_index_mod.Index(bounds, properties=prop)

    def query_point(self, u: float, v: float) -> np.ndarray:
        if self._rtree is not None:
            return np.asarray(list(self._rtree.intersection((u, v, u, v))), dtype=np.int64)
        mask = (
            (self.min_coords[:, 0] - 1e-7 <= u)
            & (u <= self.max_coords[:, 0] + 1e-7)
            & (self.min_coords[:, 1] - 1e-7 <= v)
            & (v <= self.max_coords[:, 1] + 1e-7)
        )
        return np.flatnonzero(mask)


def build_uv_grid_mapping(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_coords: np.ndarray,
    sample_n: int = 64,
) -> Tuple[np.ndarray, UVGridMapping]:
    """Compute forward (mesh -> grid) and inverse (grid -> mesh) barycentric mappings."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    uvs = np.asarray(uv_coords, dtype=np.float64)

    tri_triangles = verts[tris]
    uv_triangles = uvs[tris]
    uv_centers = np.mean(uv_triangles, axis=1)

    u_min, v_min = np.min(uvs, axis=0) - 1e-6
    u_max, v_max = np.max(uvs, axis=0) + 1e-6
    u_values = np.linspace(u_min, u_max, sample_n)
    v_values = np.linspace(v_min, v_max, sample_n)

    U, V = np.meshgrid(u_values, v_values)
    grid_points_2d = np.stack([U.ravel(), V.ravel()], axis=-1)
    v_idx_grid, u_idx_grid = np.meshgrid(range(sample_n), range(sample_n), indexing="ij")
    index_array = np.stack([v_idx_grid.ravel(), u_idx_grid.ravel()], axis=-1)

    spatial_fwd = _SpatialTriangleIndex(uv_triangles)
    center_tree_fwd = cKDTree(uv_centers)

    grid_coords_mask = np.zeros((sample_n, sample_n, 4), dtype=np.float32)
    forward_bary = np.zeros((sample_n, sample_n, 3), dtype=np.float64)
    forward_tri_idx = np.zeros((sample_n, sample_n), dtype=np.int64)

    for (u_val, v_val), (vi, ui) in zip(grid_points_2d, index_array):
        candidates = spatial_fwd.query_point(u_val, v_val)
        found = False
        for tri_idx in candidates:
            alpha, beta, gamma, is_inside = barycentric_coordinates(
                np.array([u_val, v_val]), uv_triangles[tri_idx]
            )
            if is_inside:
                m_tri = tri_triangles[tri_idx]
                grid_coords_mask[vi, ui, :3] = alpha * m_tri[0] + beta * m_tri[1] + gamma * m_tri[2]
                grid_coords_mask[vi, ui, 3] = 1.0
                forward_bary[vi, ui] = [alpha, beta, gamma]
                forward_tri_idx[vi, ui] = tri_idx
                found = True
                break
        if not found:
            _, nearest_idx = center_tree_fwd.query([u_val, v_val])
            alpha, beta, gamma, _ = barycentric_coordinates(
                np.array([u_val, v_val]), uv_triangles[nearest_idx]
            )
            m_tri = tri_triangles[nearest_idx]
            grid_coords_mask[vi, ui, :3] = alpha * m_tri[0] + beta * m_tri[1] + gamma * m_tri[2]
            forward_bary[vi, ui] = [alpha, beta, gamma]
            forward_tri_idx[vi, ui] = nearest_idx

    cover_mask = optimized_generate_mask(uvs, u_values, v_values)
    dilated_mask = mask_extend(grid_coords_mask[:, :, 3])
    extend_mask = dilated_mask | cover_mask
    grid_coords_mask[:, :, 3] = extend_mask.astype(np.float32)

    # Inverse mapping: each original mesh vertex expressed in terms of grid triangles
    quad_tri_faces = mask_tri(extend_mask)
    if len(quad_tri_faces) == 0:
        raise ValueError("Empty grid mask after UV sampling; check UV coordinates.")

    quad_2d_triangles = grid_points_2d[quad_tri_faces]
    quad_2d_centers = np.mean(quad_2d_triangles, axis=1)
    spatial_inv = _SpatialTriangleIndex(quad_2d_triangles)
    center_tree_inv = cKDTree(quad_2d_centers)

    inverse_bary = np.zeros((len(uvs), 3), dtype=np.float64)
    inverse_grid_tri = np.zeros((len(uvs), 3), dtype=np.int64)

    for i, (u_val, v_val) in enumerate(uvs):
        candidates = spatial_inv.query_point(u_val, v_val)
        found = False
        for tri_idx in candidates:
            alpha, beta, gamma, is_inside = barycentric_coordinates(
                np.array([u_val, v_val]), quad_2d_triangles[tri_idx]
            )
            if is_inside:
                inverse_bary[i] = [alpha, beta, gamma]
                inverse_grid_tri[i] = quad_tri_faces[tri_idx]
                found = True
                break
        if not found:
            # Fallback to nearest valid grid triangle center (prevents zeroed vertices)
            _, nearest_idx = center_tree_inv.query([u_val, v_val])
            alpha, beta, gamma, _ = barycentric_coordinates(
                np.array([u_val, v_val]), quad_2d_triangles[nearest_idx]
            )
            inverse_bary[i] = [alpha, beta, gamma]
            inverse_grid_tri[i] = quad_tri_faces[nearest_idx]

    mapping = UVGridMapping(
        sample_n=sample_n,
        forward_bary=forward_bary,
        forward_tri_idx=forward_tri_idx,
        mask=extend_mask,
        inverse_bary=inverse_bary,
        inverse_grid_tri=inverse_grid_tri,
        uv_coords=uvs,
    )
    return grid_coords_mask, mapping


def forward_deform_to_grid(
    mapping: UVGridMapping,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Update the (N, N, 4) masked grid in milliseconds for deformed mesh vertices."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    tri_verts = verts[tris[mapping.forward_tri_idx]]
    pts = np.einsum("ijkl,ijk->ijl", tri_verts, mapping.forward_bary)
    out = np.zeros((mapping.sample_n, mapping.sample_n, 4), dtype=np.float32)
    out[:, :, :3] = pts
    out[:, :, 3] = mapping.mask.astype(np.float32)
    return out


def inverse_sample_to_mesh(
    mapping: UVGridMapping,
    grid_coords_mask: np.ndarray,
) -> np.ndarray:
    """Reconstruct original mesh vertex coordinates (V, 3) from an optimized grid."""
    grid_pts = np.asarray(grid_coords_mask[:, :, :3], dtype=np.float64).reshape(-1, 3)
    tri_verts = grid_pts[mapping.inverse_grid_tri]
    return np.einsum("ijk,ij->ik", tri_verts, mapping.inverse_bary)
