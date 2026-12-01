"""Mask operations, normalization, and grid OBJ/NPY conversion."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from scipy.ndimage import binary_erosion

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


KERNEL_GAUSS_2PI = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=np.uint8)
KERNEL_FAIRNESS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def normalize_mask(
    pc: np.ndarray,
    mask: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Normalize masked 3D grid coordinates into the unit ball centered at valid centroid.

    Fixes the original prototype bug by masking ``pc`` *before* computing the centroid.
    """
    mask_f = np.asarray(mask, dtype=np.float64)
    if mask_f.ndim == 2:
        mask_f = mask_f[..., None]
    mask_bool = mask_f > 0

    pc_f = np.asarray(pc, dtype=np.float64) * mask_bool
    count = float(np.sum(mask_bool))
    if count < 1.0:
        return np.zeros_like(pc_f), 1.0, np.zeros(3, dtype=np.float64)

    centroid = np.sum(pc_f, axis=(0, 1)) / count
    centered = (pc_f - centroid) * mask_bool
    norms = np.linalg.norm(centered, axis=2)
    m = float(np.max(norms))
    if m < eps:
        m = eps
    normalized_pc = (centered / m) * mask_bool
    return normalized_pc, m, centroid


def denormalize_mask(
    pc: np.ndarray,
    m: float,
    centroid: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Invert ``normalize_mask`` while zeroing invalid grid pixels."""
    mask_f = np.asarray(mask, dtype=np.float64)
    if mask_f.ndim == 2:
        mask_f = mask_f[..., None]
    return (np.asarray(pc, dtype=np.float64) * m + centroid) * (mask_f > 0)


def convert_mask(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Erode the validity mask for Gaussian curvature (7-pt) and fairness (5-pt) stencils."""
    m2d = np.squeeze(np.asarray(mask)) > 0
    if cv2 is not None:
        m_u8 = m2d.astype(np.uint8)
        gauss_mask = cv2.erode(m_u8, KERNEL_GAUSS_2PI, iterations=1)[1:-1, 1:-1] > 0
        fairness_mask = cv2.erode(m_u8, KERNEL_FAIRNESS, iterations=1)[1:-1, 1:-1] > 0
    else:
        gauss_mask = binary_erosion(m2d, structure=KERNEL_GAUSS_2PI.astype(bool), border_value=0)[1:-1, 1:-1]
        fairness_mask = binary_erosion(m2d, structure=KERNEL_FAIRNESS.astype(bool), border_value=0)[1:-1, 1:-1]
    return m2d[..., None], gauss_mask[..., None], fairness_mask[..., None]


def mask_extend(mask: np.ndarray) -> np.ndarray:
    """Dilate valid mask pixels to cover all corners of any cell touching the patch."""
    m = np.asarray(mask) > 0
    combined = m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]
    indices = np.argwhere(combined)
    if len(indices) == 0:
        return m.copy()
    out = m.copy()
    a = indices
    b = np.stack((indices[:, 0], indices[:, 1] + 1), axis=-1)
    c = np.stack((indices[:, 0] + 1, indices[:, 1] + 1), axis=-1)
    d = np.stack((indices[:, 0] + 1, indices[:, 1]), axis=-1)
    corners = np.vstack((a, b, c, d))
    out[corners[:, 0], corners[:, 1]] = True
    return out


def optimized_generate_mask(
    uv_coords: np.ndarray,
    u_values: np.ndarray,
    v_values: np.ndarray,
) -> np.ndarray:
    """Mark all grid cells containing mesh UV vertices (clamped safely to [0, N-2])."""
    nu = len(u_values)
    nv = len(v_values)
    u_indices = np.clip(np.searchsorted(u_values, uv_coords[:, 0]) - 1, 0, nu - 2)
    v_indices = np.clip(np.searchsorted(v_values, uv_coords[:, 1]) - 1, 0, nv - 2)

    cover_mask = np.zeros((nv, nu), dtype=bool)
    cover_mask[v_indices, u_indices] = True
    cover_mask[v_indices + 1, u_indices + 1] = True
    cover_mask[v_indices, u_indices + 1] = True
    cover_mask[v_indices + 1, u_indices] = True
    return cover_mask


def mask_quad(mask: np.ndarray) -> np.ndarray:
    """Build quad face indices (K, 4) where all 4 corners of a grid cell are valid."""
    m = np.squeeze(np.asarray(mask)) > 0
    n = m.shape[1]
    combined = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    indices = np.argwhere(combined)
    if len(indices) == 0:
        return np.zeros((0, 4), dtype=np.int64)
    a = indices[:, 0] * n + indices[:, 1]
    b = a + 1
    c = b + n
    d = a + n
    return np.stack((a, b, c, d), axis=-1)


def mask_tri(mask: np.ndarray) -> np.ndarray:
    """Build triangulated grid faces (2K, 3) split consistently along the diagonal."""
    m = np.squeeze(np.asarray(mask)) > 0
    n = m.shape[1]
    combined = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    indices = np.argwhere(combined)
    if len(indices) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    a = indices[:, 0] * n + indices[:, 1]
    b = a + 1
    c = b + n
    d = a + n
    triangles = np.stack((a, b, d, b, c, d), axis=-1)
    return triangles.reshape(-1, 3)


def save_quad_obj(path: Union[str, Path], points: np.ndarray, quads: np.ndarray) -> None:
    """Write an OBJ mesh with quad (or triangle) faces."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points).reshape(-1, 3)
    with out.open("w", encoding="utf-8") as f:
        for p in pts:
            f.write(f"v {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
        for q in quads:
            idx_str = " ".join(str(int(i) + 1) for i in q)
            f.write(f"f {idx_str}\n")


def grid_npy_to_obj(npy_path: Union[str, Path], obj_path: Union[str, Path]) -> None:
    """Convert an (N, N, 4) masked-grid `.npy` file to a quad `.obj` file."""
    arr = np.load(str(npy_path))
    mask = arr[:, :, -1]
    points = arr[:, :, :-1].reshape(-1, 3)
    quads = mask_quad(mask)
    save_quad_obj(obj_path, points, quads)


def obj_to_grid_npy(obj_path: Union[str, Path]) -> np.ndarray:
    """Parse a square grid `.obj` file into `(N, N, 4)` without external OBJ parsers."""
    verts = []
    with Path(obj_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    vertices = np.asarray(verts, dtype=np.float64)
    n = int(round(np.sqrt(len(vertices))))
    if n * n != len(vertices):
        raise ValueError(f"Expected square grid vertex count in {obj_path}, got {len(vertices)}")
    points = vertices.reshape((n, n, 3))
    mask_2d = np.where(np.all(points == 0, axis=-1), 0.0, 1.0)[..., None]
    return np.concatenate((points, mask_2d), axis=-1)
