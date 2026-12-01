"""Smooth parametric Bezier surface dataset generator (ported from GSO-Net b-spline-surface.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.special import comb

from .generator import generate_bezier_mask


def bernstein_poly(i: int, n: int, t: np.ndarray) -> np.ndarray:
    """Evaluate Bernstein basis polynomial B_{i,n}(t)."""
    return comb(n, i) * (t ** i) * ((1.0 - t) ** (n - i))


def evaluate_bezier_surface(
    control_points: np.ndarray,
    u_vals: np.ndarray,
    v_vals: np.ndarray,
) -> np.ndarray:
    """Evaluate tensor-product Bezier surface at parameter grids ``u_vals`` and ``v_vals``.

    Args:
        control_points: Array of shape ``(n_u, n_v, 3)``.
        u_vals: 1D array of shape ``(H,)`` in ``[0, 1]``.
        v_vals: 1D array of shape ``(W,)`` in ``[0, 1]``.

    Returns:
        Surface coordinates of shape ``(H, W, 3)``.
    """
    pts = np.asarray(control_points, dtype=np.float64)
    n_u, n_v, _ = pts.shape
    bu = np.stack([bernstein_poly(i, n_u - 1, u_vals) for i in range(n_u)], axis=1)  # (H, n_u)
    bv = np.stack([bernstein_poly(j, n_v - 1, v_vals) for j in range(n_v)], axis=1)  # (W, n_v)
    return np.einsum("hu,uvd,wv->hwd", bu, pts, bv)


def select_uv_segment(
    min_len: float = 0.3,
    max_len: float = 0.8,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Sample a parameter sub-interval ``[start, end]`` matching ``b-spline-surface.py``."""
    if rng is None:
        rng = np.random.default_rng()
    start = float(rng.uniform(0.1, max(0.11, 0.9 - min_len)))
    end = min(1.0, start + float(rng.uniform(min_len, max_len)))
    return start, end


def normalize_grid_unit_ball(points: np.ndarray) -> np.ndarray:
    """Center grid at centroid and scale by max L2 radius (`pc_normalize`)."""
    pts = np.asarray(points, dtype=np.float64)
    centroid = np.mean(pts, axis=(0, 1))
    centered = pts - centroid
    radius = max(float(np.max(np.linalg.norm(centered, axis=-1))), 1e-12)
    return centered / radius


def edge_length_variance(grid: np.ndarray) -> float:
    """Compute variance of the 4 boundary arc lengths (`caltuator_eage` in prototype)."""
    g = np.asarray(grid, dtype=np.float64)
    top = float(np.linalg.norm(g[:-1, 0, :] - g[1:, 0, :], axis=-1).sum())
    down = float(np.linalg.norm(g[:-1, -1, :] - g[1:, -1, :], axis=-1).sum())
    left = float(np.linalg.norm(g[0, :-1, :] - g[0, 1:, :], axis=-1).sum())
    right = float(np.linalg.norm(g[-1, :-1, :] - g[-1, 1:, :], axis=-1).sum())
    return float(np.var([top, down, left, right]))


def discrete_grid_gaussian_stats(grid: np.ndarray) -> Tuple[float, float, float]:
    """Compute differential Gaussian curvature sums matching ``criterion_gauss_curvature_batch``."""
    g = np.asarray(grid, dtype=np.float64)
    # Match torch.gradient axis-order (Xu along axis 1, Xv along axis 0)
    dv, du = np.gradient(g, axis=(0, 1))
    duv, duu = np.gradient(du, axis=(0, 1))
    dvv, _ = np.gradient(dv, axis=(0, 1))

    xu = du.reshape(-1, 3)
    xv = dv.reshape(-1, 3)
    xuu = duu.reshape(-1, 3)
    xuv = duv.reshape(-1, 3)
    xvv = dvv.reshape(-1, 3)

    e_coeff = np.einsum("ij,ij->i", xu, xu)
    f_coeff = np.einsum("ij,ij->i", xu, xv)
    g_coeff = np.einsum("ij,ij->i", xv, xv)

    normal_raw = np.cross(xu, xv)
    norm_len = np.clip(np.linalg.norm(normal_raw, axis=1, keepdims=True), 1e-12, None)
    normal = normal_raw / norm_len

    l_coeff = np.einsum("ij,ij->i", xuu, normal)
    m_coeff = np.einsum("ij,ij->i", xuv, normal)
    n_coeff = np.einsum("ij,ij->i", xvv, normal)

    denom = e_coeff * g_coeff - f_coeff ** 2
    safe_denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    k = (l_coeff * n_coeff - m_coeff ** 2) / safe_denom

    residual_pos = float(np.sum(k[k > 0]))
    residual_neg = float(np.sum(k[k < 0]))
    residual_abs = float(np.sum(np.abs(k)))
    return residual_pos, residual_neg, residual_abs


def _passes_quality_filter(var: float, k_pos: float, k_neg: float, k_abs: float) -> bool:
    if not (np.isfinite(var) and np.isfinite(k_pos) and np.isfinite(k_neg) and np.isfinite(k_abs)):
        return False
    if var > 0.5 or k_pos > 10000.0 or k_neg < -10000.0 or k_abs > 15000.0 or k_pos < -k_neg:
        return False
    return True


def generate_single_bezier_patch(
    grid_size: int = 64,
    rng: Optional[np.random.Generator] = None,
    max_attempts: int = 200,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate one normalized `(grid_size, grid_size, 3)` Bezier surface patch passing filters."""
    if rng is None:
        rng = np.random.default_rng()

    last_grid: Optional[np.ndarray] = None
    last_stats: Dict[str, float] = {}

    for _ in range(max_attempts):
        n_split = int(rng.integers(4, 21))
        n_split1 = int(rng.integers(n_split, 21))

        ii, jj = np.meshgrid(np.arange(n_split1), np.arange(n_split), indexing="ij")
        ctrl = np.zeros((n_split1, n_split, 3), dtype=np.float64)
        ctrl[:, :, 0] = ii + rng.uniform(-1.0, 1.0, size=(n_split1, n_split))
        ctrl[:, :, 1] = jj + rng.uniform(-1.0, 1.0, size=(n_split1, n_split))
        ctrl[:, :, 2] = rng.uniform(0.0, 1.0, size=(n_split1, n_split)) * (n_split + n_split1) / 2.0

        u0, u1 = select_uv_segment(0.3, 0.8, rng=rng)
        v0, v1 = select_uv_segment(0.3, 0.8, rng=rng)
        u_vals = np.linspace(u0, u1, num=grid_size)
        v_vals = np.linspace(v0, v1, num=grid_size)

        surface = evaluate_bezier_surface(ctrl, u_vals, v_vals)
        norm_surface = normalize_grid_unit_ball(surface)
        var = edge_length_variance(norm_surface)
        k_pos, k_neg, k_abs = discrete_grid_gaussian_stats(norm_surface)

        last_grid = norm_surface.astype(np.float32)
        last_stats = {"edge_var": var, "k_pos": k_pos, "k_neg": k_neg, "k_abs": k_abs}
        if _passes_quality_filter(var, k_pos, k_neg, k_abs):
            return last_grid, last_stats

    assert last_grid is not None
    return last_grid, last_stats


def bezier_grid_to_trimesh_arrays(grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a ``(H, W, 3)`` Bezier grid to triangulated ``(vertices, faces)``."""
    h, w, _ = grid.shape
    verts = np.asarray(grid, dtype=np.float64).reshape(-1, 3)
    faces: List[Tuple[int, int, int]] = []
    for i in range(h - 1):
        for j in range(w - 1):
            a = i * w + j
            b = a + 1
            c = (i + 1) * w + j + 1
            d = (i + 1) * w + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    return verts, np.asarray(faces, dtype=np.int64)


def generate_bezier_dataset(
    output_dir: Union[str, Path],
    count: int,
    grid_size: int = 64,
    mask_source_dir: Optional[Union[str, Path]] = None,
    attach_mask: bool = False,
    seed: int = 42,
) -> int:
    """Generate ``count`` Bezier patches into ``output_dir`` as ``bezier_XXXXX.npy``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    mask_files: List[Path] = []
    if attach_mask and mask_source_dir is not None and Path(mask_source_dir).is_dir():
        mask_files = sorted(Path(mask_source_dir).glob("*.npy"))

    for idx in range(count):
        grid, _ = generate_single_bezier_patch(grid_size=grid_size, rng=rng)
        if attach_mask:
            if mask_files:
                m = np.load(str(mask_files[int(rng.integers(0, len(mask_files)))]))[:, :, -1]
            else:
                m = generate_bezier_mask(grid_size=grid_size, rng=rng)
            arr = np.concatenate([grid.astype(np.float32), m[:, :, None].astype(np.float32)], axis=-1)
        else:
            arr = grid.astype(np.float32)
        np.save(str(out / f"bezier_{idx:05d}.npy"), arr)
    return count
