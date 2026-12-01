"""Geometric evaluation metrics matching Section 3.4 & Eq. (7) of the CAD 2025 paper."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.mesh_utils import (
    compute_vertex_angle_deficits,
    load_mesh_preserve_topology,
    split_mesh_connected_components,
)


def compute_hausdorff_metrics(
    vertices_in: np.ndarray,
    vertices_out: np.ndarray,
    weld_vertices: bool = True,
) -> Dict[str, float]:
    """Compute bilateral Hausdorff metrics d_H, d_{H-99}, and d_{H-a} (Eq. 7).

    Returns both ``d_Ha_union`` (exact ``mean(d_set) / diag(A) * 100%`` in Eq. 7)
    and ``d_Ha_avg`` (balanced ``0.5 * (mean(d12) + mean(d21)) / diag(A) * 100%``),
    along with one-sided means and per-vertex arrays.
    """
    v1 = np.asarray(vertices_in, dtype=np.float64)
    v2 = np.asarray(vertices_out, dtype=np.float64)
    if weld_vertices and len(v2) > 0:
        v2_eval = np.unique(np.round(v2, 7), axis=0)
    else:
        v2_eval = v2

    diag = float(np.linalg.norm(v1.max(axis=0) - v1.min(axis=0)))
    diag = max(diag, 1e-12)

    d12, _ = cKDTree(v2_eval).query(v1)
    d21, _ = cKDTree(v1).query(v2_eval)
    d_set = np.concatenate([d12, d21])

    return {
        "diag_in": diag,
        "d_H": float(np.max(d_set) / diag * 100.0),
        "d_H99": float(np.percentile(d_set, 99.0) / diag * 100.0),
        "d_Ha": float(np.mean(d_set) / diag * 100.0),
        "d_Ha_sym": float(0.5 * (np.mean(d12) + np.mean(d21)) / diag * 100.0),
        "d_in_to_out_mean": float(np.mean(d12) / diag * 100.0),
        "d_out_to_in_mean": float(np.mean(d21) / diag * 100.0),
    }


def compute_developability_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    seam_vertices: Optional[Iterable[int]] = None,
    kappa_th: float = 5e-4,
) -> Dict[str, float]:
    """Compute interior Gaussian curvature statistics and connected patch count N_P."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    defects, interior_mask = compute_vertex_angle_deficits(verts, tris, seam_vertices=seam_vertices)
    abs_def = np.abs(defects[interior_mask])

    patches = split_mesh_connected_components(verts, tris)
    if len(abs_def) == 0:
        k_mean, k_max, sat_ratio = 0.0, 0.0, 1.0
    else:
        k_mean = float(np.mean(abs_def))
        k_max = float(np.max(abs_def))
        sat_ratio = float(np.mean(abs_def <= kappa_th))

    return {
        "N_P": int(len(patches)),
        "num_vertices": int(len(verts)),
        "num_faces": int(len(tris)),
        "num_interior_verts": int(np.sum(interior_mask)),
        "K_mean": k_mean,
        "K_max": k_max,
        "satisfied_ratio": sat_ratio,
    }


def evaluate_mesh_pair(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    kappa_th: float = 5e-4,
) -> Dict[str, float]:
    """Load input and optimized OBJ meshes and compute all paper evaluation metrics."""
    m_in = load_mesh_preserve_topology(input_path)
    m_out = load_mesh_preserve_topology(output_path)

    haus = compute_hausdorff_metrics(np.asarray(m_in.vertices), np.asarray(m_out.vertices))
    dev = compute_developability_metrics(np.asarray(m_out.vertices), np.asarray(m_out.faces), kappa_th=kappa_th)
    dev_in = compute_developability_metrics(np.asarray(m_in.vertices), np.asarray(m_in.faces), kappa_th=kappa_th)

    k_in = dev_in["K_mean"]
    k_rate = ((k_in - dev["K_mean"]) / k_in * 100.0) if k_in > 1e-12 else 0.0
    return {
        **haus,
        **dev,
        "K_mean_input": k_in,
        "K_reduction_pct": float(k_rate),
        "num_vertices_input": int(len(m_in.vertices)),
    }
