"""Build compact PBR-ready JSON geometry assets for the interactive 3D Web Studio.

Exports:
  1. All 29 surface patch presets (4 core patches in ``examples/patches/`` + all
     25 Section 4.2 paper patches from ``examples/paper_patches/manifest.json``),
     including 64x64 bidirectional ``UVGridMapping`` barycentrics, signed discrete
     Gaussian curvature, ``default_camera``, and published Stage 2 ``ref_opt``.
  2. All multi-patch 3D Model Explorer assets (``Bunny``, ``Dog``, ``Kitten``)
     across all paper variants (``input``, ``seg_input``, ``ion2020``,
     ``zhao2022``, ``zhao2023``, ``ours_before_merge``, ``ours_final``), ICP-aligned
     to the input coordinate frame, grounded at floor ``minY = -0.82``, and paired
     with per-vertex patch IDs for smooth indexed PBR shading.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.metrics import (
    compute_developability_metrics,
    compute_hausdorff_metrics,
)
from patch_dev.geometry.mesh_utils import (
    compute_vertex_angle_deficits,
    identify_boundary_vertices,
    load_mesh_preserve_topology,
)
from patch_dev.geometry.sampling import build_uv_grid_mapping
from patch_dev.geometry.uv import parameterize_patch

CORE_PATCH_SPECS: Sequence[Tuple[str, str, str, Path, Optional[Path]]] = [
    ("patch_811v", "core", "Freeform Saddle (811v)", REPO_ROOT / "examples" / "patches" / "patch_811v.obj", None),
    ("cad_patch", "core", "CAD Double-Curved Panel", REPO_ROOT / "examples" / "patches" / "cad_patch.obj", None),
    ("cad_hole", "core", "CAD Panel w/ Cutout Hole", REPO_ROOT / "examples" / "patches" / "cad_hole.obj", None),
    ("piece_1", "core", "Curved Shell Strip", REPO_ROOT / "examples" / "patches" / "piece_1.obj", None),
]

CATEGORY_LABELS: Dict[str, str] = {
    "core": "Core & Interactive Presets",
    "fig08_smooth": "Fig. 8 · Smooth Freeform",
    "fig09_model": "Fig. 9 · Model Components",
    "fig10_resolution": "Fig. 10 · Mesh Resolution",
    "fig11_hole": "Fig. 11 · Interior Holes",
    "fig12_nonuniform": "Fig. 12 · Non-Uniform Triangulation",
    "fig13_noise": "Fig. 13 · Gaussian Noise Stability",
}

PRETTY_PATCH_NAMES: Dict[str, str] = {
    "smooth_1": "Smooth Wave I",
    "smooth_2": "Smooth Saddle II",
    "smooth_3": "Smooth Ridge III",
    "smooth_4": "Smooth Twist IV",
    "smooth_5": "Smooth Freeform V",
    "bunny_part1": "Bunny Head Shell",
    "bunny_part3": "Bunny Body Shell",
    "rabbit_1": "Rabbit Back Patch",
    "rabbit_2": "Rabbit Ear Patch",
    "einstein": "Einstein Bust Patch",
    "res_500": "500 Vertices",
    "res_1000": "1,000 Vertices",
    "res_2000": "2,000 Vertices",
    "res_4096": "4,096 Vertices",
    "hole_cad4": "Quad CAD w/ Cutouts",
    "hole_center": "Central Circular Hole",
    "hole_array": "3x3 Perforated Array",
    "hole_tog": "TOG Multi-Hole Strip",
    "hole_chi": "Complex Concave Cut",
    "cyclide_uniform": "Dupin Cyclide (Uniform)",
    "cyclide_nonuniform": "Dupin Cyclide (Non-Uniform)",
    "noise_0.0": "Clean Patch (0.0%)",
    "noise_0.5": "Gaussian Noise 0.5%",
    "noise_1.0": "Gaussian Noise 1.0%",
    "noise_2.0": "Gaussian Noise 2.0%",
}

MODEL_SPECS: Sequence[Tuple[str, str, Sequence[Tuple[str, str, Path, Optional[Path]]]]] = [
    (
        "bunny",
        "Stanford Bunny (Table 1)",
        [
            ("input", "Input Mesh", REPO_ROOT / "examples" / "models" / "bunny" / "input.obj", None),
            (
                "seg_input",
                "Segmented Seams",
                REPO_ROOT / "examples" / "models" / "bunny" / "seg_input.obj",
                REPO_ROOT / "examples" / "models" / "bunny" / "seg_seams.json",
            ),
            ("ion2020", "Ion et al. (2020)", REPO_ROOT / "examples" / "models" / "bunny" / "ion2020.obj", None),
            ("zhao2022", "Zhao et al. (2022)", REPO_ROOT / "examples" / "models" / "bunny" / "zhao2022.obj", None),
            ("baseline", "Zhao et al. (2023)", REPO_ROOT / "examples" / "models" / "bunny" / "zhao2023.obj", None),
            ("ours_before_merge", "Ours (Before Merge)", REPO_ROOT / "examples" / "models" / "bunny" / "ours_before_merge.obj", None),
            ("ours_final", "Ours (CAD 2025)", REPO_ROOT / "examples" / "models" / "bunny" / "ours_final.obj", None),
        ],
    ),
    (
        "dog",
        "Dog Sculpture (Table 1)",
        [
            ("input", "Input Mesh", REPO_ROOT / "examples" / "models" / "dog" / "input.obj", None),
            (
                "seg_input",
                "Segmented Seams",
                REPO_ROOT / "examples" / "models" / "dog" / "seg_input.obj",
                REPO_ROOT / "examples" / "models" / "dog" / "seg_seams.json",
            ),
            ("ion2020", "Ion et al. (2020)", REPO_ROOT / "examples" / "models" / "dog" / "ion2020.obj", None),
            ("zhao2022", "Zhao et al. (2022)", REPO_ROOT / "examples" / "models" / "dog" / "zhao2022.obj", None),
            ("baseline", "Zhao et al. (2023)", REPO_ROOT / "examples" / "models" / "dog" / "zhao2023.obj", None),
            ("ours_before_merge", "Ours (Before Merge)", REPO_ROOT / "examples" / "models" / "dog" / "ours_before_merge.obj", None),
            ("ours_final", "Ours (CAD 2025)", REPO_ROOT / "examples" / "models" / "dog" / "ours_final.obj", None),
        ],
    ),
    (
        "kitten",
        "Kitten Sculpture (Table 1)",
        [
            ("input", "Input Mesh", REPO_ROOT / "examples" / "models" / "kitten" / "input.obj", None),
            (
                "seg_input",
                "Segmented Seams",
                REPO_ROOT / "examples" / "models" / "kitten" / "seg_input.obj",
                REPO_ROOT / "examples" / "models" / "kitten" / "seg_seams.json",
            ),
            ("baseline", "Zhao et al. (2022)", REPO_ROOT / "examples" / "models" / "kitten" / "zhao2022.obj", None),
            ("ours_before_merge", "Ours (Before Merge)", REPO_ROOT / "examples" / "models" / "kitten" / "ours_before_merge.obj", None),
            ("ours_final", "Ours (CAD 2025)", REPO_ROOT / "examples" / "models" / "kitten" / "ours_final.obj", None),
        ],
    ),
]


def _round_list(arr: np.ndarray, decimals: int = 5) -> List[float]:
    return np.round(np.asarray(arr, dtype=np.float64), decimals).ravel().tolist()


def _boundary_edges_flat(faces: np.ndarray) -> List[int]:
    """Return flat [u0, v0, u1, v1, ...] of mesh boundary edges (1 incident face)."""
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        return []
    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    unique_e, counts = np.unique(edges, axis=0, return_counts=True)
    bnd = unique_e[counts == 1]
    return bnd.astype(np.int64).ravel().tolist()


def _select_control_handles(
    vertices: np.ndarray,
    boundary_verts: np.ndarray,
    num_handles: int = 6,
) -> List[int]:
    """Pick well-spaced control vertices via greedy farthest-point sampling."""
    n = len(vertices)
    if n == 0:
        return []
    bnd_set = set(int(v) for v in boundary_verts.tolist())
    interior = np.array([i for i in range(n) if i not in bnd_set], dtype=np.int64)
    pool = interior if len(interior) >= num_handles else np.arange(n, dtype=np.int64)

    center = np.mean(vertices[pool], axis=0)
    first = int(pool[int(np.argmin(np.linalg.norm(vertices[pool] - center, axis=1)))])
    chosen = [first]
    min_dist = np.linalg.norm(vertices[pool] - vertices[first], axis=1)
    while len(chosen) < min(num_handles, len(pool)):
        nxt_idx = int(np.argmax(min_dist))
        nxt = int(pool[nxt_idx])
        if nxt in chosen:
            break
        chosen.append(nxt)
        d = np.linalg.norm(vertices[pool] - vertices[nxt], axis=1)
        min_dist = np.minimum(min_dist, d)
    return chosen


def _connected_patch_ids(faces: np.ndarray, num_verts: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Group vertices and faces into connected components sharing vertices."""
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0 or num_verts == 0:
        return np.zeros(num_verts, dtype=np.int64), np.zeros(0, dtype=np.int64), 0

    parent = np.arange(num_verts, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        _union(ia, ib)
        _union(ib, ic)

    vert_roots = np.array([_find(v) for v in range(num_verts)], dtype=np.int64)
    unique_roots, vert_ids = np.unique(vert_roots, return_inverse=True)
    face_ids = vert_ids[tris[:, 0]]
    return vert_ids.astype(np.int64), face_ids.astype(np.int64), int(len(unique_roots))


def _compute_patch_camera(verts: np.ndarray, faces: np.ndarray) -> List[float]:
    """Compute a pleasant oblique 3/4 camera position facing the front of a patch."""
    if len(faces) == 0 or len(verts) == 0:
        return [1.85, 1.35, 2.15]
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    mean_n = np.sum(cross, axis=0)
    n_norm = float(np.linalg.norm(mean_n))
    if n_norm > 1e-6:
        front = mean_n / n_norm
    else:
        cov = verts.T @ verts
        vals, vecs = np.linalg.eigh(cov)
        front = vecs[:, int(np.argmin(vals))]
        if front[2] < 0:
            front = -front

    view_dir = front * 0.86 + np.array([0.28, 0.42, 0.32], dtype=np.float64)
    vd_norm = float(np.linalg.norm(view_dir))
    if vd_norm < 1e-6:
        view_dir = np.array([0.4, 0.5, 0.77], dtype=np.float64)
    else:
        view_dir = view_dir / vd_norm
    if view_dir[1] < -0.15:
        view_dir = -view_dir
    if view_dir[1] < 0.22:
        view_dir[1] = 0.22
        view_dir = view_dir / np.linalg.norm(view_dir)
    # Avoid near-vertical gimbal lock with OrbitControls Y-up
    if abs(view_dir[1]) > 0.92:
        view_dir = view_dir + np.array([0.25, 0.0, 0.35], dtype=np.float64)
        view_dir = view_dir / np.linalg.norm(view_dir)
    return np.round(view_dir * 2.35, 3).tolist()


def _icp_align_vertices(vi_raw: np.ndarray, vo_raw: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Align baseline vertices onto input frame when separated/rotated by export."""
    m_raw = compute_hausdorff_metrics(vi_raw, vo_raw)
    if m_raw["d_Ha"] < 1.2:
        return vo_raw, False

    ci = 0.5 * (vi_raw.max(axis=0) + vi_raw.min(axis=0))
    co = 0.5 * (vo_raw.max(axis=0) + vo_raw.min(axis=0))
    vi0 = vi_raw - ci
    vo0 = vo_raw - co
    tree_in = cKDTree(vi0)

    best_d = float("inf")
    best_vo = vo0
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            r = np.zeros((3, 3))
            for i in range(3):
                r[i, perm[i]] = signs[i]
            if round(np.linalg.det(r)) != 1:
                continue
            cand = vo0 @ r.T
            d = float(np.mean(tree_in.query(cand)[0]))
            if d < best_d:
                best_d = d
                best_vo = cand

    cur = best_vo.copy()
    for _ in range(30):
        _, nn = tree_in.query(cur)
        cs, cd = cur.mean(axis=0), vi0[nn].mean(axis=0)
        u, _, vt = np.linalg.svd((cur - cs).T @ (vi0[nn] - cd))
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = vt.T @ u.T
        cur = (cur - cs) @ r.T + cd

    return cur + ci, True


def _load_seam_edges(seam_json_path: Optional[Path]) -> List[int]:
    if seam_json_path is None or not seam_json_path.is_file():
        return []
    raw = json.loads(seam_json_path.read_text(encoding="utf-8"))
    pairs = raw.get("seams", raw) if isinstance(raw, dict) else raw
    flat: List[int] = []
    for edge in pairs:
        flat.extend([int(edge[0]), int(edge[1])])
    return flat


def _weld_if_triangle_soup(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weld duplicated per-corner vertices when an OBJ was exported as unwelded triangle soup."""
    if len(verts) == 0 or len(faces) == 0:
        return verts, faces
    bnd = identify_boundary_vertices(faces)
    if len(bnd) < int(0.95 * len(verts)):
        return verts, faces
    _, unique_idx, inverse = np.unique(np.round(verts, 6), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(unique_idx)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    return verts[unique_idx[order]], inv_order[inverse][faces]


def build_patch_preset(
    name: str,
    label: str,
    mesh_path: Path,
    category: str = "core",
    ref_opt_path: Optional[Path] = None,
    sample_n: int = 64,
    num_handles: int = 6,
) -> Dict[str, Any]:
    """Build a self-contained JSON preset for the interactive ONNX patch studio."""
    mesh = load_mesh_preserve_topology(mesh_path)
    verts_raw = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts_raw, faces = _weld_if_triangle_soup(verts_raw, faces)

    center = np.mean(verts_raw, axis=0)
    verts = verts_raw - center
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    scale = 2.0 / max(diag, 1e-8)
    verts = verts * scale

    uvs = parameterize_patch(verts, faces, method="auto")
    _, mapping = build_uv_grid_mapping(verts, faces, uvs, sample_n=sample_n)

    bnd_verts = identify_boundary_vertices(faces)
    bnd_edges = _boundary_edges_flat(faces)
    handles = _select_control_handles(verts, bnd_verts, num_handles=num_handles)
    defects, interior_mask = compute_vertex_angle_deficits(verts_raw, faces)
    dev = compute_developability_metrics(verts_raw, faces)
    default_camera = _compute_patch_camera(verts, faces)

    payload: Dict[str, Any] = {
        "name": name,
        "category": category,
        "label": label,
        "sample_n": int(sample_n),
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
        "vertices": _round_list(verts, 5),
        "faces": faces.astype(np.int64).ravel().tolist(),
        "uv_coords": _round_list(mapping.uv_coords, 5),
        "boundary_vertices": bnd_verts.astype(np.int64).tolist(),
        "boundary_edges": bnd_edges,
        "interior_mask": interior_mask.astype(np.uint8).tolist(),
        "control_indices": handles,
        "mask": mapping.mask.astype(np.uint8).ravel().tolist(),
        "forward_tri_idx": mapping.forward_tri_idx.astype(np.int64).ravel().tolist(),
        "forward_bary": _round_list(mapping.forward_bary, 5),
        "inverse_grid_tri": mapping.inverse_grid_tri.astype(np.int64).ravel().tolist(),
        "inverse_bary": _round_list(mapping.inverse_bary, 5),
        "baseline_k_mean": float(round(dev["K_mean"], 6)),
        "baseline_k_max": float(round(dev["K_max"], 6)),
        "k_in_signed": _round_list(defects * interior_mask.astype(np.float64), 6),
        "k_in": _round_list(np.abs(defects) * interior_mask.astype(np.float64), 6),
        "default_camera": default_camera,
    }

    if ref_opt_path is not None and ref_opt_path.is_file():
        ref_mesh = load_mesh_preserve_topology(ref_opt_path)
        ref_raw = np.asarray(ref_mesh.vertices, dtype=np.float64)
        ref_faces = np.asarray(ref_mesh.faces, dtype=np.int64)
        ref_raw, ref_faces = _weld_if_triangle_soup(ref_raw, ref_faces)
        ref_verts = (ref_raw - center) * scale

        ref_defects, ref_int = compute_vertex_angle_deficits(ref_raw, ref_faces)
        ref_dev = compute_developability_metrics(ref_raw, ref_faces)
        ref_haus = compute_hausdorff_metrics(verts_raw, ref_raw)
        k_in_mean = dev["K_mean"]
        drop_pct = ((k_in_mean - ref_dev["K_mean"]) / k_in_mean * 100.0) if k_in_mean > 1e-12 else 0.0

        payload["ref_vertices"] = _round_list(ref_verts, 5)
        payload["ref_signed_k"] = _round_list(ref_defects * ref_int.astype(np.float64), 6)
        payload["ref_interior_mask"] = ref_int.astype(np.uint8).tolist()
        if len(ref_faces) != len(faces) or not np.array_equal(ref_faces, faces):
            payload["ref_faces"] = ref_faces.astype(np.int64).ravel().tolist()
            payload["ref_boundary_edges"] = _boundary_edges_flat(ref_faces)
        payload["ref_metrics"] = {
            "K_mean": float(round(ref_dev["K_mean"], 6)),
            "K_max": float(round(ref_dev["K_max"], 6)),
            "K_reduction_pct": float(round(drop_pct, 2)),
            "d_Ha": float(round(ref_haus["d_Ha"], 4)),
            "d_H99": float(round(ref_haus["d_H99"], 4)),
        }

    return payload


def _build_model_variant(
    mesh_path: Path,
    label: str,
    ref_raw_verts: np.ndarray,
    ref_center: np.ndarray,
    ref_scale: float,
    ref_min_y_norm: float,
    floor_y: float,
    ref_diag_raw: float,
    seam_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export one model variant aligned via ICP and grounded uniformly on the studio floor."""
    mesh = load_mesh_preserve_topology(mesh_path)
    verts_raw = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    aligned_raw, was_aligned = _icp_align_vertices(ref_raw_verts, verts_raw)

    # Apply uniform reference normalization & ground onto studio floor y = floor_y
    verts = (aligned_raw - ref_center) * ref_scale
    verts[:, 1] += floor_y - ref_min_y_norm

    ref_verts_norm = (ref_raw_verts - ref_center) * ref_scale
    ref_verts_norm[:, 1] += floor_y - ref_min_y_norm

    vert_patch_ids, face_patch_ids, n_patches = _connected_patch_ids(faces, len(verts))
    defects, interior_mask = compute_vertex_angle_deficits(aligned_raw, faces)
    dev = compute_developability_metrics(aligned_raw, faces)

    # Seam edges: use explicit seg_seams.json on seg_input, else open patch boundaries
    seam_edges = _load_seam_edges(seam_json_path) if seam_json_path is not None else _boundary_edges_flat(faces)

    if len(verts) > 0 and len(ref_verts_norm) > 0:
        d_out_to_in, _ = cKDTree(ref_verts_norm).query(verts)
        diag_norm = ref_diag_raw * ref_scale
        haus_pct_verts = (d_out_to_in / max(diag_norm, 1e-8)) * 100.0
    else:
        haus_pct_verts = np.zeros(len(verts), dtype=np.float64)

    haus_metrics = compute_hausdorff_metrics(ref_raw_verts, aligned_raw)

    model_center = np.mean(verts, axis=0) if len(verts) else np.zeros(3)
    patch_dirs = np.zeros((max(n_patches, 1), 3), dtype=np.float64)
    tri_centroids = np.mean(verts[faces], axis=1) if len(faces) else np.zeros((0, 3))
    for pid in range(n_patches):
        sel = face_patch_ids == pid
        if np.any(sel):
            c = np.mean(tri_centroids[sel], axis=0)
            direction = c - model_center
            norm = float(np.linalg.norm(direction))
            if norm > 1e-6:
                patch_dirs[pid] = direction / norm

    return {
        "label": label,
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
        "num_patches": int(n_patches),
        "icp_aligned": bool(was_aligned),
        "vertices": _round_list(verts, 5),
        "faces": faces.astype(np.int64).ravel().tolist(),
        "vertex_patch_ids": vert_patch_ids.astype(np.int64).tolist(),
        "face_patch_ids": face_patch_ids.astype(np.int64).tolist(),
        "patch_dirs": _round_list(patch_dirs, 4),
        "seam_edges": seam_edges,
        "gaussian_k": _round_list(defects * interior_mask.astype(np.float64), 6),
        "hausdorff_v": _round_list(haus_pct_verts, 4),
        "metrics": {
            "N_P": int(dev["N_P"]),
            "K_mean": float(round(dev["K_mean"], 6)),
            "K_max": float(round(dev["K_max"], 6)),
            "d_Ha": float(round(haus_metrics["d_Ha"], 4)),
            "d_H99": float(round(haus_metrics["d_H99"], 4)),
        },
    }


def build_model_asset(
    name: str,
    title: str,
    variant_specs: Sequence[Tuple[str, str, Path, Optional[Path]]],
) -> Dict[str, Any]:
    """Build ICP-aligned, floor-grounded multi-variant JSON for a full 3D model."""
    ref_key, _, ref_path, _ = variant_specs[0]
    ref_mesh = load_mesh_preserve_topology(ref_path)
    ref_raw = np.asarray(ref_mesh.vertices, dtype=np.float64)
    ref_center = np.mean(ref_raw, axis=0)
    ref_diag_raw = float(np.linalg.norm(ref_raw.max(axis=0) - ref_raw.min(axis=0)))
    ref_scale = 2.0 / max(ref_diag_raw, 1e-8)
    ref_norm = (ref_raw - ref_center) * ref_scale
    ref_min_y_norm = float(np.min(ref_norm[:, 1]))
    floor_y = -0.82

    variants: Dict[str, Any] = {}
    for key, label, path, seam_path in variant_specs:
        variants[key] = _build_model_variant(
            mesh_path=path,
            label=label,
            ref_raw_verts=ref_raw,
            ref_center=ref_center,
            ref_scale=ref_scale,
            ref_min_y_norm=ref_min_y_norm,
            floor_y=floor_y,
            ref_diag_raw=ref_diag_raw,
            seam_json_path=seam_path,
        )

    return {
        "name": name,
        "title": title,
        "default_left": "input",
        "default_right": "ours_final" if "ours_final" in variants else ref_key,
        "variants": variants,
    }


def collect_all_patch_specs() -> List[Tuple[str, str, str, Path, Optional[Path]]]:
    """Combine the 4 core patches with all 25 Section 4.2 patches from manifest.json."""
    specs: List[Tuple[str, str, str, Path, Optional[Path]]] = list(CORE_PATCH_SPECS)
    paper_dir = REPO_ROOT / "examples" / "paper_patches"
    manifest_file = paper_dir / "manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        for cat, items in manifest.items():
            for item in items:
                raw_name = str(item["name"])
                slug = raw_name.replace(".", "_")
                label = PRETTY_PATCH_NAMES.get(raw_name, raw_name)
                in_p = paper_dir / item["input"]
                ref_p = paper_dir / item["ref_opt"] if item.get("ref_opt") else None
                specs.append((slug, cat, label, in_p, ref_p))
    return specs


def build_all_studio_assets(
    out_root: Path,
    sample_n: int = 64,
    patches_only: bool = False,
) -> Dict[str, Any]:
    """Generate all patch JSONs, model JSONs, and manifest.json into ``out_root``."""
    patches_dir = out_root / "patches"
    models_dir = out_root / "models"
    patches_dir.mkdir(parents=True, exist_ok=True)
    if not patches_only:
        models_dir.mkdir(parents=True, exist_ok=True)

    all_patches = collect_all_patch_specs()
    manifest_patches: List[Dict[str, Any]] = []
    for name, category, label, in_path, ref_path in all_patches:
        if not in_path.is_file():
            continue
        data = build_patch_preset(
            name=name,
            label=label,
            mesh_path=in_path,
            category=category,
            ref_opt_path=ref_path,
            sample_n=sample_n,
        )
        out_file = patches_dir / f"{name}.json"
        out_file.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        size_kb = out_file.stat().st_size / 1024.0
        ref_m = data.get("ref_metrics")
        ref_str = f" ref_drop={ref_m['K_reduction_pct']}%" if ref_m else ""
        print(f"[PATCH] {category}/{name}: {data['num_vertices']}v {data['num_faces']}f ({size_kb:.1f} KB){ref_str}")
        entry: Dict[str, Any] = {
            "name": name,
            "category": category,
            "category_label": CATEGORY_LABELS.get(category, category),
            "label": label,
            "file": f"patches/{name}.json",
            "num_vertices": data["num_vertices"],
            "num_faces": data["num_faces"],
            "k_in_mean": data["baseline_k_mean"],
            "has_ref": ref_m is not None,
        }
        if ref_m is not None:
            entry["ref_k_mean"] = ref_m["K_mean"]
            entry["ref_drop_pct"] = ref_m["K_reduction_pct"]
            entry["ref_d_ha"] = ref_m["d_Ha"]
        manifest_patches.append(entry)

    manifest: Dict[str, Any] = {
        "categories": [{"id": k, "label": v} for k, v in CATEGORY_LABELS.items()],
        "patches": manifest_patches,
        "models": [],
    }

    if not patches_only:
        for name, title, vspecs in MODEL_SPECS:
            valid_specs = [v for v in vspecs if v[2].is_file()]
            if not valid_specs:
                continue
            mdata = build_model_asset(name, title, valid_specs)
            out_file = models_dir / f"{name}.json"
            out_file.write_text(json.dumps(mdata, separators=(",", ":")), encoding="utf-8")
            size_kb = out_file.stat().st_size / 1024.0
            ours_m = mdata["variants"]["ours_final"]["metrics"]
            summary_parts = [f"{k}:{v['metrics']['d_Ha']:.3f}%" for k, v in mdata["variants"].items()]
            print(
                f"[MODEL] {name} ({size_kb:.1f} KB): patches={ours_m['N_P']}, K_mean={ours_m['K_mean']:.5f} | "
                + ", ".join(summary_parts)
            )
            manifest["models"].append(
                {
                    "name": name,
                    "title": title,
                    "file": f"models/{name}.json",
                    "variants": {k: v["metrics"] for k, v in mdata["variants"].items()},
                }
            )

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {len(manifest_patches)} patches and {len(manifest['models'])} models to {out_root}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PBR-ready JSON geometry assets for Web 3D Studio.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "project_page" / "assets" / "studio"),
        help="Destination folder for studio/patches and studio/models JSON assets.",
    )
    parser.add_argument("--sample-n", type=int, default=64, help="Sampling grid resolution (default: 64).")
    parser.add_argument("--patches-only", action="store_true", help="Only export patch designer presets.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_all_studio_assets(Path(args.output_dir), sample_n=args.sample_n, patches_only=args.patches_only)


if __name__ == "__main__":
    main()
