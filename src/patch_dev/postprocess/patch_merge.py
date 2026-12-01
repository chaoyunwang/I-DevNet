"""Stage (e) helper: identify and merge adjacent patches across low-curvature seams."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

from ..geometry.mesh_utils import compute_vertex_angle_deficits, split_mesh_by_seams


def find_mergeable_patch_pairs(
    vertices: np.ndarray,
    faces: np.ndarray,
    seam_edges: Iterable[Tuple[int, int]],
    curvature_threshold: float = 0.05,
) -> List[Dict[str, object]]:
    """Evaluate average seam curvature between adjacent patches to suggest merges."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    seam_list = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in seam_edges]

    patches = split_mesh_by_seams(verts, tris, seam_edges=seam_list)
    face_to_patch: Dict[int, int] = {}
    for p_idx, p in enumerate(patches):
        for fi in p["face_indices"]:
            face_to_patch[int(fi)] = p_idx

    edge_to_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, f in enumerate(tris):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            edge_to_faces[(min(a, b), max(a, b))].append(fi)

    # Compute full-mesh angle deficits treating seam vertices as interior (if un-split)
    defects, _ = compute_vertex_angle_deficits(verts, tris, seam_vertices=None)

    pair_edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for edge in seam_list:
        f_list = edge_to_faces.get(edge, [])
        p_ids = sorted({face_to_patch[fi] for fi in f_list if fi in face_to_patch})
        if len(p_ids) == 2:
            pair_edges[(p_ids[0], p_ids[1])].append(edge)

    suggestions: List[Dict[str, object]] = []
    for (p0, p1), edges in sorted(pair_edges.items()):
        seam_verts = sorted({v for e in edges for v in e})
        mean_k = float(np.mean(np.abs(defects[seam_verts]))) if seam_verts else 0.0
        max_k = float(np.max(np.abs(defects[seam_verts]))) if seam_verts else 0.0
        suggestions.append(
            {
                "patch_pair": (p0, p1),
                "num_edges": len(edges),
                "mean_seam_curvature": mean_k,
                "max_seam_curvature": max_k,
                "mergeable": mean_k <= curvature_threshold,
                "edges": edges,
            }
        )
    suggestions.sort(key=lambda item: float(item["mean_seam_curvature"]))
    return suggestions


def merge_patches_by_seam_edges(
    seam_edges: Iterable[Tuple[int, int]],
    edges_to_remove: Iterable[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Return updated seam edge list after removing selected shared seam edges."""
    remove_set: Set[Tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b))) for a, b in edges_to_remove
    }
    return [
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in seam_edges
        if (min(int(a), int(b)), max(int(a), int(b))) not in remove_set
    ]
