"""Triangle mesh I/O, discrete Gaussian curvature, seam splitting, and perturbation helpers."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np
import trimesh


def load_mesh_preserve_topology(path: Union[str, Path]) -> trimesh.Trimesh:
    """Load a mesh preserving exact vertex ordering, duplicate seams, and UV coords."""
    loaded = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"No mesh geometry found in {path}")
        loaded = trimesh.util.concatenate(geoms)
    return loaded


def save_obj_with_uv(
    path: Union[str, Path],
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: Optional[np.ndarray] = None,
) -> None:
    """Export a triangle mesh to OBJ, optionally including per-vertex UV coordinates."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    has_uv = uv is not None and len(uv) == len(verts)

    with out.open("w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        if has_uv:
            for t in uv:
                f.write(f"vt {t[0]:.8f} {t[1]:.8f}\n")
        for tri in tris:
            a, b, c = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
            if has_uv:
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
            else:
                f.write(f"f {a} {b} {c}\n")


def identify_boundary_vertices(faces: np.ndarray) -> np.ndarray:
    """Return sorted indices of boundary vertices (vertices on edges belonging to 1 face)."""
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        return np.zeros(0, dtype=np.int64)
    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    unique_e, counts = np.unique(edges, axis=0, return_counts=True)
    bnd_edges = unique_e[counts == 1]
    if len(bnd_edges) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(bnd_edges.ravel())


def compute_vertex_angle_deficits(
    vertices: np.ndarray,
    faces: np.ndarray,
    seam_vertices: Optional[Iterable[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute discrete Gaussian curvature (angle deficit |2pi - sum(theta)|) for interior vertices.

    Returns:
        defects: ``(V,)`` signed angle deficits ``2pi - sum(theta)`` (0 on boundary/seam vertices).
        interior_mask: ``(V,)`` boolean mask of interior vertices.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n_verts = len(verts)
    angle_sums = np.zeros(n_verts, dtype=np.float64)

    if len(tris) > 0:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]

        def _corner_angles(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
            u = b - a
            w = c - a
            nu = np.linalg.norm(u, axis=1)
            nw = np.linalg.norm(w, axis=1)
            denom = np.maximum(nu * nw, 1e-12)
            cos_a = np.clip(np.sum(u * w, axis=1) / denom, -1.0, 1.0)
            return np.arccos(cos_a)

        a0 = _corner_angles(v0, v1, v2)
        a1 = _corner_angles(v1, v2, v0)
        a2 = _corner_angles(v2, v0, v1)

        np.add.at(angle_sums, tris[:, 0], a0)
        np.add.at(angle_sums, tris[:, 1], a1)
        np.add.at(angle_sums, tris[:, 2], a2)

    bnd = identify_boundary_vertices(tris)
    interior_mask = np.ones(n_verts, dtype=bool)
    interior_mask[bnd] = False
    if seam_vertices is not None:
        sv = list(seam_vertices)
        if sv:
            interior_mask[np.asarray(sv, dtype=np.int64)] = False

    defects = np.zeros(n_verts, dtype=np.float64)
    defects[interior_mask] = 2.0 * np.pi - angle_sums[interior_mask]
    return defects, interior_mask


def split_mesh_by_seams(
    vertices: np.ndarray,
    faces: np.ndarray,
    seam_edges: Optional[Iterable[Tuple[int, int]]] = None,
) -> List[Dict]:
    """Split a triangle mesh into connected patches across non-seam edges.

    Each returned patch dictionary contains:
      - ``vertices``: ``(Vp, 3)``
      - ``faces``: ``(Fp, 3)``
      - ``global_vert_indices``: ``(Vp,)`` mapping local vertex -> global vertex
      - ``face_indices``: ``(Fp,)`` indices into original ``faces``
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n_faces = len(tris)

    seam_set: Set[Tuple[int, int]] = set()
    if seam_edges is not None:
        for a, b in seam_edges:
            key = (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
            seam_set.add(key)

    edge_to_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for f_idx, f in enumerate(tris):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            edge_to_faces[key].append(f_idx)

    adj: List[List[int]] = [[] for _ in range(n_faces)]
    for key, f_list in edge_to_faces.items():
        if key in seam_set or len(f_list) < 2:
            continue
        for i in range(len(f_list)):
            for j in range(i + 1, len(f_list)):
                fi, fj = f_list[i], f_list[j]
                adj[fi].append(fj)
                adj[fj].append(fi)

    visited = np.zeros(n_faces, dtype=bool)
    patches: List[Dict] = []

    for start_f in range(n_faces):
        if visited[start_f]:
            continue
        comp: List[int] = []
        queue = deque([start_f])
        visited[start_f] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)

        comp_arr = np.asarray(sorted(comp), dtype=np.int64)
        patch_tris_global = tris[comp_arr]

        # Partition each global vertex's incident face-fan inside this patch across
        # non-seam edges so internal longitudinal slits open into topological disks.
        patch_edge_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        v_to_local_faces: Dict[int, List[int]] = defaultdict(list)
        for loc_f, tri in enumerate(patch_tris_global):
            v0, v1, v2 = int(tri[0]), int(tri[1]), int(tri[2])
            v_to_local_faces[v0].append(loc_f)
            v_to_local_faces[v1].append(loc_f)
            v_to_local_faces[v2].append(loc_f)
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                ekey = (a, b) if a < b else (b, a)
                if ekey not in seam_set:
                    patch_edge_faces[ekey].append(loc_f)

        local_gv_list: List[int] = []
        face_v_to_local: Dict[Tuple[int, int], int] = {}
        for gv in sorted(v_to_local_faces.keys()):
            unvisited = set(v_to_local_faces[gv])
            while unvisited:
                seed_f = min(unvisited)
                fan_id = len(local_gv_list)
                local_gv_list.append(gv)
                q = deque([seed_f])
                unvisited.remove(seed_f)
                while q:
                    cur_f = q.popleft()
                    face_v_to_local[(cur_f, gv)] = fan_id
                    tri = patch_tris_global[cur_f]
                    for u in (int(tri[0]), int(tri[1]), int(tri[2])):
                        if u == gv:
                            continue
                        ekey = (gv, u) if gv < u else (u, gv)
                        if ekey in seam_set:
                            continue
                        for nb_f in patch_edge_faces.get(ekey, ()):
                            if nb_f in unvisited:
                                unvisited.remove(nb_f)
                                q.append(nb_f)

        global_vids = np.asarray(local_gv_list, dtype=np.int64)
        local_tris = np.empty_like(patch_tris_global)
        for loc_f, tri in enumerate(patch_tris_global):
            local_tris[loc_f, 0] = face_v_to_local[(loc_f, int(tri[0]))]
            local_tris[loc_f, 1] = face_v_to_local[(loc_f, int(tri[1]))]
            local_tris[loc_f, 2] = face_v_to_local[(loc_f, int(tri[2]))]

        patches.append(
            {
                "vertices": verts[global_vids].copy(),
                "faces": local_tris,
                "global_vert_indices": global_vids,
                "face_indices": comp_arr,
            }
        )
    return patches


def split_mesh_connected_components(vertices: np.ndarray, faces: np.ndarray) -> List[Dict]:
    """Split an already-cut mesh into disconnected triangle patches."""
    return split_mesh_by_seams(vertices, faces, seam_edges=None)


def extract_seams_from_split_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Recover a welded mesh and its seam edge pairs from a cut/split multi-patch OBJ."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)

    # Quantize coordinates to weld coincident seam vertices
    quant = np.round(verts / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    welded_verts = verts[unique_idx]
    welded_tris = inv[tris]

    # Edges that were boundary in the cut mesh but become internal (count == 2) when welded are seams
    cut_edge_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for f in tris:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            cut_edge_counts[key] += 1

    seam_edges_set: Set[Tuple[int, int]] = set()
    for f in tris:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            if cut_edge_counts[key] == 1:
                wa, wb = int(inv[a]), int(inv[b])
                if wa != wb:
                    wkey = (wa, wb) if wa < wb else (wb, wa)
                    seam_edges_set.add(wkey)

    # Filter out outer boundaries that remain count == 1 after welding
    welded_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for f in welded_tris:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            welded_counts[key] += 1

    true_seams = sorted([e for e in seam_edges_set if welded_counts[e] >= 2])
    return welded_verts, welded_tris, true_seams


def add_gaussian_noise_to_mesh(
    vertices: np.ndarray,
    noise_level_pct: float,
    seed: int = 42,
) -> np.ndarray:
    """Perturb vertices with Gaussian noise std = ``(noise_level_pct / 100) * bbox_diag`` (Fig. 10)."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    if noise_level_pct <= 0.0:
        return verts
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    sigma = (noise_level_pct / 100.0) * diag
    rng = np.random.default_rng(seed)
    return verts + rng.normal(loc=0.0, scale=sigma, size=verts.shape)
