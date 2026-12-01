"""Surface patch dataset construction (Section 3.3): Bezier masks, near-developable & Poisson patches."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.special import comb as nCr

from ..geometry.mesh_utils import load_mesh_preserve_topology, split_mesh_connected_components
from ..geometry.sampling import build_uv_grid_mapping
from ..geometry.uv import parameterize_patch


def _cubic_bezier_curve(points: List[Tuple[float, float]], num: int = 120) -> np.ndarray:
    n = len(points) - 1
    pts = np.asarray(points, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, num)
    curve = np.zeros((num, 2), dtype=np.float64)
    for i in range(n + 1):
        coeff = nCr(n, i) * ((1.0 - ts) ** (n - i)) * (ts ** i)
        curve += coeff[:, None] * pts[i][None, :]
    return curve


def generate_bezier_mask(
    grid_size: int = 64,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a smooth random closed Bezier-bounded mask of shape ``(grid_size, grid_size)``."""
    if rng is None:
        rng = np.random.default_rng()

    q1 = grid_size // 4
    q3 = (3 * grid_size) // 4
    edge_points = [
        (0, int(rng.integers(q1, q3))),
        (int(rng.integers(q1, q3)), grid_size - 1),
        (grid_size - 1, int(rng.integers(q1, q3))),
        (int(rng.integers(q1, q3)), 0),
    ]

    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for i in range(len(edge_points)):
        start = edge_points[i]
        end = edge_points[(i + 1) % len(edge_points)]
        mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        ctrl1 = (mid[0] + float(rng.uniform(-4.0, 4.0)), start[1])
        ctrl2 = (mid[0] + float(rng.uniform(-4.0, 4.0)), end[1])
        curve = _cubic_bezier_curve([start, ctrl1, ctrl2, end], num=120)
        xs = np.clip(np.round(curve[:, 0]).astype(int), 0, grid_size - 1)
        ys = np.clip(np.round(curve[:, 1]).astype(int), 0, grid_size - 1)
        mask[xs, ys] = 1

    filled = ndimage.binary_fill_holes(mask).astype(np.float32)
    return filled


def add_masks_to_bezier_grids(
    bezier_dir: Union[str, Path],
    output_dir: Union[str, Path],
    mask_source_dir: Optional[Union[str, Path]] = None,
    seed: int = 42,
) -> int:
    """Attach validity masks (sampled from ``mask_source_dir`` or Bezier-generated) to (64,64,3) grids."""
    src = Path(bezier_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    mask_files: List[Path] = []
    if mask_source_dir is not None and Path(mask_source_dir).is_dir():
        mask_files = sorted(Path(mask_source_dir).glob("*.npy"))

    count = 0
    for npy_path in sorted(src.glob("*.npy")):
        arr = np.load(str(npy_path))
        coords = arr[:, :, :3]
        h, w = coords.shape[:2]
        if mask_files:
            m_src = np.load(str(mask_files[int(rng.integers(0, len(mask_files)))]))
            m = m_src[:, :, -1]
        else:
            m = generate_bezier_mask(grid_size=h, rng=rng)
        out_arr = np.concatenate([coords.astype(np.float32), m[:, :, None].astype(np.float32)], axis=-1)
        np.save(str(out / npy_path.name), out_arr)
        count += 1
    return count


def _build_vertex_adjacency(faces: np.ndarray) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]]]:
    v_nbrs: Dict[int, Set[int]] = defaultdict(set)
    v_faces: Dict[int, Set[int]] = defaultdict(set)
    for fi, f in enumerate(faces):
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        v_nbrs[a].update((b, c))
        v_nbrs[b].update((a, c))
        v_nbrs[c].update((a, b))
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)
    return v_nbrs, v_faces


def _expand_patch_faces(
    v_nbrs: Dict[int, Set[int]],
    v_faces: Dict[int, Set[int]],
    seed_vertex: int,
    depth: int,
) -> np.ndarray:
    patch_verts = {seed_vertex}
    frontier = {seed_vertex}
    for _ in range(depth):
        next_f: Set[int] = set()
        for v in frontier:
            next_f.update(v_nbrs[v] - patch_verts)
        patch_verts.update(next_f)
        frontier = next_f
        if not frontier:
            break
    faces_set: Set[int] = set()
    for v in patch_verts:
        faces_set.update(v_faces[v])
    return np.asarray(sorted(faces_set), dtype=np.int64)


def extract_near_developable_patches(
    input_mesh_path: Union[str, Path],
    target_dev_mesh_path: Union[str, Path],
    output_dir: Union[str, Path],
    sample_n: int = 64,
    pad_rings: int = 2,
) -> int:
    """Extract near-developable patches on input mesh corresponding to segmented target patches (Section 3.3.1)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    m_in = load_mesh_preserve_topology(input_mesh_path)
    m_tgt = load_mesh_preserve_topology(target_dev_mesh_path)

    in_verts = np.asarray(m_in.vertices, dtype=np.float64)
    in_faces = np.asarray(m_in.faces, dtype=np.int64)
    in_centers = np.mean(in_verts[in_faces], axis=1)
    kdtree_in = cKDTree(in_centers)

    v_nbrs, v_faces = _build_vertex_adjacency(in_faces)
    face_nbrs: Dict[int, Set[int]] = defaultdict(set)
    for fi, f in enumerate(in_faces):
        for v in f:
            face_nbrs[fi].update(v_faces[int(v)])

    tgt_patches = split_mesh_connected_components(np.asarray(m_tgt.vertices), np.asarray(m_tgt.faces))
    stem = Path(input_mesh_path).stem
    saved = 0

    for idx, tp in enumerate(tgt_patches, start=1):
        t_verts = tp["vertices"]
        t_faces = tp["faces"]
        if len(t_faces) < 4:
            continue
        t_centers = np.mean(t_verts[t_faces], axis=1)
        _, nearest_in_faces = kdtree_in.query(t_centers)
        face_set = {int(f) for f in nearest_in_faces}

        # Dilate by `pad_rings` to fill holes left by nearest-face projection
        for _ in range(pad_rings):
            expanded = set(face_set)
            for fi in face_set:
                expanded.update(face_nbrs[fi])
            face_set = expanded

        sub_faces_global = in_faces[sorted(face_set)]
        unique_v, inv = np.unique(sub_faces_global.ravel(), return_inverse=True)
        p_verts = in_verts[unique_v]
        p_faces = inv.reshape(-1, 3)

        uvs = parameterize_patch(p_verts, p_faces, method="lscm")
        grid_mask, _ = build_uv_grid_mapping(p_verts, p_faces, uvs, sample_n=sample_n)
        np.save(str(out / f"{stem}_neardev_{idx}.npy"), grid_mask)
        saved += 1
    return saved


def _farthest_point_seeds(vertices: np.ndarray, k: int, rng: np.random.Generator) -> List[int]:
    """Poisson-like blue-noise vertex seed sampling on mesh vertices."""
    n = len(vertices)
    k = min(k, n)
    if k <= 0:
        return []
    first = int(rng.integers(0, n))
    seeds = [first]
    min_dist2 = np.sum((vertices - vertices[first]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_dist2))
        seeds.append(nxt)
        d2 = np.sum((vertices - vertices[nxt]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)
    return seeds


def sample_multiresolution_patches(
    mesh_path: Union[str, Path],
    output_dir: Union[str, Path],
    num_patches: int = 10,
    min_splits: int = 5,
    max_splits: int = 30,
    sample_n: int = 64,
    seed: int = 42,
) -> int:
    """Sample patches at varied resolutions using f_num = 6 * depth^2 (Eq. 6 in Section 3.3.2)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    mesh = load_mesh_preserve_topology(mesh_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_nbrs, v_faces = _build_vertex_adjacency(faces)

    n_min = max(2, int(np.sqrt(len(faces) / 6.0 / max_splits)))
    n_max = max(n_min + 1, int(np.sqrt(len(faces) / 6.0 / min_splits)))

    seeds = _farthest_point_seeds(verts, num_patches, rng)
    stem = Path(mesh_path).stem
    saved = 0

    for seed_v in seeds:
        depth = int(rng.integers(n_min, n_max + 1))
        sel_face_idx = _expand_patch_faces(v_nbrs, v_faces, seed_v, depth)
        if len(sel_face_idx) < 6:
            continue
        sub_faces = faces[sel_face_idx]
        unique_v, inv = np.unique(sub_faces.ravel(), return_inverse=True)
        p_verts = verts[unique_v]
        p_faces = inv.reshape(-1, 3)

        try:
            uvs = parameterize_patch(p_verts, p_faces, method="lscm")
            grid_mask, _ = build_uv_grid_mapping(p_verts, p_faces, uvs, sample_n=sample_n)
            np.save(str(out / f"{stem}_vertex-depth_{seed_v}-{depth}.npy"), grid_mask)
            saved += 1
        except Exception:
            continue
    return saved


def filter_low_coverage_samples(
    data_dir: Union[str, Path],
    min_mask_pixels: int = 1000,
    dry_run: bool = False,
) -> Tuple[int, int]:
    """Identify (and optionally remove) `.npy` samples whose valid mask pixel sum < threshold."""
    root = Path(data_dir)
    total = 0
    flagged = 0
    for p in sorted(root.rglob("*.npy")):
        total += 1
        arr = np.load(str(p))
        pix = float(np.sum(arr[:, :, -1] > 0))
        if pix < min_mask_pixels:
            flagged += 1
            if not dry_run:
                p.unlink()
    return total, flagged


def _classify_sample_source(filename: str) -> str:
    lower = filename.lower()
    if lower.startswith("bezier"):
        return "bezier"
    if "random_ring" in lower or "vertex-depth" in lower:
        return "random_ring"
    if "block_subsampled" in lower or "neardev" in lower:
        return "block_subsampled"
    return "other"


def inspect_dataset_dir(
    data_dir: Union[str, Path],
    min_mask_pixels: int = 1000,
) -> Dict[str, object]:
    """Inspect `.npy` masked-grid splits (`train/`, `test/`, or flat) and report composition."""
    root = Path(data_dir)
    splits: Dict[str, Dict[str, object]] = {}

    candidate_dirs = [root / s for s in ("train", "test") if (root / s).is_dir()]
    if not candidate_dirs and root.is_dir():
        candidate_dirs = [root]

    for sdir in candidate_dirs:
        files = sorted(sdir.glob("*.npy"))
        counts = {"bezier": 0, "random_ring": 0, "block_subsampled": 0, "other": 0}
        shapes: Dict[str, int] = {}
        mask_sums: List[float] = []
        below_thresh = 0
        for fp in files:
            src = _classify_sample_source(fp.name)
            counts[src] += 1
            arr = np.load(str(fp))
            shp = str(tuple(arr.shape))
            shapes[shp] = shapes.get(shp, 0) + 1
            ms = float(np.sum(arr[:, :, -1] > 0)) if arr.shape[-1] >= 4 else float(arr.shape[0] * arr.shape[1])
            mask_sums.append(ms)
            if ms < min_mask_pixels:
                below_thresh += 1

        split_key = sdir.name if sdir != root else "all"
        splits[split_key] = {
            "total": len(files),
            "by_source": counts,
            "shapes": shapes,
            "mask_pixels": {
                "min": float(min(mask_sums)) if mask_sums else 0.0,
                "median": float(np.median(mask_sums)) if mask_sums else 0.0,
                "mean": float(np.mean(mask_sums)) if mask_sums else 0.0,
                "max": float(max(mask_sums)) if mask_sums else 0.0,
                f"below_{min_mask_pixels}": below_thresh,
            },
        }
    return {"root": str(root), "splits": splits}
