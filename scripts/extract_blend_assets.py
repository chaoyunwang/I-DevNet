"""Extract missing Table 1 baseline OBJs, segmented seam meshes, and Section 4.2 paper patches from `blender_scenes/`.

Run via:
    blender --background --python scripts/extract_blend_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = REPO_ROOT / "blender_scenes"


def _load_obj_verts_raw(path: Path) -> np.ndarray:
    vs = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(vs, dtype=np.float64)


def _export_object_obj(obj, out_path: Path, rot_mat: np.ndarray | None = None, shift: np.ndarray | None = None, include_uv: bool = True) -> Tuple[int, int, np.ndarray]:
    """Export mesh object in world coords (optionally aligned via 3x3 rotation + shift) to clean tri/poly OBJ."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = obj.data
    mw = np.array(obj.matrix_world, dtype=np.float64)
    verts = np.array([list(v.co) + [1.0] for v in mesh.vertices], dtype=np.float64) @ mw.T
    verts = verts[:, :3]
    if rot_mat is not None:
        verts = verts @ rot_mat.T
    if shift is not None:
        verts = verts + shift

    uv_layer = mesh.uv_layers.active.data if (include_uv and mesh.uv_layers.active and len(mesh.uv_layers.active.data) > 0) else None
    with out_path.open("w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        if uv_layer is not None:
            for poly in mesh.polygons:
                for lp_idx in poly.loop_indices:
                    uv = uv_layer[lp_idx].uv
                    f.write(f"vt {uv[0]:.8f} {uv[1]:.8f}\n")
            lp_counter = 1
            for poly in mesh.polygons:
                n = len(poly.vertices)
                idxs = [f"{int(v_idx)+1}/{lp_counter+k}" for k, v_idx in enumerate(poly.vertices)]
                lp_counter += n
                f.write("f " + " ".join(idxs) + "\n")
        else:
            for poly in mesh.polygons:
                idxs = [str(int(v_idx) + 1) for v_idx in poly.vertices]
                f.write("f " + " ".join(idxs) + "\n")
    return len(verts), len(mesh.polygons), verts


def _find_best_axis_alignment(blend_verts: np.ndarray, disk_verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Find best signed-axis permutation (90-deg rotations) + translation matching `blend_verts` to `disk_verts`."""
    from itertools import permutations, product

    b_ext = blend_verts.max(axis=0) - blend_verts.min(axis=0)
    d_ext = disk_verts.max(axis=0) - disk_verts.min(axis=0)
    b_cen = 0.5 * (blend_verts.max(axis=0) + blend_verts.min(axis=0))
    d_cen = 0.5 * (disk_verts.max(axis=0) + disk_verts.min(axis=0))

    best_err = float("inf")
    best_r = np.eye(3)
    best_shift = d_cen - b_cen

    # Search proper axis-aligned rotations (det = +1) plus reflections only if needed
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            r = np.zeros((3, 3))
            for i in range(3):
                r[i, perm[i]] = signs[i]
            if round(np.linalg.det(r)) != 1:
                continue
            cand_min = np.min(blend_verts @ r.T, axis=0)
            cand_max = np.max(blend_verts @ r.T, axis=0)
            cand_cen = 0.5 * (cand_min + cand_max)
            cand_ext = cand_max - cand_min
            # Symmetric Hausdorff bound check via extents + mean radius profile
            err = float(np.linalg.norm(cand_ext - d_ext))
            if err < best_err:
                best_err = err
                best_r = r
                best_shift = d_cen - cand_cen
    return best_r, best_shift, best_err


def extract_model_assets() -> None:
    specs = [
        (
            "bunny",
            SCENES_DIR / "bunny.blend",
            {
                "ion2020.obj": "x-bunny_ion2020",
                "zhao2022.obj": "x-bunny_zhao2022",
                "seg_input.obj": "0-mark_seam.001",
            },
            "0-mark_seam.001",
        ),
        (
            "dog",
            SCENES_DIR / "dog.blend",
            {
                "ion2020.obj": "x_2020ion",
                "zhao2022.obj": "x_zhao2022",
                "seg_input.obj": "0-mark_seam.002",
            },
            "0-mark_seam.002",
        ),
        (
            "kitten",
            SCENES_DIR / "kitten.blend",
            {
                "zhao2022.obj": "x_kitten_zhao2022_output",
                "seg_input.obj": "0-mark_seam.001",
            },
            "0-mark_seam.001",
        ),
    ]

    for mname, blend_path, exports, seam_obj_name in specs:
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        dst_dir = REPO_ROOT / "examples" / "models" / mname
        disk_in = _load_obj_verts_raw(dst_dir / "input.obj")

        ref_obj = bpy.data.objects.get("input") or bpy.data.objects.get("compare_input")
        mw = np.array(ref_obj.matrix_world, dtype=np.float64)
        b_in = (np.array([list(v.co) + [1.0] for v in ref_obj.data.vertices]) @ mw.T)[:, :3]
        rot_mat, shift, ext_err = _find_best_axis_alignment(b_in, disk_in)
        print(f"[{mname}] alignment ext_err={ext_err:.6f}, shift={shift.round(4)}")

        for out_name, obj_name in exports.items():
            obj = bpy.data.objects.get(obj_name)
            if obj is None:
                print(f"  [WARN] Missing {obj_name} in {blend_path.name}")
                continue
            nv, nf, _ = _export_object_obj(obj, dst_dir / out_name, rot_mat=rot_mat, shift=shift, include_uv=False)
            print(f"  Exported {dst_dir.name}/{out_name} from '{obj_name}': V={nv}, F={nf}")

        seam_obj = bpy.data.objects.get(seam_obj_name)
        if seam_obj is not None:
            seams = [[int(e.vertices[0]), int(e.vertices[1])] for e in seam_obj.data.edges if e.use_seam]
            cyl_obj = bpy.data.objects.get(f"{seam_obj.name}_SeamCylinders")
            if not seams and cyl_obj is not None and cyl_obj.type == "MESH" and len(cyl_obj.data.vertices) > 0:
                from collections import deque as _deque

                mw_c = np.array(cyl_obj.matrix_world, dtype=np.float64)
                cv = (np.array([list(v.co) + [1.0] for v in cyl_obj.data.vertices]) @ mw_c.T)[:, :3]
                cadj: List[List[int]] = [[] for _ in range(len(cv))]
                for e in cyl_obj.data.edges:
                    a, b = int(e.vertices[0]), int(e.vertices[1])
                    cadj[a].append(b)
                    cadj[b].append(a)
                seen = [False] * len(cv)
                centroids = []
                for start_v in range(len(cv)):
                    if seen[start_v]:
                        continue
                    comp_vs = []
                    q = _deque([start_v])
                    seen[start_v] = True
                    while q:
                        cur = q.popleft()
                        comp_vs.append(cur)
                        for nb in cadj[cur]:
                            if not seen[nb]:
                                seen[nb] = True
                                q.append(nb)
                    centroids.append(cv[comp_vs].mean(axis=0))

                mw_s = np.array(seam_obj.matrix_world, dtype=np.float64)
                sv = (np.array([list(v.co) + [1.0] for v in seam_obj.data.vertices]) @ mw_s.T)[:, :3]
                edge_pairs = []
                edge_mids = []
                for e in seam_obj.data.edges:
                    a, b = int(e.vertices[0]), int(e.vertices[1])
                    edge_pairs.append((min(a, b), max(a, b)))
                    edge_mids.append(0.5 * (sv[a] + sv[b]))

                c_arr = np.asarray(centroids, dtype=np.float64)
                m_arr = np.asarray(edge_mids, dtype=np.float64)
                idxs_list = []
                dists_list = []
                for start in range(0, len(c_arr), 128):
                    blk = c_arr[start : start + 128]
                    d2 = np.sum((blk[:, None, :] - m_arr[None, :, :]) ** 2, axis=-1)
                    bi = np.argmin(d2, axis=1)
                    idxs_list.append(bi)
                    dists_list.append(np.sqrt(d2[np.arange(len(blk)), bi]))
                idxs = np.concatenate(idxs_list)
                dists = np.concatenate(dists_list)
                seams_set = {edge_pairs[int(i)] for i in idxs}
                seams = [[a, b] for a, b in sorted(seams_set)]
                print(
                    f"  Matched {len(seams)} seams from '{cyl_obj.name}' ({len(centroids)} cylinders, max_dist={float(np.max(dists)):.6f})"
                )

            if not seams and len(seam_obj.data.materials) > 1:
                # Recover seams from adjacent faces with differing patch material_index
                edge_mats: Dict[Tuple[int, int], List[int]] = {}
                for poly in seam_obj.data.polygons:
                    vs = list(poly.vertices)
                    for k in range(len(vs)):
                        a, b = int(vs[k]), int(vs[(k + 1) % len(vs)])
                        key = (a, b) if a < b else (b, a)
                        edge_mats.setdefault(key, []).append(int(poly.material_index))
                seams = [[k[0], k[1]] for k, ms in edge_mats.items() if len(set(ms)) > 1 or len(ms) == 1]
            # Fallback: extract boundary seams from the split fusion object if present
            if not seams:
                fus = next((o for o in bpy.data.objects if "opt_fusion" in o.name and o.type == "MESH"), None)
                if fus is not None:
                    e_cnt: Dict[Tuple[int, int], int] = {}
                    for poly in fus.data.polygons:
                        vs = list(poly.vertices)
                        for k in range(len(vs)):
                            a, b = int(vs[k]), int(vs[(k + 1) % len(vs)])
                            key = (a, b) if a < b else (b, a)
                            e_cnt[key] = e_cnt.get(key, 0) + 1
                    # Map fusion boundary edge 3D coords back to seam_obj vertex indices
                    mw_s = np.array(seam_obj.matrix_world, dtype=np.float64)
                    sv = (np.array([list(v.co) + [1.0] for v in seam_obj.data.vertices]) @ mw_s.T)[:, :3]
                    mw_f = np.array(fus.matrix_world, dtype=np.float64)
                    fv = (np.array([list(v.co) + [1.0] for v in fus.data.vertices]) @ mw_f.T)[:, :3]
                    from scipy.spatial import cKDTree
                    tree_s = cKDTree(sv)
                    bnd_edges = [k for k, cnt in e_cnt.items() if cnt == 1]
                    seams_set = set()
                    for a, b in bnd_edges:
                        d1, i1 = tree_s.query(fv[a])
                        d2, i2 = tree_s.query(fv[b])
                        if i1 != i2:
                            seams_set.add((int(min(i1, i2)), int(max(i1, i2))))
                    seams = [[a, b] for a, b in sorted(seams_set)]
            (dst_dir / "seg_seams.json").write_text(json.dumps({"seams": seams, "num_seams": len(seams)}), encoding="utf-8")
            print(f"  Exported {dst_dir.name}/seg_seams.json: {len(seams)} seam edges (mats={len(seam_obj.data.materials)})")


def extract_paper_patches() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(SCENES_DIR / "patch_noise.blend"))
    root = REPO_ROOT / "examples" / "paper_patches"
    groups: Dict[str, List[Tuple[str, str, str]]] = {
        "fig08_smooth": [
            ("smooth_1", "10067_0.025_267_-624_891_.001", "10067_0.025_267_-624_891_.001_opt"),
            ("smooth_2", "2827_0.217_216_-783_999_.001", "2827_0.217_216_-783_999_.001_opt"),
            ("smooth_3", "4196_0.052_1256_-1800_3057_.001", "4196_0.052_1256_-1800_3057_.001_opt"),
            ("smooth_4", "5065_0.293_586_-1436_2023_.001", "5065_0.293_586_-1436_2023_.001_opt"),
            ("smooth_5", "9923_0.016_526_-2008_2535_", "9923_0.016_526_-2008_2535_opt"),
        ],
        "fig09_model": [
            ("bunny_part1", "bunny_part1", "bunny_part1_opt"),
            ("bunny_part3", "bunny_part3", "bunny_part3_opt"),
            ("rabbit_1", "Figure_Data_Fig20_Rabbit_input.001", "Figure_Data_Fig20_Rabbit_input.001_opt"),
            ("rabbit_2", "Figure_Data_Fig20_Rabbit_input.002", "Figure_Data_Fig20_Rabbit_input.002_opt"),
            ("einstein", "Supp_Data_Einstein_input.003", "Supp_Data_Einstein_input.003_opt"),
        ],
        "fig10_resolution": [
            ("res_500", "500", "500-opt"),
            ("res_1000", "1000", "1000-opt"),
            ("res_2000", "2000", "2000-opt"),
            ("res_4096", "4096", "4096-opt"),
        ],
        "fig11_hole": [
            ("hole_cad4", "cad4", "cad4_opt"),
            ("hole_center", "center_hole", "center_hole_opt"),
            ("hole_array", "array_hole", "array_hole_opt"),
            ("hole_tog", "tog_hole", "tog_hole_opt"),
            ("hole_chi", "CHI_hole", "CHI_hole_opt"),
        ],
        "fig12_nonuniform": [
            ("cyclide_uniform", "Figure_Data_Fig21_cyclide_input_uniform", "Figure_Data_Fig21_cyclide_input_uniform_opt"),
            ("cyclide_nonuniform", "Figure_Data_Fig21_cyclide_input_nouniform", "Figure_Data_Fig21_cyclide_input_nouniform_opt"),
        ],
        "fig13_noise": [
            ("noise_0.0", "noise-0.0%-0.0%", "noise-0.0%-0.0%_opt"),
            ("noise_0.5", "noise-0.5%-0.25%", "noise-0.5%-0.25%_opt"),
            ("noise_1.0", "noise-1%-0.5%", "noise-1%-0.5%_opt"),
            ("noise_2.0", "noise-2%-0.843%", "noise-2%-0.843%_opt"),
        ],
    }

    manifest: Dict[str, List[Dict[str, str]]] = {}
    for gname, pairs in groups.items():
        manifest[gname] = []
        gdir = root / gname
        for case_name, in_obj_name, opt_obj_name in pairs:
            o_in = bpy.data.objects.get(in_obj_name)
            o_opt = bpy.data.objects.get(opt_obj_name)
            if o_in is None or o_opt is None:
                print(f"  [WARN] Missing pair ({in_obj_name}, {opt_obj_name})")
                continue
            _export_object_obj(o_in, gdir / f"{case_name}_input.obj")
            _export_object_obj(o_opt, gdir / f"{case_name}_ref_opt.obj")
            manifest[gname].append({
                "name": case_name,
                "input": f"{gname}/{case_name}_input.obj",
                "ref_opt": f"{gname}/{case_name}_ref_opt.obj",
            })
        print(f"[patch_noise] Exported {len(manifest[gname])} pairs in {gname}/")

    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    extract_model_assets()
    extract_paper_patches()
