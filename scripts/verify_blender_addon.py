"""Live end-to-end Blender 4.x/5.x verification for `patch_dev_addon` operators & ONNX inference.

Run via:
    blender --background --python scripts/verify_blender_addon.py -- \
        --output-json experiments/blender_addon_verification.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import addon_utils
import bmesh
import bpy
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--output-json", default=str(REPO_ROOT / "experiments" / "blender_addon_verification.json"))
    return p.parse_args(argv)


def _mean_abs_interior_k(obj) -> float:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    vals = []
    for v in bm.verts:
        if v.is_boundary or not v.link_loops:
            continue
        ang_sum = sum(
            (lp.link_loop_prev.vert.co - lp.vert.co).angle(lp.link_loop_next.vert.co - lp.vert.co)
            for lp in v.link_loops
        )
        vals.append(abs(2.0 * math.pi - ang_sum))
    bm.free()
    return float(np.mean(vals)) if vals else 0.0


def main() -> None:
    args = _parse_args()
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    pdf_out = out_json.parent / "_verify_addon_papercraft.pdf"

def _find_installed_addon_module() -> str:
    for mod_name in bpy.context.preferences.addons.keys():
        if mod_name == "patch_dev_addon" or mod_name.endswith(".patch_dev_addon"):
            return mod_name
    for mod_name in list(sys.modules.keys()):
        if mod_name == "patch_dev_addon" or mod_name.endswith(".patch_dev_addon"):
            return mod_name
    return "patch_dev_addon"


def _cleanup_existing_addon() -> None:
    candidates = [
        mod_name
        for mod_name in list(bpy.context.preferences.addons.keys())
        if mod_name == "patch_dev_addon" or mod_name.endswith(".patch_dev_addon")
    ]
    if "patch_dev_addon" not in candidates:
        candidates.append("patch_dev_addon")
    for mod_name in candidates:
        try:
            addon_utils.disable(mod_name, default_set=True)
        except Exception:
            pass
    user_addon_dir = Path(bpy.utils.user_resource("SCRIPTS", path="addons")) / "patch_dev_addon"
    if user_addon_dir.exists():
        shutil.rmtree(user_addon_dir, ignore_errors=True)


def main() -> None:
    args = _parse_args()
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    pdf_out = out_json.parent / "_verify_addon_papercraft.pdf"

    addon_src = REPO_ROOT / "blender_addons" / "patch_dev_addon"
    report = {"blender_version": bpy.app.version_string, "operators": {}, "onnx_live_patch": {}}
    installed_mod = None

    _cleanup_existing_addon()

    try:
        # 0. Package clean zip WITH bundled ONNX checkpoints (0 .pyc) & test real Blender addon_install + addon_enable
        with tempfile.TemporaryDirectory() as ztmp:
            zpath = Path(ztmp) / "patch_dev_addon.zip"
            with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fp in sorted(addon_src.rglob("*")):
                    if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc" and fp.name != ".DS_Store":
                        zf.write(fp, (Path("patch_dev_addon") / fp.relative_to(addon_src)).as_posix())
                for ckpt_name in ("coarse_model.onnx", "fine_model.onnx"):
                    ckpt_path = REPO_ROOT / "checkpoints" / ckpt_name
                    if not ckpt_path.is_file():
                        raise FileNotFoundError(f"Missing checkpoint for addon bundle test: {ckpt_path}")
                    zf.write(ckpt_path, (Path("patch_dev_addon") / "checkpoints" / ckpt_name).as_posix())
            with zipfile.ZipFile(zpath, "r") as zf:
                names = zf.namelist()
            assert all("__pycache__" not in n and not n.endswith(".pyc") for n in names), "Unexpected pyc in addon zip"
            report["addon_zip_clean_files"] = len(names)

            r_inst = bpy.ops.preferences.addon_install(filepath=str(zpath), overwrite=True)
            mod_name = "patch_dev_addon"
            try:
                r_en = bpy.ops.preferences.addon_enable(module=mod_name)
            except Exception:
                mod_name = _find_installed_addon_module()
                r_en = bpy.ops.preferences.addon_enable(module=mod_name)
            installed_mod = _find_installed_addon_module()
            report["installed_module"] = installed_mod
            report["operators"]["addon_install"] = str(r_inst)
            report["operators"]["addon_enable"] = str(r_en)

        addon_mod = importlib.import_module(installed_mod)
        addon_dir = Path(addon_mod.__file__).resolve().parent
        assert addon_dir != addon_src.resolve(), f"Expected installed addon outside repo, got {addon_dir}"
        report["installed_from_zip"] = True

        compat_mod = importlib.import_module(f"{installed_mod}.compat")
        sampling_mod = importlib.import_module(f"{installed_mod}.core_sampling")
        drag_mod = importlib.import_module(f"{installed_mod}.op_drag_design")
        seg_mod = importlib.import_module(f"{installed_mod}.op_interactive_seg")

        get_addon_prefs = compat_mod.get_addon_prefs
        deform_quad_to_tri = sampling_mod.deform_quad_to_tri
        deform_tri_to_quad = sampling_mod.deform_tri_to_quad
        resolve_model_paths = sampling_mod.resolve_model_paths
        run_onnx_grid_inference = sampling_mod.run_onnx_grid_inference
        sample_uv_inversion = sampling_mod.sample_uv_inversion
        _get_deformed_vertices = drag_mod._get_deformed_vertices
        _extract_cut_uv = seg_mod._extract_cut_uv
        _process_patch_job = seg_mod._process_patch_job

        prefs = get_addon_prefs(bpy.context)
        assert prefs is not None, "get_addon_prefs(context) returned None after addon_enable!"

        # First verify zero-config resolution from bundled ONNX inside installed zip
        c_auto, f_auto = resolve_model_paths(bpy.context)
        assert c_auto.is_file() and f_auto.is_file() and addon_dir in c_auto.parents, f"Bundled ONNX not resolved: {c_auto}"
        report["auto_bundled_onnx_ok"] = True

        # Then verify explicit preference path override
        prefs.coarse_model_path = str(REPO_ROOT / "checkpoints" / "coarse_model.onnx")
        prefs.fine_model_path = str(REPO_ROOT / "checkpoints" / "fine_model.onnx")
        c_res, f_res = resolve_model_paths(bpy.context)
        assert c_res.is_file() and f_res.is_file()
        report["addon_prefs_resolved"] = True

        # Dependency check
        r_dep = bpy.ops.patchdev.check_dependencies(install_missing=False)
        report["operators"]["check_dependencies"] = str(r_dep)

        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

        patch_path = REPO_ROOT / "examples" / "patches" / "patch_811v.obj"
        before_objs = set(bpy.data.objects.keys())
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(patch_path))
        else:
            bpy.ops.import_scene.obj(filepath=str(patch_path))
        obj = next(bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in before_objs and bpy.data.objects[k].type == "MESH")
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        # 1. Setup Paper Workbench (PATCH & MODEL)
        r1 = bpy.ops.patchdev.setup_paper_workbench(preset="MODEL")
        r2 = bpy.ops.patchdev.setup_paper_workbench(preset="PATCH")
        report["operators"]["setup_paper_workbench"] = {"model": str(r1), "patch": str(r2)}

        # 2. Extract UVs and run live ONNX coarse + fine inference inside Blender
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED")
        bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        uvs = np.zeros((len(bm.verts), 2), dtype=np.float64)
        for face in bm.faces:
            for lp in face.loops:
                uvs[lp.vert.index] = lp[uv_layer].uv[:]
        verts = np.array([v.co for v in bm.verts], dtype=np.float64)
        faces = np.array([[lp.vert.index for lp in f.loops] for f in bm.faces], dtype=np.int64)
        bm.free()

        k_before = _mean_abs_interior_k(obj)
        t0 = time.perf_counter()
        _, fwd_map, inv_idx, grid_mask = sample_uv_inversion(verts, faces, uvs, sample_n=64)
        t_sample = (time.perf_counter() - t0) * 1000.0

        sess_c = ort.InferenceSession(str(c_res), providers=["CPUExecutionProvider"])
        sess_f = ort.InferenceSession(str(f_res), providers=["CPUExecutionProvider"])
        t1 = time.perf_counter()
        g_c = run_onnx_grid_inference(grid_mask, sess_c)
        g_f = run_onnx_grid_inference(g_c, sess_f)
        t_infer = (time.perf_counter() - t1) * 1000.0

        v_opt = deform_quad_to_tri(inv_idx, g_f)

        # Real Blender LATTICE modifier depsgraph deformation -> ONNX test
        bpy.context.scene.patchdev_apply_lattice = True
        lat_obj = next(o for o in bpy.data.objects if o.type == "LATTICE")
        lat_obj.data.points[-1].co_deform.z += 0.35
        bpy.context.view_layer.update()
        deformed_v = _get_deformed_vertices(obj)
        assert float(np.max(np.linalg.norm(deformed_v - verts, axis=1))) > 0.05, "Lattice deformation had no effect"
        g_def = deform_tri_to_quad(fwd_map, deformed_v[faces], 64)
        g_def_opt = run_onnx_grid_inference(run_onnx_grid_inference(g_def, sess_c), sess_f)
        v_def_opt = deform_quad_to_tri(inv_idx, g_def_opt)
        assert v_def_opt.shape == verts.shape
        bpy.context.scene.patchdev_apply_lattice = False
        bpy.context.view_layer.update()

        # Duplicate initial mesh as Reference for post-process Stage 2 interior refinement
        ref_mesh = obj.data.copy()
        ref_obj = bpy.data.objects.new(obj.name + "_ref", ref_mesh)
        bpy.context.collection.objects.link(ref_obj)

        for vi, v in enumerate(obj.data.vertices):
            v.co = v_opt[vi]
        obj.data.update()
        k_after_onnx = _mean_abs_interior_k(obj)

        # 3. Stage 2 Interior Numerical Refinement operator inside Blender
        bpy.context.scene.patchdev_ref_model = ref_obj
        bpy.context.scene.patchdev_opt_model = obj
        bpy.context.scene.patchdev_inter_iters = 60
        r_inter = bpy.ops.patchdev.interior_gauss_opt()
        k_after_post = _mean_abs_interior_k(obj)
        report["operators"]["interior_gauss_opt"] = str(r_inter)

        # Hausdorff heatmap operator
        bpy.context.scene.patchdev_vis_mesh1 = ref_obj
        bpy.context.scene.patchdev_vis_mesh2 = obj
        r_hmap = bpy.ops.patchdev.hausdorff_heatmap()
        report["operators"]["hausdorff_heatmap"] = str(r_hmap)

        report["onnx_live_patch"] = {
            "mesh": patch_path.name,
            "sampling_ms": round(t_sample, 2),
            "onnx_2pass_ms": round(t_infer, 2),
            "K_mean_input": round(k_before, 6),
            "K_mean_after_onnx": round(k_after_onnx, 6),
            "K_mean_after_interior_post": round(k_after_post, 6),
            "reduction_onnx_pct": round((k_before - k_after_onnx) / max(k_before, 1e-12) * 100.0, 2),
            "reduction_total_pct": round((k_before - k_after_post) / max(k_before, 1e-12) * 100.0, 2),
            "drag_cached_update_ok": True,
        }

        # 4. Visualization & Figure operators
        bpy.context.view_layer.objects.active = obj
        bpy.context.scene.patchdev_cyl_mode = "BOUNDARY"
        r_cyl = bpy.ops.patchdev.create_seam_cylinders()
        bpy.context.view_layer.objects.active = obj

        bpy.context.scene.patchdev_vis_sample_n = 32
        r_grid = bpy.ops.patchdev.generate_mask_grid()
        bpy.context.view_layer.objects.active = obj

        r_sph = bpy.ops.patchdev.generate_sample_spheres()
        bpy.context.view_layer.objects.active = obj

        r_gmap = bpy.ops.patchdev.gaussian_heatmap()
        r_blk = bpy.ops.patchdev.color_blocks()
        bpy.ops.object.mode_set(mode="OBJECT")
        r_remesh = bpy.ops.patchdev.boundary_aligned_remesh(iterations=1)
        report["operators"].update({
            "create_seam_cylinders": str(r_cyl),
            "generate_mask_grid": str(r_grid),
            "generate_sample_spheres": str(r_sph),
            "gaussian_heatmap": str(r_gmap),
            "color_blocks": str(r_blk),
            "boundary_aligned_remesh": str(r_remesh),
        })

        # 5. Export Papercraft PDF
        r_pdf = bpy.ops.patchdev.export_papercraft_pdf(filepath=str(pdf_out))
        report["operators"]["export_papercraft_pdf"] = str(r_pdf)
        report["pdf_bytes"] = pdf_out.stat().st_size if pdf_out.exists() else 0
        if pdf_out.exists():
            pdf_out.unlink()

        # 6. Seam & Slit-Boundary operators on real segmented Dog mesh + seams
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

        dog_obj_path = REPO_ROOT / "examples" / "models" / "dog" / "seg_input.obj"
        dog_seams_path = REPO_ROOT / "examples" / "models" / "dog" / "seg_seams.json"
        before_dog = set(bpy.data.objects.keys())
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(dog_obj_path))
        else:
            bpy.ops.import_scene.obj(filepath=str(dog_obj_path))
        dog_obj = next(bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in before_dog and bpy.data.objects[k].type == "MESH")
        bpy.context.view_layer.objects.active = dog_obj
        dog_obj.select_set(True)

        seam_pairs = {tuple(sorted(e)) for e in json.loads(dog_seams_path.read_text(encoding="utf-8"))["seams"]}
        bm_d = bmesh.new()
        bm_d.from_mesh(dog_obj.data)
        for e in bm_d.edges:
            key = (min(e.verts[0].index, e.verts[1].index), max(e.verts[0].index, e.verts[1].index))
            e.seam = key in seam_pairs
        bm_d.to_mesh(dog_obj.data)
        bm_d.free()
        dog_obj.data.update()

        dog_ref = dog_obj.copy()
        dog_ref.data = dog_obj.data.copy()
        dog_ref.name = "dog_ref"
        bpy.context.collection.objects.link(dog_ref)

        dog_dst = dog_obj.copy()
        dog_dst.data = dog_obj.data.copy()
        dog_dst.name = "dog_dst"
        bpy.context.collection.objects.link(dog_dst)
        # Clear seams on dog_dst before testing transfer_seams
        for e in dog_dst.data.edges:
            e.use_seam = False

        bpy.context.scene.patchdev_seam_src = dog_obj
        bpy.context.scene.patchdev_seam_dst = dog_dst
        r_xfer = bpy.ops.patchdev.transfer_seams()

        bpy.context.view_layer.objects.active = dog_obj
        bpy.context.scene.patchdev_ref_model = dog_ref
        bpy.context.scene.patchdev_opt_model = dog_obj
        bpy.context.scene.patchdev_slit_iters = 5
        bpy.context.scene.patchdev_slit_ws = 0.05
        r_slit = bpy.ops.patchdev.slit_boundary_opt()

        bpy.context.view_layer.objects.active = dog_obj
        bpy.context.scene.patchdev_smooth_iters = 1
        bpy.context.scene.patchdev_smooth_factor = 0.2
        r_sm_v = bpy.ops.patchdev.smooth_seam_verts()
        bpy.ops.object.mode_set(mode="OBJECT")

        # Exercise interactive_seg patch UV/sampling worker on one component
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED")
        bpy.ops.object.mode_set(mode="OBJECT")
        bm_uv = bmesh.new()
        bm_uv.from_mesh(dog_obj.data)
        bm_uv.faces.ensure_lookup_table()
        uv_lay = bm_uv.loops.layers.uv.verify()
        first_patch_faces = [f.index for f in list(bm_uv.faces)[:30]]
        f_sub, v_sub, uv_sub, _ = _extract_cut_uv(bm_uv, uv_lay, first_patch_faces)
        _, _, _, g_sub = _process_patch_job(1, v_sub, f_sub, uv_sub)
        bm_uv.free()

        r_split = bpy.ops.patchdev.split_seams()
        r_merge = bpy.ops.patchdev.merge_seams()

        report["operators"].update({
            "transfer_seams": str(r_xfer),
            "slit_boundary_opt": str(r_slit),
            "smooth_seam_verts": str(r_sm_v),
            "split_seams": str(r_split),
            "merge_seams": str(r_merge),
            "interactive_seg_worker": "OK" if g_sub.shape == (64, 64, 4) else "FAIL",
        })

    finally:
        if installed_mod:
            try:
                addon_utils.disable(installed_mod, default_set=True)
            except Exception:
                pass
            if bpy.context.area is not None:
                try:
                    bpy.ops.preferences.addon_remove(module=installed_mod)
                except Exception:
                    pass
            user_addon_dir = Path(bpy.utils.user_resource("SCRIPTS", path="addons")) / "patch_dev_addon"
            if user_addon_dir.exists():
                shutil.rmtree(user_addon_dir, ignore_errors=True)

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
