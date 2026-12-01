"""Batch headless Workbench renderer for the packaged paper `.blend` scenes in `blender_scenes/`.

Run via:
    blender --background --python scripts/figures/render_paper_blends.py -- \
        --res 1024 --output-dir experiments/verified_renders
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCENES_DIR = REPO_ROOT / "blender_scenes"


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Render shots from packaged paper .blend scenes.")
    p.add_argument("--res", type=int, default=1024)
    p.add_argument("--output-dir", default=str(REPO_ROOT / "experiments" / "verified_renders"))
    p.add_argument("--scenes", type=str, default=None, help="Optional comma-separated scene stems to render (e.g. patch,bunny).")
    p.add_argument("--scenes-dir", type=str, default=str(SCENES_DIR), help="Directory containing .blend scene files.")
    return p.parse_args(argv)


def _auto_frame_camera(cam_obj, target_objs: List[bpy.types.Object]) -> None:
    pts: List[Vector] = []
    for obj in target_objs:
        for c in obj.bound_box:
            pts.append(obj.matrix_world @ Vector(c))
    if not pts:
        return
    bmin = Vector((min(v.x for v in pts), min(v.y for v in pts), min(v.z for v in pts)))
    bmax = Vector((max(v.x for v in pts), max(v.y for v in pts), max(v.z for v in pts)))
    center = 0.5 * (bmin + bmax)
    radius = max(0.5 * (bmax - bmin).length, 1e-4)

    cam_obj.data.lens = 35.0
    fov = 2.0 * math.atan(18.0 / cam_obj.data.lens)
    dist = radius / math.sin(fov * 0.5) * 1.15
    direction = (cam_obj.location - center)
    if direction.length < 1e-6:
        direction = Vector((0.35, -0.70, 0.60))
    else:
        direction.normalize()
    cam_obj.location = center + direction * dist
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()


def _configure_freestyle(scene, freestyle_mode: str, res: int) -> None:
    vl = bpy.context.view_layer
    if freestyle_mode == "patch_wire":
        scene.render.use_freestyle = True
        scene.render.line_thickness_mode = "ABSOLUTE"
        scene.render.line_thickness = max(0.45, 0.55 * (res / 1024.0))
        fs = vl.freestyle_settings
        fs.crease_angle = 0.0
        for idx, ls in enumerate(fs.linesets):
            ls.show_render = idx == 0
            if idx == 0:
                ls.select_border = True
                ls.select_contour = True
                ls.select_crease = True
                ls.select_edge_mark = False
                if ls.linestyle:
                    ls.linestyle.thickness = 1.0
    else:
        scene.render.use_freestyle = False


def _render_shot(
    blend_path: Path,
    shot_name: str,
    visible_objs: List[str],
    out_dir: Path,
    res: int,
    color_type: str = "MATERIAL",
    cam_name: Optional[str] = None,
    freestyle_mode: str = "none",
    auto_frame: bool = False,
) -> Optional[Path]:
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.display.shading.color_type = color_type
    _configure_freestyle(scene, freestyle_mode, res)

    if cam_name and cam_name in bpy.data.objects:
        scene.camera = bpy.data.objects[cam_name]
    elif scene.camera is None:
        cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
        if cams:
            scene.camera = cams[0]

    for col in bpy.data.collections:
        col.hide_render = False
        col.hide_viewport = False

    targets: List[bpy.types.Object] = []
    for o in bpy.data.objects:
        if o.type == "MESH":
            show = o.name in visible_objs
            o.hide_render = not show
            o.hide_viewport = not show
            if show:
                if o.name not in scene.collection.objects:
                    scene.collection.objects.link(o)
                targets.append(o)

    if auto_frame and scene.camera is not None and targets:
        _auto_frame_camera(scene.camera, targets)

    out_png = out_dir / f"{shot_name}.png"
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)

    if out_png.exists():
        with Image.open(str(out_png)) as im:
            rgba = im.convert("RGBA")
            bb = rgba.split()[-1].getbbox()
            if bb is not None:
                crop_path = out_dir / f"{shot_name}_cropped.png"
                rgba.crop(bb).save(str(crop_path))
                return crop_path
    return out_png if out_png.exists() else None


def _build_contact_sheet(shots: List[Tuple[str, Path]], out_path: Path, cols: int = 4) -> None:
    if not shots:
        return
    cell = 360
    pad = 24
    rows = (len(shots) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + pad)), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, png_p) in enumerate(shots):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * (cell + pad)
        with Image.open(str(png_p)) as im:
            rgba = im.convert("RGBA")
            rgba.thumbnail((cell - 20, cell - 20), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            comp = Image.alpha_composite(bg, rgba).convert("RGB")
            px = x0 + (cell - comp.width) // 2
            py = y0 + (cell - comp.height) // 2
            sheet.paste(comp, (px, py))
        draw.text((x0 + 10, y0 + cell + 2), label, fill=(20, 20, 20))
    sheet.save(str(out_path))


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = Path(args.scenes_dir)
    scene_filter = {s.strip().lower() for s in args.scenes.split(",") if s.strip()} if args.scenes else None

    # (blend_path, shot_name, visible_objs, color_type, cam_name, freestyle_mode, auto_frame)
    plan: List[Tuple[Path, str, List[str], str, Optional[str], str, bool]] = [
        (scenes_dir / "bunny.blend", "bunny_ours_final", ["6-merge-opt", "6-merge-opt_SeamCylinders"], "MATERIAL", "摄像机", "none", False),
        (scenes_dir / "bunny.blend", "bunny_zhao2023", ["x-bunny_zhao2023", "x-bunny_zhao2023_SeamCylinders"], "MATERIAL", "摄像机", "none", False),
        (scenes_dir / "dog.blend", "dog_ours_final", ["7merge_opt", "7merge_opt_SeamCylinders"], "MATERIAL", None, "none", False),
        (scenes_dir / "dog.blend", "dog_zhao2023", ["x-dog_zhao2023", "x-dog_zhao2023_SeamCylinders"], "MATERIAL", None, "none", False),
        (scenes_dir / "kitten.blend", "kitten_ours_final", ["7-merge-opt.001", "7-merge-opt.001_SeamCylinders"], "MATERIAL", None, "none", False),
        (scenes_dir / "kitten.blend", "kitten_zhao2023", ["x_Kitten_zhao2023", "x_Kitten_zhao2023_SeamCylinders"], "MATERIAL", None, "none", False),
        (scenes_dir / "patch.blend", "patch_fig2_input", ["1-ori_tri.002"], "MATERIAL", "specific_this_摄像机", "patch_wire", False),
        (scenes_dir / "patch.blend", "patch_fig2_grid_opt", ["3-opt_uv_grid.003"], "MATERIAL", "specific_this_摄像机", "patch_wire", False),
        (scenes_dir / "patch.blend", "patch_fig2_out", ["4-opt_tri.003"], "MATERIAL", "specific_this_摄像机", "patch_wire", False),
        (scenes_dir / "patch.blend", "patch_fig19_grid64", ["ori_64_uvgrid"], "MATERIAL", "specific_this_摄像机", "patch_wire", False),
        (scenes_dir / "patch_noise.blend", "patch_hole_chi_opt", ["CHI_hole_opt"], "MATERIAL", "main_patch-摄像机", "patch_wire", True),
        (scenes_dir / "patch_noise.blend", "patch_noise2_opt", ["noise-2%-0.843%_opt"], "MATERIAL", "摄像机.010", "patch_wire", True),
        (scenes_dir / "tri_drag.blend", "drag_stage0_opt", ["4-opt_tri"], "MATERIAL", None, "none", False),
        (scenes_dir / "tri_drag.blend", "drag_stage4_opt", ["4-opt_tri.005"], "MATERIAL", None, "none", True),
        (scenes_dir / "interactive_cut_bunny.blend", "cut_1seg_opt", ["1-seg_opt", "1-seg_opt_SeamCylinders"], "MATERIAL", None, "none", False),
        (scenes_dir / "interactive_cut_bunny.blend", "cut_5seg_opt", ["5_seg_opt", "5_seg_opt_SeamCylinders"], "MATERIAL", None, "none", False),
    ]

    if scene_filter is not None:
        plan = [item for item in plan if item[0].stem.lower() in scene_filter]
        if not plan:
            raise ValueError(f"No shots matched --scenes={args.scenes}")

    for blend_p, *_ in plan:
        if not blend_p.is_file():
            raise FileNotFoundError(
                f"Missing Blender scene: {blend_p}. Run `python scripts/download_assets.py --blender-scenes` (or `--mirror`) first."
            )

    rendered: List[Tuple[str, Path]] = []
    for blend_p, shot_name, objs, cmode, cam, fs_mode, af in plan:
        res_p = _render_shot(
            blend_p, shot_name, objs, out_dir, args.res,
            color_type=cmode, cam_name=cam, freestyle_mode=fs_mode, auto_frame=af,
        )
        if res_p is not None:
            rendered.append((shot_name, res_p))
            print(f"[RENDERED] {shot_name} -> {res_p.name}")

    sheet_p = out_dir / "blend_renders_overview.png"
    _build_contact_sheet(rendered, sheet_p, cols=4)
    print(f"Saved {len(rendered)} Blender shots & overview sheet -> {sheet_p}")


if __name__ == "__main__":
    main()
