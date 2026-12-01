"""Headless Blender Workbench renderer matching paper .blend scene configs (Section 4 & 渲染说明.txt).

Usage (Blender 3.x / 4.x / 5.x):
    blender --background --python scripts/figures/blender_render_scene.py -- \
        --input examples/patches/patch_simplif.obj \
        --output outputs/patch_render.png \
        --preset patch \
        --res 3000 \
        --add-seam-cylinders
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender Workbench paper renderer.")
    parser.add_argument("--input", required=True, help="Input .obj or .ply file")
    parser.add_argument("--output", required=True, help="Output RGBA .png file")
    parser.add_argument("--preset", choices=["model", "patch"], default="patch", help="Paper color management preset")
    parser.add_argument("--color-mode", choices=["MATERIAL", "VERTEX"], default="MATERIAL")
    parser.add_argument("--studio-light", default="paint.sl", help="paint.sl (default) or outdoor.sl")
    parser.add_argument("--res", type=int, default=3000, help="Square render resolution")
    parser.add_argument("--lens", type=float, default=None, help="Camera focal length (mm)")
    parser.add_argument("--azim", type=float, default=-58.0, help="Camera azimuth angle (deg)")
    parser.add_argument("--elev", type=float, default=24.0, help="Camera elevation angle (deg)")
    parser.add_argument("--add-seam-cylinders", action="store_true", help="Add black tubes along seam/boundary edges")
    parser.add_argument("--cylinder-diameter", type=float, default=0.015)
    parser.add_argument("--autocrop", action="store_true", help="Crop output RGBA to tight non-transparent bbox")
    return parser.parse_args(argv)


def _clear_scene() -> None:
    import bpy

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def _import_mesh(path: Path):
    import bpy

    ext = path.suffix.lower()
    before = set(bpy.data.objects.keys())
    if ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=str(path))
        else:
            bpy.ops.import_mesh.ply(filepath=str(path))
    else:
        raise ValueError(f"Unsupported mesh extension: {ext}")

    added = [bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in before]
    meshes = [o for o in added if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh imported from {path}")
    return meshes[0]


def _setup_workbench(preset: str, color_mode: str, studio_light: str, res: int) -> None:
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.display.render_aa = "FXAA"
    sh = scene.display.shading
    sh.light = "STUDIO"
    try:
        sh.studio_light = studio_light
    except Exception:
        pass
    sh.color_type = color_mode
    sh.show_specular_highlight = True
    sh.show_shadows = False
    sh.show_cavity = False

    vs = scene.view_settings
    target_vt = "Filmic" if preset == "model" else "Standard"
    target_looks = (
        ["High Contrast", "Filmic - High Contrast", "None"]
        if preset == "model"
        else ["Medium High Contrast", "Filmic - Medium High Contrast", "None"]
    )
    try:
        vs.view_transform = target_vt
    except Exception:
        pass
    for lk in target_looks:
        try:
            vs.look = lk
            break
        except Exception:
            continue
    vs.exposure = 0.0
    vs.gamma = 1.0


def _assign_pastel_material(obj) -> None:
    import bpy

    mat = bpy.data.materials.get("PatchDev_Block") or bpy.data.materials.new("PatchDev_Block")
    # Linear approximation of pastel blue #7FABD1 used in patch.blend (0.212, 0.407, 0.638)
    mat.diffuse_color = (0.212, 0.407, 0.638, 1.0)
    mat.metallic = 0.3
    mat.roughness = 0.1
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _add_seam_cylinders(obj, diameter: float) -> None:
    import bpy
    import bmesh
    from mathutils import Matrix

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    bm_cyl = bmesh.new()
    for e in bm.edges:
        if e.seam or e.is_boundary:
            p1 = obj.matrix_world @ e.verts[0].co
            p2 = obj.matrix_world @ e.verts[1].co
            vec = p2 - p1
            length = vec.length
            if length < 1e-8:
                continue
            rot = vec.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            trans = Matrix.Translation((p1 + p2) * 0.5)
            bmesh.ops.create_cone(
                bm_cyl,
                cap_ends=True,
                segments=8,
                radius1=diameter * 0.5,
                radius2=diameter * 0.5,
                depth=length,
                matrix=trans @ rot,
            )
    bm.free()

    mesh = bpy.data.meshes.new(obj.name + "_SeamCylinders")
    bm_cyl.to_mesh(mesh)
    bm_cyl.free()
    cyl_obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(cyl_obj)
    mat = bpy.data.materials.get("Black_seam_edge") or bpy.data.materials.new("Black_seam_edge")
    mat.diffuse_color = (0.0, 0.0, 0.0, 1.0)
    cyl_obj.data.materials.append(mat)


def _frame_camera(obj, preset: str, lens_override: float | None, azim_deg: float, elev_deg: float) -> None:
    import bpy
    from mathutils import Vector

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    bmin = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    bmax = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = 0.5 * (bmin + bmax)
    radius = max(0.5 * (bmax - bmin).length, 1e-3)

    lens = lens_override if lens_override is not None else (24.0 if preset == "model" else 31.0)
    fov = 2.0 * math.atan(18.0 / lens)
    dist = radius / math.sin(fov * 0.5) * 1.15

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    offset = Vector((
        dist * math.cos(el) * math.cos(az),
        dist * math.cos(el) * math.sin(az),
        dist * math.sin(el),
    ))

    cam_data = bpy.data.cameras.new("PaperCam")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("PaperCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = center + offset
    direction = center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj


def main() -> None:
    import bpy

    args = parse_args()
    in_path = Path(args.input).resolve()
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _clear_scene()
    obj = _import_mesh(in_path)
    _setup_workbench(args.preset, args.color_mode, args.studio_light, args.res)
    if args.color_mode == "MATERIAL":
        _assign_pastel_material(obj)
    if args.add_seam_cylinders:
        _add_seam_cylinders(obj, args.cylinder_diameter)
    _frame_camera(obj, args.preset, args.lens, args.azim, args.elev)

    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)

    if args.autocrop:
        from PIL import Image

        im = Image.open(str(out_path)).convert("RGBA")
        bb = im.split()[-1].getbbox()
        if bb is not None:
            im.crop(bb).save(str(out_path))
    print(f"Rendered {in_path.name} -> {out_path}")


if __name__ == "__main__":
    main()
