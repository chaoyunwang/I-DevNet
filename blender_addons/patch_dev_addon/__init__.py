"""Unified Blender Addon Suite for Interactive Developable Surface Design (CAD 2025)."""

bl_info = {
    "name": "PatchDev: Interactive Developable Surface Design",
    "author": "Chaoyun Wang, Jianlei Wang, Chengcheng Tang, Nanning Zheng, Caigui Jiang",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N-Panel) > PatchDev",
    "description": "Real-time drag-and-drop design, interactive piecewise optimization, post-processing, curvature/Hausdorff visualization, and papercraft PDF export.",
    "category": "Mesh",
}

from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

import bpy
from bpy.props import BoolProperty, StringProperty

from . import (
    op_drag_design,
    op_interactive_seg,
    op_papercraft_pdf,
    op_postprocess,
    op_visualization,
)
from .compat import get_addon_prefs

HF_WEIGHTS_BASE = "https://huggingface.co/Chao-Yun/I-DevNet/resolve/main"
HF_MIRROR_WEIGHTS_BASE = "https://hf-mirror.com/Chao-Yun/I-DevNet/resolve/main"
PIP_PACKAGE_NAMES = {"PIL": "pillow"}


def _default_checkpoint_path(filename: str) -> str:
    addon_dir = Path(__file__).resolve().parent
    # Works when run from repo `blender_addons/patch_dev_addon/` or installed alongside `checkpoints/`
    for base in (addon_dir.parent.parent, addon_dir):
        cand = base / "checkpoints" / filename
        if cand.exists():
            return str(cand)
    return str(addon_dir / "checkpoints" / filename)


class PatchDevPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    coarse_model_path: StringProperty(
        name="Coarse ONNX Model",
        description="Path to coarse_model.onnx (Stage 1 neural network)",
        subtype="FILE_PATH",
        default=_default_checkpoint_path("coarse_model.onnx"),
    )
    fine_model_path: StringProperty(
        name="Fine ONNX Model",
        description="Path to fine_model.onnx (Stage 2 neural refinement network)",
        subtype="FILE_PATH",
        default=_default_checkpoint_path("fine_model.onnx"),
    )

    def draw(self, context):
        layout = self.layout
        c_ok = Path(bpy.path.abspath(self.coarse_model_path)).is_file()
        f_ok = Path(bpy.path.abspath(self.fine_model_path)).is_file()

        box = layout.box()
        box.label(text=f"ONNX Models Status: Coarse {'[OK]' if c_ok else '[Missing]'} | Fine {'[OK]' if f_ok else '[Missing]'}")
        box.prop(self, "coarse_model_path")
        box.prop(self, "fine_model_path")
        row_dl = box.row(align=True)
        row_dl.operator("patchdev.download_onnx_models", text="Download ONNX (HF Hub)", icon="IMPORT").use_mirror = False
        row_dl.operator("patchdev.download_onnx_models", text="Download via Mirror", icon="URL").use_mirror = True

        row_dep = layout.row(align=True)
        row_dep.operator("patchdev.check_dependencies", text="Check Dependencies", icon="PLUGIN").install_missing = False
        row_dep.operator("patchdev.check_dependencies", text="Install Missing Dependencies", icon="PACKAGE").install_missing = True


class PATCHDEV_OT_DownloadOnnxModels(bpy.types.Operator):
    """Download pretrained coarse_model.onnx & fine_model.onnx from Hugging Face Hub"""

    bl_idname = "patchdev.download_onnx_models"
    bl_label = "Download Pretrained ONNX Models"

    use_mirror: BoolProperty(default=False)

    def execute(self, context):
        base_url = HF_MIRROR_WEIGHTS_BASE if self.use_mirror else HF_WEIGHTS_BASE
        ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        downloaded = {}
        for fname in ("coarse_model.onnx", "fine_model.onnx"):
            dest = ckpt_dir / fname
            tmp = dest.with_suffix(".onnx.part")
            url = f"{base_url}/{fname}"
            try:
                with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                tmp.replace(dest)
                downloaded[fname] = dest
            except Exception as exc:
                if tmp.exists():
                    tmp.unlink()
                self.report({"ERROR"}, f"Failed downloading {fname}: {exc}")
                return {"CANCELLED"}

        prefs = get_addon_prefs(context)
        if prefs is not None:
            prefs.coarse_model_path = str(downloaded["coarse_model.onnx"])
            prefs.fine_model_path = str(downloaded["fine_model.onnx"])
        self.report({"INFO"}, f"Downloaded ONNX weights into {ckpt_dir}")
        return {"FINISHED"}


class PATCHDEV_OT_CheckDependencies(bpy.types.Operator):
    """Check (and optionally install) Python dependencies inside Blender's Python"""

    bl_idname = "patchdev.check_dependencies"
    bl_label = "Check Python Dependencies"

    install_missing: BoolProperty(default=False)

    def execute(self, context):
        required = ["numpy", "scipy", "onnxruntime", "PIL"]
        optional = ["joblib", "matplotlib", "rtree", "rectpack", "shapely"]
        missing_req = []
        for mod in required:
            try:
                __import__(mod)
            except ImportError:
                missing_req.append(mod)

        missing_opt = []
        for mod in optional:
            try:
                __import__(mod)
            except ImportError:
                missing_opt.append(mod)

        if self.install_missing and (missing_req or missing_opt):
            pkgs = [PIP_PACKAGE_NAMES.get(p, p) for p in (missing_req + missing_opt)]
            subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])
            self.report({"INFO"}, f"Installed: {', '.join(pkgs)}")
        elif missing_req:
            self.report({"WARNING"}, f"Missing required: {', '.join(missing_req)} (optional: {', '.join(missing_opt)})")
        else:
            self.report({"INFO"}, f"All required packages ready! Optional missing: {missing_opt or 'None'}")
        return {"FINISHED"}


_MODULES = (
    op_drag_design,
    op_interactive_seg,
    op_postprocess,
    op_visualization,
    op_papercraft_pdf,
)


def register():
    bpy.utils.register_class(PatchDevPreferences)
    bpy.utils.register_class(PATCHDEV_OT_DownloadOnnxModels)
    bpy.utils.register_class(PATCHDEV_OT_CheckDependencies)
    for mod in _MODULES:
        mod.register()


def unregister():
    for mod in reversed(_MODULES):
        mod.unregister()
    bpy.utils.unregister_class(PATCHDEV_OT_CheckDependencies)
    bpy.utils.unregister_class(PATCHDEV_OT_DownloadOnnxModels)
    bpy.utils.unregister_class(PatchDevPreferences)


if __name__ == "__main__":
    register()
