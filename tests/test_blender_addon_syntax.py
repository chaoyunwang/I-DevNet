"""Syntax and cleanliness checks across src/, scripts/, and blender_addons/."""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCodeCleanlinessAndBlenderSyntax(unittest.TestCase):
    def test_all_python_files_compile_without_hardcoded_paths(self) -> None:
        targets = []
        for sub in ("src", "scripts", "blender_addons", "tests"):
            targets.extend(sorted((REPO_ROOT / sub).rglob("*.py")))

        self.assertGreater(len(targets), 20)
        for py_file in targets:
            src = py_file.read_text(encoding="utf-8")
            ast.parse(src, filename=str(py_file))
            py_compile.compile(str(py_file), doraise=True)
            if py_file.name != "test_blender_addon_syntax.py":
                self.assertNotIn("E:\\code\\", src, msg=f"Hardcoded prototype path found in {py_file}")
                self.assertNotIn("E:/code/", src, msg=f"Hardcoded prototype path found in {py_file}")

    def test_release_hygiene_no_private_paths_or_backup_blends(self) -> None:
        forbidden = [
            "10.181.",
            "/home/cy/",
            "E:\\电脑文件",
            "F:\\autodl_",
            "D:\\blender",
        ]
        scan_files = [REPO_ROOT / "README.md"]
        for sub in ("docs", "src", "scripts", "configs", "blender_addons", "blender_scenes"):
            for ext in ("*.py", "*.md", "*.yaml"):
                scan_files.extend(sorted((REPO_ROOT / sub).rglob(ext)))

        for fp in scan_files:
            txt = fp.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, txt, msg=f"Forbidden private/local token '{tok}' in {fp}")

        backups = list((REPO_ROOT / "blender_scenes").glob("*.blend1"))
        self.assertEqual(backups, [], msg=f"Backup .blend1 files present: {backups}")

    def test_download_assets_cli_list_and_dry_run(self) -> None:
        script = REPO_ROOT / "scripts" / "download_assets.py"
        expected_archives = (
            "datasets_real_sample_subset.tar.gz",
            "datasets_block_data.tar.gz",
            "input_block.zip",
            "combine_sample_bezier_training0227.zip",
            "blender_scenes.tar.gz",
            "figure_sources.tar.gz",
            "patch_dev_addon_v1.0.0_with_onnx.zip",
            "media_4k_videos.tar",
            "presentation_ppts.tar",
        )
        res_list = subprocess.run(
            [sys.executable, str(script), "--list"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        for archive in expected_archives:
            self.assertIn(archive, res_list.stdout)

        res_dry = subprocess.run(
            [sys.executable, str(script), "--all", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        for archive in expected_archives:
            self.assertIn(archive, res_dry.stdout)

    def test_package_blender_addon_clean_zip(self) -> None:
        script = REPO_ROOT / "scripts" / "package_blender_addon.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            zip_light = tmp_dir / "patch_dev_addon_light.zip"
            subprocess.run(
                [sys.executable, str(script), "--output", str(zip_light)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            with zipfile.ZipFile(zip_light, "r") as zf:
                names = zf.namelist()
            self.assertIn("patch_dev_addon/__init__.py", names)
            self.assertIn("patch_dev_addon/compat.py", names)
            self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in names))

            zip_bundle = tmp_dir / "patch_dev_addon_onnx.zip"
            subprocess.run(
                [sys.executable, str(script), "--include-onnx", "--output", str(zip_bundle)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            with zipfile.ZipFile(zip_bundle, "r") as zf:
                bundle_names = zf.namelist()
            self.assertIn("patch_dev_addon/checkpoints/coarse_model.onnx", bundle_names)
            self.assertIn("patch_dev_addon/checkpoints/fine_model.onnx", bundle_names)
            self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in bundle_names))

    def test_addon_compat_get_addon_prefs_and_hex(self) -> None:
        compat_path = REPO_ROOT / "blender_addons" / "patch_dev_addon" / "compat.py"
        spec = importlib.util.spec_from_file_location("patch_dev_addon_compat_standalone", str(compat_path))
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        compat = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compat)

        prefs_legacy = object()
        ctx_legacy = SimpleNamespace(preferences=SimpleNamespace(addons={"patch_dev_addon": SimpleNamespace(preferences=prefs_legacy)}))
        self.assertIs(compat.get_addon_prefs(ctx_legacy), prefs_legacy)

        prefs_ext = object()
        ctx_ext = SimpleNamespace(
            preferences=SimpleNamespace(addons={"bl_ext.user_default.patch_dev_addon": SimpleNamespace(preferences=prefs_ext)})
        )
        self.assertIs(compat.get_addon_prefs(ctx_ext), prefs_ext)
        self.assertIsNone(compat.get_addon_prefs(None))

        r, g, b = compat.hex_to_rgb("#336699")
        self.assertAlmostEqual(r, 0x33 / 255.0, places=6)
        self.assertAlmostEqual(g, 0x66 / 255.0, places=6)
        self.assertAlmostEqual(b, 0x99 / 255.0, places=6)

    def test_documentation_consistency_and_no_broken_links(self) -> None:
        training_doc = (REPO_ROOT / "docs" / "TRAINING_AND_DATA.md").read_text(encoding="utf-8")
        self.assertIn("nb=4", training_doc)
        self.assertNotIn("nb=2", training_doc)

        figures_doc = (REPO_ROOT / "docs" / "FIGURES_GUIDE.md").read_text(encoding="utf-8")
        self.assertNotIn("../figure_sources/", figures_doc)
        self.assertNotIn("../experiments/verified_renders/", figures_doc)
        self.assertIn("scripts/download_assets.py --blender-scenes --figure-sources", figures_doc)

        examples_doc = (REPO_ROOT / "examples" / "README.md").read_text(encoding="utf-8")
        self.assertIn("paper_patches/", examples_doc)
        self.assertIn("29,909", examples_doc)


if __name__ == "__main__":
    unittest.main()
