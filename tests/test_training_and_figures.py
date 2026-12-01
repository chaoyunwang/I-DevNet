"""Unit tests for Bezier surface generation, curriculum configs, render utilities, and Blender scripts."""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "figures"))

from patch_dev.config import load_config
from patch_dev.dataset.bezier_surface import (
    bezier_grid_to_trimesh_arrays,
    discrete_grid_gaussian_stats,
    edge_length_variance,
    generate_single_bezier_patch,
)
from patch_dev.dataset.generator import inspect_dataset_dir
from render_utils import auto_crop_rgba_folder, save_gaussian_colorbar, save_hausdorff_colorbar


class TestTrainingAndFigures(unittest.TestCase):
    def test_generate_single_bezier_patch(self):
        rng = np.random.default_rng(42)
        grid, stats = generate_single_bezier_patch(grid_size=64, rng=rng)
        self.assertEqual(grid.shape, (64, 64, 3))
        self.assertTrue(np.all(np.isfinite(grid)))
        self.assertLessEqual(float(np.max(np.linalg.norm(grid, axis=-1))), 1.0 + 1e-4)
        self.assertLessEqual(edge_length_variance(grid), 0.5)
        k_pos, k_neg, k_abs = discrete_grid_gaussian_stats(grid)
        self.assertLessEqual(k_abs, 15000.0)
        self.assertGreaterEqual(k_pos, -1e-6)
        self.assertLessEqual(k_neg, 1e-6)

        verts, faces = bezier_grid_to_trimesh_arrays(grid)
        self.assertEqual(len(verts), 64 * 64)
        self.assertEqual(len(faces), 63 * 63 * 2)

    def test_inspect_example_dataset(self):
        info = inspect_dataset_dir(REPO_ROOT / "examples" / "grid_samples", min_mask_pixels=1000)
        splits = info["splits"]
        self.assertIn("train", splits)
        self.assertIn("test", splits)
        self.assertGreaterEqual(splits["train"]["total"], 1)
        self.assertGreaterEqual(splits["test"]["total"], 1)

    def test_stage_configs_load(self):
        expected = [
            "train_stage0_pretrain.yaml",
            "train_stage1_mae.yaml",
            "train_stage2_local.yaml",
            "train_stage5_coarse_angle.yaml",
            "train_stage6_fine_opt2.yaml",
        ]
        for fname in expected:
            cfg = load_config(REPO_ROOT / "configs" / fname)
            self.assertIn("loss", cfg)
            self.assertIn("lr", cfg)
            self.assertIn("num_epochs", cfg)

    def test_colorbars_and_union_autocrop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            p1 = save_hausdorff_colorbar(tmp / "cb_h.png")
            p2 = save_gaussian_colorbar(tmp / "cb_g.png")
            self.assertTrue(p1.exists() and p1.stat().st_size > 100)
            self.assertTrue(p2.exists() and p2.stat().st_size > 100)

            crop_dir = tmp / "rgba"
            crop_dir.mkdir()
            # Image 1 occupies [10..30, 10..30]; Image 2 occupies [20..50, 15..45]
            a1 = np.zeros((64, 64, 4), dtype=np.uint8)
            a1[10:30, 10:30] = [255, 0, 0, 255]
            a2 = np.zeros((64, 64, 4), dtype=np.uint8)
            a2[15:45, 20:50] = [0, 0, 255, 255]
            Image.fromarray(a1, "RGBA").save(crop_dir / "a.png")
            Image.fromarray(a2, "RGBA").save(crop_dir / "b.png")

            bbox, out_files = auto_crop_rgba_folder(crop_dir)
            self.assertEqual(bbox, (10, 10, 50, 45))
            self.assertEqual(len(out_files), 2)
            for out_p in out_files:
                with Image.open(out_p) as im:
                    self.assertEqual(im.size, (40, 35))

    def test_blender_python_scripts_ast_valid(self):
        targets = [
            REPO_ROOT / "blender_addons" / "patch_dev_addon" / "op_visualization.py",
            REPO_ROOT / "scripts" / "figures" / "blender_render_scene.py",
        ]
        for path in targets:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))

    def test_blender_scenes_and_compat_helper(self):
        scenes_dir = REPO_ROOT / "blender_scenes"
        self.assertTrue((scenes_dir / "RENDER_NOTES.txt").exists())
        self.assertTrue((scenes_dir / "README.md").exists())

        # Large .blend Studio scenes are distributed via Cloud Drive; verify all 8 when present
        if any(scenes_dir.glob("*.blend")):
            expected_blends = [
                "bunny.blend",
                "dog.blend",
                "kitten.blend",
                "patch.blend",
                "patch_noise.blend",
                "tri_drag.blend",
                "interactive_cut_bunny.blend",
                "model_video.blend",
            ]
            for bname in expected_blends:
                self.assertTrue((scenes_dir / bname).exists(), msg=f"Missing {bname}")
            for m in ("bunny", "dog", "kitten"):
                tex_dir = scenes_dir / "textures" / m
                self.assertTrue(tex_dir.is_dir() and any(tex_dir.glob("*.png")), msg=f"Missing textures for {m}")

        sys.path.insert(0, str(REPO_ROOT / "blender_addons" / "patch_dev_addon"))
        import compat  # noqa: E402

        rgb = compat.hex_to_rgb("#8CC3DA")
        self.assertEqual(len(rgb), 3)
        self.assertAlmostEqual(rgb[0], 0x8C / 255.0, places=5)
        self.assertAlmostEqual(rgb[1], 0xC3 / 255.0, places=5)
        self.assertAlmostEqual(rgb[2], 0xDA / 255.0, places=5)


if __name__ == "__main__":
    unittest.main()
