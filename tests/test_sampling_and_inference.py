"""Tests for pure-SciPy LSCM UV, bidirectional grid sampling, and neural patch optimization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology, split_mesh_by_seams
from patch_dev.geometry.sampling import build_uv_grid_mapping, inverse_sample_to_mesh
from patch_dev.geometry.uv import parameterize_patch
from patch_dev.inference.optimizer import PatchDevelopableOptimizer


class TestSamplingAndInference(unittest.TestCase):
    def test_lscm_and_sampling_roundtrip_including_hole(self) -> None:
        for fname in ("patch_811v.obj", "cad_patch.obj", "cad_hole.obj"):
            mesh = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / fname)
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            uv = parameterize_patch(verts, faces, method="lscm")
            self.assertEqual(uv.shape, (len(verts), 2))
            self.assertTrue(np.all(np.isfinite(uv)))

            grid, mapping = build_uv_grid_mapping(verts, faces, uv, sample_n=64)
            recon = inverse_sample_to_mesh(mapping, grid)
            haus = compute_hausdorff_metrics(verts, recon, weld_vertices=False)
            self.assertLess(haus["d_Ha"], 0.25, msg=f"High sampling roundtrip error on {fname}: {haus['d_Ha']:.4f}%")

    def test_neural_patch_optimization_and_cached_deform(self) -> None:
        opt = PatchDevelopableOptimizer()
        for fname in ("patch_811v.obj", "cad_patch.obj"):
            mesh = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / fname)
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            dev_in = compute_developability_metrics(verts, faces)
            res = opt.optimize_patch(verts, faces, opt_iters=2)
            verts_opt = res["vertices_opt"]
            dev_out = compute_developability_metrics(verts_opt, faces)
            haus = compute_hausdorff_metrics(verts, verts_opt, weld_vertices=False)

            self.assertLess(dev_out["K_mean"], dev_in["K_mean"] * 0.5, msg=f"Expected >50% K_mean reduction on {fname}")
            self.assertLess(haus["d_Ha"], 3.0)

        # Verify real-time cached drag deformation update
        deformed = verts.copy()
        deformed[:, 2] += 0.1 * np.sin(deformed[:, 0])
        verts_drag_opt = opt.update_deformed_patch(res["mapping"], deformed, faces, opt_iters=2)
        self.assertEqual(verts_drag_opt.shape, deformed.shape)
        self.assertTrue(np.all(np.isfinite(verts_drag_opt)))

    def test_split_mesh_by_seams_internal_slit_opens_disk(self) -> None:
        """An open cylinder (chi=0) cut along one vertical seam opens into a disk (chi=1)."""
        n_theta, n_z = 8, 4
        angles = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
        zs = np.linspace(0.0, 1.0, n_z)
        verts = np.array([[np.cos(a), np.sin(a), z] for z in zs for a in angles], dtype=np.float64)
        faces = []
        for iz in range(n_z - 1):
            for it in range(n_theta):
                it_n = (it + 1) % n_theta
                a = iz * n_theta + it
                b = iz * n_theta + it_n
                c = (iz + 1) * n_theta + it_n
                d = (iz + 1) * n_theta + it
                faces.append([a, b, c])
                faces.append([a, c, d])
        faces_arr = np.asarray(faces, dtype=np.int64)
        slit_seams = [(iz * n_theta, (iz + 1) * n_theta) for iz in range(n_z - 1)]

        parts = split_mesh_by_seams(verts, faces_arr, seam_edges=slit_seams)
        self.assertEqual(len(parts), 1)
        pv, pf = parts[0]["vertices"], parts[0]["faces"]
        edges = set()
        for tri in pf:
            for k in range(3):
                u, v = int(tri[k]), int(tri[(k + 1) % 3])
                edges.add((u, v) if u < v else (v, u))
        euler_chi = len(pv) - len(edges) + len(pf)
        self.assertEqual(euler_chi, 1)
        self.assertEqual(len(pv), (n_theta + 1) * n_z)


if __name__ == "__main__":
    unittest.main()
