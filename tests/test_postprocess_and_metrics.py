"""Tests for analytical-gradient post-processing, Table 1 metrics, and papercraft PDF."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from scipy.optimize import check_grad
from scipy.spatial import cKDTree

from patch_dev.evaluation.metrics import compute_developability_metrics, evaluate_mesh_pair
from patch_dev.fabrication.papercraft import export_papercraft_pdf
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from patch_dev.postprocess.interior_opt import _build_interior_problem, optimize_patch_interior
from patch_dev.postprocess.slit_boundary import angle_deficit_loss_and_grad, optimize_slit_boundary


class TestPostprocessAndMetrics(unittest.TestCase):
    def test_analytical_gradient_matches_finite_difference(self) -> None:
        mesh = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / "patch_239v.obj")
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        from patch_dev.geometry.mesh_utils import identify_boundary_vertices

        bnd = set(int(v) for v in identify_boundary_vertices(faces))
        inter = sorted(v for v in range(len(verts)) if v not in bnd)
        tri_arr, max_t, fixed = _build_interior_problem(faces, inter, inter)
        x0 = verts[inter].ravel()
        fix_pos = verts[fixed]

        def f(x):
            val, _, _ = angle_deficit_loss_and_grad(x.reshape(-1, 3), fix_pos, tri_arr, max_t)
            return val

        def g(x):
            _, grad, _ = angle_deficit_loss_and_grad(x.reshape(-1, 3), fix_pos, tri_arr, max_t)
            return grad.ravel()

        err = check_grad(f, g, x0, epsilon=1e-7)
        grad_norm = np.linalg.norm(g(x0))
        rel_err = err / max(grad_norm, 1e-12)
        self.assertLess(rel_err, 1e-4, msg=f"Analytical gradient mismatch: rel_err={rel_err}")

    def test_stage2_interior_opt_converges_on_neural_patch(self) -> None:
        mesh = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / "patch_239v.obj")
        mesh.fix_normals()
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)

        opt = PatchDevelopableOptimizer()
        neural = opt.optimize_patch(verts, faces, opt_iters=2)["vertices_opt"]
        pp = optimize_patch_interior(
            patch_vertices=neural,
            patch_faces=faces,
            ref_kdtree=cKDTree(verts),
            ref_vertices=verts,
            ref_normals=normals,
            kappa_th=5e-4,
            max_epochs=30,
        )
        self.assertLess(pp["angle_max_after"], 5e-4)
        dev = compute_developability_metrics(pp["vertices"], pp["faces"])
        self.assertLess(dev["K_max"], 5e-4)

    def test_stage1_slit_boundary_reduces_1ring_loss(self) -> None:
        # Synthetic folded grid with a center slit seam
        xs, ys = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
        zs = 0.25 * (xs ** 2 + ys ** 2)
        verts = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
        faces = []
        for r in range(6):
            for c in range(6):
                a = r * 7 + c
                b = a + 1
                d = a + 7
                e = d + 1
                faces.append([a, b, e])
                faces.append([a, e, d])
        faces = np.asarray(faces, dtype=np.int64)
        seam_edges = [(r * 7 + 3, (r + 1) * 7 + 3) for r in range(6)]
        normals = np.tile([0.0, 0.0, 1.0], (len(verts), 1))

        res = optimize_slit_boundary(verts, faces, seam_edges, verts, normals, w_d=1.0, w_p=0.01, w_s=0.01, maxiter=25)
        self.assertLess(res["slit_1ring_loss_after"], res["slit_1ring_loss_before"])

    def test_table1_benchmarks_and_papercraft_pdf(self) -> None:
        m_dir = REPO_ROOT / "examples" / "models"
        bunny = evaluate_mesh_pair(m_dir / "bunny" / "input.obj", m_dir / "bunny" / "ours_final.obj")
        dog = evaluate_mesh_pair(m_dir / "dog" / "input.obj", m_dir / "dog" / "ours_final.obj")
        kitten = evaluate_mesh_pair(m_dir / "kitten" / "input.obj", m_dir / "kitten" / "ours_final.obj")

        self.assertEqual(bunny["N_P"], 6)
        self.assertEqual(dog["N_P"], 10)
        self.assertEqual(kitten["N_P"], 11)
        self.assertAlmostEqual(bunny["d_Ha"], 0.387, delta=0.02)
        self.assertAlmostEqual(dog["d_Ha"], 0.504, delta=0.03)
        self.assertAlmostEqual(kitten["d_Ha"], 0.331, delta=0.02)

        tmp_dir = Path(tempfile.mkdtemp(prefix="patchdev_pdf_test_"))
        try:
            pdf_path = tmp_dir / "bunny_test.pdf"
            info = export_papercraft_pdf(m_dir / "bunny" / "ours_final.obj", pdf_path)
            self.assertTrue(pdf_path.exists())
            self.assertGreater(pdf_path.stat().st_size, 1024)
            self.assertEqual(info["num_patches"], 6)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
