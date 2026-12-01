"""Reproduce Figs. 8-13: Single-patch robustness experiments (Fair, Model, Resolution, Hole, Non-uniform, Noise)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.dataset.bezier_surface import bezier_grid_to_trimesh_arrays, generate_single_bezier_patch
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from render_utils import export_tri_obj, render_mesh_preview


def _make_grid_surface(non_uniform: bool = False, nx: int = 35, ny: int = 35) -> Tuple[np.ndarray, np.ndarray]:
    """Generate uniform or strongly non-uniform analytic saddle patch (`Fig. 12`)."""
    t = np.linspace(-1.0, 1.0, nx)
    s = np.linspace(-1.0, 1.0, ny)
    if non_uniform:
        # Concentrate vertices heavily toward edges and one corner
        t = np.sign(t) * (np.abs(t) ** 2.4)
        s = np.sign(s) * (np.abs(s) ** 0.45)
    uu, vv = np.meshgrid(t, s, indexing="ij")
    zz = 0.35 * (uu ** 2 - vv ** 2) + 0.15 * np.sin(2.0 * uu) * np.cos(1.5 * vv)
    grid = np.stack([uu, vv, zz], axis=-1)
    return bezier_grid_to_trimesh_arrays(grid)


def _subdivide_midpoint(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Simple 1-to-4 Loop midpoint subdivision for multi-resolution comparison."""
    edge_mid: Dict[Tuple[int, int], int] = {}
    new_verts = list(verts)
    new_faces = []

    def mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in edge_mid:
            edge_mid[key] = len(new_verts)
            new_verts.append(0.5 * (verts[a] + verts[b]))
        return edge_mid[key]

    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        new_faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
    return np.asarray(new_verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int64)


def _run_pair(
    opt: PatchDevelopableOptimizer,
    name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    out_sub: Path,
    uv_coords: np.ndarray | None = None,
) -> Dict[str, object]:
    res = opt.optimize_patch(verts, faces, uv_coords=uv_coords, opt_iters=2, sample_n=64)
    v_opt = res["vertices_opt"]
    m_in = compute_developability_metrics(verts, faces)
    m_out = compute_developability_metrics(v_opt, faces)
    haus = compute_hausdorff_metrics(verts, v_opt)
    k_red = ((m_in["K_mean"] - m_out["K_mean"]) / max(m_in["K_mean"], 1e-12)) * 100.0

    export_tri_obj(out_sub / f"{name}_input.obj", verts, faces)
    export_tri_obj(out_sub / f"{name}_opt.obj", v_opt, faces)
    return {
        "name": name,
        "verts": len(verts),
        "faces": len(faces),
        "K_mean_in": m_in["K_mean"],
        "K_mean_opt": m_out["K_mean"],
        "K_reduction_pct": k_red,
        "d_H": haus["d_H"],
        "d_Ha": haus["d_Ha"],
        "v_in": verts,
        "v_opt": v_opt,
        "tris": faces,
    }


def _render_grid_figure(cases: List[Dict[str, object]], title: str, save_path: Path) -> None:
    n = len(cases)
    fig = plt.figure(figsize=(3.8 * n, 6.8))
    for i, c in enumerate(cases):
        ax1 = fig.add_subplot(2, n, i + 1, projection="3d")
        render_mesh_preview(ax1, c["v_in"], c["tris"], title=f"{c['name']}\nInput |K|={c['K_mean_in']:.4f}")
        ax2 = fig.add_subplot(2, n, n + i + 1, projection="3d")
        render_mesh_preview(
            ax2, c["v_opt"], c["tris"],
            title=f"Opt |K|={c['K_mean_opt']:.4f} (-{c['K_reduction_pct']:.1f}%)\nd_Ha={c['d_Ha']:.2f}%",
        )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=190)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Figs. 8-13 single-patch experiments.")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "outputs" / "fig08_13"))
    parser.add_argument("--only", type=str, default="fig08,fig09,fig10,fig11,fig12,fig13", help="Comma subset to run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {s.strip().lower() for s in args.only.split(",") if s.strip()}

    opt = PatchDevelopableOptimizer(DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH)
    all_metrics: Dict[str, List[Dict[str, object]]] = {}

    def strip_arrays(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        return [{k: v for k, v in d.items() if k not in ("v_in", "v_opt", "tris")} for d in items]

    if "fig08" in selected:
        rng = np.random.default_rng(42)
        cases = []
        for idx in range(3):
            grid, _ = generate_single_bezier_patch(grid_size=32, rng=rng)
            vs, fs = bezier_grid_to_trimesh_arrays(grid)
            cases.append(_run_pair(opt, f"fair_{idx+1}", vs, fs, out_dir / "fig08"))
        _render_grid_figure(cases, "Fig. 8: Fair Surface Patches", out_dir / "fig08_fair.png")
        all_metrics["fig08"] = strip_arrays(cases)

    if "fig09" in selected:
        cases = []
        for pname in ["piece_1.obj", "patch_811v.obj"]:
            m = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / pname)
            cases.append(_run_pair(opt, Path(pname).stem, np.asarray(m.vertices), np.asarray(m.faces), out_dir / "fig09"))
        _render_grid_figure(cases, "Fig. 9: Sampled Model Patches", out_dir / "fig09_model_patches.png")
        all_metrics["fig09"] = strip_arrays(cases)

    if "fig10" in selected:
        m239 = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / "patch_239v.obj")
        m811 = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / "patch_811v.obj")
        v_hi, f_hi = _subdivide_midpoint(np.asarray(m811.vertices), np.asarray(m811.faces))
        cases = [
            _run_pair(opt, f"res_{len(m239.vertices)}v", np.asarray(m239.vertices), np.asarray(m239.faces), out_dir / "fig10"),
            _run_pair(opt, f"res_{len(m811.vertices)}v", np.asarray(m811.vertices), np.asarray(m811.faces), out_dir / "fig10"),
            _run_pair(opt, f"res_{len(v_hi)}v", v_hi, f_hi, out_dir / "fig10"),
        ]
        _render_grid_figure(cases, "Fig. 10: Varying Mesh Resolutions", out_dir / "fig10_resolutions.png")
        all_metrics["fig10"] = strip_arrays(cases)

    if "fig11" in selected:
        cases = []
        for pname in ["cad_patch.obj", "cad_hole.obj"]:
            m = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / pname)
            cases.append(_run_pair(opt, Path(pname).stem, np.asarray(m.vertices), np.asarray(m.faces), out_dir / "fig11"))
        _render_grid_figure(cases, "Fig. 11: Surface Patches with Holes", out_dir / "fig11_holes.png")
        all_metrics["fig11"] = strip_arrays(cases)

    if "fig12" in selected:
        vu, fu = _make_grid_surface(non_uniform=False)
        vn, fn = _make_grid_surface(non_uniform=True)
        cases = [
            _run_pair(opt, "uniform_grid", vu, fu, out_dir / "fig12"),
            _run_pair(opt, "nonuniform_grid", vn, fn, out_dir / "fig12"),
        ]
        _render_grid_figure(cases, "Fig. 12: Uniform vs Non-Uniform Triangulation", out_dir / "fig12_nonuniform.png")
        all_metrics["fig12"] = strip_arrays(cases)

    if "fig13" in selected:
        m_cad = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / "cad_patch.obj")
        v_base = np.asarray(m_cad.vertices, dtype=np.float64)
        f_base = np.asarray(m_cad.faces, dtype=np.int64)
        diag = float(np.linalg.norm(v_base.max(axis=0) - v_base.min(axis=0)))
        rng = np.random.default_rng(123)
        cases = []
        for sigma_pct in [0.0, 0.5, 1.0, 2.0]:
            noise = rng.normal(0.0, (sigma_pct / 100.0) * diag * 0.15, size=v_base.shape)
            cases.append(_run_pair(opt, f"noise_{sigma_pct:.1f}pct", v_base + noise, f_base, out_dir / "fig13"))
        _render_grid_figure(cases, "Fig. 13: Varying Gaussian Noise Intensities", out_dir / "fig13_noise.png")
        all_metrics["fig13"] = strip_arrays(cases)

    (out_dir / "patch_experiments_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"Saved Figs. {sorted(selected)} outputs to {out_dir}")


if __name__ == "__main__":
    main()
