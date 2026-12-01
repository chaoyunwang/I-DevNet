"""Experiment 2: Reproduce full segmented mesh pipeline from scratch (`seg_input` + seams -> final)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology, save_obj_with_uv
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from patch_dev.postprocess.interior_opt import optimize_mesh_interiors
from patch_dev.postprocess.slit_boundary import optimize_slit_boundary


def _run_model(opt: PatchDevelopableOptimizer, model_name: str, out_dir: Path) -> Dict[str, object]:
    mdir = REPO_ROOT / "examples" / "models" / model_name
    mesh = load_mesh_preserve_topology(mdir / "seg_input.obj")
    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    seam_data = json.loads((mdir / "seg_seams.json").read_text(encoding="utf-8"))
    seams = [tuple(e) for e in seam_data["seams"]]

    ref_mesh = trimesh.Trimesh(vertices=verts_in, faces=faces, process=False)
    ref_mesh.fix_normals()
    ref_normals = np.asarray(ref_mesh.vertex_normals, dtype=np.float64)

    def stage_metrics(v_cur: np.ndarray, f_cur: np.ndarray, cur_seams) -> Dict[str, float]:
        haus = compute_hausdorff_metrics(verts_in, v_cur)
        sv = {u for e in cur_seams for u in e} if cur_seams else None
        dev = compute_developability_metrics(v_cur, f_cur, seam_vertices=sv)
        return {**haus, **dev}

    stages: List[Dict[str, object]] = []
    stages.append({"stage": "input_segmented", "time_s": 0.0, **stage_metrics(verts_in, faces, seams)})
    print(f"[{model_name}] input K_mean={stages[-1]['K_mean']:.5f}", flush=True)

    # Stage B: Coarse + Fine Neural Optimization + Seam Fusion
    t0 = time.perf_counter()
    neural_res = opt.optimize_segmented_mesh(
        verts_in, faces, seam_edges=seams, opt_iters=2, sample_n=64,
        seam_smooth_iters=1, seam_smooth_factor=0.2, n_jobs=-1,
    )
    t_neural = time.perf_counter() - t0
    v_neural = neural_res["vertices_opt"]
    stages.append({"stage": "neural_opt_fusion", "time_s": round(t_neural, 3), **stage_metrics(v_neural, faces, seams)})
    print(f"[{model_name}] neural_opt ({t_neural:.2f}s) K_mean={stages[-1]['K_mean']:.5f}, d_Ha={stages[-1]['d_Ha']:.3f}%", flush=True)

    # Stage C: Stage 1 Slit Boundary Smoothing
    t1 = time.perf_counter()
    s1 = optimize_slit_boundary(
        opt_vertices=v_neural, faces=faces, seam_edges=seams,
        ref_vertices=verts_in, ref_normals=ref_normals,
    )
    t_slit = time.perf_counter() - t1
    v_slit = s1["vertices_opt"]
    stages.append({"stage": "post_slit_boundary", "time_s": round(t_slit, 3), **stage_metrics(v_slit, faces, seams)})
    print(f"[{model_name}] post_slit ({t_slit:.2f}s) K_mean={stages[-1]['K_mean']:.5f}, d_Ha={stages[-1]['d_Ha']:.3f}%", flush=True)

    # Stage D: Stage 2 Algorithm 1 Patch Interior Refinement
    t2 = time.perf_counter()
    s2 = optimize_mesh_interiors(
        opt_vertices=v_slit, faces=faces, ref_vertices=verts_in,
        ref_normals=ref_normals, seam_edges=seams, max_epochs=50,
    )
    t_inter = time.perf_counter() - t2
    v_final = s2["vertices_opt"]
    f_final = s2["faces_opt"]
    # Boundary vertices of split patches act as seam vertices (compute_developability_metrics ignores boundary verts!)
    stages.append({"stage": "post_interior_alg1", "time_s": round(t_inter, 3), **stage_metrics(v_final, f_final, [])})
    print(f"[{model_name}] post_interior ({t_inter:.2f}s) K_mean={stages[-1]['K_mean']:.5f}, sat={stages[-1]['satisfied_ratio']*100:.1f}%, d_Ha={stages[-1]['d_Ha']:.3f}%", flush=True)

    out_obj = out_dir / f"{model_name}_repro_final.obj"
    save_obj_with_uv(out_obj, v_final, f_final)
    return {"model": model_name, "num_seams": len(seams), "output_obj": str(out_obj), "stages": stages}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify end-to-end segmented pipeline from scratch.")
    p.add_argument("--models", default="bunny,dog")
    p.add_argument("--output-dir", default=str(REPO_ROOT / "experiments" / "full_pipeline"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = PatchDevelopableOptimizer(DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH)

    results = [_run_model(opt, m.strip(), out_dir) for m in args.models.split(",") if m.strip()]
    out_json = out_dir / "pipeline_metrics.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for r in results:
        print(f"\n=== Pipeline Verification: {r['model']} ({r['num_seams']} seams) ===")
        for st in r["stages"]:
            print(
                f"  {st['stage']:22s} | t={st['time_s']:5.2f}s | K_mean={st['K_mean']:.5f} | "
                f"sat={st['satisfied_ratio']*100:5.1f}% | d_Ha={st['d_Ha']:.3f}%"
            )


if __name__ == "__main__":
    main()
