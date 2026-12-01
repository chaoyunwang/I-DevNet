"""Reproduce full Table 1 benchmark evaluation across all 4 methods on Bunny, Dog, and Kitten."""

from __future__ import annotations

import argparse
import json
import numpy as np
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.metrics import evaluate_mesh_pair
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology


def _icp_align_to_input(in_p: Path, out_p: Path):
    """Align a baseline mesh separated for visual rendering in .blend back onto input frame."""
    from itertools import permutations, product
    from scipy.spatial import cKDTree

    m_in = load_mesh_preserve_topology(in_p)
    m_out = load_mesh_preserve_topology(out_p)
    vi = np.asarray(m_in.vertices, dtype=np.float64)
    vo = np.asarray(m_out.vertices, dtype=np.float64).copy()
    fi = np.asarray(m_in.faces, dtype=np.int64)
    fo = np.asarray(m_out.faces, dtype=np.int64)

    # Check if already well-aligned (d_Ha < 1.2%)
    m_raw = evaluate_mesh_pair(in_p, out_p)
    if m_raw["d_Ha"] < 1.2:
        return m_raw

    ci = 0.5 * (vi.max(axis=0) + vi.min(axis=0))
    co = 0.5 * (vo.max(axis=0) + vo.min(axis=0))
    vi0 = vi - ci
    vo0 = vo - co
    tree_in = cKDTree(vi0)

    best_d = float("inf")
    best_vo = vo0
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            r = np.zeros((3, 3))
            for i in range(3):
                r[i, perm[i]] = signs[i]
            if round(np.linalg.det(r)) != 1:
                continue
            cand = vo0 @ r.T
            d = float(np.mean(tree_in.query(cand)[0]))
            if d < best_d:
                best_d = d
                best_vo = cand

    cur = best_vo.copy()
    for _ in range(30):
        _, nn = tree_in.query(cur)
        cs, cd = cur.mean(axis=0), vi0[nn].mean(axis=0)
        u, _, vt = np.linalg.svd((cur - cs).T @ (vi0[nn] - cd))
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = vt.T @ u.T
        cur = (cur - cs) @ r.T + cd

    from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics

    haus = compute_hausdorff_metrics(vi0, cur)
    dev = compute_developability_metrics(cur, fo)
    dev_in = compute_developability_metrics(vi, fi)
    k_in = dev_in["K_mean"]
    return {
        **haus,
        **dev,
        "K_mean_input": k_in,
        "K_reduction_pct": ((k_in - dev["K_mean"]) / k_in * 100.0) if k_in > 1e-12 else 0.0,
        "num_vertices_input": len(vi),
        "aligned_from_blend_offset": True,
    }

# Reference Table 1 values published in CAD 2025 paper
PAPER_TABLE1: Dict[Tuple[str, str], Dict[str, object]] = {
    ("Bunny", "Ion2020"): {"d_Ha": 0.803, "N_P": 26},
    ("Bunny", "Zhao2022"): {"d_Ha": 0.728, "N_P": 20},
    ("Bunny", "Zhao2023"): {"d_Ha": 0.729, "N_P": 11},
    ("Bunny", "Ours (final)"): {"d_Ha": 0.382, "N_P": 6},
    ("Dog", "Ion2020"): {"d_Ha": 0.891, "N_P": 25},
    ("Dog", "Zhao2022"): {"d_Ha": 0.733, "N_P": 18},
    ("Dog", "Zhao2023"): {"d_Ha": 0.843, "N_P": 11},
    ("Dog", "Ours (final)"): {"d_Ha": 0.485, "N_P": 10},
    ("Kitten", "Zhao2022"): {"d_Ha": 0.551, "N_P": 20},
    ("Kitten", "Zhao2023"): {"d_Ha": 0.487, "N_P": 11},
    ("Kitten", "Ours (final)"): {"d_Ha": 0.323, "N_P": 11},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Table 1 metrics from examples/models/.")
    parser.add_argument("--models-dir", type=str, default=str(REPO_ROOT / "examples" / "models"))
    parser.add_argument("--output", "--output-json", dest="output", type=str, default=None, help="Optional JSON report path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.models_dir)
    cases = [
        ("Bunny", "bunny/input.obj", "bunny/ion2020.obj", "Ion2020"),
        ("Bunny", "bunny/input.obj", "bunny/zhao2022.obj", "Zhao2022"),
        ("Bunny", "bunny/input.obj", "bunny/zhao2023.obj", "Zhao2023"),
        ("Bunny", "bunny/input.obj", "bunny/ours_before_merge.obj", "Ours (before merge)"),
        ("Bunny", "bunny/input.obj", "bunny/ours_final.obj", "Ours (final)"),
        ("Dog", "dog/input.obj", "dog/ion2020.obj", "Ion2020"),
        ("Dog", "dog/input.obj", "dog/zhao2022.obj", "Zhao2022"),
        ("Dog", "dog/input.obj", "dog/zhao2023.obj", "Zhao2023"),
        ("Dog", "dog/input.obj", "dog/ours_before_merge.obj", "Ours (before merge)"),
        ("Dog", "dog/input.obj", "dog/ours_final.obj", "Ours (final)"),
        ("Kitten", "kitten/input.obj", "kitten/zhao2022.obj", "Zhao2022"),
        ("Kitten", "kitten/input.obj", "kitten/zhao2023.obj", "Zhao2023"),
        ("Kitten", "kitten/input.obj", "kitten/ours_before_merge.obj", "Ours (before merge)"),
        ("Kitten", "kitten/input.obj", "kitten/ours_final.obj", "Ours (final)"),
    ]

    rows = []
    print("| Model | Method | #Verts (in) | N_P (Paper) | d_{H-a} (Paper) | d_{H-99} | d_H | K_mean (rad) |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for model_name, in_rel, out_rel, method_label in cases:
        in_p = root / in_rel
        out_p = root / out_rel
        if not in_p.exists() or not out_p.exists():
            continue
        m = _icp_align_to_input(in_p, out_p)
        ref = PAPER_TABLE1.get((model_name, method_label), {})
        row = {
            "model": model_name,
            "method": method_label,
            "paper_d_Ha": ref.get("d_Ha"),
            "paper_N_P": ref.get("N_P"),
            **m,
        }
        rows.append(row)
        p_np = f" ({ref['N_P']})" if "N_P" in ref else ""
        p_ha = f" ({ref['d_Ha']:.3f}%)" if "d_Ha" in ref else ""
        print(
            f"| {model_name} | {method_label} | {m['num_vertices_input']} | {m['N_P']}{p_np} | "
            f"{m['d_Ha']:.3f}%{p_ha} | {m['d_H99']:.3f}% | {m['d_H']:.3f}% | {m['K_mean']:.6f} |"
        )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved Table 1 JSON report to {out}")


if __name__ == "__main__":
    main()
