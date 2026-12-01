"""Evaluate an optimized mesh against its input reference mesh (Section 3.4 metrics)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.metrics import evaluate_mesh_pair


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate paper geometric metrics between input and optimized meshes.")
    parser.add_argument("--input", type=str, required=True, help="Input reference .obj mesh")
    parser.add_argument("--output", type=str, required=True, help="Optimized .obj mesh")
    parser.add_argument("--kappa-th", type=float, default=5e-4, help="Angle deficit threshold (default 5e-4)")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_mesh_pair(args.input, args.output, kappa_th=args.kappa_th)
    print(json.dumps(metrics, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
