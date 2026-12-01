"""Reproduce Figure 11: K_mean and d_{H-a} across optimization stages (a)-(e)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.evaluation.visualize import plot_optimization_stages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot stage metrics chart (Fig. 11).")
    parser.add_argument("--data-json", type=str, default=None, help="Optional custom JSON stage metrics")
    parser.add_argument("--output", type=str, default=str(REPO_ROOT / "outputs" / "fig11_opt_process.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage_data = json.loads(Path(args.data_json).read_text(encoding="utf-8")) if args.data_json else None
    plot_optimization_stages(stage_data=stage_data, save_path=args.output)
    print(f"Saved stage metrics chart to {args.output}")


if __name__ == "__main__":
    main()
