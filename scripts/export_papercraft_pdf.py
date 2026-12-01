"""Export printable A4 papercraft PDF drawings from a segmented developable mesh."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.fabrication.papercraft import export_papercraft_pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unfold developable patches and pack into an A4 papercraft PDF.")
    parser.add_argument("--input", type=str, required=True, help="Input segmented developable .obj mesh")
    parser.add_argument("--output", type=str, required=True, help="Output .pdf path")
    parser.add_argument("--paper-width", type=float, default=210.0, help="Page width in mm (A4=210)")
    parser.add_argument("--paper-height", type=float, default=297.0, help="Page height in mm (A4=297)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    info = export_papercraft_pdf(
        mesh_path=args.input,
        output_pdf=args.output,
        paper_width_mm=args.paper_width,
        paper_height_mm=args.paper_height,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
