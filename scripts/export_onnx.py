"""Export a trained ResUNet PyTorch (.pth) checkpoint to ONNX (.onnx)."""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from patch_dev.models.resunet import load_resunet_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ResUNet .pth weights to ONNX.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Input .pth state_dict checkpoint")
    parser.add_argument("--output", type=str, required=True, help="Output .onnx path")
    parser.add_argument("--arch", type=str, default="resunet", choices=["resunet", "resunet_cbam", "resunet_4ch"])
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version")
    parser.add_argument("--grid-size", type=int, default=64, help="Spatial grid size N")
    parser.add_argument("--verify", action="store_true", help="Verify numerical parity using onnxruntime if installed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = load_resunet_checkpoint(args.checkpoint, device=device, arch=args.arch)
    in_ch = 4 if args.arch == "resunet_4ch" else 3
    dummy = torch.randn(1, in_ch, args.grid_size, args.grid_size, device=device)

    export_kwargs = dict(
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(out_path), **export_kwargs)
    print(f"Exported ONNX model to {out_path}")

    if args.verify:
        try:
            import onnxruntime as ort  # type: ignore

            with torch.no_grad():
                pt_out = model(dummy).numpy()
            sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"input": dummy.numpy()})[0]
            max_diff = float(np.max(np.abs(pt_out - ort_out)))
            print(f"ONNX parity check max |diff| = {max_diff:.3e}")
        except ImportError:
            print("onnxruntime not installed; skipping runtime parity check.")


if __name__ == "__main__":
    main()
