"""Generate the secondary (opt2) dataset by running the coarse model over train/test .npy splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch
from tqdm import tqdm

from patch_dev import DEFAULT_COARSE_PTH
from patch_dev.geometry.mask_ops import normalize_mask
from patch_dev.models.resunet import load_resunet_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build opt2 dataset for fine-model training (Section 4.1).")
    parser.add_argument("--input-dir", type=str, required=True, help="Root dataset dir (contains train/ and/or test/)")
    parser.add_argument("--output-dir", type=str, required=True, help="Destination root directory for opt2 .npy files")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_COARSE_PTH), help="Coarse model .pth path")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = load_resunet_checkpoint(args.checkpoint, device=device)

    in_root = Path(args.input_dir)
    out_root = Path(args.output_dir)
    npy_files = sorted(in_root.rglob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found under {in_root}")

    total = 0
    with torch.no_grad():
        for i in tqdm(range(0, len(npy_files), args.batch_size), desc="Building opt2 dataset"):
            batch_paths = npy_files[i : i + args.batch_size]
            xs = []
            masks = []
            for p in batch_paths:
                arr = np.load(str(p))
                mask = arr[:, :, -1:]
                coords = arr[:, :, :-1]
                x_norm, _, _ = normalize_mask(coords, mask)
                xs.append(x_norm.astype(np.float32).transpose(2, 0, 1))
                masks.append(mask.astype(np.float32))

            x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            y_np = net(x_t).detach().cpu().numpy()

            for idx, p in enumerate(batch_paths):
                mask = masks[idx]
                out_hwc = y_np[idx].transpose(1, 2, 0)
                pred_norm, _, _ = normalize_mask(out_hwc, mask)
                out_arr = np.concatenate([pred_norm.astype(np.float32), mask], axis=-1)

                rel = p.relative_to(in_root)
                dst = out_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(dst), out_arr)
                total += 1

    print(f"Saved {total} coarse-optimized grid samples to {out_root}")


if __name__ == "__main__":
    main()
