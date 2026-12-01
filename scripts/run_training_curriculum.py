"""End-to-end multi-stage training curriculum orchestrator (Stage 0 -> Stage 6 + ONNX export)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from patch_dev.config import load_config
from patch_dev.geometry.mask_ops import normalize_mask
from patch_dev.models.resunet import build_model, load_resunet_checkpoint
from patch_dev.training.dataset import MaskedGridDataset
from patch_dev.training.trainer import Trainer, set_seed

STAGE_CONFIG_MAP: Dict[str, Path] = {
    "stage0": REPO_ROOT / "configs" / "train_stage0_pretrain.yaml",
    "stage1": REPO_ROOT / "configs" / "train_stage1_mae.yaml",
    "stage2": REPO_ROOT / "configs" / "train_stage2_local.yaml",
    "stage5": REPO_ROOT / "configs" / "train_stage5_coarse_angle.yaml",
    "stage6": REPO_ROOT / "configs" / "train_stage6_fine_opt2.yaml",
}


def build_opt2_dataset(
    input_dir: Path,
    output_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int = 64,
) -> int:
    """Apply coarse model to every `.npy` under `input_dir` and write normalized `opt2` dataset."""
    net = load_resunet_checkpoint(checkpoint_path, device=device, arch="resunet")
    npy_files = sorted(input_dir.rglob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found under {input_dir}")

    total = 0
    with torch.no_grad():
        for i in range(0, len(npy_files), batch_size):
            batch_paths = npy_files[i : i + batch_size]
            xs, masks = [], []
            for p in batch_paths:
                arr = np.load(str(p))
                m = arr[:, :, -1:]
                x_norm, _, _ = normalize_mask(arr[:, :, :-1], m)
                xs.append(x_norm.astype(np.float32).transpose(2, 0, 1))
                masks.append(m.astype(np.float32))
            x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            y_np = net(x_t).detach().cpu().numpy()

            for idx, p in enumerate(batch_paths):
                m = masks[idx]
                pred_norm, _, _ = normalize_mask(y_np[idx].transpose(1, 2, 0), m)
                out_arr = np.concatenate([pred_norm.astype(np.float32), m], axis=-1)
                dst = output_dir / p.relative_to(input_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(dst), out_arr)
                total += 1
    return total


def export_resunet_to_onnx(checkpoint_path: Path, onnx_path: Path, grid_size: int = 64) -> Optional[Path]:
    """Export trained ResUNet `.pth` weights to ONNX if optional `onnx` dependencies are installed."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_resunet_checkpoint(checkpoint_path, device="cpu", arch="resunet")
    dummy = torch.randn(1, 3, grid_size, grid_size)
    kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
    try:
        import inspect

        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **kwargs)
        else:
            torch.onnx.export(model, dummy, str(onnx_path), **kwargs)
        return onnx_path
    except Exception as exc:
        print(f"[WARN] Skipping ONNX export for {checkpoint_path.name} (optional onnx/onnxscript missing or unsupported: {exc})")
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full multi-stage curriculum for PatchDev.")
    parser.add_argument("--data-dir", type=str, required=True, help="Root dataset with train/ and test/")
    parser.add_argument("--output-dir", type=str, required=True, help="Output folder for stages & artifacts")
    parser.add_argument(
        "--stages",
        type=str,
        default="stage1,stage2,stage5,opt2,stage6,export",
        help="Comma-separated stages from {stage0,stage1,stage2,stage5,opt2,stage6,export}",
    )
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional initial .pth checkpoint")
    parser.add_argument("--epochs-override", type=int, default=None, help="Override epoch count per stage (e.g. 1 for smoke test)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size across stages")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    stages: List[str] = [s.strip() for s in args.stages.split(",") if s.strip()]
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Curriculum runner on {device} | stages={stages}")

    current_ckpt: Optional[Path] = Path(args.init_checkpoint) if args.init_checkpoint else None
    coarse_ckpt: Optional[Path] = None
    fine_ckpt: Optional[Path] = None
    opt2_dir: Path = out_dir / "dataset_opt2"

    summary: Dict[str, object] = {"device": str(device), "stages": {}}

    for st in stages:
        if st in STAGE_CONFIG_MAP:
            cfg = load_config(STAGE_CONFIG_MAP[st])
            loss_cfg = cfg.get("loss", {})
            st_data_dir = opt2_dir if (st == "stage6" and opt2_dir.exists()) else data_dir
            st_out_dir = out_dir / st

            epochs = args.epochs_override if args.epochs_override is not None else int(cfg["num_epochs"])
            bs = args.batch_size if args.batch_size is not None else int(cfg["batch_size"])
            lr = float(cfg["lr"])

            train_set = MaskedGridDataset(
                st_data_dir,
                mode="train",
                aug_low=float(cfg.get("aug_low", 0.0)),
                aug_high=float(cfg.get("aug_high", 0.3)),
            )
            val_set = MaskedGridDataset(st_data_dir, mode="test")

            net = build_model(str(cfg.get("arch", "resunet"))).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=lr)
            trainer = Trainer(
                net=net,
                train_set=train_set,
                val_set=val_set,
                optimizer=opt,
                output_dir=st_out_dir,
                batch_size=bs,
                num_workers=args.num_workers,
                grad_clip=float(cfg.get("grad_clip", 1e-3)),
                w_prox=float(loss_cfg["w_prox"]),
                w_fair=float(loss_cfg["w_fair"]),
                w_gauss=float(loss_cfg["w_gauss"]),
                prox_mode=str(loss_cfg["prox_mode"]),
                gauss_mode=str(loss_cfg["gauss_mode"]),
                window_size=int(loss_cfg.get("window_size", 5)),
                save_every=int(cfg.get("save_every", 100)),
                load_model=current_ckpt,
                use_tensorboard=True,
            )
            print(f"\n=== Running {st} ({cfg.get('description', '')}) | init={current_ckpt} ===")
            history = trainer.run(num_epochs=epochs)
            best_path = st_out_dir / "best_model.pth"
            current_ckpt = best_path if best_path.exists() else (st_out_dir / "last_model.pth")
            if st == "stage5":
                coarse_ckpt = current_ckpt
            elif st == "stage6":
                fine_ckpt = current_ckpt

            summary["stages"][st] = {
                "data_dir": str(st_data_dir),
                "checkpoint": str(current_ckpt),
                "epochs": epochs,
                "final_metrics": history[-1] if history else {},
            }

        elif st == "opt2":
            src_ckpt = coarse_ckpt or current_ckpt
            if src_ckpt is None or not src_ckpt.exists():
                raise RuntimeError("opt2 stage requires a coarse checkpoint from stage5 or --init-checkpoint.")
            n = build_opt2_dataset(
                input_dir=data_dir,
                output_dir=opt2_dir,
                checkpoint_path=src_ckpt,
                device=device,
                batch_size=args.batch_size or 64,
            )
            print(f"\n=== Built opt2 dataset: {n} samples -> {opt2_dir} ===")
            summary["stages"]["opt2"] = {"samples": n, "output_dir": str(opt2_dir), "source_ckpt": str(src_ckpt)}

        elif st == "export":
            exports: Dict[str, str] = {}
            c_src = coarse_ckpt or current_ckpt
            if c_src and c_src.exists():
                c_onnx = export_resunet_to_onnx(c_src, out_dir / "coarse_model.onnx")
                if c_onnx is not None:
                    exports["coarse_onnx"] = str(c_onnx)
                    print(f"Exported coarse ONNX -> {c_onnx}")
            if fine_ckpt and fine_ckpt.exists():
                f_onnx = export_resunet_to_onnx(fine_ckpt, out_dir / "fine_model.onnx")
                if f_onnx is not None:
                    exports["fine_onnx"] = str(f_onnx)
                    print(f"Exported fine ONNX   -> {f_onnx}")
            summary["stages"]["export"] = exports

        else:
            raise ValueError(f"Unknown curriculum stage: {st}")

    summary_path = out_dir / "curriculum_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved curriculum summary -> {summary_path}")


if __name__ == "__main__":
    main()
