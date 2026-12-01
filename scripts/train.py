"""Train ResUNet for masked patch developability optimization across curriculum stages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from patch_dev.config import load_config
from patch_dev.models.resunet import build_model
from patch_dev.training.dataset import MaskedGridDataset
from patch_dev.training.trainer import Trainer, set_seed

STAGE_DEFAULTS: Dict[str, Tuple[str, str, float, float, float, float]] = {
    # stage: (prox_mode, gauss_mode, w_prox, w_fair, w_gauss, lr)
    "pretrain": ("mse", "angle", 1.0, 0.0, 0.0, 1e-3),
    "stage1_mae": ("mae", "area", 5.0, 1.0, 1.0, 1e-4),
    "stage2_local": ("local_minima_sq", "area", 100.0, 50.0, 1.0, 1e-4),
    "coarse": ("local_minima_sq", "angle", 1.0, 0.0, 2.0, 1e-5),
    "fine": ("local_minima_sq", "angle", 1.0, 0.0, 1.0, 1e-5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train masked-grid ResUNet developable patch optimizer.")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON/YAML config file")
    parser.add_argument("--data-dir", type=str, required=True, help="Dataset directory containing train/ and test/")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for checkpoints and logs")
    parser.add_argument("--pretrain-model", type=str, default=None, help="Checkpoint to resume/fine-tune from")
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=list(STAGE_DEFAULTS.keys()),
        help="Training stage preset (overrides config stage if specified)",
    )
    parser.add_argument("--arch", type=str, default=None, choices=["resunet", "resunet_cbam", "resunet_4ch"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--w-prox", type=float, default=None)
    parser.add_argument("--w-fair", type=float, default=None)
    parser.add_argument("--w-gauss", type=float, default=None)
    parser.add_argument("--prox-mode", type=str, default=None, choices=["local_minima_sq", "local_minima", "mse", "mae"])
    parser.add_argument("--gauss-mode", type=str, default=None, choices=["angle", "angle_sq", "area"])
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preload", action="store_true", help="Preload all .npy samples into RAM")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def resolve_train_params(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    loss_cfg = cfg.get("loss", {})
    stage = args.stage or str(cfg.get("stage", "coarse"))
    if stage not in STAGE_DEFAULTS:
        raise ValueError(f"Unsupported stage: {stage}")
    d_prox, d_gauss_mode, d_wp, d_wf, d_wg, d_lr = STAGE_DEFAULTS[stage]

    return {
        "stage": stage,
        "arch": args.arch or str(cfg.get("arch", "resunet")),
        "seed": args.seed if args.seed is not None else int(cfg.get("seed", 42)),
        "epochs": args.epochs if args.epochs is not None else int(cfg.get("num_epochs", 1000)),
        "batch_size": args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 128)),
        "lr": args.lr if args.lr is not None else float(cfg.get("lr", d_lr)),
        "grad_clip": args.grad_clip if args.grad_clip is not None else float(cfg.get("grad_clip", 1e-3)),
        "w_prox": args.w_prox if args.w_prox is not None else float(loss_cfg.get("w_prox", d_wp)),
        "w_fair": args.w_fair if args.w_fair is not None else float(loss_cfg.get("w_fair", d_wf)),
        "w_gauss": args.w_gauss if args.w_gauss is not None else float(loss_cfg.get("w_gauss", d_wg)),
        "prox_mode": args.prox_mode or str(loss_cfg.get("prox_mode", d_prox)),
        "gauss_mode": args.gauss_mode or str(loss_cfg.get("gauss_mode", d_gauss_mode)),
        "window_size": int(loss_cfg.get("window_size", 5)),
        "save_every": args.save_every if args.save_every is not None else int(cfg.get("save_every", 100)),
        "pretrain_model": args.pretrain_model or cfg.get("pretrain_model"),
        "aug_low": float(cfg.get("aug_low", 0.0)),
        "aug_high": float(cfg.get("aug_high", 0.3)),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config) if args.config else {}
    p = resolve_train_params(cfg, args)

    set_seed(p["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using device: {device} | stage={p['stage']} | epochs={p['epochs']} | lr={p['lr']} | "
        f"prox={p['prox_mode']}({p['w_prox']}) | fair={p['w_fair']} | gauss={p['gauss_mode']}({p['w_gauss']})"
    )

    preload = args.preload or bool(cfg.get("preload", False))
    train_set = MaskedGridDataset(
        args.data_dir,
        mode="train",
        preload=preload,
        aug_low=p["aug_low"],
        aug_high=p["aug_high"],
    )
    val_set = MaskedGridDataset(
        args.data_dir,
        mode="test",
        preload=preload,
    )

    net = build_model(p["arch"]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=p["lr"])

    trainer = Trainer(
        net=net,
        train_set=train_set,
        val_set=val_set,
        optimizer=optimizer,
        output_dir=args.output_dir,
        batch_size=p["batch_size"],
        num_workers=args.num_workers,
        grad_clip=p["grad_clip"],
        w_prox=p["w_prox"],
        w_fair=p["w_fair"],
        w_gauss=p["w_gauss"],
        prox_mode=p["prox_mode"],
        gauss_mode=p["gauss_mode"],
        window_size=p["window_size"],
        save_every=p["save_every"],
        load_model=p["pretrain_model"],
    )
    trainer.run(num_epochs=p["epochs"])


if __name__ == "__main__":
    main()
