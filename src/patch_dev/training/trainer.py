"""Reproducible training loop fixing prototype bugs (optimizer.step, val_loader, no shutdown)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .losses import MaskedPatchLoss

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except Exception:
    SummaryWriter = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    """Training and validation manager for masked grid ResUNet models."""

    def __init__(
        self,
        net: nn.Module,
        train_set: Dataset,
        val_set: Dataset,
        optimizer: torch.optim.Optimizer,
        output_dir: Union[str, Path],
        batch_size: int = 128,
        num_workers: int = 0,
        grad_clip: float = 1e-3,
        w_prox: float = 1.0,
        w_fair: float = 0.0,
        w_gauss: float = 2.0,
        prox_mode: str = "local_minima_sq",
        gauss_mode: str = "angle",
        window_size: int = 5,
        save_every: int = 100,
        load_model: Optional[Union[str, Path]] = None,
        use_tensorboard: bool = True,
    ) -> None:
        self.net = net
        self.optimizer = optimizer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.grad_clip = grad_clip
        self.w_prox = w_prox
        self.w_fair = w_fair
        self.w_gauss = w_gauss
        self.prox_mode = prox_mode
        self.gauss_mode = gauss_mode
        self.save_every = save_every

        self.criterion = MaskedPatchLoss(window_size=window_size).to(self.device)
        pin = self.device.type == "cuda"
        self.train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
        )
        self.val_loader = DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )

        self.best_val_loss = float("inf")
        self.history: List[Dict[str, float]] = []

        if load_model is not None and Path(load_model).exists():
            ckpt = torch.load(str(load_model), map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]
            self.net.load_state_dict(ckpt, strict=True)

        self.writer = None
        if use_tensorboard and SummaryWriter is not None:
            try:
                self.writer = SummaryWriter(str(self.output_dir / "tensorboard_logs"))
            except Exception:
                self.writer = None

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    def save_checkpoint(self, name: str) -> Path:
        path = self.output_dir / f"{name}.pth"
        torch.save(self.net.state_dict(), str(path))
        return path

    def _run_epoch(self, loader: DataLoader, training: bool) -> Dict[str, float]:
        self.net.train(mode=training)
        sums = {"loss_total": 0.0, "loss_prox": 0.0, "loss_fair": 0.0, "loss_gauss": 0.0}
        steps = 0

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for x, mask, gauss_mask, fairness_mask in loader:
                x = x.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)
                gauss_mask = gauss_mask.to(self.device, non_blocking=True)
                fairness_mask = fairness_mask.to(self.device, non_blocking=True)

                if training:
                    self.optimizer.zero_grad()

                y = self.net(x) * mask
                loss, metrics = self.criterion.compute_total_loss(
                    x=x,
                    y=y,
                    mask=mask,
                    gauss_mask=gauss_mask,
                    fairness_mask=fairness_mask,
                    w_prox=self.w_prox,
                    w_fair=self.w_fair,
                    w_gauss=self.w_gauss,
                    prox_mode=self.prox_mode,
                    gauss_mode=self.gauss_mode,
                )

                if training:
                    loss.backward()
                    if self.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=self.grad_clip)
                    self.optimizer.step()

                for k in sums:
                    sums[k] += metrics[k]
                steps += 1

        if steps == 0:
            return sums
        return {k: v / steps for k, v in sums.items()}

    def run(self, num_epochs: int) -> List[Dict[str, float]]:
        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            train_stats = self._run_epoch(self.train_loader, training=True)
            val_stats = self._run_epoch(self.val_loader, training=False)
            elapsed = time.time() - t0

            row = {
                "epoch": epoch,
                "time_s": round(elapsed, 3),
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"val_{k}": v for k, v in val_stats.items()},
            }
            self.history.append(row)

            if self.writer is not None:
                for k, v in train_stats.items():
                    self.writer.add_scalar(f"Train/{k}", v, epoch)
                for k, v in val_stats.items():
                    self.writer.add_scalar(f"Val/{k}", v, epoch)

            print(
                f"Epoch {epoch:4d}/{num_epochs} | {elapsed:.2f}s | "
                f"Train total={train_stats['loss_total']:.6f} "
                f"(prox={train_stats['loss_prox']:.6f}, gauss={train_stats['loss_gauss']:.6f}) | "
                f"Val total={val_stats['loss_total']:.6f} "
                f"(prox={val_stats['loss_prox']:.6f}, gauss={val_stats['loss_gauss']:.6f})"
            )

            if val_stats["loss_total"] < self.best_val_loss:
                self.best_val_loss = val_stats["loss_total"]
                self.save_checkpoint("best_model")

            if self.save_every > 0 and epoch % self.save_every == 0:
                self.save_checkpoint(f"epoch_{epoch}")

        self.save_checkpoint("last_model")
        (self.output_dir / "history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        if self.writer is not None:
            self.writer.close()
        return self.history
