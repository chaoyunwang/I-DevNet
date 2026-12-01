"""Masked geometric loss functions for patch-based developable surface learning (Section 3.2)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedPatchLoss(nn.Module):
    """Combined masked proximity, fairness, and discrete Gaussian curvature losses."""

    def __init__(self, window_size: int = 5) -> None:
        super().__init__()
        self.window_size = int(window_size)
        laplacian = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("laplacian_kernel", laplacian, persistent=False)

    @staticmethod
    def _safe_norm_factor(mask: torch.Tensor, batch_size: int) -> torch.Tensor:
        return torch.numel(mask) / torch.sum(mask > 0).clamp_min(1.0) / max(batch_size, 1)

    def mask_mse(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sq = ((x - y) ** 2) * mask
        return torch.sum(sq) * self._safe_norm_factor(mask, y.size(0))

    def mask_mae(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ae = torch.abs(x - y) * mask
        return torch.sum(ae) * self._safe_norm_factor(mask, y.size(0))

    def mask_local_minima(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
        window_size: int | None = None,
        squared: bool = True,
    ) -> torch.Tensor:
        """Regional neighborhood proximity loss (Eq. 4-5 in paper, default R=5)."""
        r = self.window_size if window_size is None else int(window_size)
        pad = r // 2
        batch, channels, height, width = x.size()

        y_unfolded = F.unfold(y, kernel_size=(r, r), padding=(pad, pad))
        y_unfolded = y_unfolded.view(batch, channels, r, r, height, width)
        x_expanded = x.unsqueeze(2).unsqueeze(3).expand(-1, -1, r, r, -1, -1)

        sq_dist = torch.sum((x_expanded - y_unfolded) ** 2, dim=1)
        if not squared:
            sq_dist = torch.sqrt(sq_dist + 1e-12)
        local_minima = torch.amin(sq_dist, dim=(1, 2)).unsqueeze(1)
        return torch.sum(local_minima * mask) * self._safe_norm_factor(mask, batch)

    def mask_fairness(self, y: torch.Tensor, fairness_mask: torch.Tensor) -> torch.Tensor:
        """Masked 2D discrete Laplacian fairness loss (device-agnostic via F.conv2d)."""
        c = y.size(1)
        weight = self.laplacian_kernel.to(device=y.device, dtype=y.dtype).repeat(c, 1, 1, 1)
        residual = F.conv2d(y, weight, padding=0, groups=c)
        residual = residual * fairness_mask
        return torch.sum(residual ** 2) * self._safe_norm_factor(fairness_mask, y.size(0))

    def mask_gauss(
        self,
        y: torch.Tensor,
        gauss_mask: torch.Tensor,
        mode: str = "angle",
    ) -> torch.Tensor:
        """Masked discrete Gaussian curvature loss over valid 6-triangle interior stencils.

        Args:
            y: ``(B, 3, H, W)`` predicted grid coordinates.
            gauss_mask: ``(B, 1, H-2, W-2)`` eroded mask for 7-point stencil.
            mode: ``'angle'`` (``|2pi - sum theta|``), ``'angle_sq'`` (``(2pi - sum theta)^2``),
                  or ``'area'`` (``|(2pi - sum theta) / area|``).
        """
        yp = y.permute(0, 2, 3, 1)
        left = yp[:, :-2, 1:-1, :]
        right = yp[:, 2:, 1:-1, :]
        top = yp[:, 1:-1, :-2, :]
        down = yp[:, 1:-1, 2:, :]
        center = yp[:, 1:-1, 1:-1, :]
        left_top = yp[:, :-2, :-2, :]
        right_down = yp[:, 2:, 2:, :]

        v1 = (left - center).reshape(-1, 3)
        v2 = (left_top - center).reshape(-1, 3)
        v3 = (top - center).reshape(-1, 3)
        v4 = (right - center).reshape(-1, 3)
        v5 = (right_down - center).reshape(-1, 3)
        v6 = (down - center).reshape(-1, 3)

        eps_cos = 1e-6
        t1 = torch.acos(torch.clamp(F.cosine_similarity(v1, v2, dim=1), -1.0 + eps_cos, 1.0 - eps_cos))
        t2 = torch.acos(torch.clamp(F.cosine_similarity(v2, v3, dim=1), -1.0 + eps_cos, 1.0 - eps_cos))
        t3 = torch.acos(torch.clamp(F.cosine_similarity(v3, v4, dim=1), -1.0 + eps_cos, 1.0 - eps_cos))
        t4 = torch.acos(torch.clamp(F.cosine_similarity(v4, v5, dim=1), -1.0 + eps_cos, 1.0 - eps_cos))
        t5 = torch.acos(torch.clamp(F.cosine_similarity(v5, v6, dim=1), -1.0 + eps_cos, 1.0 - eps_cos))
        t6 = torch.acos(torch.clamp(F.cosine_similarity(v6, v1, dim=1), -1.0 + eps_cos, 1.0 - eps_cos))

        angle_deficit = (2.0 * math.pi) - t1 - t2 - t3 - t4 - t5 - t6
        if mode == "area":
            a1 = 0.5 * torch.norm(torch.linalg.cross(v1, v2, dim=-1), dim=-1)
            a2 = 0.5 * torch.norm(torch.linalg.cross(v2, v3, dim=-1), dim=-1)
            a3 = 0.5 * torch.norm(torch.linalg.cross(v3, v4, dim=-1), dim=-1)
            a4 = 0.5 * torch.norm(torch.linalg.cross(v4, v5, dim=-1), dim=-1)
            a5 = 0.5 * torch.norm(torch.linalg.cross(v5, v6, dim=-1), dim=-1)
            a6 = 0.5 * torch.norm(torch.linalg.cross(v6, v1, dim=-1), dim=-1)
            area_all = a1 + a2 + a3 + a4 + a5 + a6 + 1e-6
            vals = torch.abs(angle_deficit / area_all)
        elif mode == "angle_sq":
            vals = angle_deficit ** 2
        elif mode == "angle":
            vals = torch.abs(angle_deficit)
        else:
            raise ValueError(f"Unsupported gauss loss mode: {mode}")

        masked = vals * gauss_mask.reshape(-1)
        return torch.sum(masked) * self._safe_norm_factor(gauss_mask, y.size(0))

    def compute_total_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
        gauss_mask: torch.Tensor,
        fairness_mask: torch.Tensor,
        w_prox: float = 1.0,
        w_fair: float = 0.0,
        w_gauss: float = 2.0,
        prox_mode: str = "local_minima_sq",
        gauss_mode: str = "angle",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if prox_mode == "local_minima_sq":
            l_prox = self.mask_local_minima(x, y, mask, squared=True)
        elif prox_mode == "local_minima":
            l_prox = self.mask_local_minima(x, y, mask, squared=False)
        elif prox_mode == "mse":
            l_prox = self.mask_mse(x, y, mask)
        elif prox_mode == "mae":
            l_prox = self.mask_mae(x, y, mask)
        else:
            raise ValueError(f"Unsupported prox_mode: {prox_mode}")

        l_fair = self.mask_fairness(y, fairness_mask)
        l_gauss = self.mask_gauss(y, gauss_mask, mode=gauss_mode)
        total = w_prox * l_prox + w_fair * l_fair + w_gauss * l_gauss

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_prox": float(l_prox.detach().item()),
            "loss_fair": float(l_fair.detach().item()),
            "loss_gauss": float(l_gauss.detach().item()),
        }
        return total, metrics
