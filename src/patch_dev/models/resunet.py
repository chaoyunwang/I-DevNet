"""ResUNet architectures for masked 2D grid surface optimization.

Layer names (m_head, m_down1..3, m_body, m_up3..1, m_tail) match the published
checkpoints so state_dicts load with ``strict=True``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from . import basicblock as B
from .cbam import CBAM


def _get_downsample_block(mode: str):
    if mode == "avgpool":
        return B.downsample_avgpool
    if mode == "maxpool":
        return B.downsample_maxpool
    if mode == "strideconv":
        return B.downsample_strideconv
    raise NotImplementedError(f"downsample mode [{mode}] is not found")


def _get_upsample_block(mode: str):
    if mode == "upconv":
        return B.upsample_upconv
    if mode == "pixelshuffle":
        return B.upsample_pixelshuffle
    if mode == "convtranspose":
        return B.upsample_convtranspose
    raise NotImplementedError(f"upsample mode [{mode}] is not found")


class ResUNet(nn.Module):
    """Residual U-Net with IMDBlocks operating on (B, 3, H, W) masked grid coordinates."""

    def __init__(
        self,
        in_nc: int = 3,
        out_nc: int = 3,
        nc: Sequence[int] = (16, 32, 64, 128),
        nb: int = 4,
        act_mode: str = "L",
        downsample_mode: str = "strideconv",
        upsample_mode: str = "convtranspose",
    ) -> None:
        super().__init__()
        self.m_head = B.conv(in_nc, nc[0], bias=False, mode="C")

        downsample_block = _get_downsample_block(downsample_mode)
        self.m_down1 = B.sequential(
            *[B.IMDBlock(nc[0], nc[0], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[0], nc[1], bias=False, mode="2"),
        )
        self.m_down2 = B.sequential(
            *[B.IMDBlock(nc[1], nc[1], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[1], nc[2], bias=False, mode="2"),
        )
        self.m_down3 = B.sequential(
            *[B.IMDBlock(nc[2], nc[2], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[2], nc[3], bias=False, mode="2"),
        )

        self.m_body = B.sequential(
            *[B.IMDBlock(nc[3], nc[3], bias=False, mode="C" + act_mode) for _ in range(nb)]
        )

        upsample_block = _get_upsample_block(upsample_mode)
        self.m_up3 = B.sequential(
            upsample_block(nc[3], nc[2], bias=False, mode="2"),
            *[B.IMDBlock(nc[2], nc[2], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_up2 = B.sequential(
            upsample_block(nc[2], nc[1], bias=False, mode="2"),
            *[B.IMDBlock(nc[1], nc[1], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_up1 = B.sequential(
            upsample_block(nc[1], nc[0], bias=False, mode="2"),
            *[B.IMDBlock(nc[0], nc[0], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )

        self.m_tail = B.conv(nc[0], out_nc, bias=False, mode="C")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        x1 = self.m_head(x)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        x = self.m_tail(x + x1)
        return x + x0

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class ResUNetCBAM(nn.Module):
    """ResUNet variant augmented with CBAM attention modules (experimental ablation)."""

    def __init__(
        self,
        in_nc: int = 3,
        out_nc: int = 3,
        nc: Sequence[int] = (16, 32, 64, 128),
        nb: int = 4,
        act_mode: str = "L",
        downsample_mode: str = "strideconv",
        upsample_mode: str = "convtranspose",
    ) -> None:
        super().__init__()
        self.m_head = B.conv(in_nc, nc[0], bias=False, mode="C")
        downsample_block = _get_downsample_block(downsample_mode)
        self.m_down1 = B.sequential(
            *[B.IMDBlock(nc[0], nc[0], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[0], nc[1], bias=False, mode="2"),
        )
        self.m_down2 = B.sequential(
            *[B.IMDBlock(nc[1], nc[1], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[1], nc[2], bias=False, mode="2"),
        )
        self.m_down3 = B.sequential(
            *[B.IMDBlock(nc[2], nc[2], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[2], nc[3], bias=False, mode="2"),
        )
        self.m_body = B.sequential(
            *[B.IMDBlock(nc[3], nc[3], bias=False, mode="C" + act_mode) for _ in range(nb)]
        )

        self.cbam1 = CBAM(nc[0])
        self.cbam2 = CBAM(nc[1])
        self.cbam3 = CBAM(nc[2])
        self.cbam4 = CBAM(nc[3])
        self.cbam_body = CBAM(nc[3])
        self.cbam_up3 = CBAM(nc[2])
        self.cbam_up2 = CBAM(nc[1])
        self.cbam_up1 = CBAM(nc[0])

        upsample_block = _get_upsample_block(upsample_mode)
        self.m_up3 = B.sequential(
            upsample_block(nc[3], nc[2], bias=False, mode="2"),
            *[B.IMDBlock(nc[2], nc[2], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_up2 = B.sequential(
            upsample_block(nc[2], nc[1], bias=False, mode="2"),
            *[B.IMDBlock(nc[1], nc[1], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_up1 = B.sequential(
            upsample_block(nc[1], nc[0], bias=False, mode="2"),
            *[B.IMDBlock(nc[0], nc[0], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_tail = B.conv(nc[0], out_nc, bias=False, mode="C")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        x1 = self.cbam1(self.m_head(x))
        x2 = self.cbam2(self.m_down1(x1))
        x3 = self.cbam3(self.m_down2(x2))
        x4 = self.cbam4(self.m_down3(x3))
        x = self.cbam_body(self.m_body(x4))
        x = self.cbam_up3(self.m_up3(x + x4))
        x = self.cbam_up2(self.m_up2(x + x3))
        x = self.cbam_up1(self.m_up1(x + x2))
        x = self.m_tail(x + x1)
        return x + x0

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class ResUNet4Channel(nn.Module):
    """4-channel (XYZ + mask) ResUNet+CBAM variant (experimental ablation)."""

    def __init__(
        self,
        in_nc: int = 4,
        out_nc: int = 3,
        nc: Sequence[int] = (32, 64, 128, 256),
        nb: int = 4,
        act_mode: str = "L",
        downsample_mode: str = "strideconv",
        upsample_mode: str = "convtranspose",
    ) -> None:
        super().__init__()
        self.m_head = B.conv(in_nc, nc[0], bias=False, mode="C")
        downsample_block = _get_downsample_block(downsample_mode)
        self.m_down1 = B.sequential(
            *[B.IMDBlock(nc[0], nc[0], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[0], nc[1], bias=False, mode="2"),
        )
        self.m_down2 = B.sequential(
            *[B.IMDBlock(nc[1], nc[1], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[1], nc[2], bias=False, mode="2"),
        )
        self.m_down3 = B.sequential(
            *[B.IMDBlock(nc[2], nc[2], bias=False, mode="C" + act_mode) for _ in range(nb)],
            downsample_block(nc[2], nc[3], bias=False, mode="2"),
        )
        self.m_body = B.sequential(
            *[B.IMDBlock(nc[3], nc[3], bias=False, mode="C" + act_mode) for _ in range(nb)]
        )

        self.cbam1 = CBAM(nc[0])
        self.cbam2 = CBAM(nc[1])
        self.cbam3 = CBAM(nc[2])
        self.cbam4 = CBAM(nc[3])
        self.cbam_body = CBAM(nc[3])
        self.cbam_up3 = CBAM(nc[2])
        self.cbam_up2 = CBAM(nc[1])
        self.cbam_up1 = CBAM(nc[0])

        upsample_block = _get_upsample_block(upsample_mode)
        self.m_up3 = B.sequential(
            upsample_block(nc[3], nc[2], bias=False, mode="2"),
            *[B.IMDBlock(nc[2], nc[2], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_up2 = B.sequential(
            upsample_block(nc[2], nc[1], bias=False, mode="2"),
            *[B.IMDBlock(nc[1], nc[1], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_up1 = B.sequential(
            upsample_block(nc[1], nc[0], bias=False, mode="2"),
            *[B.IMDBlock(nc[0], nc[0], bias=False, mode="C" + act_mode) for _ in range(nb)],
        )
        self.m_tail = B.conv(nc[0], out_nc, bias=False, mode="C")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x[:, :3, :, :]
        x1 = self.cbam1(self.m_head(x))
        x2 = self.cbam2(self.m_down1(x1))
        x3 = self.cbam3(self.m_down2(x2))
        x4 = self.cbam4(self.m_down3(x3))
        x = self.cbam_body(self.m_body(x4))
        x = self.cbam_up3(self.m_up3(x + x4))
        x = self.cbam_up2(self.m_up2(x + x3))
        x = self.cbam_up1(self.m_up1(x + x2))
        x = self.m_tail(x + x1)
        return x + x0

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def build_model(arch: str = "resunet") -> nn.Module:
    """Instantiate a model architecture by name."""
    key = arch.lower()
    if key == "resunet":
        return ResUNet()
    if key in ("resunet_cbam", "resunetcbam"):
        return ResUNetCBAM()
    if key in ("resunet_4ch", "resunet_4channel", "resunet4channel"):
        return ResUNet4Channel()
    raise ValueError(f"Unknown architecture: {arch}")


def load_resunet_checkpoint(
    model_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    arch: str = "resunet",
) -> nn.Module:
    """Load a trained ResUNet checkpoint strictly onto the target device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = build_model(arch).to(device)
    state_dict = torch.load(str(model_path), map_location=device, weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model
