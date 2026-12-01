"""Dataset loader for (N, N, 4) masked surface patch grids."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from ..geometry.mask_ops import convert_mask, normalize_mask


def random_rotation_matrix_diag_qr(
    low: float = 0.0,
    high: float = 0.3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Online random affine + QR-orthogonal augmentation matrix used during training."""
    if rng is None:
        rand_mat = np.random.uniform(low, high, size=(3, 3))
        q, _ = np.linalg.qr(np.random.rand(3, 3))
    else:
        rand_mat = rng.uniform(low, high, size=(3, 3))
        q, _ = np.linalg.qr(rng.random((3, 3)))
    np.fill_diagonal(rand_mat, 1.0)
    return np.dot(rand_mat, q)


class MaskedGridDataset(Dataset):
    """PyTorch Dataset reading ``(H, W, 4)`` masked surface grid `.npy` files."""

    def __init__(
        self,
        root_dir: Union[str, Path],
        mode: str = "train",
        preload: bool = False,
        aug_low: float = 0.0,
        aug_high: float = 0.3,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.preload = preload
        self.aug_low = aug_low
        self.aug_high = aug_high

        split_dir = Path(root_dir) / mode
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Dataset split directory does not exist: {split_dir}")

        self.files: List[Path] = sorted(split_dir.glob("*.npy"))
        if not self.files:
            raise ValueError(f"No .npy files found in {split_dir}")

        self._cache: Optional[List[np.ndarray]] = None
        if self.preload:
            self._cache = [np.load(str(p)) for p in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        arr = self._cache[idx] if self._cache is not None else np.load(str(self.files[idx]))
        mask_raw = arr[:, :, -1:]
        noisy = arr[:, :, :-1].astype(np.float64, copy=True)

        if self.mode == "train" and self.aug_high > 0.0:
            rot = random_rotation_matrix_diag_qr(low=self.aug_low, high=self.aug_high)
            noisy = np.dot(noisy, rot)

        mask, gauss_mask, fairness_mask = convert_mask(mask_raw)
        noisy = noisy * mask
        noisy, _, _ = normalize_mask(noisy, mask)

        # Convert HWC -> CHW float32 tensors directly (avoids torchvision uint8/dtype quirks)
        x_t = torch.from_numpy(np.ascontiguousarray(noisy.transpose(2, 0, 1))).float()
        m_t = torch.from_numpy(np.ascontiguousarray(mask.transpose(2, 0, 1))).float()
        gm_t = torch.from_numpy(np.ascontiguousarray(gauss_mask.transpose(2, 0, 1))).float()
        fm_t = torch.from_numpy(np.ascontiguousarray(fairness_mask.transpose(2, 0, 1))).float()
        return x_t, m_t, gm_t, fm_t
