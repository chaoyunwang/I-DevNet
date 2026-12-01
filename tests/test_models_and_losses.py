"""Tests for ResUNet model loading, masked losses, and 2-epoch training loop."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from patch_dev import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from patch_dev.models.resunet import ResUNet, load_resunet_checkpoint
from patch_dev.training.dataset import MaskedGridDataset
from patch_dev.training.losses import MaskedPatchLoss
from patch_dev.training.trainer import Trainer, set_seed


class TestModelsAndLosses(unittest.TestCase):
    def test_resunet_forward_and_checkpoints(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        net = ResUNet()
        y = net(x)
        self.assertEqual(y.shape, (2, 3, 64, 64))

        for ckpt in (DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH):
            loaded = load_resunet_checkpoint(ckpt, device="cpu")
            with torch.no_grad():
                out = loaded(x)
            self.assertEqual(out.shape, (2, 3, 64, 64))
            self.assertTrue(torch.isfinite(out).all())

        if torch.cuda.is_available():
            loaded_gpu = load_resunet_checkpoint(DEFAULT_COARSE_PTH, device="cuda")
            with torch.no_grad():
                out_gpu = loaded_gpu(x.cuda())
            self.assertTrue(torch.isfinite(out_gpu).all())

    def test_all_masked_losses_finite_and_differentiable(self) -> None:
        ds = MaskedGridDataset(REPO_ROOT / "examples" / "grid_samples", mode="train", aug_high=0.0)
        x, mask, gm, fm = ds[0]
        x = x.unsqueeze(0).requires_grad_(True)
        mask = mask.unsqueeze(0)
        gm = gm.unsqueeze(0)
        fm = fm.unsqueeze(0)

        net = ResUNet()
        y = net(x) * mask
        crit = MaskedPatchLoss()

        for gmode in ("angle", "angle_sq", "area"):
            loss, metrics = crit.compute_total_loss(
                x=x,
                y=y,
                mask=mask,
                gauss_mask=gm,
                fairness_mask=fm,
                w_prox=1.0,
                w_fair=1.0,
                w_gauss=2.0,
                prox_mode="local_minima_sq",
                gauss_mode=gmode,
            )
            self.assertTrue(torch.isfinite(loss), msg=f"Non-finite loss for gauss_mode={gmode}")
            self.assertGreater(metrics["loss_total"], 0.0)

        loss.backward()
        has_grad = any(p.grad is not None and torch.any(p.grad != 0) for p in net.parameters())
        self.assertTrue(has_grad)

    def test_two_epoch_training_smoke_updates_weights(self) -> None:
        set_seed(42)
        tmp_dir = Path(tempfile.mkdtemp(prefix="patchdev_train_test_"))
        try:
            train_ds = MaskedGridDataset(REPO_ROOT / "examples" / "grid_samples", mode="train", preload=True)
            val_ds = MaskedGridDataset(REPO_ROOT / "examples" / "grid_samples", mode="test", preload=True)
            net = ResUNet()
            before_w = net.m_head.weight.detach().clone()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4)

            trainer = Trainer(
                net=net,
                train_set=train_ds,
                val_set=val_ds,
                optimizer=opt,
                output_dir=tmp_dir,
                batch_size=2,
                save_every=0,
                use_tensorboard=False,
            )
            history = trainer.run(num_epochs=2)
            self.assertEqual(len(history), 2)
            self.assertTrue((tmp_dir / "best_model.pth").exists())
            self.assertTrue((tmp_dir / "history.json").exists())
            after_w = net.m_head.weight.detach()
            self.assertFalse(torch.allclose(before_w, after_w), "Weights did not update; optimizer.step() missing?")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
