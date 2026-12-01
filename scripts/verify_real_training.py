"""Experiment 4: Real GPU training convergence on real `.npy` samples from `F:` (Stage 1 & Coarse-to-Fine)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev import DEFAULT_COARSE_PTH
from patch_dev.evaluation.metrics import compute_developability_metrics
from patch_dev.geometry.mask_ops import convert_mask, normalize_mask
from patch_dev.geometry.mesh_utils import load_mesh_preserve_topology
from patch_dev.inference.optimizer import PatchDevelopableOptimizer
from patch_dev.models.resunet import build_model
from patch_dev.training.dataset import random_rotation_matrix_diag_qr
from patch_dev.training.trainer import Trainer, set_seed


class _SubsetNpyDataset(Dataset):
    """Read-only deterministic subset loader avoiding multi-GB disk duplication."""

    def __init__(self, files: List[Path], augment: bool = False) -> None:
        self.arrays = [np.load(str(p)) for p in files]
        self.augment = augment
        self.tf = transforms.Compose([transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        arr = self.arrays[idx]
        mask = arr[:, :, -1:]
        coords = arr[:, :, :-1]
        if self.augment:
            coords = np.dot(coords, random_rotation_matrix_diag_qr(0.0, 0.3))
        m_exp, g_mask, f_mask = convert_mask(mask)
        coords = coords * m_exp
        coords, _, _ = normalize_mask(coords, m_exp)
        return (
            self.tf(coords).float(),
            self.tf(m_exp).float(),
            self.tf(g_mask).float(),
            self.tf(f_mask).float(),
        )


def _select_real_files(split_dir: Path, count: int) -> List[Path]:
    all_files = sorted(split_dir.glob("*.npy"))
    step = max(1, len(all_files) // count)
    picked = []
    for p in all_files[::step]:
        arr = np.load(str(p))
        if np.sum(arr[:, :, -1] > 0) >= 1000:
            picked.append(p)
        if len(picked) >= count:
            break
    return picked


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify real GPU training convergence on real dataset subset.")
    p.add_argument(
        "--source-dir",
        default=str(REPO_ROOT / "examples" / "grid_samples"),
    )
    p.add_argument("--output-dir", default=str(REPO_ROOT / "experiments" / "training_verify"))
    p.add_argument("--n-train", type=int, default=512)
    p.add_argument("--n-val", type=int, default=128)
    p.add_argument("--scratch-epochs", type=int, default=15)
    p.add_argument("--finetune-epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)
    src = Path(args.source_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_files = _select_real_files(src / "train", args.n_train)
    val_files = _select_real_files(src / "test", args.n_val)
    print(f"Loaded real subset on {device}: train={len(train_files)}, val={len(val_files)}")

    ds_train = _SubsetNpyDataset(train_files, augment=True)
    ds_val = _SubsetNpyDataset(val_files, augment=False)

    # 1. Stage 1 from-scratch convergence verification (MAE + Area Gauss)
    s1_dir = out_dir / "_tmp_stage1"
    net1 = build_model("resunet").to(device)
    opt1 = torch.optim.AdamW(net1.parameters(), lr=1e-4)
    tr1 = Trainer(
        net=net1, train_set=ds_train, val_set=ds_val, optimizer=opt1, output_dir=s1_dir,
        batch_size=args.batch_size, w_prox=5.0, w_fair=1.0, w_gauss=1.0,
        prox_mode="mae", gauss_mode="area", save_every=0, use_tensorboard=False,
    )
    hist_s1 = tr1.run(num_epochs=args.scratch_epochs)

    # 2. Coarse-to-Fine Angle-Deficit Fine-Tuning from coarse_model.pth
    s5_dir = out_dir / "_tmp_stage5"
    net5 = build_model("resunet").to(device)
    opt5 = torch.optim.AdamW(net5.parameters(), lr=1e-5)
    tr5 = Trainer(
        net=net5, train_set=ds_train, val_set=ds_val, optimizer=opt5, output_dir=s5_dir,
        batch_size=args.batch_size, w_prox=1.0, w_fair=0.0, w_gauss=2.0,
        prox_mode="local_minima_sq", gauss_mode="angle", save_every=0,
        load_model=DEFAULT_COARSE_PTH, use_tensorboard=False,
    )
    hist_s5 = tr5.run(num_epochs=args.finetune_epochs)
    s5_ckpt = s5_dir / "best_model.pth"

    # Build in-memory opt2 arrays using freshly trained Stage 5 checkpoint
    net5.eval()
    opt2_train_arrs, opt2_val_arrs = [], []
    with torch.no_grad():
        for src_ds, dst_list in [(ds_train, opt2_train_arrs), (ds_val, opt2_val_arrs)]:
            for arr in src_ds.arrays:
                m = arr[:, :, -1:]
                xn, _, _ = normalize_mask(arr[:, :, :-1], m)
                xt = torch.from_numpy(xn.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0).to(device)
                yn = net5(xt)[0].detach().cpu().numpy().transpose(1, 2, 0)
                yp, _, _ = normalize_mask(yn, m)
                dst_list.append(np.concatenate([yp.astype(np.float32), m.astype(np.float32)], axis=-1))

    class _ArrDS(_SubsetNpyDataset):
        def __init__(self, arrs, augment: bool):
            self.arrays = arrs
            self.augment = augment
            self.tf = transforms.Compose([transforms.ToTensor()])

    s6_dir = out_dir / "_tmp_stage6"
    net6 = build_model("resunet").to(device)
    opt6 = torch.optim.AdamW(net6.parameters(), lr=1e-5)
    tr6 = Trainer(
        net=net6, train_set=_ArrDS(opt2_train_arrs, True), val_set=_ArrDS(opt2_val_arrs, False),
        optimizer=opt6, output_dir=s6_dir, batch_size=args.batch_size,
        w_prox=1.0, w_fair=0.0, w_gauss=1.0, prox_mode="local_minima_sq", gauss_mode="angle",
        save_every=0, load_model=s5_ckpt, use_tensorboard=False,
    )
    hist_s6 = tr6.run(num_epochs=args.finetune_epochs)
    s6_ckpt = s6_dir / "best_model.pth"

    # Verify freshly trained Coarse+Fine weights actually optimize patch_811v.obj
    mesh_p = load_mesh_preserve_topology(REPO_ROOT / "examples" / "patches" / "patch_811v.obj")
    v_in, f_in = np.asarray(mesh_p.vertices, dtype=np.float64), np.asarray(mesh_p.faces, dtype=np.int64)
    k_in = compute_developability_metrics(v_in, f_in)["K_mean"]
    fresh_opt = PatchDevelopableOptimizer(s5_ckpt, s6_ckpt, device=str(device))
    res_p = fresh_opt.optimize_patch(v_in, f_in, opt_iters=2)
    k_fresh = compute_developability_metrics(res_p["vertices_opt"], f_in)["K_mean"]
    red_pct = (k_in - k_fresh) / max(k_in, 1e-12) * 100.0

    # Plot curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    e1 = [r["epoch"] for r in hist_s1]
    axes[0].plot(e1, [r["train_loss_total"] for r in hist_s1], "o-", label="Train Total Loss")
    axes[0].plot(e1, [r["val_loss_total"] for r in hist_s1], "s--", label="Val Total Loss")
    axes[0].set_title(f"Stage 1 From-Scratch Convergence ({len(train_files)} real patches)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MAE + Area-Gauss Loss")
    axes[0].grid(True, alpha=0.35); axes[0].legend()

    e5 = [r["epoch"] for r in hist_s5]
    e6 = [r["epoch"] + len(e5) for r in hist_s6]
    axes[1].plot(e5, [r["val_loss_gauss"] for r in hist_s5], "o-", label="Stage 5 Coarse Val Angle-Gauss")
    axes[1].plot(e6, [r["val_loss_gauss"] for r in hist_s6], "s-", label="Stage 6 Fine (opt2) Val Angle-Gauss")
    axes[1].set_title(f"Coarse->Fine Angle-Deficit (patch_811v K_mean -{red_pct:.1f}%)")
    axes[1].set_xlabel("Cumulative Epoch"); axes[1].set_ylabel("Masked Angle-Deficit Loss")
    axes[1].grid(True, alpha=0.35); axes[1].legend()

    fig.tight_layout()
    fig.savefig(str(out_dir / "training_curves.png"), dpi=200)
    plt.close(fig)

    summary = {
        "device": str(device),
        "n_train": len(train_files),
        "n_val": len(val_files),
        "stage1_from_scratch": hist_s1,
        "stage5_coarse_finetune": hist_s5,
        "stage6_fine_opt2": hist_s6,
        "fresh_model_patch811v_eval": {"K_mean_in": k_in, "K_mean_fresh_opt": k_fresh, "K_reduction_pct": red_pct},
    }
    (out_dir / "training_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Cleanup heavy temporary .pth files cleanly
    import shutil
    for d in (s1_dir, s5_dir, s6_dir):
        if d.exists():
            shutil.rmtree(d)

    print(
        f"Training verification complete: Stage1 val {hist_s1[0]['val_loss_total']:.1f}->{hist_s1[-1]['val_loss_total']:.1f} | "
        f"Fresh model patch_811v K_mean {k_in:.6f}->{k_fresh:.6f} (-{red_pct:.2f}%)"
    )


if __name__ == "__main__":
    main()
