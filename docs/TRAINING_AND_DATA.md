# Training Lineage & Dataset Construction Guide / 模型训练谱系与数据构造全解析

> **Paper**: *Interactive Design of Developable Surfaces by Patch-based Learning* (CAD 2025)
>
> All exact counts, model filenames, hyperparameters, and loss values below were audited directly from the original training archive, Zhao et al. (2023) `block_data` benchmarks, and saved TensorBoard event logs.

---

## 0. Quickstart — Which Dataset Tier Should I Use?

Choose the reproducibility tier matching your hardware and storage budget (external datasets are downloaded & SHA256-verified via [`scripts/download_assets.py`](../scripts/download_assets.py); see [`CLOUD_DRIVE_ASSETS.md`](CLOUD_DRIVE_ASSETS.md)):

| Tier | Download | Samples | Typical Purpose & Runtime | Quickstart Command |
| --- | :---: | :---: | --- | --- |
| **Tier 1: Built-in Smoke** | `0 MB` *(in repo)* | `examples/grid_samples/` | End-to-end code, loss, `opt2` & ONNX export verification (`~1 min`) | `python scripts/run_training_curriculum.py --data-dir examples/grid_samples --output-dir runs/smoke --stages stage1,stage5,opt2,stage6,export --epochs-override 1 --batch-size 2` |
| **Tier 2: Stratified Real Subset** | `247.9 MiB` (`--subset`) | `2,500` train / `600` test | Fast GPU convergence & ablation experiments (`--mirror` supported) | `python scripts/download_assets.py --subset && python scripts/run_training_curriculum.py --data-dir datasets/real_sample_subset --output-dir runs/subset --stages stage0,stage1,stage2,stage5,opt2,stage6,export` |
| **Tier 3: Full Paper Dataset** | `2.72 GiB + 204 MiB` (`--full-dataset --block-data --input-block`) | `48,359` train / `6,259` test | Full 7-stage reproduction (`Stage 0..5 -> opt2 -> Stage 6 -> ONNX`) | `python scripts/download_assets.py --full-dataset --block-data --input-block` then Section 0.2 & Section 3 below |

### 0.2 Assembling the Full `48,359`-Patch Training Set from Downloaded Archives

Why does `--full-dataset` (`combine_sample_bezier_training0227.zip`) contain **`29,909` train / `6,259` test** `.npy` grids instead of `48,359`? Because `combine_sample_bezier_training0227` holds **Part 1 (`8,320` Bezier) + Part 2 (`21,589` Poisson `random_ring`)**, while the remaining **`18,450` near-developable sub-patches (Part 3b)** are built from `input_block` / `block_data`:

```bash
# 1. Download all raw training ingredients
python scripts/download_assets.py --full-dataset --block-data --input-block

# 2. Sample multi-resolution patches from Part 3a/3b block sources and merge into train/
mkdir -p datasets/full_48k/train datasets/full_48k/test
cp datasets/combine_sample_bezier_training0227/train/*.npy datasets/full_48k/train/
cp datasets/combine_sample_bezier_training0227/test/*.npy  datasets/full_48k/test/

for m in datasets/input_block/*.obj; do
    python scripts/prepare_dataset.py poisson-sample \
        --mesh "$m" --output-dir datasets/full_48k/train --num-patches 10 --min-splits 2 --max-splits 5
done

# 3. Remove narrow strips (< 1000 valid UV pixels), inspect counts, then build Coarse opt2
python scripts/prepare_dataset.py filter --data-dir datasets/full_48k/train --min-pixels 1000
python scripts/prepare_dataset.py inspect --data-dir datasets/full_48k
```

### 0.3 Expected Hardware, VRAM, Runtime & Reproducibility Scope

| Tier / Workload | Typical GPU VRAM | Approximate Wall-Clock (Single RTX 4090 24 GB) | Notes for Smaller GPUs |
| --- | :---: | --- | --- |
| **Tier 1 Smoke Curriculum** (`1` ep/stage) | `~1.8 GB` | `~20–40 sec` *(works on CPU too)* | Default `--batch-size 2` runs on any GPU/CPU |
| **Tier 2 Subset Curriculum** (`2,500` train) | `~4.2 GB` (`bs=64`) | `~15–25 min` for smoke epochs; `~2–4 h` full epochs | Halve `--batch-size` if `< 6 GB` VRAM |
| **Tier 3 Full Curriculum** (`48,359` train, `bs=256`) | `~10–14 GB` | Multi-hour to multi-day across 2,500+ total curriculum epochs | Use `--batch-size 64` or `128` on 8–12 GB GPUs and scale LR proportionally |
| **Pretrained Evaluation & Inference** | CPU or `~1.0 GB` | Table 1 eval `~5s`; 2-pass patch inference `~50 ms` | Pretrained `checkpoints/{coarse,fine}_model.{pth,onnx}` ship directly in Git |

> **Scope Transparency**: All quantitative Table 1 metrics, Section 4.2 patch benchmarks, post-processing convergence, Blender 5.0 addon operators, ONNX export equivalence, and end-to-end 1-epoch curriculum training (`stage1 -> stage5 -> opt2 -> stage6 -> export`) were freshly executed and verified on clean trees. Full 2,500+ epoch from-scratch training on all `48,359` patches uses the identical curriculum configs and trainer (`stages stage0..6`) documented below, rather than re-running multi-day historical training in CI. Also note that the 12 raw `.obj` source meshes for Part 2 (`random_ring`) are distributed as pre-sampled `(64, 64, 4)` `.npy` grids inside `--full-dataset`.

---

## 1. Complete Dataset Composition & Construction Pipeline (数据来源与构造细节)

Every training/test sample is stored as a `(64, 64, 4)` float32 `.npy` tensor (`[x, y, z, mask]`), normalized inside the masked valid region (`mask ∈ {0, 1}`) to centroid `0` and max L2 norm `1` (`normalize_mask`).

### 1.1 Three Original Data Sources

| Part | Source Strategy | Original Generator / Source Files | Clean Module in This Repo | Raw Count (Train / Test) | Final `opt2` Count (after `<1000` filter) |
| --- | --- | --- | --- | --- | --- |
| **Part 1** | Smooth parametric **Bezier surfaces** + real/random masks | `GSO-NET-developable_surface_dataset/b-spline-surface.py` + `add_mask_tobezier.py` | [`src/patch_dev/dataset/bezier_surface.py`](../src/patch_dev/dataset/bezier_surface.py) | **8,320 / 2,081** (10,401 total) | **8,320 / 2,081** |
| **Part 2** | **Multi-resolution Poisson/ring-depth patches** (`random_ring`) | `sample_face_get_uv.py` + `patch_ghrough_all_parrael_possion.py` (`f_num = 6 * depth^2`) | [`src/patch_dev/dataset/generator.py`](../src/patch_dev/dataset/generator.py) | **21,589 / 4,178** (25,767 total) | **21,589 / 4,178** |
| **Part 3a** | **Near-developable blocks** extracted from Zhao et al. (2023) | 237 pairs in `block_data/{input,output}` -> `block_face_get_uv.py` + `untitled.py` | `extract_near_developable_patches` | **4,000** (`input_block/`) | *(sub-sampled below)* |
| **Part 3b** | **Sub-sampled near-developable blocks** (10 sub-patches/block) | `sample_block.py` / `untitled-Copy1.py` (`spl_num ∈ [2, 5]`) | `sample_multiresolution_patches` | **39,774** (train only) | **18,450** *(21,324 removed with `mask.sum() < 1000`)* |
| **Total** | **`combine_sample_bezier_training0227_copy_opt2`** | Filtered via `untitled-Copy2.py` + coarse inference via `construct_opt_dataset.py` | `scripts/prepare_dataset.py` + `scripts/build_fine_dataset.py` | **75,942 / 6,259** (unfiltered copy) | **48,359 / 6,259** (54,618 total) |

#### Exact Source Models for Part 2 (`random_ring`, `25,767` patches)
- **10 Training Models (21,589 patches)**:
  `bear` (2,946), `bunny` (2,700), `fish` (2,437), `bird` (2,308), `dolphin` (2,253), `rabbit` (2,210), `cow` (1,942), `finger` (1,883), `dog` (1,802), `christmas` (1,108).
- **2 Held-Out Test Models (4,178 patches)**:
  `kitten` (2,134), `venus` (2,044).

#### Part 1 Bezier Surface Generation & Filtering Criteria
1. Sample random control grid dimensions `n_split ∈ [4, 20]`, `n_split1 ∈ [n_split, 20]`.
2. Control point coordinates: `x = i + U(-1, 1)`, `y = j + U(-1, 1)`, `z = U(0, 1) * (n_split + n_split1) / 2`.
3. Evaluate tensor-product Bezier surface on a `64 × 64` sub-interval `[u0, u1] × [v0, v1]` sampled with `length ∈ [0.3, 0.8]` inside `[0.1, 0.9]`.
4. Normalize via `pc_normalize` (zero centroid, unit max radius).
5. Quality filters (`b-spline-surface.py` line 234):
   - Boundary edge-length variance `var <= 0.5`
   - `K_pos <= 10000`, `K_neg >= -10000`, `K_abs <= 15000`, and `K_pos >= -K_neg`.
6. Attach masks sampled from real-mesh UV masks (`add_mask_tobezier.py`), or synthetic closed Bezier boundaries (`generate_bezier_mask`).

#### Part 3 Near-Developable Block Construction & Filtering
1. From Zhao et al. (2023) `EvoDevelop` (`237` input/output pairs), split each optimized developable output mesh into connected patch components.
2. Project patch face centroids back to the original input mesh via KD-tree nearest neighbor, dilate by 2 vertex/face rings to seal small projection holes, and UV-unwrap (`LSCM` / Blender `ANGLE_BASED`).
3. Sample each of the `4,000` blocks into `(64, 64, 4)` grids, then expand random ring sub-patches (`10` sub-patches per block) -> `39,774` sub-sampled patches.
4. Remove low-coverage samples where `sum(mask) < 1000` pixels (`~24%` grid occupancy threshold). Among the `39,774` sub-sampled patches, `21,324` narrow/slender strips had `< 1000` valid pixels and were filtered out, leaving `18,450` clean blocks (`8,320 + 21,589 + 18,450 = 48,359` training samples).

#### Online Data Augmentation & Stencil Erosion (`MaskedGridDataset` / `data_process.py`)
- Random 3D rotation orthogonalization: `random_rotation_matrix_diag_qr(low=0.0, high=0.3)` applied on the fly during training (`mode='train'`).
- Mask boundary handling:
  - `mask_exp`: input mask zero-padded on the `1`-pixel outer border (`M[0,:]=M[-1,:]=M[:,0]=M[:,-1]=0`).
  - `M_gauss`: eroded with `W_gc` (7-point hexagonal stencil: center + L/R/T/B/TL/BR).
  - `M_fair`: eroded with `W_fair` (5-point cross stencil: center + L/R/T/B).

### 1.2 Reproducible Dataset Commands

```bash
# 1. Inspect existing example dataset (or any full dataset)
python scripts/prepare_dataset.py inspect --data-dir examples/grid_samples

# 2. Generate smooth Bezier surfaces with validity masks
python scripts/prepare_dataset.py generate-bezier --output-dir outputs/bezier_demo --count 100 --attach-mask

# 3. Sample multi-resolution patches from a 3D mesh (f_num = 6 * depth^2)
python scripts/prepare_dataset.py poisson-sample --mesh examples/models/bunny/input.obj --output-dir outputs/ring_demo --num-patches 20

# 4. Extract near-developable patches from an input/target pair
python scripts/prepare_dataset.py near-dev --input-mesh examples/models/bunny/input.obj --target-mesh examples/models/bunny/zhao2023.obj --output-dir outputs/neardev_demo

# 5. Orchestrate all 3 dataset parts into train/ and test/ and filter < 1000 mask pixels
python scripts/prepare_dataset.py build-full-dataset \
    --output-dir outputs/full_dataset \
    --mesh-train-dir /path/to/10_train_meshes \
    --mesh-test-dir /path/to/2_test_meshes \
    --block-input-dir /path/to/block_data/input \
    --block-output-dir /path/to/block_data/output
```

---

## 2. Exact Multi-Stage Model Training Lineage (模型完整训练演进路线)

The final shipped models (`checkpoints/coarse_model.pth` and `checkpoints/fine_model.pth`) were **not** trained from random weights in one shot. They were produced through a **7-stage curriculum** verified by TensorBoard event logs inside `autodl-tmp.zip` and `mask_grid_0227.zip`:

### Architecture Choice (`ResUNet`, `2,820,832` params, 10.82 MB `.pth`)
- **Chosen**: 3-channel `ResUNet(in_nc=3, out_nc=3, nc=[16, 32, 64, 128], nb=4)` (`src/patch_dev/models/resunet.py`, matching `checkpoints/README.md`), masking happens inside data prep and loss computation (`y = net(x) * mask`).
- *(Abandoned early experiment on 2024-02-27..28)*: 4-channel input + CBAM (`ResUNet_cbam` / `ResUNet_4channel`, `nc=[32, 64, 128, 256]`, 43.19 MB in `auto_encoder.pth` / `pretrained/Developable_best.pth`), discarded in favor of the lighter 3-channel `ResUNet` for faster interactive CPU/ONNX inference.

### Chronological Training Table

| Stage | Historical Checkpoint Name | Date & TB Event Log | Dataset | Prox Mode | Gauss Mode | Weights `(w_prox, w_fair, w_gauss)` | LR & Epochs | Observed Loss Trajectory (from TB logs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Stage 0** | `pretrained_auto_en-de.pth` -> `checkpoint_init9000.pth` | `2023-12-25` -> `2024-02-28` | GSO-Net smooth surfaces (later masked) | `mse` | — | `(1, 0, 0)` | `1e-3`, init autoencoder | Identity mapping initialization |
| **Stage 1a** | `Developable_mae1000.pth` | `2024-02-28..29` (`1709125192`) | `29,909` train / `6,259` test | `mae` | `area` | `(10, 1, 1)` | `1e-4`, **983 ep** | Eval total `1473.28 -> 985.73` (`gauss 769.28 -> 442.04`) |
| *Side test* | `Developable_local300.pth` | `2024-02-29` (`1709171487`) | `29,909` train | `local_minima_sq (R=5)` | `area` | `(400, 1, 1)` | **327 ep** | Eval total `774.12 -> 700.86` (tested before resuming 1c) |
| **Stage 1c** | `Developable_mae1573.pth` (resumed from `mae1000`) | `2024-02-29` (`1709187709`) | `29,909` train | `mae` | `area` | `(5, 1, 1)` | `1e-4`, **+573 ep** | Eval total `673.13 -> 646.18` (`gauss 336.70 -> 289.41`) |
| **Stage 2** | `Developable_mae1573_local.pth` | `2024-04-01` (`1711963864`) | `29,909` train | `local_minima_sq (R=5)` | `area` | `(100, 50, 1.0)` | **242 ep** | Train total `470.07 -> 406.77` (`gauss 281.47 -> 228.34`) |
| **Stage 3** | `Developable_mae1573_local_block.pth` | `2024-04-01` (`1711975954`) | Added `4,000` near-dev blocks | `local_minima_sq (R=5)` | `area` | `(100, 50, 1.0)` | **128 ep** | Train `gauss 1385.68 -> 237.72` |
| **Stage 4** | `Developable_mae1573_local_block_subsample.pth` | `2024-04-01..02` (`1711985616`) | Filtered `48,359` train (`mask >= 1000`) | `local_minima_sq (R=5)` | `area` | `(100, 50, 1.0)` | **656 ep** | Train total `520.47 -> 364.49`, Eval `gauss 321.36 -> 193.43` |
| **Stage 5 (Coarse Model)** | `Developable_mae1573_local_block_subsample_fine_angle_weight2.pth` -> **`checkpoints/coarse_model.{pth,onnx}`** | `2024-06-09..11` (`1717930060` + `1717937018` + sweep `weight1..4`) | Filtered `48,359` train / `6,259` test | `local_minima_sq (R=5)` | `angle` (`\|2π - Σθ\|`) | **`(1, 0, 2)`** *(tested `w_gauss ∈ {1,2,3,4}`)* | `1e-5`, `bs=256`, AdamW | Pure angle deficit `Eval loss_gauss 0.01547 -> 0.00981` |
| **Stage 6 (Fine Model)** | `Developable_mae1573_local_block_subsample_fine_angle_weight1_opt2.pth` -> **`checkpoints/fine_model.{pth,onnx}`** | `2024-06-11..12` | **`opt2`** (`48,359` train / `6,259` test inferred by Coarse Model) | `local_minima_sq (R=5)` | `angle` (`\|2π - Σθ\|`) | **`(1, 0, 1)`** | `1e-5`, `bs=256`, AdamW | Secondary residual refinement (`Coarse -> Fine`) |

### Key Implementation Observations
1. **Why switch from `area` Gaussian to pure angle deficit `|2π - Σθ|` in Stage 5?** Dividing by triangle fan area (`area_all`) blows up near thin sliver border triangles; switching to unweighted angle deficit `|2π - Σθ|` (scale-invariant in 3D!) eliminated exploding gradients and stabilized fine-tuning at `lr=1e-5` with `w_fair=0`.
2. **Double Normalization for `opt2`**: In `construct_opt_dataset.py` (now `scripts/build_fine_dataset.py`), inputs are `normalize_mask`-ed before feeding the Coarse Model, AND the Coarse Model's output is `normalize_mask`-ed **again** before saving `opt2`.
3. **Bugs fixed in clean `Trainer`**: The historical `nntools.py` omitted `self.optimizer.step()` inside one intermediate copy and lacked `torch.no_grad()` + `val_loader` separation in places; [`src/patch_dev/training/trainer.py`](../src/patch_dev/training/trainer.py) fixes all of these with gradient clipping (`1e-3`).

---

## 3. Running Training & Curriculum Reproduction

### Run a Single Stage Using Exact Historical Configs

```bash
# Stage 0: Autoencoder initialization
python scripts/train.py --config configs/train_stage0_pretrain.yaml --data-dir /path/to/dataset --output-dir outputs/stage0

# Stage 1: MAE + area Gaussian
python scripts/train.py --config configs/train_stage1_mae.yaml --data-dir /path/to/dataset --pretrain-model outputs/stage0/best_model.pth --output-dir outputs/stage1

# Stage 2-4: Regional local minima (R=5)
python scripts/train.py --config configs/train_stage2_local.yaml --data-dir /path/to/dataset --pretrain-model outputs/stage1/best_model.pth --output-dir outputs/stage2

# Stage 5: Coarse Model (angle deficit, w_gauss=2)
python scripts/train.py --config configs/train_stage5_coarse_angle.yaml --data-dir /path/to/dataset --pretrain-model outputs/stage2/best_model.pth --output-dir outputs/stage5_coarse

# Build opt2 dataset with Coarse Model
python scripts/build_fine_dataset.py --input-dir /path/to/dataset --output-dir /path/to/dataset_opt2 --checkpoint outputs/stage5_coarse/best_model.pth

# Stage 6: Fine Model on opt2 (angle deficit, w_gauss=1)
python scripts/train.py --config configs/train_stage6_fine_opt2.yaml --data-dir /path/to/dataset_opt2 --pretrain-model outputs/stage5_coarse/best_model.pth --output-dir outputs/stage6_fine

# Export ONNX for real-time Blender / CPU inference
python scripts/export_onnx.py --checkpoint outputs/stage5_coarse/best_model.pth --output outputs/coarse_model.onnx --verify
python scripts/export_onnx.py --checkpoint outputs/stage6_fine/best_model.pth --output outputs/fine_model.onnx --verify
```

### Or Orchestrate the Whole Curriculum in One Command

```bash
# Quick 1-epoch smoke curriculum on included sample grids
python scripts/run_training_curriculum.py \
    --data-dir examples/grid_samples \
    --output-dir outputs/curriculum_smoke \
    --stages stage1,stage5,opt2,stage6,export \
    --epochs-override 1 \
    --batch-size 2

# Full curriculum on real dataset
python scripts/run_training_curriculum.py \
    --data-dir /path/to/combine_sample_bezier_training0227_copy \
    --output-dir outputs/full_curriculum \
    --stages stage0,stage1,stage2,stage5,opt2,stage6,export
```
