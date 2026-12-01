# I-DevNet

## Interactive Design of Developable Surfaces by Patch-based Learning

[![CAD](https://img.shields.io/badge/Computer--Aided%20Design-Accepted-success.svg)](https://www.sciencedirect.com/science/article/pii/S0010448525001319)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project-Page-1D4E89.svg)](https://chaoyunwang.github.io/I-DevNet/)
[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Studio-FFD21E.svg)](https://huggingface.co/spaces/Chao-Yun/I-DevNet)
[![HuggingFace Models](https://img.shields.io/badge/🤗%20HuggingFace-Models-blue.svg)](https://huggingface.co/Chao-Yun/I-DevNet)
[![HuggingFace Datasets](https://img.shields.io/badge/🤗%20HuggingFace-Datasets%20%26%20Scenes-teal.svg)](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![Blender](https://img.shields.io/badge/Blender-3.6%20%7C%204.x%20%7C%205.x-E87D0D.svg)](blender_addons/README.md)

**Official implementation of *"Interactive Design of Developable Surfaces by Patch-based Learning"***

**Accepted by *Computer-Aided Design (CAD)*, Vol. 103970, 2025**

> **Authors:** Chaoyun Wang¹, Jianlei Wang¹, Chengcheng Tang², Nanning Zheng¹, Caigui Jiang¹\*
>
> **Institutes:** ¹Xi'an Jiaotong University, ²Meta Reality Labs

[**[Paper (ScienceDirect)]**](https://www.sciencedirect.com/science/article/pii/S0010448525001319) | [**[Project Page]**](https://chaoyunwang.github.io/I-DevNet/) | [**[HF Live 3D Studio]**](https://huggingface.co/spaces/Chao-Yun/I-DevNet) | [**[HF Pretrained Weights]**](https://huggingface.co/Chao-Yun/I-DevNet) | [**[HF Datasets & Scenes]**](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data) | [**[Data & Assets Guide]**](docs/CLOUD_DRIVE_ASSETS.md) | [**[Verification Report]**](docs/VERIFICATION_REPORT.md)

![I-DevNet Teaser](assets/teaser.jpg)

---

### News
* **[2025.09.06]** Accepted by *Computer-Aided Design (CAD)*.
* **[Release v1.0]** Complete reproducible codebase, pretrained PyTorch & ONNX checkpoints, Blender 3.6–5.x interactive addon, benchmarks (`Bunny`, `Dog`, `Kitten` + 25 Section 4.2 patches), figure scripts, and Academic Project Page released.

---

### Overview

Surface patches with arbitrary boundaries and irregular triangular topologies are mapped into regular `64 × 64` masked geometry images via angle-preserving LSCM parameterization and bidirectional barycentric sampling. A coarse-to-fine `ResUNet` neural network optimizes developability in milliseconds, enabling two flagship interactive applications:

1. **Real-Time Drag-and-Drop Patch Design**: Interactive control-point / lattice deformation with live developability optimization (`~40–60 ms` 2-pass inference).
2. **Interactive Piecewise Developable Approximation**: Human-in-the-loop semantic seam cutting, parallel patch optimization, two-stage analytical-gradient post-processing (slit boundary smoothing + Algorithm 1 interior refinement), and A4 papercraft PDF unfolding.

---

### Repository Structure

```
I-DevNet/
├── assets/teaser.jpg            # Paper teaser overview image
├── checkpoints/                 # Pretrained Coarse & Fine weights (.pth and .onnx)
├── configs/                     # Training & post-processing YAML configs (Stages 0, 1, 2, 5, 6)
├── examples/
│   ├── patches/                 # Single patches (fair/CAD, hole, multi-resolution sampled)
│   ├── paper_patches/           # Exact 25 Section 4.2 patch pairs (Figs. 8-13) + manifest.json
│   ├── models/{bunny,dog,kitten}/ # Table 1 benchmark meshes, seams (582/444/1000) & baselines
│   └── grid_samples/{train,test}/ # (64, 64, 4) masked-grid .npy smoke-test split
├── src/patch_dev/
│   ├── models/                  # ResUNet, ResUNetCBAM, ResUNet4Channel, BasicSR blocks
│   ├── geometry/                # Mask ops, pure-SciPy LSCM UV, internal-slit disk splitting & sampling
│   ├── training/                # Masked regional/fairness/Gaussian losses, Dataset, Trainer
│   ├── inference/               # Unified PyTorch / ONNX coarse-to-fine PatchDevelopableOptimizer
│   ├── postprocess/             # Stage 1 slit boundary + Stage 2 Algorithm 1 + patch merging
│   ├── dataset/                 # Bezier mask, near-developable & Poisson patch generators
│   ├── evaluation/              # Eq. (7) Hausdorff & Gaussian curvature metrics + plotting
│   └── fabrication/             # Standalone 2D unfolding, A4 packing, papercraft PDF export
├── scripts/                     # Standalone CLI scripts (train, curriculum, download_assets, infer, eval, reproduce)
│   └── figures/                 # Headless paper figure reproduction & Blender Workbench renderer
├── blender_addons/
│   └── patch_dev_addon/         # Unified Blender 3.6 / 4.x / 5.x interactive addon suite
├── blender_scenes/              # Render notes & README (.blend scenes downloaded via scripts/download_assets.py)
├── tests/                       # 21 unit, CLI, addon-packaging & release-hygiene tests
└── docs/                        # Training lineage, figure guide, external data manifest, verification report
```

### Data & External Assets Hosting Matrix

To keep `git clone` fast (`~61 MB`), code, pretrained weights, and paper evaluation fixtures live directly in GitHub, while multi-gigabyte training datasets and `.blend` Studio files are hosted externally with SHA256 verification via [`scripts/download_assets.py`](scripts/download_assets.py):

| Artifact Group | Location | Size | What Is Included |
| --- | --- | :---: | --- |
| **Core Repo & Benchmarks** | GitHub (`release/v1.0`) | `~61 MB` | Source code, `checkpoints/{coarse,fine}_model.{pth,onnx}`, Table 1 meshes & seams (`Bunny`, `Dog`, `Kitten`), all 25 Section 4.2 patches, `examples/grid_samples/` smoke split |
| **Pretrained Weights** | [HF Model Hub (`Chao-Yun/I-DevNet`)](https://huggingface.co/Chao-Yun/I-DevNet) | `~43 MB` | Standalone mirror of `coarse_model.{pth,onnx}` & `fine_model.{pth,onnx}` streamed by Web Studio & the Blender Addon |
| **Large Datasets, Scenes & Archives** | [HF Dataset Hub (`Chao-Yun/I-DevNet-Data`)](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data) *(+ `--mirror` / Cloud Drive)* | `20 MiB – 2.72 GiB` | Stratified real subset (`248 MiB`), `block_data` 237 pairs (`124 MiB`), `input_block` 4,000 blocks (`80 MiB`), full `29,909 / 6,259` split (`2.72 GiB`), 8 `.blend` scenes (`105 MiB`), figure sources (`48 MiB`), standalone `--blender-addon` zip (`20 MiB`), `--media-4k` (`856 MiB`), `--ppts` (`1.43 GiB`) |

Inspect or download any external bundle automatically with SHA256 checksum verification (see **[docs/CLOUD_DRIVE_ASSETS.md](docs/CLOUD_DRIVE_ASSETS.md)** for full details and offline Cloud Drive extraction):

```bash
python scripts/download_assets.py --list
python scripts/download_assets.py --core                              # subset + block-data + blender-scenes + figure-sources
python scripts/download_assets.py --blender-addon --mirror            # Ready-to-install Blender .zip with ONNX weights
python scripts/download_assets.py --all --local-dir /path/to/archives # Verify & extract Cloud Drive downloads
```

---

### 1. Environment Installation

Python `3.9+` with PyTorch (CUDA recommended) is required:

```bash
git clone https://github.com/chaoyunwang/I-DevNet.git
cd I-DevNet

conda create -n idevnet python=3.10 -y
conda activate idevnet

pip install -e ".[full]"
# Or install core dependencies only:
# pip install -r requirements.txt
```

Verify installation and run all 21 unit tests:

```bash
python -m unittest discover -s tests -v
```

---

### 2. How to Use & Reproduce Paper Results

#### A. Optimize a Single Surface Patch (`.obj` or `.npy`)

```bash
python scripts/optimize_patch.py \
  --input examples/patches/patch_811v.obj \
  --output outputs/patch_811v_opt.obj \
  --iters 2 \
  --postprocess \
  --preview-png outputs/patch_811v_preview.png
```

#### B. Optimize a Segmented Multi-Patch Mesh (From Scratch with Seams)

Supports both pre-split `.obj` meshes and welded `.obj` + `--seams` JSON edge lists (`examples/models/{bunny,dog,kitten}/seg_input.obj`):

```bash
python scripts/optimize_mesh.py \
  --input examples/models/bunny/seg_input.obj \
  --seams examples/models/bunny/seg_seams.json \
  --output outputs/bunny_opt.obj \
  --iters 2 \
  --slit-postprocess \
  --interior-postprocess
```

#### C. Reproduce Quantitative Tables & Paper Benchmarks

1. **Table 1 (`Bunny`, `Dog`, `Kitten` vs. Ion et al. 2020, Zhao et al. 2022, Zhao et al. 2023)**:
   ```bash
   python scripts/reproduce_table1.py --output-json outputs/table1.json
   ```
   Verified reproduced $d_{H-a}$ / $N_P$: **Bunny `0.382%` ($N_P=6$)**, **Dog `0.485%` ($N_P=10$)**, **Kitten `0.323%` ($N_P=11$)**.
2. **End-to-End Segmented Pipeline (`seg_input` → Final)**:
   ```bash
   python scripts/verify_full_pipeline.py --models bunny,dog,kitten --output-dir outputs/full_pipeline
   ```
3. **Section 4.2 All 25 Patch Benchmarks (Figs. 8–13: Smooth, Model, Resolution, Holes, Non-Uniform, Noise)**:
   ```bash
   python scripts/verify_paper_patches.py --output-dir outputs/paper_patches_eval
   python scripts/eval_patch_robustness.py --output-dir outputs/patch_robustness
   ```
4. **UV Sampling Resolution Error (Appendix Fig. 19)** & **Optimization Curve (Fig. 16)**:
   ```bash
   python scripts/eval_sampling_error.py
   python scripts/plot_opt_process.py --output outputs/fig16_opt_process.png
   ```
5. **Evaluate Any Mesh Pair** & **Export A4 Papercraft PDF (Fig. 18)**:
   ```bash
   python scripts/evaluate.py --input examples/models/bunny/input.obj --output examples/models/bunny/ours_final.obj
   python scripts/export_papercraft_pdf.py --input examples/models/bunny/ours_final.obj --output outputs/bunny_papercraft.pdf
   ```

---

### 3. Training from Scratch (3-Tier Reproducibility & 7-Stage Curriculum)

For exact dataset composition (`8,320` Bezier + `21,589` Poisson `random_ring` + `18,450` near-developable Zhao 2023 blocks) and per-stage hyperparameters, see **[docs/TRAINING_AND_DATA.md](docs/TRAINING_AND_DATA.md)**.

- **Tier 1 — Zero-Download Pipeline Verification (~1 min, included `examples/grid_samples/`)**:
  ```bash
  python scripts/run_training_curriculum.py \
    --data-dir examples/grid_samples \
    --output-dir runs/smoke_curriculum \
    --stages stage1,stage5,opt2,stage6,export \
    --epochs-override 1 \
    --batch-size 2
  ```
- **Tier 2 — Stratified Real Dataset (`247.9 MiB` download: `2,500` train / `600` test real patches)**:
  ```bash
  python scripts/download_assets.py --subset          # Add --mirror in Mainland China
  python scripts/run_training_curriculum.py \
    --data-dir datasets/real_sample_subset \
    --output-dir runs/subset_curriculum \
    --stages stage0,stage1,stage2,stage5,opt2,stage6,export
  ```
- **Tier 3 — Full Paper 7-Stage Curriculum (`48,359` train / `6,259` test)**:
  Download `--full-dataset`, `--block-data`, and `--input-block` (or synthesize from raw meshes with `prepare_dataset.py`), then train the full Coarse → `opt2` → Fine → ONNX pipeline:
  ```bash
  # Optional: download full dataset & near-developable block sources
  python scripts/download_assets.py --full-dataset --block-data --input-block

  # Train single stage, construct Coarse-inferred opt2 dataset, train Fine model & verify ONNX export
  python scripts/train.py --config configs/train_coarse.yaml --data-dir datasets/combine_sample_bezier_training0227 --output-dir runs/coarse
  python scripts/build_fine_dataset.py --input-dir datasets/combine_sample_bezier_training0227 --output-dir datasets/opt2 --checkpoint runs/coarse/best_model.pth
  python scripts/train.py --config configs/train_fine.yaml --data-dir datasets/opt2 --pretrain-model runs/coarse/best_model.pth --output-dir runs/fine
  python scripts/export_onnx.py --checkpoint runs/coarse/best_model.pth --output checkpoints/coarse_model.onnx --verify
  python scripts/export_onnx.py --checkpoint runs/fine/best_model.pth --output checkpoints/fine_model.onnx --verify
  ```

Construct custom `(64, 64, 4)` datasets from any `.obj` meshes via `prepare_dataset.py`:
```bash
python scripts/prepare_dataset.py inspect --data-dir examples/grid_samples
python scripts/prepare_dataset.py generate-bezier --output-dir outputs/bezier_demo --count 100 --attach-mask
python scripts/prepare_dataset.py poisson-sample --mesh examples/models/bunny/input.obj --output-dir outputs/poisson_demo
python scripts/prepare_dataset.py filter --data-dir outputs/poisson_demo --min-pixels 1000 --dry-run
```

---

### 4. Blender-Free Interactive 3D Web Studio

No Blender installation required — explore and sculpt developable surfaces directly in your browser (either online on the **[Project Page](https://chaoyunwang.github.io/I-DevNet/#studio)** / **[HF Live Studio](https://huggingface.co/spaces/Chao-Yun/I-DevNet)** or offline locally):

```bash
python scripts/web_studio.py --port 8080
```

Features included in both browser & standalone CLI modes:
- **Mode A — Live ONNX Patch Designer (3D Lattice Cage FFD)**: Drag handles on a PCA-aligned **`2×2×2 Box` or `3×3×2 Curved` 3D Lattice Control Cage** around any patch (including all **29 benchmark patches** and custom uploaded `.obj` files), adjust parametric `Bend / Twist / Bump / Noise`, run real `coarse_model.onnx` + `fine_model.onnx` via `onnxruntime-web`, inspect **PBR Clay**, **CAD Steel**, **Zebra Rulings**, **Signed $K$ (`bwr`)**, and **Hausdorff Err**, view the live `64 × 64` masked geometry image & metrics HUD, and export `.obj` (plus **Stage 2 SciPy Interior Refine** and **A4 Papercraft PDF Export** in local Python mode).
- **Mode B — Full 3D Model Explorer & Clickable Table 1**: Inspect smooth PBR multi-patch models (`Bunny`, `Dog`, `Kitten` across `Input`, `Seg Seams`, `Ion 2020`, `Zhao 2022`, `Zhao 2023`, `Ours Pre-Merge`, and `Ours Final`) with a 4-stage pipeline scrubber, crease seams, Gaussian curvature / white-to-crimson Hausdorff heatmaps, and an interactive **Explode Patches** slider.

---

### 5. Interactive Blender Addon (3.6 / 4.x / 5.x) & Paper Figures

- Package a clean installable `.zip` (zero `__pycache__/`, optionally bundling `coarse_model.onnx` & `fine_model.onnx`):
  ```bash
  python scripts/package_blender_addon.py --include-onnx --output outputs/patch_dev_addon.zip
  ```
- Install `outputs/patch_dev_addon.zip` via `Edit -> Preferences -> Add-ons -> Install from Disk...`, then open addon preferences to use the **Check Dependencies** / **Install Missing Dependencies** and **Download ONNX (HF Hub / Mirror)** buttons if needed (see **[blender_addons/README.md](blender_addons/README.md)**).
- Supported interactive workflows inside `View3D > N-Panel > PatchDev`:
  1. Real-Time Drag-and-Drop Surface Design (`patchdev.drag_design` with Lattice modifier + 2-pass ONNX)
  2. Interactive Seam Cutting & Incremental Optimization (`patchdev.start_interactive_seg`, `patchdev.pencil_to_seam`, `patchdev.split_seams`, `patchdev.merge_seams`)
  3. Two-Stage Post-Processing (`patchdev.slit_boundary_opt`, `patchdev.interior_gauss_opt`, `patchdev.boundary_aligned_remesh`)
  4. Paper Workbench Visualization & Heatmaps (`patchdev.gaussian_heatmap`, `patchdev.hausdorff_heatmap`, `patchdev.color_blocks`, `patchdev.create_seam_cylinders`, `patchdev.setup_paper_workbench`)
  5. Printable A4 Papercraft PDF Export (`patchdev.export_papercraft_pdf`)
- Verify the packaged addon end-to-end inside real headless Blender (`addon_install` + `Lattice` depsgraph + all 16+ operators):
  ```bash
  blender --background --python scripts/verify_blender_addon.py -- --output-json outputs/blender_verify.json
  ```
- Headless `.blend` Studio renders (after `python scripts/download_assets.py --blender-scenes`) and Python figure scripts (all 25 figures documented in **[docs/FIGURES_GUIDE.md](docs/FIGURES_GUIDE.md)**):
  ```bash
  blender --background --python scripts/figures/render_paper_blends.py -- --res 1024 --output-dir outputs/blend_renders
  python scripts/figures/fig02_03_uv_sampling_and_geoimage.py
  python scripts/figures/fig04_06_method_diagrams.py
  python scripts/figures/fig05_metric_hausdorff.py
  python scripts/figures/fig07_drag_patch.py
  python scripts/figures/fig08_13_patch_experiments.py
  python scripts/figures/fig15_17_model_comparisons.py
  python scripts/figures/fig19_sampling_resolution.py
  ```

---

### Citation

If you find this work useful in your research, please cite:

```bibtex
@article{wang2025interactive,
  title={Interactive design of developable surfaces by patch-based learning},
  author={Wang, Chaoyun and Wang, Jianlei and Tang, Chengcheng and Zheng, Nanning and Jiang, Caigui},
  journal={Computer-Aided Design},
  pages={103970},
  year={2025},
  publisher={Elsevier}
}

@inproceedings{wang2024gso,
  title={GSO-Net: Grid Surface Optimization via Learning Geometric Constraints},
  author={Wang, Chaoyun and Xin, Jingmin and Zheng, Nanning and Jiang, Caigui},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2024}
}
```
