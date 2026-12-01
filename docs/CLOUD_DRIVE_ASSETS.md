# External Datasets, Blender Scenes & Design Assets

To keep the GitHub repository (`https://github.com/chaoyunwang/I-DevNet`, branch `release/v1.0`) fast to clone (`~61 MB` including pretrained `.pth`/`.onnx` weights and all evaluation meshes), multi-gigabyte training datasets, Blender `.blend` Studio scenes, and editable vector/KeyShot sources are hosted externally on **Hugging Face Dataset Hub** ([`Chao-Yun/I-DevNet-Data`](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data)), with built-in Mainland China mirror (`--mirror`) and offline Cloud Drive extraction support via [`scripts/download_assets.py`](../scripts/download_assets.py).

---

## 1. Where Each Asset Lives

| Asset Category | Storage Location | Size | Notes |
| --- | --- | :---: | --- |
| **Source Code, Checkpoints (`.pth`/`.onnx`), Benchmarks & Smoke Split** | GitHub (`release/v1.0`) | `~61 MB` | Ready immediately after `git clone` (`examples/models/`, `examples/paper_patches/`, `examples/grid_samples/`) |
| **Pretrained Model Hub** | [`huggingface.co/Chao-Yun/I-DevNet`](https://huggingface.co/Chao-Yun/I-DevNet) | `~43 MB` | `coarse_model.{pth,onnx}`, `fine_model.{pth,onnx}` |
| **External Datasets & `.blend` Scenes** | [`huggingface.co/datasets/Chao-Yun/I-DevNet-Data`](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data) | `48 MiB – 2.72 GiB` | Download, SHA256-verify & extract via `scripts/download_assets.py` |
| **Web Studio Compressed Demo Videos** | GitHub (`gh-pages` / `project_page/assets/videos/`) | `~45 MB` | Streamed directly in HTML5 gallery & [HF Live Space](https://huggingface.co/spaces/Chao-Yun/I-DevNet) |

---

## 2. Archive Catalog & Verified SHA256 Checksums

| CLI Flag (`download_assets.py`) | Archive Filename | Exact Size | SHA256 Prefix | Extracted Target Path | Contents |
| --- | --- | :---: | :---: | --- | --- |
| `--subset` | `datasets_real_sample_subset.tar.gz` | `247.9 MiB` (`259,974,760 B`) | `59b417994de0...` | `datasets/real_sample_subset/` | Stratified real `(64,64,4)` `.npy` subset (`2,500` train + `600` test) |
| `--block-data` | `datasets_block_data.tar.gz` | `123.8 MiB` (`129,792,384 B`) | `14a9b8a1e4c6...` | `datasets/block_data/` | Zhao et al. (2023) `237` input/output `.obj` pairs (`474` meshes) |
| `--input-block` | `input_block.zip` | `80.4 MiB` (`84,285,460 B`) | `97fdebb3c235...` | `datasets/input_block/` | `4,000` extracted near-developable block meshes from `block_data` |
| `--full-dataset` | `combine_sample_bezier_training0227.zip` | `2.72 GiB` (`2,924,551,749 B`) | `8d33276f6338...` | `datasets/combine_sample_bezier_training0227/` | Full raw training `.npy` split (`29,909` train + `6,259` test grids) |
| `--blender-scenes` | `blender_scenes.tar.gz` | `105.0 MiB` (`110,051,330 B`) | `6e588fe73b6f...` | `blender_scenes/` | All 8 repaired paper `.blend` scenes + `textures/` |
| `--figure-sources` | `figure_sources.tar.gz` | `47.6 MiB` (`49,882,597 B`) | `04b37dd4bc31...` | `figure_sources/` | Editable Visio (`绘图.vsdx`, `绘图.svg`) & KeyShot (`patch_spline.ksp`) |
| `--blender-addon` | `patch_dev_addon_v1.0.0_with_onnx.zip` | `20.0 MiB` (`21,022,764 B`) | `f42094720c22...` | `outputs/patch_dev_addon_v1.0.0_with_onnx.zip` | Ready-to-install Blender 3.6–5.x addon zip **with bundled ONNX weights** *(not extracted)* |
| `--media-4k` | `media_4k_videos.tar` | `855.6 MiB` (`897,136,640 B`) | `800a75360f8f...` | `media_4k_videos/` | Original 8 high-res 4K/1080p demo & real cardstock turntable MP4 videos |
| `--ppts` | `presentation_ppts.tar` | `1.43 GiB` (`1,530,951,680 B`) | `25c26a0868bb...` | `presentation_ppts/` | Original PPT decks (`video.pptx`, `paper_figures.pptx`, `vertical_poster.pptx`) |

> Note: Full `.opt2` (`48,359` train / `6,259` test with near-developable sub-patches) does not need a separate multi-GB download — reproduce it deterministically from `--full-dataset` + `--input-block` + `--block-data` using `scripts/prepare_dataset.py` and `scripts/build_fine_dataset.py` (see [`docs/TRAINING_AND_DATA.md`](TRAINING_AND_DATA.md)).

---

## 3. One-Command Download & Extraction

```bash
cd I-DevNet

# Inspect full archive catalog & target extraction paths
python scripts/download_assets.py --list

# Download core training + Studio bundle (subset + block-data + blender-scenes + figure-sources)
python scripts/download_assets.py --core

# Or use the Mainland China mirror (hf-mirror.com)
python scripts/download_assets.py --core --mirror

# Download only specific assets (e.g. full training dataset, Blender scenes, standalone addon, or archival media)
python scripts/download_assets.py --full-dataset
python scripts/download_assets.py --blender-scenes
python scripts/download_assets.py --blender-addon
python scripts/download_assets.py --media-4k --ppts
```

### Offline / Cloud Drive (Google Drive or Baidu Netdisk) Mirrors

If downloading manually from a Cloud Drive share or behind an HTTP mirror:

1. Download any subset of the exact archives listed in Section 2 into a folder (for example `downloads/`).
2. Run `--local-dir` to verify SHA256 integrity and extract cleanly into the expected repository paths:
   ```bash
   python scripts/download_assets.py --all --local-dir /path/to/downloaded_archives
   ```
3. Or point the downloader at any HTTP base mirror hosting the archives:
   ```bash
   python scripts/download_assets.py --core --base-url https://your-mirror.example.com/idevnet
   ```

---

## 4. Expected Post-Extraction Layout & Ready-to-Run Commands

After extraction inside `I-DevNet/`, the workspace layout looks like:

```text
I-DevNet/
├── blender_scenes/
│   ├── bunny.blend, dog.blend, kitten.blend, patch.blend, patch_noise.blend,
│   │   tri_drag.blend, interactive_cut_bunny.blend, model_video.blend
│   └── textures/
├── figure_sources/
│   ├── 绘图.vsdx, 绘图.svg
│   └── patch_spline.ksp
└── datasets/
    ├── real_sample_subset/{train,test}/
    ├── block_data/{input,output}/
    ├── input_block/
    └── combine_sample_bezier_training0227/{train,test}/
```

Verify and use them immediately:

```bash
# 1. Headlessly render all 16 publication shots (or filter with --scenes patch,bunny)
blender --background --python scripts/figures/render_paper_blends.py -- --res 1024 --output-dir outputs/blend_renders

# 2. Inspect dataset composition or extract near-developable patches from block_data
python scripts/prepare_dataset.py inspect --data-dir datasets/real_sample_subset
python scripts/prepare_dataset.py near-dev \
    --input-mesh datasets/block_data/input/Figure_Data_Fig21_cone_input.obj \
    --target-mesh datasets/block_data/output/Figure_Data_Fig21_cone_output.obj \
    --output-dir outputs/neardev_demo

# 3. Train the multi-stage curriculum on real .npy patches and export ONNX
python scripts/run_training_curriculum.py \
    --data-dir datasets/real_sample_subset \
    --output-dir runs/subset_curriculum \
    --stages stage0,stage1,stage2,stage5,opt2,stage6,export
```
