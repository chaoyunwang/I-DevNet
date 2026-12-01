# Source Provenance & Prototype Bug-Fix Log

This repository consolidates and refactors the research code, checkpoints, and benchmark models scattered across four original working directories into a clean, self-contained, reproducible package.

## 1. Original Source Mapping

| New Location | Original Source(s) | Notes |
| --- | --- | --- |
| `checkpoints/coarse_model.{pth,onnx}` | `<ORIGINAL_WORKSPACE>/code/inference_onnx/model_convert/Developable_mae1573_local_block_subsample_fine_angle_weight2.{pth,onnx}` | Final Stage-1 coarse `ResUNet` checkpoint |
| `checkpoints/fine_model.{pth,onnx}` | `<ORIGINAL_WORKSPACE>/code/inference_onnx/model_convert/Developable_mae1573_local_block_subsample_fine_angle_weight1_opt2.{pth,onnx}` | Final Stage-2 fine `ResUNet` checkpoint trained on `opt2` |
| `src/patch_dev/models/` | `<ORIGINAL_WORKSPACE>/code/mask_grid_0227/{basicblock,cbam,new_model}.py` & `autodl-tmp.zip` | Exact state_dict-compatible `ResUNet`, `ResUNetCBAM`, `ResUNet4Channel` |
| `src/patch_dev/training/` | `autodl-tmp.zip/autodl-tmp/mask_grid_0227/{main,data,data_process,nntools,utils}.py` | Refactored training loop with critical bug fixes |
| `src/patch_dev/geometry/` | `autodl-tmp/untitled.py`, `untitled-Copy1.py`, `inference_onnx/script_drag_tri_convert_opt.py` | Pure-SciPy LSCM UV + fast vectorized sampling & mesh utilities |
| `src/patch_dev/postprocess/` | `inference_onnx/script_opt_boundary_gaussian.py`, `script_region_to_gaussian_parallel_local_remesh.py` | Standalone Stage 1 & Stage 2 L-BFGS-B with analytical gradients |
| `src/patch_dev/dataset/` | `GSO-NET-developable_surface_dataset/b-spline-surface.py`, `Mask-GSO-NET-.../mask_generate.py`, `inference_onnx/{block_face_get_uv,sample_block}.py`, `autodl-tmp/untitled-Copy2.py` | Bezier parametric surface & mask generators, near-developable extraction, Poisson sampling, filtering, dataset inspection |
| `scripts/figures/` | `inference_onnx/{paper-plot_uv_inverse_sampling,figure_generate_sample_point,figure_generate_mask_grid,script_create_seam_cylinder,color_bar,auto_crop_image_rgba,paper_model_process}.py` & `paper_mask-grid/model/*/*.blend` | Reproducible figure assets (UV plots, geo RGB image, PLY heatmaps, Workbench headless renderer, union autocrop, colorbars) |
| `docs/{TRAINING_AND_DATA,FIGURES_GUIDE}.md` | `autodl-tmp.zip` TensorBoard `events.out.tfevents.*`, `渲染说明.txt`, `.blend` scenes, `main.tex` | Complete 7-stage training curriculum, 3-part dataset breakdown, and map of all 25 figures |
| `src/patch_dev/evaluation/` | `inference_onnx/{computer_hausdorf_avg,computer_hausdorff_hist,computer_gaussian_hist,paper_model_process}.py` | Eq. (7) metrics (`d_H`, `d_H99`, `d_Ha`, `K_mean`, `K_max`, `N_P`) & plots |
| `src/patch_dev/fabrication/` | `inference_onnx/script_uv_flat_fabricate_pdf_entire_uv_map_mark_re_color_ucopy.py` | Standalone 2D unfolding, packing, and A4 PDF generation |
| `blender_addons/patch_dev_addon/` | `<ORIGINAL_WORKSPACE>/code/inference_onnx/script_*.py` & `paper_mask-grid/to_jianlei/*.py` | Unified Blender 3.6/4.x/5.x addon replacing ~15 separate prototype scripts |
| `blender_scenes/` & `figure_sources/` | `<ORIGINAL_WORKSPACE>/paper_mask-grid/{model,figure,*}` | Packaged 8 original `.blend` scenes (repaired/packed `textures/`), `RENDER_NOTES.txt`, `绘图.{vsdx,svg}`, `patch_spline.ksp` |
| `examples/models/` & `examples/paper_patches/` | `inference_onnx/mesh_dis_hausdorff/` & `.blend` scenes | Table 1 benchmarks (`input`, `ion2020`, `zhao2022`, `zhao2023`, `ours_*`, `seg_input`, `seg_seams`) & 25 Fig. 8–13 patch pairs |
| `examples/patches/` | `code/patch*.obj`, `paper_mask-grid/model/patch_noise/cad*.obj`, `inference_onnx/test_piece/1.obj` | Fair/CAD, hole, and sampled patches |
| `examples/grid_samples/` | `combine_sample_bezier_training0227/` | 10-file smoke-test subset (a stratified `3,100`-sample real `.npy` subset `datasets/real_sample_subset/` was used for GPU training verification) |
| `experiments/` & `docs/VERIFICATION_REPORT.md` | Linux RTX 4090 GPU server + Windows Blender 5.1.1 + Linux Blender 5.0.1 | Verified Table 1, from-scratch pipelines, 25 patches, GPU training, figure plots & 16-shot `.blend` renders |

## 2. Large Assets Retained Outside Git

To keep the public repository lightweight while enabling full GPU reproduction:
- Raw block & sample datasets (~14 GB, 237 input/output pairs in `block_data/`): downloadable/prepared separately via `scripts/prepare_dataset.py near-dev`.
- Full training dataset (`combine_sample_bezier_training0227`, 22,417 train + 6,259 test `.npy`, ~3 GB) and `opt2` archives: generated or pointed to via `--data-dir <DATASET_DIR>`.
- High-bitrate 4K/1080p comparison videos remain external; `.blend` scenes, `textures/`, `figure_sources/`, stratified real training subset, and `block_data` are hosted on [`Chao-Yun/I-DevNet-Data`](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data) via `python scripts/download_assets.py`.

## 3. Prototype Bugs Fixed

1. **`nntools.py` commented-out `optimizer.step()`**: The final June 2024 `autodl-tmp.zip` snapshot had `#self.optimizer.step()` commented out; restored `self.optimizer.step()` in `Trainer`.
2. **`nntools.py` validation on `train_loader`**: `evaluate()` previously iterated over `self.train_loader` and tracked `training_summary[0]` for saving `best_model.pth`; fixed to evaluate on `self.val_loader` and select best checkpoint by `val_loss`.
3. **`main.py` auto-shutdown**: Removed `os.system("/usr/bin/shutdown")` so local runs do not shut down the workstation.
4. **`utils.py` hardcoded `.cuda()` in `mask_fairness`**: Replaced per-step `nn.Conv2d(...).cuda()` with a registered buffer + `F.conv2d`, enabling seamless CPU and GPU execution.
5. **`data_process.py` unmasked centroid**: `normalize_mask` previously computed `np.sum(pc) / np.sum(mask)` without multiplying `pc` by `mask` first; fixed to mask before computing centroid and max norm.
6. **`sampling.py` out-of-bounds & zero-denom bugs**: Clipped `optimized_generate_mask` indices to `[0, N - 2]`, guarded `abs(denom) < 1e-12` in `barycentric_coordinates`, and added nearest-grid-triangle fallback for inverse-sampling boundary vertices.
7. **`arccos` NaN & finite-difference bottleneck in post-processing**: Clamped cosine dot products to `[-1 + 1e-12, 1 - 1e-12]` and replaced finite-difference L-BFGS-B with exact vectorized analytical gradients (`jac=True`).
8. **Hardcoded `E:\code\...` paths & Blender 4.x/5.x compatibility**: Replaced all hardcoded Windows paths with AddonPreferences + relative checkpoint discovery, prefixed scene properties with `patchdev_`, added Blender 3.6/4.x/5.x `temp_override`, `color_attributes`, and `compat.hex_to_rgb` shims, removed top-level `matplotlib`/`joblib` hard crashes in addon operators (with Pillow PDF export fallback), and fixed an eager `dict.get(..., fix_map[...])` `KeyError` in `op_postprocess.py`.
9. **Internal longitudinal slit splitting & `.blend` seam/OBJ extraction (`mesh_utils.py`, `extract_blend_assets.py`)**: Updated `split_mesh_by_seams` to partition vertex face-fans across non-seam edges so cylindrical patches cut by internal slits open cleanly into Euler $\chi=1$ disks (`non_disk=[]` across all 66 patches of Bunny/Dog/Kitten), added `_SeamCylinders` centroid matching (`582 / 444 / 1000` seams), and disabled per-loop UV splitting (`include_uv=False`) when exporting comparison OBJs so `trimesh(..., process=False)` preserves welded mesh vertex counts.
