# Paper Figures Reproduction & Rendering Guide / 论文全部配图还原指南

> **Paper**: *Interactive Design of Developable Surfaces by Patch-based Learning* (CAD 2025)
>
> Every scene parameter, color-management preset, original Blender/Python script, and source mesh path below was audited from the original `.blend` archives, `inference_onnx/`, and the published LaTeX paper sources.

---

## 1. The Paper's 4-Stage Figure Production Pipeline (论文制图四步流水线)

1. **Geometry & Vertex Attribute Generation**
   - **Segmentation coloring**: Distinct pastel diffuse materials per connected component (`PALETTE` 10 colors, `metallic=0.3, roughness=0.1` matching `Block_1` in `patch.blend`).
   - **Seam / boundary edge tubes (`_SeamCylinders`)**: Black cylinder chains (`diameter=0.015..0.03`, `Black_seam_edge` RGBA `(0,0,0,1)`) generated along marked seams and boundaries so seams remain razor-sharp under transparent Workbench renders.
   - **Gaussian curvature heatmap (`bwr`)**: Angle deficit `2π - Σθ` at interior non-seam vertices, percentile-clamped to `[10%, 90%]` -> blue (negative) / white (zero / developable) / red (positive).
   - **Hausdorff distance heatmap (`white -> red`)**: One-sided or bilateral nearest-vertex distance normalized by `diag(A) * 100%`, mapped to white `(1,1,1)` -> red `(1,0,0)`.
2. **Exact Blender Workbench Studio Rendering (`渲染说明.txt` & `.blend` audit)**
   - **Engine**: `BLENDER_WORKBENCH`, `3000 × 3000 px` (or `2000 × 2000` for `tri_drag.blend`), `film_transparent = True`, anti-aliasing `FXAA`.
   - **Lighting & Shading**: `STUDIO` lighting (`paint.sl` for models & `patch.blend`, `outdoor.sl` for `patch_noise.blend`), `show_specular_highlight = True`, `show_shadows = False`, `show_cavity = False`.
   - **Color Management (Crucial Difference!)**:
     - **Full 3D models** (`bunny.blend`, `dog.blend`, `kitten.blend`, `Interactive process_cut/bunny.blend`): `view_transform = Filmic`, `look = High Contrast`.
     - **Surface patches** (`patch.blend`, `patch_noise.blend`, `tri_drag.blend`): `view_transform = Standard`, `look = Medium High Contrast`.
   - Reproduced headlessly via [`scripts/figures/blender_render_scene.py`](../scripts/figures/blender_render_scene.py) or interactively via **PatchDev Blender Addon Panel 4 (`Setup Paper Workbench`)**.
3. **2D Scientific Plots & Tickless Colorbars**
   - UV sampling & inverse sampling scatter/triangulation overlays (`paper-plot_uv_inverse_sampling.py` -> [`fig02_03_uv_sampling_and_geoimage.py`](../scripts/figures/fig02_03_uv_sampling_and_geoimage.py)).
   - Loss/stage progression line chart (`paper_model_process.py` -> [`scripts/plot_opt_process.py`](../scripts/plot_opt_process.py)).
   - Tickless vertical colorbars (`color_bar.py` -> [`render_utils.py colorbar`](../scripts/figures/render_utils.py)).
4. **Shared Union-BBox Auto-Crop & Composite Layout**
   - Multi-column sub-renders are batch-cropped using their **shared union alpha bounding box** (`auto_crop_image_rgba.py` -> `render_utils.py autocrop`), preserving identical object scale and pixel alignment before Visio (`绘图.vsdx`) and LaTeX `overpic` composition.

---

## 2. Complete Map of All 25 Paper Figures (Teaser + Main Figs. 1–18 + Appendix Figs. 19–24)

*(Numbering follows `Rebuttal/main_revised_before.tex` & `main.tex` figure sequence.)*

| Paper Fig # | LaTeX Label & Asset Name | Original Source Scene / Meshes / Tool | Render Preset | Reproducible Command / Tool in This Repo |
| --- | --- | --- | --- | --- |
| **Teaser** | `Figure/teaserfigure.jpg` | `bunny.blend`, `Interactive process_cut/bunny.blend`, `模型制作结果及视频/`, `绘图.vsdx` | Model `Filmic/High Contrast` + Real photo | `blender_render_scene.py --preset model` + [`fig15_17_model_comparisons.py`](../scripts/figures/fig15_17_model_comparisons.py) |
| **Fig. 1** | `fig:tang_strip_patch` (`tang_strip_patch.jpg`) | `bunny/dev_examples_for_Amir/` + `bunny/patch_spline_compare/` + KeyShot `patch_spline.ksp` | Spline keyshot vs Patch Workbench | Interactive patch design (`optimize_patch.py`) + KeyShot/Blender render |
| **Fig. 2** | `fig:patch_process` (`patch_process.jpg`) | `patch.blend` (`patch_simplif.obj`, `2-uv_grid`, `3-opt_uv_grid`, `4-opt_tri`) + `paper-plot_uv_inverse_sampling.py` (`output_image_large*.png`) | Patch `Standard/Med-High` | `python scripts/figures/fig02_03_uv_sampling_and_geoimage.py` |
| **Fig. 3** | `fig:sample_point` (`sample_inverse.jpg`) | `patch.blend` (`1-ori_tri_sample_spheres_*`, `4-opt_tri_vertices_spheres`) + `figure_generate_sample_point.py` + `sample*.png` / `invers_sample*.png` | Matplotlib 2D + Patch 3D spheres | `python scripts/figures/fig02_03_uv_sampling_and_geoimage.py` + Addon `Generate Sample Spheres` |
| **Fig. 4** | `fig:region&conv` (`region&conv.jpg`) | `绘图.vsdx` diagram + Eq. (4)–(6) stencils (`R=5`, $W_{gc}$, $W_{fair}$) | Vector schematic | `python scripts/figures/fig04_06_method_diagrams.py` (`fig04_region_and_kernels.png`) |
| **Fig. 5** | `fig:metric_hausdorff` (`metric_hausdorff.jpg`) | `mesh_dis_hausdorff/{input,smooth_input,zhao2023}.obj` | Model Hausdorff vertex color | `python scripts/figures/fig05_metric_hausdorff.py` |
| **Fig. 6** | `fig:post_process_vert` (`post_process_vert.jpg`) | `绘图.vsdx` slit boundary / 1-ring / interior classification | Vector schematic | `python scripts/figures/fig04_06_method_diagrams.py` (`fig06_postprocess_verts.png`) |
| **Fig. 7** | `fig:drag_patch` (`drag_patch.jpg`) | `interactive_drag_patch/tri_drag.blend` (`stage0..4` + `stage0..4_opt`) | Patch `Standard/Med-High` | `python scripts/figures/fig07_drag_patch.py` |
| **Fig. 8** | `fig:patch_smooth` (`smooth_patch.png`) | `patch_noise.blend` (`render/smooth_patch/patch1..5/`) | Patch `Standard/Med-High` | `python scripts/figures/fig08_13_patch_experiments.py --only fig08` |
| **Fig. 9** | `fig:patch_model` (`patch_model.jpg`) | `patch_noise.blend` (`bunny_patch1..2`, `rabbit_patch1..2`, `enisten_patch2`) | Patch `Standard/Med-High` | `python scripts/figures/fig08_13_patch_experiments.py --only fig09` |
| **Fig. 10** | `fig:patch_resolutions` (`patch_resolutions.jpg`) | `patch_noise.blend` (`render/resolution_patch/{500,1000,2000,4096}`) | Patch `Standard/Med-High` | `python scripts/figures/fig08_13_patch_experiments.py --only fig10` |
| **Fig. 11** | `fig:patch_hole` (`patch_hole.jpg`) | `patch_noise.blend` (`render/hole_patch/{ori,array,center,chi,tog,cad_hole}`) | Patch `Standard/Med-High` | `python scripts/figures/fig08_13_patch_experiments.py --only fig11` |
| **Fig. 12** | `fig:patch_nonuniform` (`patch_nonuniform.jpg`) | `patch_noise.blend` (`render/cylclide/{uniform,nonuniform}*`) | Patch `Standard/Med-High` | `python scripts/figures/fig08_13_patch_experiments.py --only fig12` |
| **Fig. 13** | `fig:patch_noise` (`patch_noise.jpg`) | `patch_noise.blend` (`render/noise_patch/{0.0,0.5,1.0,2.0}*`) | Patch `Standard/Med-High` | `python scripts/figures/fig08_13_patch_experiments.py --only fig13` |
| **Fig. 14** | `fig:optimization_process` (`optimization_process_pencil.jpg`) | `Interactive process_cut/bunny.blend` (`1_seg`..`5_seg` & `_opt`) | Model `Filmic/High Contrast` | Interactive seam cutting in Addon (`op_interactive_seg.py`) + `blender_render_scene.py --preset model` |
| **Fig. 15** | `fig:dog_process` (`dog_process.png`) | `dog/dog.blend` (`process_{ori,opt,seam,inter,merge}` + `_gaussianmap` + `_hausdorffmap`) | Model `Filmic/High Contrast` + `VERTEX` | `python scripts/figures/fig15_17_model_comparisons.py` + `blender_render_scene.py --color-mode VERTEX` |
| **Fig. 16** | `fig:plot_opt_process` (`plot_opt_process.png`) | `inference_onnx/paper_model_process.py` | Matplotlib 2-axis line plot | `python scripts/plot_opt_process.py` (and `fig15_17_model_comparisons.py`) |
| **Fig. 17** | `fig:compare_other` (`compare_other.jpg`) | `{bunny,dog,kitten}.blend` (`compare_{input,ion2020,zhao2022,zhao2023}` vs `ours`) | Model `Filmic/High Contrast` | `python scripts/figures/fig15_17_model_comparisons.py` |
| **Fig. 18** | `fig:bunny_dog_kitten_making` (`bunny_dog_kitten_making.jpg`) | `drawings/*.pdf` + `模型制作结果及视频/model/*.jpg` | Physical cardstock print + cut + glue | `python scripts/export_papercraft_pdf.py --input examples/models/bunny/ours_final.obj --output outputs/bunny_net.pdf` |
| **Fig. 19 (App.)** | `fig:sample_resolution` (`sample_resolution.jpg`) | `patch.blend` (`ori`, `ori_{32,64,128}_{uvgrid,tri}`) | Patch `Standard/Med-High` + `VERTEX` | `python scripts/figures/fig19_sampling_resolution.py` |
| **Fig. 20 (App.)** | `fig:bunny_process` (`bunny_process.jpg`) | `bunny/bunny.blend` (`process_*`, `process_gaussianmap_*`, `process_hausdorffmap_*`) | Model `Filmic/High Contrast` + `VERTEX` | `python scripts/figures/fig15_17_model_comparisons.py` |
| **Fig. 21 (App.)** | `fig:kitten_process` (`kitten_process.jpg`) | `kitten/kitten.blend` (`process_*`, `process_gaussianmap_*`, `process_hausdorffmap_*`) | Model `Filmic/High Contrast` + `VERTEX` | `python scripts/figures/fig15_17_model_comparisons.py` |
| **Fig. 22 (App.)** | `fig:bunny_compare_hausdorff` | `bunny/bunny.blend` (`compare_hausdorffmap_*`) | Model `VERTEX` + `white->red` colorbar | `fig15_17_model_comparisons.py` (`outputs/fig15_17/bunny/*.ply` + `fig_appendix_bunny_hausdorff.png`) |
| **Fig. 23 (App.)** | `fig:dog_compare_hausdorff` | `dog/dog.blend` (`compare_hausdorffmap_*`) | Model `VERTEX` + `white->red` colorbar | `fig15_17_model_comparisons.py` (`outputs/fig15_17/dog/*.ply` + `fig_appendix_dog_hausdorff.png`) |
| **Fig. 24 (App.)** | `fig:kitten_compare_hausdorff` | `kitten/kitten.blend` (`compare_hausdorffmap_*`) | Model `VERTEX` + `white->red` colorbar | `fig15_17_model_comparisons.py` (`outputs/fig15_17/kitten/*.ply` + `fig_appendix_kitten_hausdorff.png`) |

---

## 3. High-Resolution Blender Workbench Rendering Workflow

Every figure script above writes `.obj` and vertex-colored `.ply` meshes plus quick headless Matplotlib previews. To obtain exact **3000×3000** publication renders matching the paper's `.blend` files:

```bash
# 1. Render a patch mesh with black seam/boundary cylinders (Standard / Medium High Contrast)
blender --background --python scripts/figures/blender_render_scene.py -- \
    --input outputs/fig02_03/4-opt_tri.obj \
    --output outputs/fig02_03/4-opt_tri_blender.png \
    --preset patch --res 3000 --add-seam-cylinders

# 2. Render a vertex-colored Hausdorff / Gaussian PLY on a 3D model (Filmic / High Contrast)
blender --background --python scripts/figures/blender_render_scene.py -- \
    --input outputs/fig15_17/bunny/ours_final_gaussian.ply \
    --output outputs/fig15_17/bunny/ours_final_gaussian.png \
    --preset model --color-mode VERTEX --res 3000 --azim -75 --elev 15

# 3. Union-bbox crop all RGBA PNGs in a folder for pixel-locked side-by-side layout
python scripts/figures/render_utils.py autocrop --input-dir outputs/fig15_17/bunny/renders

# 4. Generate tickless vertical colorbars matching the paper
python scripts/figures/render_utils.py colorbar --output-dir outputs/fig15_17/colorbars
```

---

## 4. Packaged Paper `.blend` Scenes & Design Assets (`blender_scenes/`, `figure_sources/`)

To keep the main Git repository fast to clone, the 8 original repaired `.blend` scenes, UV textures, and editable design sources are hosted on [`Chao-Yun/I-DevNet-Data`](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data) (see [`CLOUD_DRIVE_ASSETS.md`](CLOUD_DRIVE_ASSETS.md)):

```bash
# Download & extract blender_scenes/ and figure_sources/ into repo root (add --mirror in China)
python scripts/download_assets.py --blender-scenes --figure-sources
```

Once extracted:
- **`.blend` Scenes (`blender_scenes/`)**: `bunny.blend`, `dog.blend`, `kitten.blend` (repaired relative `//textures/...` links & packed image resources), `patch.blend`, `patch_noise.blend`, `tri_drag.blend`, `interactive_cut_bunny.blend`, `model_video.blend`, [`README.md`](../blender_scenes/README.md), and [`RENDER_NOTES.txt`](../blender_scenes/RENDER_NOTES.txt).
- **Textures (`blender_scenes/textures/{bunny,dog,kitten}/`)**: 11 papercraft UV/patch texture PNGs.
- **Design Sources (`figure_sources/`)**: `绘图.vsdx`, `绘图.svg`, and KeyShot file `patch_spline.ksp`.
- **Reproducible Headless `.blend` Verification Render** (all 16 shots, or filter via `--scenes`):
  ```bash
  blender --background --python scripts/figures/render_paper_blends.py -- --res 1024 --output-dir outputs/verified_renders
  # Or fast single-scene test:
  blender --background --python scripts/figures/render_paper_blends.py -- --scenes patch --res 512 --output-dir outputs/blend_patch
  ```
  Produces camera-aligned auto-cropped Workbench shots summarized in `outputs/verified_renders/blend_renders_overview.png`.
