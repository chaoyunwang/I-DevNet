# Paper Blender Scenes & Source Assets

All original paper `.blend` scenes (with relative `//textures/` paths repaired and packed) are hosted on Hugging Face Datasets (**[`Chao-Yun/I-DevNet-Data`](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data)**) so the core GitHub repository stays lightweight.

## 1. One-Command Download

```bash
# Downloads blender_scenes.tar.gz (~97 MB), verifies SHA-256, and extracts .blend files + textures/ here
python scripts/download_assets.py --blender-scenes

# In China / restricted networks:
python scripts/download_assets.py --blender-scenes --mirror
```

## 2. Included `.blend` Scenes

| Scene File | Render Preset (`RENDER_NOTES.txt`) | Key Paper Figures | Notable Meshes / Objects |
| --- | --- | --- | --- |
| `bunny.blend` | Workbench `3000×3000`, `Filmic / High Contrast`, `paint.sl` | Teaser, Fig. 15, Fig. 17, App. Fig. 20, App. Fig. 22 | `input`, `smooth_bunny`, `0-mark_seam.001`, `2-opt_fusion.001`, `3boundary`, `4combined_opt`, `5merge`, `6-merge-opt`, `x-bunny_{ion2020,zhao2022,zhao2023}` |
| `dog.blend` | Workbench `3000×3000`, `Filmic / High Contrast`, `paint.sl` | Fig. 15, Fig. 17, App. Fig. 23 | `input`, `0-mark_seam.002`, `2-opt_fusion.001`, `3smooth`, `4boundary`, `5inter`, `6merge`, `7merge_opt`, `x_{2020ion,zhao2022}`, `x-dog_zhao2023` |
| `kitten.blend` | Workbench `3000×3000`, `Filmic / High Contrast`, `paint.sl` | Fig. 17, App. Fig. 21, App. Fig. 24 | `input`, `0-mark_seam.001`, `2-opt_fusion.002`, `3smooth`, `4boundary`, `5-inter-opt`, `6-merge`, `7-merge-opt.001`, `x_kitten_zhao2022_output`, `x_Kitten_zhao2023` |
| `patch.blend` | Workbench `3000×3000`, `Standard / Medium High Contrast`, `paint.sl` | Fig. 2, Fig. 3, App. Fig. 19 | `1-ori_tri.002`, `2-uv_grid.001`, `3-opt_uv_grid.003`, `4-opt_tri.003`, `sample_spheres_*`, `vertices_spheres`, `ori_{32,64,128}_{uvgrid,tri}` |
| `patch_noise.blend` | Workbench `3000×3000`, `Standard / Medium High Contrast`, `outdoor.sl` | Figs. 8–13 (Section 4.2 patches) | Smooth patches, model patches (`bunny_part*`, `Rabbit_input*`, `Einstein`), resolutions (`500..4096`), holes, `cyclide_{uniform,nouniform}`, `noise-{0.0,0.5,1,2}%` |
| `tri_drag.blend` | Workbench `2000×2000`, `Standard / Medium High Contrast` | Fig. 7 (Interactive drag-and-drop) | `1-ori_tri*` and `4-opt_tri*` across drag stages |
| `interactive_cut_bunny.blend` | Workbench `3000×3000`, `Filmic / High Contrast`, `paint.sl` | Fig. 14 (Interactive seam cutting) | `1_seg`..`5_seg` and `1-seg_opt`..`5_seg_opt` + `_SeamCylinders` |
| `model_video.blend` | Video turntable animation scene | Supplemental comparison video | Turntable camera rig & comparison meshes |

## 3. Rendering Scenes Headlessly

```bash
blender --background --python scripts/figures/render_paper_blends.py -- --res 1024 --output-dir outputs/blend_renders
```
