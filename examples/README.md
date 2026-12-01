# Example Meshes, Section 4.2 Benchmarks, and Grid Samples

Representative meshes, paper benchmark pairs, and masked-grid samples bundled directly in Git for immediate reproduction, testing, and evaluation without downloading multi-gigabyte training archives.

## 1. `patches/` — Single Surface Patches

| File | Description | Usage |
| --- | --- | --- |
| `patch_811v.obj` | Surface patch (`V=811, F=1461`) | Default single-patch optimization & Appendix Fig. 19 UV resolution test |
| `patch_239v.obj` | Light triangular patch (`V=239, F=403`) | Fast unit testing & live drag demos |
| `patch_simplif.obj` | Fig. 2 surface patch | Fig. 2 bidirectional UV sampling diagram |
| `cad_patch.obj` | Fair/CAD surface patch (`V=2500`) | Smooth CAD optimization & robustness tests |
| `cad_hole.obj` | Surface patch with interior cutout | Fig. 11 interior-hole generalization benchmark |
| `piece_1.obj` | Extracted patch piece from segmented Chair mesh | Multi-source patch evaluation |

## 2. `paper_patches/` — All 25 Section 4.2 Paper Patch Pairs (`Figs. 8–13`)

Contains `manifest.json` and all exact `25` input/output `.obj` patch pairs covering Smooth Freeform (`Fig. 8`), Model Components (`Fig. 9`), Mesh Resolutions `500–4,096` (`Fig. 10`), Interior Holes (`Fig. 11`), Non-Uniform Cyclides (`Fig. 12`), and Gaussian Noise `0.0%–2.0%` (`Fig. 13`). Verify via:

```bash
python scripts/verify_paper_patches.py --output-dir outputs/paper_patches_eval
```

## 3. `models/` — Table 1 Piecewise Developable Benchmarks

Each of `bunny/` (`V=3,301`), `dog/` (`V=2,125`), and `kitten/` (`V=8,030`) ships complete stage and baseline meshes:
- `input.obj` (original reference mesh), `seg_input.obj` + `seg_seams.json` (human-in-the-loop seam cuts)
- `ours_before_merge.obj` (`N_P = 19 / 21 / 26`), `ours_final.obj` (`N_P = 6 / 10 / 11`)
- Baselines: `ion2020.obj` (Bunny, Dog), `zhao2022.obj` (Bunny, Dog), `zhao2023.obj` (Bunny, Dog, Kitten), plus `bunny/smooth_input.obj` (Fig. 5).

Run `python scripts/reproduce_table1.py` to compute Table 1 metrics directly from these meshes, or `python scripts/verify_full_pipeline.py` to run the end-to-end segmented pipeline from `seg_input.obj`.

## 4. `grid_samples/` — `(64, 64, 4)` Masked Grid `.npy` Smoke-Test Split

Contains `6` training samples and `4` test samples (a mix of masked Bezier surfaces and Poisson/block-sampled patches) extracted from `combine_sample_bezier_training0227` (`29,909` train / `6,259` test `.npy` files in the full archive; see `docs/CLOUD_DRIVE_ASSETS.md`). Each file stores a `(64, 64, 4)` float32 array where channels `0:3` are normalized `(x, y, z)` coordinates and channel `3` is the binary validity mask.
