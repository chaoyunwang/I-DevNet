# PatchDev Unified Blender Addon Suite

Compatible with **Blender 3.6.x**, **Blender 4.x** (including 4.2+ Extensions), and **Blender 5.x** (verified end-to-end on Windows **Blender 5.1.1** and headless Linux **Blender 5.0.1**).

---

## 1. Packaging & Installation

1. **Get the installable `.zip` (choose either Option A or Option B)**:
   - **Option A — Download pre-packaged standalone `.zip` WITH ONNX weights (~20 MiB, no Python env needed):**
     Download `patch_dev_addon_v1.0.0_with_onnx.zip` directly from **[HF Dataset Hub (`Chao-Yun/I-DevNet-Data`)](https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data/resolve/main/patch_dev_addon_v1.0.0_with_onnx.zip)** or run:
     ```bash
     python scripts/download_assets.py --blender-addon   # Add --mirror in Mainland China
     ```
   - **Option B — Package cleanly from repository sources**:
     ```bash
     # Lightweight zip (downloads ONNX weights in 1 click inside Add-on Preferences)
     python scripts/package_blender_addon.py --output outputs/patch_dev_addon.zip

     # Or self-contained standalone zip with ONNX weights embedded (~20 MiB)
     python scripts/package_blender_addon.py --include-onnx --output outputs/patch_dev_addon_with_onnx.zip
     ```
2. **Install inside Blender**:
   - Open Blender -> `Edit` -> `Preferences` -> `Add-ons` -> **`Install from Disk...`** (Blender 4.2+/5.x) or **`Install...`** (Blender 3.6–4.1), and select `outputs/patch_dev_addon.zip`.
   - Check the box next to **Mesh: PatchDev: Interactive Developable Surface Design**.
3. **One-Click Dependencies & Pretrained ONNX Setup** *(inside Add-on Preferences)*:
   - Click **`Check Dependencies`** (or **`Install Missing Dependencies`** to auto-install `numpy`, `scipy`, `onnxruntime`, `pillow`, `joblib`, `matplotlib`, `rtree`, `rectpack`, `shapely` into Blender's Python).
   - Point **Coarse ONNX Model** & **Fine ONNX Model** to `checkpoints/coarse_model.onnx` & `checkpoints/fine_model.onnx` — **or click `Download ONNX (HF Hub)` / `Download via Mirror`** right inside the addon preferences panel!

### Manual Dependency Installation (Optional CLI)

Locate Blender's bundled Python binary (`<BLENDER_DIR>/4.x/python/bin/python.exe` on Windows or `<BLENDER_DIR>/5.0/python/bin/python3.11` on Linux) and run:

```bash
"<BLENDER_PYTHON>" -m pip install numpy scipy onnxruntime pillow joblib matplotlib rtree rectpack shapely
```

---

## 2. Interactive Workflows (`View3D > N-Panel > PatchDev`)

Press `N` in the 3D Viewport and open the **PatchDev** sidebar tab:

### 1. Drag Surface Design (`op_drag_design.py`, App. 1 / Fig. 7)
1. Split the 3D Viewport into **4 panes** (Top-Left: original patch, Top-Right: sampled `64×64` quad grid, Bottom-Left: optimized patch, Bottom-Right: optimized `64×64` quad grid).
2. Select a triangular surface patch (for example `examples/patches/patch_811v.obj`) and click **`Start Drag Optimization`**.
3. Check **`Apply Lattice`** to attach a bounding-box Blender `LATTICE` control cage ("外笼子") around `1-ori_tri` (select the lattice, press `Tab` for Edit Mode, and drag corner control points) — or enter Edit Mode on `1-ori_tri` directly.
4. Release the left mouse button or press `Enter` to trigger 2-pass coarse-to-fine ONNX optimization and live viewport updates (`Neural Iterations`: `0` = identity, `1` = coarse, `2` = coarse + fine).

### 2. Interactive Segmentation (`op_interactive_seg.py`, App. 2 / Fig. 14)
1. Split the 3D Viewport into **2 panes** (`0-mark_seam` left, `2-opt_fusion` right).
2. Select your input mesh (`bunny`, `dog`, `kitten`, etc.) and click **`Start Interactive Seg`**.
3. Mark seams via `Ctrl+E -> Mark Seam` — or sketch freehand strokes with the Annotate tool (`D + Drag`) and click **`Annotate Stroke to Seam`**.
4. Click **`Seg-Block & Opt-Fusion`** to incrementally extract only modified patch regions, run parallel bidirectional UV sampling + ONNX optimization, and fuse vertices smoothly across seams.
5. Utility tools in the same panel: **`Split Seams`**, **`Merge & Mark Seams`**, **`Smooth Seam Verts`**, and **`Transfer Seams`**.

### 3. Post-Processing (`op_postprocess.py`, Section 3.5)
Assign **Reference Mesh** and **Optimized Mesh**:
- **Stage 1 (`Optimize Slit Boundary`)**: Optimizes vertices along interior slit cuts and their 1-ring neighbors using L-BFGS-B (`Distance Weight` $w_p$, seam-chain `Smooth Weight` $w_s$).
- **Stage 2 (`Optimize Patch Interiors`)**: Alternates global/local angle-deficit refinement (`|K| -> 0`) until patch interiors reach numerical developability, with optional **`Boundary Aligned Remesh`**.

### 4. Visualization & Views (`op_visualization.py`)
- **`Start Sync Views`**: Synchronizes rotation, pan, and zoom across all open 3D viewports.
- **`Gaussian Curvature Heatmap`** & **`Hausdorff Distance Heatmap`** (`cKDTree`-accelerated, linear sRGB vertex color attributes supporting both Blender 3.x and 4.x/5.x) + **`Color Patch Blocks`**.
- **Paper Figure Tools**: **`Create Seam Cylinders`**, **`Generate UV Sample Spheres`**, **`Generate Mask Quad Grid`**, and **`Model Preset` / `Patch Preset`** Workbench setup (`3000×3000`).

### 5. Papercraft Export (`op_papercraft_pdf.py`, Fig. 18)
Click **`Export Papercraft PDF`** to pack unfolded UV islands onto A4 sheets (`matplotlib` vector PDF or `Pillow` raster PDF fallback). For foldable glue tabs & edge correspondence labels, see `scripts/export_papercraft_pdf.py`.

---

## 3. Automated Headless Verification & Troubleshooting

Test real `.zip` installation, `Apply Lattice` depsgraph deformation + ONNX inference, and all 16+ operators headlessly:

```bash
blender --background --python scripts/verify_blender_addon.py -- --output-json outputs/blender_verify.json
```

| Symptom | Fix |
| --- | --- |
| `Could not locate coarse_model.onnx` | In Add-on Preferences, browse to `checkpoints/coarse_model.onnx` & `checkpoints/fine_model.onnx`, or click **`Download ONNX (HF Hub)`**. |
| Missing `onnxruntime` / `scipy` inside Blender | Click **`Install Missing Dependencies`** in Add-on Preferences, or run `<BLENDER_PYTHON> -m pip install numpy scipy onnxruntime pillow`. |
| Flat planar mesh `Apply Lattice` won't scale along Z | Already fixed (`max(size, 0.05)` minimum cage thickness with 5% padding). |
| Very large mesh `Hausdorff Heatmap` slow / high RAM | Already upgraded from `distance_matrix` ($O(N^2)$) to `cKDTree` ($O(N \log N)$). |
