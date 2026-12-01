# Pretrained Checkpoints

This directory contains the final production PyTorch (`.pth`) and ONNX (`.onnx`) weights used for coarse-to-fine patch developability optimization in *Interactive Design of Developable Surfaces by Patch-based Learning* (CAD 2025).

## Architecture

- **Model**: `ResUNet` (`src/patch_dev/models/resunet.py`)
- **Input / Output**: `(B, 3, 64, 64)` normalized 3D grid coordinates masked to the valid patch support (`x * mask`)
- **Channels / Depth**: `in_nc=3, out_nc=3, nc=[16, 32, 64, 128], nb=4, act_mode='L', downsample_mode='strideconv', upsample_mode='convtranspose'`
- **Parameters**: `2,820,832`

## Model Inventory

| File | Stage | Original Source Name | Size (bytes) | SHA256 |
| --- | --- | --- | ---: | --- |
| `coarse_model.pth` | Stage 1 (Coarse) | `Developable_mae1573_local_block_subsample_fine_angle_weight2.pth` | 11,343,705 | `9E71B7C9822002E4319E52473A8D17DD980BCD718F701DED18C598109C44537D` |
| `coarse_model.onnx` | Stage 1 (Coarse, ONNX) | `Developable_mae1573_local_block_subsample_fine_angle_weight2.onnx` | 11,332,583 | `917E546DF4B07BEB2930CD9F4E4A2DF8B854AB57FCBEDEA8BE83FFF0C959752E` |
| `fine_model.pth` | Stage 2 (Fine, trained on `opt2`) | `Developable_mae1573_local_block_subsample_fine_angle_weight1_opt2.pth` | 11,343,705 | `B906E7F0F4DD1077948E2C5101EEC05FADBABDA3A3F04B8B7950006461DC0A85` |
| `fine_model.onnx` | Stage 2 (Fine, ONNX) | `Developable_mae1573_local_block_subsample_fine_angle_weight1_opt2.onnx` | 11,332,583 | `3FF7CBB22E9AFC6FC51D1A0385E92A346F3BF9FBAAD598C7F18944F8B66209A7` |

## Coarse-to-Fine Inference

- `opt_iters = 0`: Identity (sampling-error analysis only)
- `opt_iters = 1`: Single pass through `coarse_model`
- `opt_iters >= 2` (paper default `2`): One pass through `coarse_model` followed by `opt_iters - 1` passes through `fine_model`
