"""Coarse-to-fine neural inference engine for patch and segmented mesh developability."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from joblib import Parallel, delayed

from .. import DEFAULT_COARSE_PTH, DEFAULT_FINE_PTH
from ..geometry.mask_ops import denormalize_mask, normalize_mask
from ..geometry.mesh_utils import (
    identify_boundary_vertices,
    split_mesh_by_seams,
)
from ..geometry.sampling import (
    UVGridMapping,
    build_uv_grid_mapping,
    forward_deform_to_grid,
    inverse_sample_to_mesh,
)
from ..geometry.uv import parameterize_patch
from ..models.resunet import load_resunet_checkpoint


def _infer_backend(model_path: Union[str, Path]) -> str:
    suffix = Path(model_path).suffix.lower()
    if suffix == ".onnx":
        return "onnx"
    return "pytorch"


class _ModelRunner:
    """Unified PyTorch / ONNX Runtime wrapper for a single ResUNet stage."""

    def __init__(self, model_path: Union[str, Path], device: Optional[str] = None) -> None:
        self.model_path = Path(model_path)
        self.backend = _infer_backend(self.model_path)
        if self.backend == "onnx":
            try:
                import onnxruntime as ort  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "onnxruntime is required for .onnx checkpoints; use .pth or `pip install onnxruntime`."
                ) from exc
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cpu":
                providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.net = None
            self.device = None
        else:
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = torch.device(dev)
            self.net = load_resunet_checkpoint(self.model_path, device=self.device)
            self.session = None
            self.input_name = ""

    def forward_grid(self, x_bchw: np.ndarray) -> np.ndarray:
        if self.backend == "onnx":
            return self.session.run(None, {self.input_name: x_bchw.astype(np.float32)})[0]
        with torch.no_grad():
            xt = torch.from_numpy(x_bchw).to(device=self.device, dtype=torch.float32)
            yt = self.net(xt)
            return yt.detach().cpu().numpy()


class PatchDevelopableOptimizer:
    """Coarse-to-fine patch optimizer supporting PyTorch (.pth) and ONNX (.onnx) weights."""

    def __init__(
        self,
        coarse_model_path: Union[str, Path] = DEFAULT_COARSE_PTH,
        fine_model_path: Optional[Union[str, Path]] = DEFAULT_FINE_PTH,
        device: Optional[str] = None,
    ) -> None:
        self.coarse_runner = _ModelRunner(coarse_model_path, device=device)
        if fine_model_path is not None and Path(fine_model_path).exists():
            self.fine_runner = _ModelRunner(fine_model_path, device=device)
        else:
            self.fine_runner = self.coarse_runner

    def _run_stage(self, grid_coords_mask: np.ndarray, runner: _ModelRunner) -> np.ndarray:
        mask = grid_coords_mask[:, :, 3:4]
        coords = grid_coords_mask[:, :, :3]
        x_norm, scale_m, centroid = normalize_mask(coords, mask)
        x_bchw = np.expand_dims(x_norm.astype(np.float32).transpose(2, 0, 1), axis=0)
        y_bchw = runner.forward_grid(x_bchw)
        out_hwc = y_bchw[0].transpose(1, 2, 0)
        pred_coords = denormalize_mask(out_hwc, scale_m, centroid, mask)
        return np.concatenate([pred_coords.astype(np.float32), mask.astype(np.float32)], axis=-1)

    def optimize_grid(self, grid_coords_mask: np.ndarray, opt_iters: int = 2) -> np.ndarray:
        """Apply ``opt_iters`` passes (0=identity, 1=coarse, >=2=coarse + fine)."""
        if opt_iters <= 0:
            return grid_coords_mask.copy()
        out = self._run_stage(grid_coords_mask, self.coarse_runner)
        for _ in range(opt_iters - 1):
            out = self._run_stage(out, self.fine_runner)
        return out

    def prepare_patch(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        uv_coords: Optional[np.ndarray] = None,
        sample_n: int = 64,
        uv_method: str = "auto",
    ) -> Tuple[np.ndarray, UVGridMapping]:
        """Compute conformal UV parameterization and bidirectional grid sampling mapping."""
        uvs = parameterize_patch(vertices, faces, uv_coords=uv_coords, method=uv_method)
        return build_uv_grid_mapping(vertices, faces, uvs, sample_n=sample_n)

    def optimize_patch(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        uv_coords: Optional[np.ndarray] = None,
        opt_iters: int = 2,
        sample_n: int = 64,
        uv_method: str = "auto",
    ) -> Dict[str, object]:
        """Optimize a single triangular surface patch for developability."""
        t0 = time.perf_counter()
        grid_input, mapping = self.prepare_patch(
            vertices, faces, uv_coords=uv_coords, sample_n=sample_n, uv_method=uv_method
        )
        t_sample = time.perf_counter() - t0

        t1 = time.perf_counter()
        grid_opt = self.optimize_grid(grid_input, opt_iters=opt_iters)
        t_infer = time.perf_counter() - t1

        t2 = time.perf_counter()
        vertices_opt = inverse_sample_to_mesh(mapping, grid_opt)
        t_inv = time.perf_counter() - t2

        return {
            "vertices_opt": vertices_opt,
            "mapping": mapping,
            "grid_input": grid_input,
            "grid_opt": grid_opt,
            "timing": {
                "sampling_s": t_sample,
                "inference_s": t_infer,
                "inverse_s": t_inv,
                "total_s": t_sample + t_infer + t_inv,
            },
        }

    def update_deformed_patch(
        self,
        mapping: UVGridMapping,
        deformed_vertices: np.ndarray,
        faces: np.ndarray,
        opt_iters: int = 2,
    ) -> np.ndarray:
        """Real-time update for interactive drag-and-drop deformation using cached mapping."""
        grid_def = forward_deform_to_grid(mapping, deformed_vertices, faces)
        grid_opt = self.optimize_grid(grid_def, opt_iters=opt_iters)
        return inverse_sample_to_mesh(mapping, grid_opt)

    def optimize_segmented_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        seam_edges: Optional[Iterable[Tuple[int, int]]] = None,
        opt_iters: int = 2,
        sample_n: int = 64,
        uv_method: str = "auto",
        seam_smooth_iters: int = 1,
        seam_smooth_factor: float = 0.2,
        n_jobs: int = -1,
    ) -> Dict[str, object]:
        """Optimize a segmented multi-patch mesh, fuse seam averages, and smooth slit 1-ring."""
        verts = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(faces, dtype=np.int64)
        patches = split_mesh_by_seams(verts, tris, seam_edges=seam_edges)

        def _prepare_one(idx: int, patch: Dict):
            uvs = parameterize_patch(patch["vertices"], patch["faces"], method=uv_method)
            grid_in, mapping = build_uv_grid_mapping(
                patch["vertices"], patch["faces"], uvs, sample_n=sample_n
            )
            return idx, grid_in, mapping

        if len(patches) > 1 and n_jobs != 1:
            prepared = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_prepare_one)(i, p) for i, p in enumerate(patches)
            )
        else:
            prepared = [_prepare_one(i, p) for i, p in enumerate(patches)]

        patch_opt_verts: List[np.ndarray] = [None] * len(patches)  # type: ignore
        for idx, grid_in, mapping in prepared:
            grid_opt = self.optimize_grid(grid_in, opt_iters=opt_iters)
            patch_opt_verts[idx] = inverse_sample_to_mesh(mapping, grid_opt)

        # Average coincident vertices across seam boundaries (Section 3.5)
        accum = np.zeros_like(verts)
        counts = np.zeros(len(verts), dtype=np.float64)
        for p, opt_v in zip(patches, patch_opt_verts):
            g_idx = p["global_vert_indices"]
            np.add.at(accum, g_idx, opt_v)
            np.add.at(counts, g_idx, 1.0)

        counts = np.maximum(counts, 1.0)
        fused_verts = accum / counts[:, None]

        # Optional Laplacian smoothing on seam + 1-ring neighbors
        if seam_edges is not None and seam_smooth_iters > 0 and seam_smooth_factor > 0.0:
            seam_v_set = {int(v) for e in seam_edges for v in e}
            if seam_v_set:
                adj: Dict[int, set] = {i: set() for i in range(len(verts))}
                for f in tris:
                    a, b, c = int(f[0]), int(f[1]), int(f[2])
                    adj[a].update((b, c))
                    adj[b].update((a, c))
                    adj[c].update((a, b))
                smooth_targets = set(seam_v_set)
                for sv in seam_v_set:
                    smooth_targets.update(adj[sv])
                bnd_set = set(int(v) for v in identify_boundary_vertices(tris))
                for _ in range(seam_smooth_iters):
                    updated = fused_verts.copy()
                    for vi in smooth_targets:
                        if vi in bnd_set or not adj[vi]:
                            continue
                        nb_mean = fused_verts[list(adj[vi])].mean(axis=0)
                        updated[vi] = fused_verts[vi] + seam_smooth_factor * (nb_mean - fused_verts[vi])
                    fused_verts = updated

        return {
            "vertices_opt": fused_verts,
            "faces": tris,
            "num_patches": len(patches),
            "patches": patches,
        }
