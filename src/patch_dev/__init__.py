"""Interactive Design of Developable Surfaces by Patch-based Learning (CAD 2025)."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent
DEFAULT_COARSE_PTH = REPO_ROOT / "checkpoints" / "coarse_model.pth"
DEFAULT_FINE_PTH = REPO_ROOT / "checkpoints" / "fine_model.pth"
DEFAULT_COARSE_ONNX = REPO_ROOT / "checkpoints" / "coarse_model.onnx"
DEFAULT_FINE_ONNX = REPO_ROOT / "checkpoints" / "fine_model.onnx"

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PACKAGE_ROOT",
    "REPO_ROOT",
    "DEFAULT_COARSE_PTH",
    "DEFAULT_FINE_PTH",
    "DEFAULT_COARSE_ONNX",
    "DEFAULT_FINE_ONNX",
]
