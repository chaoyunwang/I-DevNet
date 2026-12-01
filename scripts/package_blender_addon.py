"""Package ``blender_addons/patch_dev_addon`` into a clean installable Blender ``.zip``."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
ADDON_SRC = REPO_ROOT / "blender_addons" / "patch_dev_addon"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"


def package_addon(output_zip: Path, include_onnx: bool = False) -> tuple[Path, int]:
    """Create a clean ``.zip`` archive for Blender Add-on / Extension installation."""
    if not ADDON_SRC.is_dir():
        raise FileNotFoundError(f"Addon directory not found: {ADDON_SRC}")

    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    file_count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(ADDON_SRC.rglob("*")):
            if not fp.is_file():
                continue
            if "__pycache__" in fp.parts or fp.suffix == ".pyc" or fp.name == ".DS_Store":
                continue
            arcname = Path("patch_dev_addon") / fp.relative_to(ADDON_SRC)
            zf.write(fp, arcname.as_posix())
            file_count += 1

        if include_onnx:
            for model_name in ("coarse_model.onnx", "fine_model.onnx"):
                model_path = CHECKPOINTS_DIR / model_name
                if not model_path.is_file():
                    raise FileNotFoundError(f"ONNX checkpoint missing: {model_path}")
                arcname = Path("patch_dev_addon") / "checkpoints" / model_name
                zf.write(model_path, arcname.as_posix())
                file_count += 1

    return output_zip, file_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package PatchDev Blender addon as a clean zip.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "outputs" / "patch_dev_addon.zip"),
        help="Destination zip path (default: outputs/patch_dev_addon.zip).",
    )
    parser.add_argument(
        "--include-onnx",
        action="store_true",
        help="Embed checkpoints/{coarse,fine}_model.onnx inside patch_dev_addon/checkpoints/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_zip, n_files = package_addon(Path(args.output), include_onnx=args.include_onnx)
    size_kb = out_zip.stat().st_size / 1024.0
    print(f"[PACKAGED] {out_zip} ({n_files} files, {size_kb:.1f} KB, include_onnx={args.include_onnx})")


if __name__ == "__main__":
    main()
