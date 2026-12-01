"""Download, SHA256-verify, and extract external I-DevNet datasets and design assets.

Large training datasets, raw ``block_data`` meshes, Blender paper scenes, and
editable figure sources are hosted externally on Hugging Face Dataset Hub
(``Chao-Yun/I-DevNet-Data``) with optional mirror and local Cloud Drive archive
verification support.

Examples:
    # List available archives, sizes, SHA256 checksums, and extraction paths
    python scripts/download_assets.py --list

    # Download core assets (stratified subset + block_data + blender_scenes + figure_sources)
    python scripts/download_assets.py --core

    # Mainland China mirror (hf-mirror.com)
    python scripts/download_assets.py --subset --mirror

    # Verify & extract manually downloaded Cloud Drive / HF archives from a folder
    python scripts/download_assets.py --all --local-dir /path/to/downloaded_archives
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_HF_BASE = "https://huggingface.co/datasets/Chao-Yun/I-DevNet-Data/resolve/main"
MIRROR_HF_BASE = "https://hf-mirror.com/datasets/Chao-Yun/I-DevNet-Data/resolve/main"


@dataclass(frozen=True)
class AssetSpec:
    key: str
    filename: str
    size_bytes: int
    sha256: str
    extract_subdir: str
    expected_dir: str
    description: str
    extract: bool = True


ASSETS: dict[str, AssetSpec] = {
    "subset": AssetSpec(
        key="subset",
        filename="datasets_real_sample_subset.tar.gz",
        size_bytes=259974760,
        sha256="59b417994de0e33c9997b878403cf257c5cf6457ff0e9497d818b43233a2a902",
        extract_subdir="datasets",
        expected_dir="datasets/real_sample_subset",
        description="Stratified real .npy subset (2,500 train + 600 test (64,64,4) grids)",
    ),
    "block-data": AssetSpec(
        key="block-data",
        filename="datasets_block_data.tar.gz",
        size_bytes=129792384,
        sha256="14a9b8a1e4c6a746f28eccfe60e37d0e67996672ddfd71186b6f883fb1425469",
        extract_subdir="datasets",
        expected_dir="datasets/block_data",
        description="Zhao et al. (2023) block_data (237 input/output .obj pairs, 474 meshes)",
    ),
    "input-block": AssetSpec(
        key="input-block",
        filename="input_block.zip",
        size_bytes=84285460,
        sha256="97fdebb3c2354d1dcd87e7860a407e5ce1fd65a2b5b9f06fe55e791daa5aff66",
        extract_subdir="datasets",
        expected_dir="datasets/input_block",
        description="Extracted 4,000 near-developable block meshes from block_data",
    ),
    "full-dataset": AssetSpec(
        key="full-dataset",
        filename="combine_sample_bezier_training0227.zip",
        size_bytes=2924551749,
        sha256="8d33276f633876900d38ceab1620502df666f6f66e341df82cebd76dd5eea1a2",
        extract_subdir="datasets",
        expected_dir="datasets/combine_sample_bezier_training0227",
        description="Full training .npy split (29,909 train + 6,259 test (64,64,4) grids)",
    ),
    "blender-scenes": AssetSpec(
        key="blender-scenes",
        filename="blender_scenes.tar.gz",
        size_bytes=110051330,
        sha256="6e588fe73b6f8f72ccd5c31e4381a953ea619036f6f75d502e8a3889b302bc9e",
        extract_subdir=".",
        expected_dir="blender_scenes",
        description="All 8 repaired paper .blend Studio scenes + textures/",
    ),
    "figure-sources": AssetSpec(
        key="figure-sources",
        filename="figure_sources.tar.gz",
        size_bytes=49882597,
        sha256="04b37dd4bc3127edb9c27edd037e0f356889bcd5de28ee57fa77975e2ab80a03",
        extract_subdir=".",
        expected_dir="figure_sources",
        description="Editable Visio (.vsdx/.svg) diagrams and KeyShot (.ksp) source",
    ),
    "blender-addon": AssetSpec(
        key="blender-addon",
        filename="patch_dev_addon_v1.0.0_with_onnx.zip",
        size_bytes=21022764,
        sha256="f42094720c22eef505b3c6f75e452945bff095d168f1908267e810ecfbefd9c4",
        extract_subdir="outputs",
        expected_dir="outputs/patch_dev_addon_v1.0.0_with_onnx.zip",
        description="Ready-to-install Blender 3.6-5.x PatchDev addon zip WITH bundled ONNX weights",
        extract=False,
    ),
    "media-4k": AssetSpec(
        key="media-4k",
        filename="media_4k_videos.tar",
        size_bytes=897136640,
        sha256="800a75360f8fd4e39721e8fb4468ebde96271d9f00e6edc982d071e1526795a8",
        extract_subdir=".",
        expected_dir="media_4k_videos",
        description="All 8 original 4K/1080p demo & real cardstock turntable MP4 videos",
    ),
    "ppts": AssetSpec(
        key="ppts",
        filename="presentation_ppts.tar",
        size_bytes=1530951680,
        sha256="25c26a0868bb3795385618b6520f39fda60ece476e0e2ea282b22726d7fde3e0",
        extract_subdir=".",
        expected_dir="presentation_ppts",
        description="Original PowerPoint decks (video.pptx, paper_figures.pptx, vertical_poster.pptx)",
    ),
}

CORE_KEYS = ("subset", "block-data", "blender-scenes", "figure-sources")


def _format_size(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    if mib >= 1024.0:
        return f"{mib / 1024.0:.2f} GiB ({mib:.1f} MiB)"
    return f"{mib:.1f} MiB"


def print_catalog() -> None:
    print("Available I-DevNet external assets (Chao-Yun/I-DevNet-Data):\n")
    for spec in ASSETS.values():
        suffix = "" if not spec.extract else "/"
        print(
            f"  --{spec.key:<15} {spec.filename:<40} "
            f"{_format_size(spec.size_bytes):>18}  sha256:{spec.sha256[:12]}...  -> {spec.expected_dir}{suffix}"
        )
        print(f"      {spec.description}")


def compute_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checksum(path: Path, expected_sha256: str) -> None:
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )


def download_file(url: str, dest: Path, expected_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "I-DevNet-AssetDownloader/1.0"})
    downloaded = 0
    last_reported = -1
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out_f:
            total = int(resp.headers.get("Content-Length") or expected_bytes or 0)
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
                pct = int(downloaded * 100 / total) if total > 0 else 0
                if pct >= last_reported + 10 or downloaded == total:
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024) if total > 0 else 0.0
                    print(f"    downloaded {mb_done:.1f} / {mb_tot:.1f} MiB ({pct}%)", flush=True)
                    last_reported = pct
        part_path.replace(dest)
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise


def _validate_member_path(target_root: Path, member_name: str) -> Path:
    resolved_root = target_root.resolve()
    candidate = (resolved_root / member_name).resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        raise ValueError(f"Unsafe archive path outside destination directory: {member_name}")
    return candidate


def extract_archive(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    name = archive_path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        mode = "r:gz"
    elif name.endswith(".tar"):
        mode = "r:"
    else:
        mode = ""

    if mode:
        with tarfile.open(archive_path, mode) as tf:
            members = tf.getmembers()
            for m in members:
                _validate_member_path(target_dir, m.name)
            try:
                tf.extractall(path=target_dir, members=members, filter="data")
            except TypeError:
                tf.extractall(path=target_dir, members=members)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                _validate_member_path(target_dir, info.filename)
            zf.extractall(path=target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and extract I-DevNet external assets.")
    p.add_argument("--subset", action="store_true", help="Download stratified real training/test .npy subset (248 MiB).")
    p.add_argument("--block-data", action="store_true", help="Download Zhao et al. (2023) 237 block_data .obj pairs (124 MiB).")
    p.add_argument("--input-block", action="store_true", help="Download 4,000 extracted near-developable block meshes (80 MiB).")
    p.add_argument("--full-dataset", action="store_true", help="Download full 29,909 train / 6,259 test .npy split (2.72 GiB).")
    p.add_argument("--blender-scenes", action="store_true", help="Download all 8 repaired .blend scenes + textures (105 MiB).")
    p.add_argument("--figure-sources", action="store_true", help="Download editable Visio/SVG & KeyShot sources (48 MiB).")
    p.add_argument("--blender-addon", action="store_true", help="Download ready-to-install Blender addon zip with bundled ONNX (20 MiB).")
    p.add_argument("--media-4k", action="store_true", help="Download all 8 original 4K/1080p demo & turntable videos (856 MiB).")
    p.add_argument("--ppts", action="store_true", help="Download original PowerPoint figure & presentation decks (1.43 GiB).")
    p.add_argument("--core", action="store_true", help="Download core recommended assets (subset, block-data, blender-scenes, figure-sources).")
    p.add_argument("--all", action="store_true", help="Download all 9 external archives.")
    p.add_argument("--mirror", action="store_true", help="Use hf-mirror.com instead of huggingface.co.")
    p.add_argument("--base-url", type=str, default=None, help="Custom base URL hosting the archive files.")
    p.add_argument(
        "--local-dir",
        type=str,
        default=None,
        help="Verify SHA256 and extract pre-downloaded archives from this local directory (skip network download).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT),
        help="Destination repo root directory (default: repository root).",
    )
    p.add_argument("--keep-archives", action="store_true", help="Keep downloaded archives under <output-dir>/_downloads/.")
    p.add_argument("--skip-checksum", action="store_true", help="Skip SHA256 verification (not recommended).")
    p.add_argument("--list", action="store_true", help="Print catalog of available archives and exit.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved URLs/paths without downloading or extracting.")
    return p.parse_args(argv)


def _resolve_selected_keys(args: argparse.Namespace) -> list[str]:
    if args.all:
        return list(ASSETS.keys())
    selected: list[str] = []
    if args.core:
        selected.extend(CORE_KEYS)
    flag_map = (
        ("subset", args.subset),
        ("block-data", args.block_data),
        ("input-block", args.input_block),
        ("full-dataset", args.full_dataset),
        ("blender-scenes", args.blender_scenes),
        ("figure-sources", args.figure_sources),
        ("blender-addon", args.blender_addon),
        ("media-4k", args.media_4k),
        ("ppts", args.ppts),
    )
    for key, enabled in flag_map:
        if enabled and key not in selected:
            selected.append(key)
    return selected


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        print_catalog()
        return 0

    selected = _resolve_selected_keys(args)
    if not selected:
        print("No assets selected. Pass --core, --all, or specific flags (--subset, --blender-scenes, ...). Use --list for details.")
        return 0

    base_url = args.base_url or (MIRROR_HF_BASE if args.mirror else DEFAULT_HF_BASE)
    base_url = base_url.rstrip("/")
    out_root = Path(args.output_dir).resolve()
    local_dir = Path(args.local_dir).resolve() if args.local_dir else None
    dl_cache = out_root / "_downloads"

    for key in selected:
        spec = ASSETS[key]
        target_dir = (out_root / spec.extract_subdir).resolve()
        url = f"{base_url}/{spec.filename}"
        print(f"[ASSET] {spec.key}: {spec.filename} ({_format_size(spec.size_bytes)})")
        if args.dry_run:
            src_desc = str(local_dir / spec.filename) if local_dir else url
            print(f"  dry-run source : {src_desc}")
            print(f"  dry-run target : {out_root / spec.expected_dir}")
            print(f"  expected sha256: {spec.sha256}")
            continue

        downloaded_here = False
        if local_dir is not None:
            archive_path = local_dir / spec.filename
            if not archive_path.is_file():
                raise FileNotFoundError(f"Missing local archive: {archive_path}")
        else:
            archive_path = dl_cache / spec.filename
            if not archive_path.is_file():
                print(f"  downloading from {url} ...")
                download_file(url, archive_path, spec.size_bytes)
                downloaded_here = True
            else:
                print(f"  using cached archive {archive_path}")

        if not args.skip_checksum:
            print(f"  verifying sha256 ({spec.sha256[:12]}...) ...")
            verify_checksum(archive_path, spec.sha256)
            print("  sha256 OK")

        expected_out = (out_root / spec.expected_dir).resolve()
        if spec.extract:
            print(f"  extracting into {target_dir} ...")
            extract_archive(archive_path, target_dir)
        else:
            expected_out.parent.mkdir(parents=True, exist_ok=True)
            if archive_path.resolve() != expected_out:
                shutil.copy2(archive_path, expected_out)
            print(f"  placed standalone archive -> {expected_out}")
        if not expected_out.exists():
            raise RuntimeError(f"Asset preparation finished but expected path not found: {expected_out}")
        print(f"  ready -> {expected_out}")

        if downloaded_here and not args.keep_archives and archive_path.exists():
            archive_path.unlink()

    if not args.dry_run and dl_cache.is_dir() and not any(dl_cache.iterdir()):
        shutil.rmtree(dl_cache, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
