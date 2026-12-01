"""Prepare masked-grid (.npy) training datasets (Section 3.3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from patch_dev.dataset.bezier_surface import generate_bezier_dataset
from patch_dev.dataset.generator import (
    add_masks_to_bezier_grids,
    extract_near_developable_patches,
    filter_low_coverage_samples,
    inspect_dataset_dir,
    sample_multiresolution_patches,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset construction & inspection CLI (Section 3.3).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gbez = sub.add_parser("generate-bezier", help="Generate smooth Bezier patches (with optional masks)")
    p_gbez.add_argument("--output-dir", required=True)
    p_gbez.add_argument("--count", type=int, default=100)
    p_gbez.add_argument("--grid-size", type=int, default=64)
    p_gbez.add_argument("--attach-mask", action="store_true")
    p_gbez.add_argument("--mask-source-dir", default=None, help="Optional dir of real-patch .npy masks")
    p_gbez.add_argument("--seed", type=int, default=42)

    p_bez = sub.add_parser("bezier-mask", help="Attach masks to Bezier surface .npy grids")
    p_bez.add_argument("--bezier-dir", required=True, help="Input directory of (64,64,3) or (64,64,4) .npy files")
    p_bez.add_argument("--output-dir", required=True, help="Output directory")
    p_bez.add_argument("--mask-source-dir", default=None, help="Optional directory of masked .npy files to sample masks from")
    p_bez.add_argument("--seed", type=int, default=42)

    p_nd = sub.add_parser("near-dev", help="Extract near-developable patches from input/output mesh pair")
    p_nd.add_argument("--input-mesh", required=True)
    p_nd.add_argument("--target-mesh", required=True)
    p_nd.add_argument("--output-dir", required=True)
    p_nd.add_argument("--sample-n", type=int, default=64)

    p_ps = sub.add_parser("poisson-sample", help="Sample multi-resolution patches from a mesh using f_num = 6*depth^2")
    p_ps.add_argument("--mesh", required=True)
    p_ps.add_argument("--output-dir", required=True)
    p_ps.add_argument("--num-patches", type=int, default=10)
    p_ps.add_argument("--min-splits", type=int, default=5)
    p_ps.add_argument("--max-splits", type=int, default=30)
    p_ps.add_argument("--sample-n", type=int, default=64)
    p_ps.add_argument("--seed", type=int, default=42)

    p_flt = sub.add_parser("filter", help="Filter out low-coverage .npy samples (mask sum < threshold)")
    p_flt.add_argument("--data-dir", required=True)
    p_flt.add_argument("--min-pixels", type=int, default=1000)
    p_flt.add_argument("--dry-run", action="store_true")

    p_full = sub.add_parser("build-full-dataset", help="Orchestrate all 3 dataset parts into train/ and test/")
    p_full.add_argument("--output-dir", required=True)
    p_full.add_argument("--bezier-train", type=int, default=8320)
    p_full.add_argument("--bezier-test", type=int, default=2081)
    p_full.add_argument("--mesh-train-dir", default=None, help="Directory of training .obj models for random ring sampling")
    p_full.add_argument("--mesh-test-dir", default=None, help="Directory of test .obj models for random ring sampling")
    p_full.add_argument("--patches-per-model", type=int, default=200)
    p_full.add_argument("--block-input-dir", default=None, help="Zhao et al. (2023) input models dir")
    p_full.add_argument("--block-output-dir", default=None, help="Zhao et al. (2023) target developable models dir")
    p_full.add_argument("--min-mask-pixels", type=int, default=1000)
    p_full.add_argument("--grid-size", type=int, default=64)
    p_full.add_argument("--seed", type=int, default=42)

    p_insp = sub.add_parser("inspect", help="Inspect dataset composition and mask coverage statistics")
    p_insp.add_argument("--data-dir", required=True)
    p_insp.add_argument("--min-pixels", type=int, default=1000)

    return parser.parse_args()


def _build_full_dataset(args: argparse.Namespace) -> None:
    out_root = Path(args.output_dir)
    train_dir = out_root / "train"
    test_dir = out_root / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Part 2 first so real-patch masks exist for Part 1 Bezier masking
    if args.mesh_train_dir and Path(args.mesh_train_dir).is_dir():
        for i, mpath in enumerate(sorted(Path(args.mesh_train_dir).glob("*.obj"))):
            n = sample_multiresolution_patches(
                mpath,
                train_dir,
                num_patches=args.patches_per_model,
                sample_n=args.grid_size,
                seed=args.seed + i,
            )
            print(f"[Train random_ring] {mpath.name}: {n} patches")

    if args.mesh_test_dir and Path(args.mesh_test_dir).is_dir():
        for i, mpath in enumerate(sorted(Path(args.mesh_test_dir).glob("*.obj"))):
            n = sample_multiresolution_patches(
                mpath,
                test_dir,
                num_patches=args.patches_per_model,
                sample_n=args.grid_size,
                seed=args.seed + 1000 + i,
            )
            print(f"[Test random_ring]  {mpath.name}: {n} patches")

    # Part 3: near-developable blocks
    if args.block_input_dir and args.block_output_dir:
        in_dir, tgt_dir = Path(args.block_input_dir), Path(args.block_output_dir)
        for mpath in sorted(in_dir.glob("*.obj")):
            cand = tgt_dir / mpath.name
            if not cand.exists():
                matches = list(tgt_dir.glob(f"{mpath.stem}*"))
                cand = matches[0] if matches else cand
            if cand.exists():
                n = extract_near_developable_patches(mpath, cand, train_dir, sample_n=args.grid_size)
                print(f"[Train near_dev]    {mpath.name}: {n} patches")

    # Part 1: Bezier patches (sample masks from train_dir if populated)
    mask_src = train_dir if any(train_dir.glob("*.npy")) else None
    n_bt = generate_bezier_dataset(
        train_dir,
        count=args.bezier_train,
        grid_size=args.grid_size,
        mask_source_dir=mask_src,
        attach_mask=True,
        seed=args.seed,
    )
    n_bv = generate_bezier_dataset(
        test_dir,
        count=args.bezier_test,
        grid_size=args.grid_size,
        mask_source_dir=mask_src,
        attach_mask=True,
        seed=args.seed + 999,
    )
    print(f"[Bezier] Generated {n_bt} train + {n_bv} test patches")

    if args.min_mask_pixels > 0:
        tot, rm = filter_low_coverage_samples(train_dir, min_mask_pixels=args.min_mask_pixels, dry_run=False)
        print(f"[Filter train] Removed {rm} / {tot} samples (< {args.min_mask_pixels} pixels)")

    summary = inspect_dataset_dir(out_root, min_mask_pixels=args.min_mask_pixels)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    args = parse_args()
    if args.cmd == "generate-bezier":
        n = generate_bezier_dataset(
            args.output_dir,
            count=args.count,
            grid_size=args.grid_size,
            mask_source_dir=args.mask_source_dir,
            attach_mask=args.attach_mask,
            seed=args.seed,
        )
        print(f"Generated {n} Bezier patches -> {args.output_dir}")
    elif args.cmd == "bezier-mask":
        n = add_masks_to_bezier_grids(args.bezier_dir, args.output_dir, args.mask_source_dir, seed=args.seed)
        print(f"Processed {n} Bezier grid samples -> {args.output_dir}")
    elif args.cmd == "near-dev":
        n = extract_near_developable_patches(args.input_mesh, args.target_mesh, args.output_dir, sample_n=args.sample_n)
        print(f"Extracted {n} near-developable patches -> {args.output_dir}")
    elif args.cmd == "poisson-sample":
        n = sample_multiresolution_patches(
            args.mesh,
            args.output_dir,
            num_patches=args.num_patches,
            min_splits=args.min_splits,
            max_splits=args.max_splits,
            sample_n=args.sample_n,
            seed=args.seed,
        )
        print(f"Sampled {n} multi-resolution patches -> {args.output_dir}")
    elif args.cmd == "filter":
        total, flagged = filter_low_coverage_samples(args.data_dir, min_mask_pixels=args.min_pixels, dry_run=args.dry_run)
        action = "Flagged" if args.dry_run else "Removed"
        print(f"{action} {flagged} / {total} low-coverage samples (< {args.min_pixels} pixels).")
    elif args.cmd == "build-full-dataset":
        _build_full_dataset(args)
    elif args.cmd == "inspect":
        summary = inspect_dataset_dir(args.data_dir, min_mask_pixels=args.min_pixels)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
