"""Run a model comparison: label the same N frames with different Claude models.

Uses the same seed so each model gets identical frames + WM predictions.
Then runs compare_labelers.py to produce the agreement report.

Usage:

    python scripts/run_model_comparison.py \
        --wm-checkpoint C:/Projects/canvas-autonomous-learner/runs/red_kong_1b/checkpoints/ft_20260504_145349/best.pth \
        --corpus-manifest C:/Projects/canvas-autonomous-learner/runs/red_kong_1b/canvas/merged_20260504_145349/dataset_meta.json \
        --hf-cache-root C:/Users/irvin/.cache/huggingface/lerobot \
        --num-samples 100 \
        --output-root ./datasets/model_comparison

Models compared: opus/max, sonnet/max, haiku/max
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PYTHON = sys.executable

VARIANTS = [
    {"name": "opus_max",   "model": "opus",   "effort": "max"},
    {"name": "sonnet_max", "model": "sonnet", "effort": "max"},
    {"name": "haiku_max",  "model": "haiku",  "effort": "max"},
]


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm-checkpoint", required=True)
    p.add_argument("--corpus-manifest", required=True)
    p.add_argument("--hf-cache-root", required=True)
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--output-root", default="./datasets/model_comparison")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parallelism", type=int, default=4)
    p.add_argument("--labeler-mode", default="wm", choices=["wm", "direct-anchored"])
    args = p.parse_args()

    output_root = Path(args.output_root)
    parquet_paths = []
    variant_names = []

    for variant in VARIANTS:
        name = variant["name"]
        out_dir = output_root / name
        parquet = out_dir / "dataset.parquet"
        parquet_paths.append(str(parquet))
        variant_names.append(name)

        if parquet.exists():
            print(f"\n[{name}] Already exists at {parquet}, skipping build.")
            continue

        print(f"\n{'='*60}")
        print(f"  Building: {name} (model={variant['model']}, effort={variant['effort']})")
        print(f"{'='*60}\n")

        cmd = [
            PYTHON, "scripts/build_bc_dataset.py",
            "--wm-checkpoint", args.wm_checkpoint,
            "--corpus-manifest", args.corpus_manifest,
            "--hf-cache-root", args.hf_cache_root,
            "--num-samples", str(args.num_samples),
            "--parallelism", str(args.parallelism),
            "--seed", str(args.seed),
            "--output", str(out_dir),
            "--labeler-mode", args.labeler_mode,
            "--labeler-model", variant["model"],
            "--labeler-effort", variant["effort"],
            "--labeler-timeout", "180",
            "--labeler-retries", "1",
            "--dump-contact-sheet", "0",
        ]
        result = subprocess.run(cmd)

        if result.returncode == 75:
            print(f"\n[{name}] Rate-limited. Partial results saved — re-run to continue.")
            return 75
        if result.returncode != 0:
            print(f"\n[{name}] Failed with exit code {result.returncode}.")
            return result.returncode

    all_exist = all(Path(p).exists() for p in parquet_paths)
    if not all_exist:
        missing = [p for p in parquet_paths if not Path(p).exists()]
        print(f"\nMissing parquet files (incomplete builds): {missing}")
        print("Re-run to continue where each left off.")
        return 1

    print(f"\n{'='*60}")
    print(f"  All builds complete. Running comparison...")
    print(f"{'='*60}\n")

    report_dir = output_root / "report"
    cmd = [
        PYTHON, "scripts/compare_labelers.py",
        "--inputs", *parquet_paths,
        "--names", *variant_names,
        "--output", str(report_dir),
    ]
    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
