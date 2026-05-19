"""Evaluate a trained BC checkpoint on the val split."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canvas_bc_distill.policy.eval import evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the BC policy.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True,
                   help="Where to write confusion.json, metrics.json, contact_sheet.png.")
    p.add_argument("--parquet-name", default="dataset_balanced")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--contact-sheet-n", type=int, default=50)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    evaluate(
        checkpoint_path=args.checkpoint,
        dataset_root=args.dataset,
        output_dir=args.output,
        parquet_name=args.parquet_name,
        val_ratio=args.val_ratio,
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
        contact_sheet_n=args.contact_sheet_n,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
