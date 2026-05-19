"""Train the BC policy."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canvas_bc_distill.policy.train import TrainConfig, train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the BC policy.")
    p.add_argument("--dataset", required=True,
                   help="Dataset root produced by build_bc_dataset.py.")
    p.add_argument("--output", required=True,
                   help="Where to write checkpoints (best.pt, final.pt, history.json).")
    p.add_argument("--parquet-name", default="dataset_balanced")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--early-stop-patience", type=int, default=5)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = TrainConfig(
        dataset_root=args.dataset,
        output_dir=args.output,
        parquet_name=args.parquet_name,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        augment=not args.no_augment,
        num_workers=args.num_workers,
        device=args.device,
        early_stop_patience=args.early_stop_patience,
    )
    summary = train(cfg)
    print("Training summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
