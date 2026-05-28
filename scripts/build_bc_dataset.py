"""Build the BC labeled dataset.

Example (red_kong_1b corpus):

    python scripts/build_bc_dataset.py \\
        --wm-checkpoint C:/Projects/canvas-autonomous-learner/runs/red_kong_1b/checkpoints/ft_20260504_145349/best.pth \\
        --corpus-manifest C:/Projects/canvas-autonomous-learner/runs/red_kong_1b/canvas/merged_20260504_145349/dataset_meta.json \\
        --hf-cache-root C:/Users/irvin/.cache/huggingface/lerobot \\
        --num-samples 5000 \\
        --parallelism 4 \\
        --output ./datasets/bc_red_kong \\
        --balance-by-action \\
        --dump-contact-sheet 50

Recommended workflow: start with `--num-samples 200` to confirm the
labeler agrees with eyeball judgment, then re-launch with the full count
(resume picks up where you left off).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Make `canvas_bc_distill.*` importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canvas_bc_distill.data.lerobot_sampler import discover_source_datasets
from canvas_bc_distill.datasets.builder import (
    BuildConfig,
    DatasetBuilder,
    LABELER_MODES,
    LABELER_MODE_WM,
    write_balanced,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a BC labeled dataset.")
    p.add_argument("--wm-checkpoint", required=True)
    p.add_argument(
        "--corpus-manifest",
        required=True,
        help="Path to dataset_meta.json from a merged canvas corpus. The "
             "WM was trained on the lerobot datasets listed under "
             "source_datasets — we sample only from those.",
    )
    p.add_argument(
        "--hf-cache-root",
        required=True,
        help="Root of the HF lerobot cache, used to remap source paths if "
             "the corpus_manifest's absolute paths don't resolve.",
    )
    p.add_argument("--num-samples", type=int, default=5000)
    p.add_argument("--parallelism", type=int, default=4)
    p.add_argument("--output", required=True)
    p.add_argument("--meta-path", default=None,
                   help="Override path to dataset_meta.json for the WM. Defaults "
                        "to the path stored in the checkpoint's saved_args.")
    p.add_argument("--save-predictions", action="store_true",
                   help="Also store the WM-predicted next-state images on disk "
                        "(adds ~40GB at 5k samples; off by default).")
    p.add_argument("--balance-by-action", action="store_true")
    p.add_argument("--dump-contact-sheet", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--cameras",
        default="base_0_rgb,left_wrist_0_rgb",
        help="Comma-separated camera keys. Default matches red_kong_1b "
             "training (dual base + wrist stacked vertically).",
    )
    p.add_argument("--stack-mode", default="vertical",
                   choices=["vertical", "horizontal", "single"])
    p.add_argument("--per-camera-size", default="224x224",
                   help="HxW per camera before stacking (default 224x224).")
    p.add_argument("--model-type", default="diffusion",
                   choices=["diffusion", "mae", "gpt"])
    p.add_argument("--device", default=None)
    p.add_argument("--log-level", default="INFO")
    p.add_argument(
        "--labeler-mode",
        default=LABELER_MODE_WM,
        choices=list(LABELER_MODES),
        help="Labeling strategy. 'wm' shows Claude WM-predicted next states; "
             "'direct-anchored' shows only s0 with an action->camera mapping "
             "baked into the prompt (no WM forward pass).",
    )
    p.add_argument(
        "--labeler-model", default="opus",
        help="Claude model name for labeling (default 'opus'). "
             "Options: opus, sonnet, haiku.",
    )
    p.add_argument(
        "--labeler-effort", default="max",
        help="Claude effort level (default 'max'). Options: max, high, low.",
    )
    p.add_argument(
        "--labeler-timeout", type=float, default=180.0,
        help="Per-call Claude CLI timeout in seconds (default 180).",
    )
    p.add_argument(
        "--labeler-retries", type=int, default=1,
        help="Extra attempts after a LabelerError. 0 = no retry (default 1).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("build_bc_dataset")

    dataset_paths = discover_source_datasets(args.corpus_manifest, args.hf_cache_root)
    if not dataset_paths:
        log.error("No source datasets resolved from corpus manifest. Check paths.")
        return 1
    log.info("Resolved %d source lerobot datasets.", len(dataset_paths))

    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    h_str, w_str = args.per_camera_size.lower().split("x")
    per_camera_size = (int(h_str), int(w_str))

    save_predictions = args.save_predictions
    if save_predictions and args.labeler_mode != LABELER_MODE_WM:
        log.warning(
            "--save-predictions has no effect in --labeler-mode %s (no WM "
            "forward pass). Ignoring.", args.labeler_mode,
        )
        save_predictions = False

    cfg = BuildConfig(
        wm_checkpoint=args.wm_checkpoint,
        output_dir=args.output,
        dataset_paths=dataset_paths,
        num_samples=args.num_samples,
        parallelism=args.parallelism,
        save_predictions=save_predictions,
        contact_sheet_size=args.dump_contact_sheet,
        seed=args.seed,
        camera_keys=cameras,
        stack_mode=args.stack_mode,
        per_camera_size=per_camera_size,
        meta_path=args.meta_path,
        model_type=args.model_type,
        device=args.device,
        labeler_mode=args.labeler_mode,
        labeler_model=args.labeler_model,
        labeler_effort=args.labeler_effort,
        labeler_timeout_s=args.labeler_timeout,
        labeler_retries=args.labeler_retries,
    )

    builder = DatasetBuilder(cfg)
    summary = builder.run()

    if summary.get("rate_limited"):
        log.info(
            "Exiting with code 75 (EX_TEMPFAIL) — re-run to resume when "
            "the Claude usage limit resets."
        )
        summary_path = Path(args.output) / "build_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        return 75

    if args.balance_by_action:
        balanced_path = Path(args.output) / "dataset_balanced.parquet"
        bal_summary = write_balanced(
            Path(args.output) / "dataset.parquet",
            balanced_path,
            seed=args.seed,
        )
        summary["balanced"] = bal_summary
        log.info("Balanced dataset written: %s", balanced_path)

    summary_path = Path(args.output) / "build_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info("Summary written: %s", summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
