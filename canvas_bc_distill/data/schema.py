"""On-disk schema for the BC dataset.

Each row in `dataset.parquet` represents one labeled `(s0, a*)` example.
The actual image bytes for `s0` live as PNGs under `images/` keyed by
`frame_uid`; we keep the parquet small + portable.

Predicted-state images (one per candidate action) are NOT stored by
default — they are regeneratable from the WM checkpoint + s0 + motor.
A `--save-predictions` flag flips them on for audit; the parquet then
gets a `predicted_paths` JSON column.
"""

from __future__ import annotations

from typing import Optional

import pyarrow as pa

# Parquet column names — keep in sync with `BCSampleRow` below.
COLUMNS = [
    "frame_uid",            # unique key, also the filename of the PNG under images/
    "frame_path",           # relative path to the PNG (e.g. "images/abc123.png")
    "action_label",         # int — the chosen action from CANDIDATES
    "label_reasoning",      # Claude's one-sentence justification
    "label_wallclock_s",    # how long the labeler took (debugging signal)
    "label_method",         # "claude_cli_opus_max" or future labelers
    "source_dataset",       # lerobot dataset basename (e.g. "autonomous-explore-...")
    "source_episode",       # episode_index within the source dataset
    "source_frame_idx",     # decision_frame_idx within the episode
    "motor_state",          # 6-float array, joint positions at s0
    "predicted_paths_json", # JSON-encoded dict {action_int: rel_path}, "" if not saved
]


def arrow_schema() -> pa.Schema:
    """Concrete Arrow schema for `dataset.parquet`."""
    return pa.schema([
        ("frame_uid", pa.string()),
        ("frame_path", pa.string()),
        ("action_label", pa.int32()),
        ("label_reasoning", pa.string()),
        ("label_wallclock_s", pa.float32()),
        ("label_method", pa.string()),
        ("source_dataset", pa.string()),
        ("source_episode", pa.int32()),
        ("source_frame_idx", pa.int32()),
        ("motor_state", pa.list_(pa.float32())),
        ("predicted_paths_json", pa.string()),
    ])


def sample_key(source_dataset: str, source_episode: int, source_frame_idx: int) -> str:
    """A short, stable identifier for a (dataset, episode, frame) tuple.

    Used as `frame_uid` so the resume path can de-duplicate on it. Since
    the same `(ep, frame)` may be sampled multiple times (with-replacement
    sampling), we DO allow duplicate rows in the parquet — `sample_key`
    just gives us a content-stable hash for the PNG file name, so two
    rows referencing the same source frame share the same PNG on disk.
    """
    return f"{source_dataset}__ep{source_episode:05d}__f{source_frame_idx:05d}"


def make_row(
    *,
    frame_uid: str,
    frame_path: str,
    action_label: int,
    label_reasoning: str,
    label_wallclock_s: float,
    label_method: str,
    source_dataset: str,
    source_episode: int,
    source_frame_idx: int,
    motor_state: list[float],
    predicted_paths_json: str = "",
) -> dict:
    return {
        "frame_uid": frame_uid,
        "frame_path": frame_path,
        "action_label": int(action_label),
        "label_reasoning": label_reasoning or "",
        "label_wallclock_s": float(label_wallclock_s),
        "label_method": label_method,
        "source_dataset": source_dataset,
        "source_episode": int(source_episode),
        "source_frame_idx": int(source_frame_idx),
        "motor_state": [float(x) for x in motor_state],
        "predicted_paths_json": predicted_paths_json or "",
    }
