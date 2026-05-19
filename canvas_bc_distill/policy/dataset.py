"""PyTorch Dataset over the BC parquet + images dir.

The on-disk layout produced by `datasets.builder` is:

    output_dir/
      dataset.parquet               # rows: frame_uid, frame_path, action_label, ...
      dataset_balanced.parquet      # (optional) action-balanced rows
      images/<frame_uid>.png        # the s0 frames

This `BCDataset` reads the parquet, resolves `frame_path` relative to
`output_dir`, and serves `(image, class_idx)` tuples where `class_idx`
is the contiguous label per `actions.ACTION_TO_CLASS`.

Validation split is **by source_episode** rather than random so adjacent
frames from the same episode don't leak across the train/val boundary.
At one decision frame per episode in the current corpus this is identical
to random splitting; we still encode the by-episode rule because future
corpora may have multiple decisions per episode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..actions import ACTION_TO_CLASS, CANDIDATES


def _imread_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class BCDataset(Dataset):
    """One row → one `(image_tensor, class_idx)` example.

    Args:
        root: dataset directory (the `--output` of `build_bc_dataset.py`).
        split: 'train' or 'val'. Allocation is deterministic from
            `seed` + `val_ratio`, split by `source_episode`.
        parquet_name: 'dataset' or 'dataset_balanced'.
        image_size: resize `(H, W)` applied to every image before tensor
            conversion. Defaults to ResNet-18's native 224x224.
        augment: if True (train only), apply color jitter. We deliberately
            do NOT apply any spatial augment that would translate the Kong
            in the frame, since the label is spatial.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        parquet_name: str = "dataset_balanced",
        image_size: tuple[int, int] = (224, 224),
        val_ratio: float = 0.2,
        seed: int = 42,
        augment: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment and (split == "train")

        for name in [parquet_name, "dataset_balanced", "dataset"]:
            p = self.root / f"{name}.parquet"
            if p.exists():
                self.parquet_path = p
                break
        else:
            raise FileNotFoundError(
                f"No dataset.parquet or dataset_balanced.parquet under {self.root}"
            )
        df = pd.read_parquet(self.parquet_path)
        df = df[df["action_label"].isin(list(CANDIDATES))].reset_index(drop=True)

        # Episode-based split.
        rng = np.random.default_rng(seed)
        episodes = pd.unique(df["source_episode"].astype(int))
        rng.shuffle(episodes)
        n_val = max(1, int(round(val_ratio * len(episodes))))
        val_eps = set(int(x) for x in episodes[:n_val])
        if split == "train":
            df = df[~df["source_episode"].isin(val_eps)].reset_index(drop=True)
        elif split == "val":
            df = df[df["source_episode"].isin(val_eps)].reset_index(drop=True)
        else:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self._df = df

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self._df.iloc[idx]
        img_path = self.root / row["frame_path"]
        img = _imread_rgb(img_path)

        h, w = self.image_size
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        if self.augment:
            img = _color_jitter(img)

        # HWC uint8 -> CHW float in [0, 255]; the model normalizes internally.
        tensor = torch.from_numpy(img).permute(2, 0, 1).contiguous().float()
        cls = int(ACTION_TO_CLASS[int(row["action_label"])])
        return tensor, cls

    def class_counts(self) -> dict[int, int]:
        counts = {a: 0 for a in CANDIDATES}
        for a in self._df["action_label"]:
            counts[int(a)] = counts.get(int(a), 0) + 1
        return counts


def _color_jitter(rgb: np.ndarray) -> np.ndarray:
    """Mild color jitter that does not move pixels in space.

    Brightness ±15%, contrast ±15%, saturation via HSV scaling ±20%.
    No translation, rotation, crop — those would alter the Kong's
    position and thus invalidate the label.
    """
    rng = np.random
    img = rgb.astype(np.float32)
    img *= rng.uniform(0.85, 1.15)                  # brightness
    mean = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean) * rng.uniform(0.85, 1.15) + mean  # contrast
    img = np.clip(img, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.8, 1.2)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return img
