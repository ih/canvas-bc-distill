"""Evaluate a trained BC policy on the val split.

Outputs:
  - `confusion.json` — per-class counts and the 3x3 confusion matrix.
  - `metrics.json` — overall accuracy, per-class precision/recall/F1.
  - `contact_sheet.png` — a 5x10 grid of val samples with the predicted
    action overlaid, for eyeballing failure modes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..actions import CANDIDATES, CLASS_TO_ACTION
from .dataset import BCDataset
from .model import BCPolicy, load_for_inference

log = logging.getLogger(__name__)


def _confusion_and_metrics(preds: list[int], targets: list[int], n_cls: int):
    cm = [[0] * n_cls for _ in range(n_cls)]
    for p, t in zip(preds, targets):
        cm[t][p] += 1

    overall_acc = sum(cm[i][i] for i in range(n_cls)) / max(1, sum(sum(r) for r in cm))
    per_class = {}
    for i in range(n_cls):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n_cls)) - tp
        fn = sum(cm[i][j] for j in range(n_cls)) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        action_int = int(CLASS_TO_ACTION[i])
        per_class[str(action_int)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(cm[i]),
        }
    return cm, {"overall_acc": overall_acc, "per_class": per_class}


def _contact_sheet(
    dataset: BCDataset,
    preds: list[int],
    targets: list[int],
    out_path: Path,
    sample_n: int = 50,
    seed: int = 42,
) -> None:
    if not preds:
        return
    rng = np.random.default_rng(seed)
    n = min(sample_n, len(preds))
    idxs = rng.choice(len(preds), size=n, replace=False)
    rows = []
    for i in idxs:
        # BCDataset returns CHW float tensors. Pull the path directly from the
        # dataframe so we can render the original RGB cleanly.
        df_row = dataset._df.iloc[int(i)]
        img_path = dataset.root / df_row["frame_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cls_pred = int(preds[int(i)])
        cls_target = int(targets[int(i)])
        a_pred = int(CLASS_TO_ACTION[cls_pred])
        a_true = int(CLASS_TO_ACTION[cls_target])
        color = (0, 255, 0) if cls_pred == cls_target else (0, 0, 255)
        label = f"pred={a_pred} true={a_true}"
        cv2.putText(img, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        rows.append(img)
    if not rows:
        return
    cols = 10
    h, w = rows[0].shape[:2]
    n_rows = (len(rows) + cols - 1) // cols
    sheet = np.zeros((n_rows * h, cols * w, 3), dtype=np.uint8)
    for i, img in enumerate(rows):
        r, c = divmod(i, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = img
    cv2.imwrite(str(out_path), sheet)


def evaluate(
    checkpoint_path: str,
    dataset_root: str,
    output_dir: str,
    *,
    parquet_name: str = "dataset_balanced",
    val_ratio: float = 0.2,
    seed: int = 42,
    batch_size: int = 64,
    device: Optional[str] = None,
    contact_sheet_n: int = 50,
) -> dict:
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_for_inference(checkpoint_path, device=str(device_t))
    val_ds = BCDataset(
        dataset_root,
        split="val",
        parquet_name=parquet_name,
        val_ratio=val_ratio,
        seed=seed,
        augment=False,
    )
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    preds: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device_t)
            logits = model(images)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    n_cls = model.num_classes
    cm, metrics = _confusion_and_metrics(preds, targets, n_cls)

    confusion = {
        "class_to_action": {str(i): int(CLASS_TO_ACTION[i]) for i in range(n_cls)},
        "matrix_rows_true_cols_pred": cm,
    }
    with open(out_dir / "confusion.json", "w") as f:
        json.dump(confusion, f, indent=2)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    _contact_sheet(val_ds, preds, targets, out_dir / "contact_sheet.png",
                   sample_n=contact_sheet_n, seed=seed)

    log.info("Eval: overall_acc=%.3f", metrics["overall_acc"])
    log.info("Per-class metrics: %s", json.dumps(metrics["per_class"], indent=2))
    return {"confusion": confusion, "metrics": metrics}
