"""Train the BC policy.

Standard supervised classification on the labeled dataset. The training
loop is intentionally compact because the dataset is small (~5k samples)
and the model is small (~11M params) — fits comfortably on the 5090 with
batch size 64 and finishes a 20-epoch run in <10 minutes.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .dataset import BCDataset
from .model import BCPolicy

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    dataset_root: str
    output_dir: str
    parquet_name: str = "dataset_balanced"
    batch_size: int = 64
    num_epochs: int = 20
    lr: float = 1e-4
    weight_decay: float = 1e-4
    val_ratio: float = 0.2
    seed: int = 42
    hidden_dim: int = 256
    dropout: float = 0.1
    augment: bool = True
    num_workers: int = 4
    device: Optional[str] = None
    early_stop_patience: int = 5

    # Stored alongside the checkpoint so inference reconstructs the same
    # architecture without needing the training config file.
    model_meta: dict = field(default_factory=dict)


def _resolve_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_loaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader, dict, dict]:
    train_ds = BCDataset(
        cfg.dataset_root,
        split="train",
        parquet_name=cfg.parquet_name,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        augment=cfg.augment,
    )
    val_ds = BCDataset(
        cfg.dataset_root,
        split="val",
        parquet_name=cfg.parquet_name,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        augment=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, train_ds.class_counts(), val_ds.class_counts()


def save_checkpoint(path: Path, model: BCPolicy, cfg: TrainConfig, extras: dict) -> None:
    payload = {
        "model": model.state_dict(),
        "config": {
            "num_classes": model.num_classes,
            "hidden_dim": cfg.hidden_dim,
            "dropout": cfg.dropout,
        },
        "train_config": asdict(cfg),
        **extras,
    }
    torch.save(payload, path)


def train(cfg: TrainConfig) -> dict:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg.device)

    train_loader, val_loader, train_counts, val_counts = _build_loaders(cfg)
    log.info("Train counts: %s | val counts: %s", train_counts, val_counts)

    model = BCPolicy(
        num_classes=len(train_counts),
        pretrained=True,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_epoch = -1
    no_improve = 0
    history = []

    for epoch in range(cfg.num_epochs):
        model.train()
        t0 = time.time()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)
        scheduler.step()

        val_loss, val_acc, _ = evaluate_loader(model, val_loader, criterion, device)
        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        epoch_s = time.time() - t0
        log.info(
            "epoch %02d  train loss=%.4f acc=%.3f  val loss=%.4f acc=%.3f  (%.1fs)",
            epoch, train_loss, train_acc, val_loss, val_acc, epoch_s,
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "epoch_s": epoch_s,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(
                out_dir / "best.pt",
                model,
                cfg,
                {"val_acc": val_acc, "epoch": epoch, "train_counts": train_counts},
            )
        else:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                log.info("Early stop at epoch %d (no improvement for %d epochs).",
                         epoch, no_improve)
                break

    save_checkpoint(
        out_dir / "final.pt",
        model,
        cfg,
        {"val_acc": history[-1]["val_acc"] if history else None,
         "epoch": history[-1]["epoch"] if history else None,
         "train_counts": train_counts},
    )

    with open(out_dir / "history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch,
                   "best_val_acc": best_val_acc}, f, indent=2)

    return {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "num_epochs_run": len(history),
        "train_counts": train_counts,
        "val_counts": val_counts,
    }


@torch.no_grad()
def evaluate_loader(
    model: BCPolicy,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[tuple[int, int]]]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    preds_targets: list[tuple[int, int]] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        for p, t in zip(preds.cpu().tolist(), labels.cpu().tolist()):
            preds_targets.append((int(p), int(t)))
    return total_loss / max(1, total), correct / max(1, total), preds_targets
