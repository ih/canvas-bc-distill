"""BC policy: ResNet-18 backbone + small MLP head over the WM action set.

The policy takes a single uint8 HxWx3 RGB frame, normalizes with ImageNet
stats, and outputs logits over `CANDIDATES`. The head is intentionally
small — the visual problem (locate red Kong, decide pan direction) is
shallow once features are learned.

Inference path on the robot is one ResNet-18 forward pass per camera
frame: ~5 ms on a 5090, <50 ms on CPU. No diffusion, no Claude.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

from ..actions import CANDIDATES


# ImageNet normalization stats — applied inside the model so callers can
# pass raw uint8 frames in [0, 255] without remembering the mean/std.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class BCPolicy(nn.Module):
    """ResNet-18 → MLP → logits over `CANDIDATES`."""

    def __init__(
        self,
        *,
        num_classes: int = len(CANDIDATES),
        pretrained: bool = True,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.resnet18(weights=weights)
        # Drop the final classifier; keep features (512-d after avgpool).
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        self.register_buffer(
            "mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        )
        self.num_classes = num_classes

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Accept either uint8 in [0,255] or float in [0,1]; return ImageNet-normalized float."""
        if x.dtype != torch.float32:
            x = x.float()
        if x.max() > 1.5:
            x = x / 255.0
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x` is a batch of CHW frames. Returns logits `[B, num_classes]`."""
        x = self.normalize(x)
        feats = self.backbone(x)
        return self.head(feats)


def load_for_inference(checkpoint_path: str, device: str = "cpu") -> BCPolicy:
    """Construct a `BCPolicy` and load weights from a training checkpoint.

    The checkpoint is the dict written by `policy.train.save_checkpoint`:
    {"model": state_dict, "config": {...}, ...}. We rebuild the model
    using the saved config so the inference-time hyperparameters match
    what was trained.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = BCPolicy(
        num_classes=config.get("num_classes", len(CANDIDATES)),
        pretrained=False,                  # weights come from the checkpoint
        hidden_dim=config.get("hidden_dim", 256),
        dropout=config.get("dropout", 0.1),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model
