"""Smoke tests for the BC policy model."""

import torch

from canvas_bc_distill.actions import CANDIDATES
from canvas_bc_distill.policy.model import BCPolicy


def test_forward_shape_uint8_input():
    model = BCPolicy(pretrained=False)
    # Batch of 2 frames at 224x224 in uint8 in [0, 255].
    x = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    logits = model(x)
    assert logits.shape == (2, len(CANDIDATES))


def test_forward_shape_float_input():
    model = BCPolicy(pretrained=False)
    x = torch.rand(3, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (3, len(CANDIDATES))


def test_load_for_inference_round_trip(tmp_path):
    from canvas_bc_distill.policy.model import load_for_inference

    model = BCPolicy(pretrained=False, hidden_dim=128, dropout=0.0)
    ckpt = {
        "model": model.state_dict(),
        "config": {"num_classes": len(CANDIDATES), "hidden_dim": 128, "dropout": 0.0},
    }
    path = tmp_path / "ckpt.pt"
    torch.save(ckpt, path)

    loaded = load_for_inference(str(path), device="cpu")
    assert loaded.num_classes == len(CANDIDATES)
    # Architecture matches: a forward pass works on a synthetic frame.
    x = torch.rand(1, 3, 224, 224)
    out = loaded(x)
    assert out.shape == (1, len(CANDIDATES))
