"""Integration tests against a real LeRobot v3 dataset on the local box.

These are best-effort tests: they skip if the expected red_kong_1b cache
isn't present. CI on a clean machine has no way to fetch the dataset
itself, so live integration validation lives here while the engineer runs
the build on the dev box.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from canvas_bc_distill.data.lerobot_sampler import LeRobotDecisionSampler

_RED_KONG_DATASET = Path(
    "C:/Users/irvin/.cache/huggingface/lerobot/red_kong_1b/"
    "autonomous-explore-20260502_114633"
)


@pytest.mark.skipif(not _RED_KONG_DATASET.exists(),
                    reason="red_kong_1b cache not present on this box")
def test_index_returns_one_decision_per_episode():
    s = LeRobotDecisionSampler([_RED_KONG_DATASET], seed=0)
    idx = s.index()
    # autonomous-explore-20260502_114633 has 240 episodes; every one has
    # exactly one scripted decision frame.
    assert len(idx) == 240
    # All decision frames in red_kong_1b's scripted recorder fire at
    # frame_index=2 (after the 2 buffer frames at the start).
    assert all(sample.decision_frame_idx == 2 for sample in idx)
    s.close()


@pytest.mark.skipif(not _RED_KONG_DATASET.exists(),
                    reason="red_kong_1b cache not present on this box")
def test_load_default_stacks_both_cameras_vertically():
    # Default config: base + wrist, raw 480x640 each, vertically stacked
    # → 960x640. The builder normally passes per_camera_size=(224, 224)
    # to get the WM's expected 448x224.
    s = LeRobotDecisionSampler([_RED_KONG_DATASET], seed=0)
    idx = s.index()
    sample = idx[0]
    frame, motor = s.load(sample)
    assert frame.shape == (960, 640, 3)
    assert frame.dtype.name == "uint8"
    assert motor is not None
    assert motor.shape == (6,)
    s.close()


@pytest.mark.skipif(not _RED_KONG_DATASET.exists(),
                    reason="red_kong_1b cache not present on this box")
def test_load_with_per_camera_size_matches_wm_input_shape():
    # Matches the BuildConfig defaults the dataset builder uses.
    s = LeRobotDecisionSampler(
        [_RED_KONG_DATASET],
        camera_keys=("base_0_rgb", "left_wrist_0_rgb"),
        stack_mode="vertical",
        per_camera_size=(224, 224),
        seed=0,
    )
    idx = s.index()
    sample = idx[0]
    frame, _ = s.load(sample)
    assert frame.shape == (448, 224, 3)
    s.close()


@pytest.mark.skipif(not _RED_KONG_DATASET.exists(),
                    reason="red_kong_1b cache not present on this box")
def test_load_single_camera_mode():
    s = LeRobotDecisionSampler(
        [_RED_KONG_DATASET], camera_keys=("base_0_rgb",), stack_mode="single", seed=0,
    )
    idx = s.index()
    sample = idx[0]
    frame, _ = s.load(sample)
    assert frame.shape == (480, 640, 3)
    s.close()
