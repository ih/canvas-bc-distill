"""Tests for the Claude CLI labeler that do NOT spawn the real CLI.

We exercise the response-parsing path with hand-crafted strings and stub
the subprocess call. Live CLI integration is exercised via the pilot
build (`scripts/build_bc_dataset.py --num-samples 5`).
"""

from __future__ import annotations

import pytest

from canvas_bc_distill.labelers.center_kong_claude import (
    ClaudeCenterKongLabeler,
    LabelerError,
)


def test_parse_response_valid_action():
    response = '{"action": 1, "reasoning": "Kong drifts toward center under move+."}'
    action, reasoning = ClaudeCenterKongLabeler._parse_response(response, [1, 2, 3])
    assert action == 1
    assert "drifts" in reasoning


def test_parse_response_tolerates_prose_around_json():
    response = (
        "After comparing the three predicted states, the answer is:\n"
        '{"action": 2, "reasoning": "move- centers the Kong best"}\n'
        "Confident."
    )
    action, _ = ClaudeCenterKongLabeler._parse_response(response, [1, 2, 3])
    assert action == 2


def test_parse_response_rejects_out_of_set_action():
    response = '{"action": 5, "reasoning": "..."}'
    with pytest.raises(LabelerError, match="not in candidate set"):
        ClaudeCenterKongLabeler._parse_response(response, [1, 2, 3])


def test_parse_response_rejects_non_integer():
    response = '{"action": "left", "reasoning": "..."}'
    with pytest.raises(LabelerError, match="non-integer"):
        ClaudeCenterKongLabeler._parse_response(response, [1, 2, 3])


def test_parse_response_rejects_missing_field():
    response = '{"choice": 1}'
    with pytest.raises(LabelerError):
        ClaudeCenterKongLabeler._parse_response(response, [1, 2, 3])


def test_parse_response_rejects_no_json():
    response = "I think action 1 is best."
    with pytest.raises(LabelerError, match="no JSON"):
        ClaudeCenterKongLabeler._parse_response(response, [1, 2, 3])


def test_label_empty_predictions_raises():
    labeler = ClaudeCenterKongLabeler(temp_dir="local/test_tmp")
    import numpy as np

    with pytest.raises(LabelerError, match="non-empty"):
        labeler.label(np.zeros((10, 10, 3), dtype=np.uint8), {})
