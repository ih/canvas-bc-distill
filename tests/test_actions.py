"""Sanity tests for the action-space constants."""

from canvas_bc_distill.actions import (
    ACTION_NAMES,
    ACTION_TO_CLASS,
    CANDIDATES,
    CLASS_TO_ACTION,
)


def test_candidates_match_canvas_world_model_encoding():
    # Mirrors `_action_color_for_int` in
    # canvas-world-model/data/canvas_builder.py — if either side changes,
    # this test catches it.
    assert CANDIDATES == (1, 2, 3)
    assert ACTION_NAMES[0] == "buffer"
    assert ACTION_NAMES[1] == "move+"
    assert ACTION_NAMES[2] == "move-"
    assert ACTION_NAMES[3] == "stay"


def test_class_mapping_is_bijective():
    assert len(ACTION_TO_CLASS) == len(CLASS_TO_ACTION) == len(CANDIDATES)
    for a, c in ACTION_TO_CLASS.items():
        assert CLASS_TO_ACTION[c] == a
    # Contiguous class ids in [0, N).
    assert sorted(CLASS_TO_ACTION.keys()) == list(range(len(CANDIDATES)))
