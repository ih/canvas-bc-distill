"""WM action-space constants.

The canvas-world-model encodes discrete actions as colored separator strips
(see canvas-world-model/data/canvas_builder.py::_action_color_for_int). Action
`0` is a buffer marker emitted at frames where no decision is made; it is not
a candidate at decision time. The BC policy chooses from `CANDIDATES`.
"""

from __future__ import annotations

# Integer encoding (matches canvas-world-model/data/canvas_builder.py)
ACTION_BUFFER = 0   # yellow — not a decision action
ACTION_MOVE_POS = 1  # green
ACTION_MOVE_NEG = 2  # blue
ACTION_STAY = 3      # red

# Candidate actions the BC policy chooses among. Must match the
# `actions.candidates` field in the WM's run config (e.g., red_kong_1b.yaml).
CANDIDATES = (ACTION_MOVE_POS, ACTION_MOVE_NEG, ACTION_STAY)

ACTION_NAMES = {
    ACTION_BUFFER: "buffer",
    ACTION_MOVE_POS: "move+",
    ACTION_MOVE_NEG: "move-",
    ACTION_STAY: "stay",
}

# Class index used by the BC policy's softmax. Maps action int → contiguous
# class id in [0, len(CANDIDATES)). Inverse is `CLASS_TO_ACTION`.
ACTION_TO_CLASS = {a: i for i, a in enumerate(CANDIDATES)}
CLASS_TO_ACTION = {i: a for a, i in ACTION_TO_CLASS.items()}
