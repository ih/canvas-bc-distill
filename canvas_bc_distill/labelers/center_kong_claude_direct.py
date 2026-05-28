"""Claude CLI labeler — direct (no world model).

Counterpart to `center_kong_claude.py`: Claude sees only the current
observation `s0` and an explicit description of what each candidate action
does to the camera frame. Used for the WM ablation — if these labels
agree with the WM-mediated ones, the WM forward pass is not contributing
information beyond what Claude can infer from s0.

The action→camera mapping is anchored explicitly in the prompt (move+ →
camera pans right; move- → camera pans left), per the red_kong_1b policy
joint orientation. If the mapping is wrong, the resulting labels will
systematically disagree with WM on off-center frames — a confusion-matrix
signal we can act on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._claude_base import LabelerError, _BaseClaudeLabeler

__all__ = ["LabelerError", "ClaudeCenterKongDirectAnchoredLabeler"]


# Action→camera mapping for red_kong_1b. move+ moves the camera/robot to
# the right, so objects (including the Kong) appear to drift LEFT in the
# frame; move- is the opposite; stay holds. Per user; verified post-run.
_ACTION_DESCRIPTIONS = {
    1: "the camera moves to the RIGHT; objects in the frame, including the Kong, drift LEFT relative to the camera.",
    2: "the camera moves to the LEFT; objects drift RIGHT relative to the camera.",
    3: "hold position; nothing moves.",
}

_ACTION_SHORT_NAMES = {1: "move+", 2: "move-", 3: "stay"}


class ClaudeCenterKongDirectAnchoredLabeler(_BaseClaudeLabeler):
    """Pick the centering action from s0 alone (no WM predictions).

    Use as:

        labeler = ClaudeCenterKongDirectAnchoredLabeler(temp_dir="local/labeler_tmp")
        result = labeler.label(s0_rgb, candidates=[1, 2, 3])
    """

    def label(
        self,
        s0_rgb: np.ndarray,
        candidates: list[int],
        *,
        cleanup: bool = True,
    ) -> dict:
        if not candidates:
            raise LabelerError("candidates must be non-empty")

        candidates = sorted(candidates)
        run_dir = self._make_task_dir()
        try:
            s0_path = run_dir / "s0.png"
            self._write_png(s0_path, s0_rgb)
            prompt = self._build_prompt(s0_path, candidates)
            return self._run(prompt, candidates)
        finally:
            if cleanup:
                self._safe_rmtree(run_dir)

    def _build_prompt(self, s0_path: Path, candidates: list[int]) -> str:
        action_lines = []
        for action_int in candidates:
            short = _ACTION_SHORT_NAMES.get(action_int, f"action_{action_int}")
            desc = _ACTION_DESCRIPTIONS.get(action_int, "(no description)")
            action_lines.append(f"  - Action {action_int} ({short}): {desc}")
        action_list = "\n".join(action_lines)
        action_ints_str = ", ".join(str(a) for a in candidates)

        return (
            "You are labeling training data for a behavior-cloning policy.\n\n"
            "Read this image using the Read tool:\n"
            f"  - Current observation s0: {self._norm_path(s0_path)}\n\n"
            "Context: a robot arm with a forward-facing camera observes a "
            "red Kong dog toy somewhere in its view. The robot can take "
            "one of these discrete actions:\n"
            f"{action_list}\n\n"
            "Task: choose the action that will move the red Kong closest "
            "to the HORIZONTAL CENTER of the camera image. If the Kong is "
            "already roughly centered in s0, prefer the stay action. If "
            "the Kong is completely absent or invisible, pick stay.\n\n"
            f"Reply with ONLY valid JSON, no surrounding text:\n"
            f'{{"action": <one of {action_ints_str}>, "reasoning": "<one short sentence>"}}\n'
        )
