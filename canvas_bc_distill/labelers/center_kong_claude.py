"""Claude CLI labeler for the red-Kong centering task (WM-mediated).

Spawns `claude -p` as a subprocess and asks Claude to compare an observation
`s0` with WM-predicted next states under each candidate action, then return
the action int whose predicted state best centers the red Kong horizontally.

Shared CLI plumbing lives in `_claude_base.py`; this module only defines
the prompt construction and the `label()` entrypoint that writes the
predicted-state PNGs Claude reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..actions import ACTION_NAMES
from ._claude_base import LabelerError, RateLimitError, _BaseClaudeLabeler  # re-exported

__all__ = ["LabelerError", "RateLimitError", "ClaudeCenterKongLabeler"]


class ClaudeCenterKongLabeler(_BaseClaudeLabeler):
    """Pick the action whose WM-predicted next state best centers the red Kong.

    Use as:

        labeler = ClaudeCenterKongLabeler(temp_dir="local/labeler_tmp")
        result = labeler.label(s0_rgb, {1: pred1_rgb, 2: pred2_rgb, 3: pred3_rgb})
        # result is a dict: {"action": int, "reasoning": str, "raw_response": str,
        #                    "wallclock_s": float}

    Threading: each `label()` call writes images to a unique subdirectory of
    `temp_dir` so multiple instances can run concurrently from a process pool
    without trampling each other. The CLI subprocess itself is the bottleneck
    — typical wallclock is 5-30 s per call.
    """

    def label(
        self,
        s0_rgb: np.ndarray,
        predicted_per_action: dict[int, np.ndarray],
        *,
        cleanup: bool = True,
    ) -> dict:
        if not predicted_per_action:
            raise LabelerError("predicted_per_action must be non-empty")

        candidates = sorted(predicted_per_action.keys())
        run_dir = self._make_task_dir()
        try:
            s0_path = run_dir / "s0.png"
            self._write_png(s0_path, s0_rgb)

            pred_paths: dict[int, Path] = {}
            for action_int, img in predicted_per_action.items():
                p = run_dir / f"pred_action_{action_int}.png"
                self._write_png(p, img)
                pred_paths[action_int] = p

            prompt = self._build_prompt(s0_path, pred_paths)
            return self._run(prompt, candidates)
        finally:
            if cleanup:
                self._safe_rmtree(run_dir)

    def _build_prompt(self, s0_path: Path, pred_paths: dict[int, Path]) -> str:
        action_lines = []
        for action_int in sorted(pred_paths.keys()):
            name = ACTION_NAMES.get(action_int, f"action_{action_int}")
            action_lines.append(
                f"  - Action {action_int} ({name}): {self._norm_path(pred_paths[action_int])}"
            )
        action_list = "\n".join(action_lines)
        action_ints = sorted(pred_paths.keys())
        action_ints_str = ", ".join(str(a) for a in action_ints)

        return (
            "You are labeling training data for a behavior-cloning policy.\n\n"
            "Read these images using the Read tool:\n"
            f"  - Current observation s0: {self._norm_path(s0_path)}\n"
            f"{action_list}\n\n"
            "Context: a robot arm with a forward-facing camera observes a "
            "red Kong dog toy somewhere in its view. Each predicted image "
            "shows what the camera would see after the robot takes the "
            "corresponding action. The predicted images are approximate "
            "(blurry, with artifacts) — use them for relative comparison, "
            "not absolute realism.\n\n"
            "Task: choose the action whose PREDICTED next state has the "
            "red Kong closest to the HORIZONTAL CENTER of the image. If "
            "the Kong is already roughly centered in s0 and all predictions "
            "look comparable, prefer the stay action. If the Kong is "
            "completely absent or invisible across all images, pick stay.\n\n"
            f"Reply with ONLY valid JSON, no surrounding text:\n"
            f'{{"action": <one of {action_ints_str}>, "reasoning": "<one short sentence>"}}\n'
        )
