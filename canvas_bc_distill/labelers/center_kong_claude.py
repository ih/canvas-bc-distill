"""Claude CLI labeler for the red-Kong centering task.

Spawns `claude -p` as a subprocess and asks Claude to compare an observation
`s0` with WM-predicted next states under each candidate action, then return
the action int whose predicted state best centers the red Kong horizontally.

Adapted from `canvas-robot-control/scorers/claude_code_scorer.py`. Differences:
- Output schema is `{"action": <int>, "reasoning": "..."}` (single chosen
  action) instead of per-action scores.
- Caller passes the action set explicitly so the prompt is action-set-agnostic.
- Subprocess-based, runs on the user's Claude Code subscription — no API
  billing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..actions import ACTION_NAMES


def _find_claude_cli() -> str:
    """Locate the `claude` CLI on the current machine.

    Mirrors canvas-robot-control's discovery logic so the labeler works out
    of the box on the same dev box that runs the live scorer.
    """
    for candidate in [
        "claude",
        os.path.expandvars(r"%APPDATA%\npm\claude.cmd"),
        os.path.expanduser("~/AppData/Roaming/npm/claude.cmd"),
    ]:
        resolved = os.path.expandvars(candidate)
        if os.path.isfile(resolved):
            return resolved
    return "claude"


class LabelerError(Exception):
    """Raised when the labeler cannot return a confident label.

    Callers should skip the sample, log the reason, and continue — a single
    failed label is not fatal to the dataset build.
    """


class ClaudeCenterKongLabeler:
    """Pick the action whose WM-predicted next state best centers the red Kong.

    Use as:

        labeler = ClaudeCenterKongLabeler(temp_dir="local/labeler_tmp")
        result = labeler.label(s0_rgb, {1: pred1_rgb, 2: pred2_rgb, 3: pred3_rgb})
        # result is a dict: {"action": int, "reasoning": str, "raw_response": str}

    Threading: each `label()` call writes images to a unique subdirectory of
    `temp_dir` so multiple instances can run concurrently from a process pool
    without trampling each other. The CLI subprocess itself is the bottleneck
    — typical wallclock is 5-30 s per call.
    """

    DEFAULT_TIMEOUT_S = 90
    DEFAULT_MODEL = "opus"
    DEFAULT_EFFORT = "max"

    def __init__(
        self,
        temp_dir: str = "local/labeler_tmp",
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        claude_cli: Optional[str] = None,
    ):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.effort = effort
        self.timeout_s = float(timeout_s)
        self.claude_cli = claude_cli or _find_claude_cli()

    def label(
        self,
        s0_rgb: np.ndarray,
        predicted_per_action: dict[int, np.ndarray],
        *,
        cleanup: bool = True,
    ) -> dict:
        """Return `{"action": int, "reasoning": str, "raw_response": str,
        "wallclock_s": float}` for one labeling task.

        `s0_rgb` and the prediction images are uint8 HxWx3 RGB arrays. They
        are written to a unique subdir of `temp_dir`, listed by absolute
        path in the prompt, and read by Claude via the Read tool. On
        success the subdir is removed (unless `cleanup=False`, useful for
        debugging the prompt or audit sampling).

        Raises `LabelerError` if the CLI times out, returns no parsable
        action, or returns an action outside the candidate set.
        """
        if not predicted_per_action:
            raise LabelerError("predicted_per_action must be non-empty")

        candidates = sorted(predicted_per_action.keys())
        run_id = uuid.uuid4().hex[:12]
        run_dir = self.temp_dir / f"task_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        try:
            s0_path = run_dir / "s0.png"
            self._write_png(s0_path, s0_rgb)

            pred_paths: dict[int, Path] = {}
            for action_int, img in predicted_per_action.items():
                p = run_dir / f"pred_action_{action_int}.png"
                self._write_png(p, img)
                pred_paths[action_int] = p

            prompt = self._build_prompt(s0_path, pred_paths)

            t0 = time.time()
            response = self._call_claude(prompt)
            wallclock_s = time.time() - t0

            action, reasoning = self._parse_response(response, candidates)
            return {
                "action": action,
                "reasoning": reasoning,
                "raw_response": response,
                "wallclock_s": wallclock_s,
            }
        finally:
            if cleanup:
                self._safe_rmtree(run_dir)

    @staticmethod
    def _write_png(path: Path, rgb: np.ndarray) -> None:
        # cv2.imwrite expects BGR.
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), bgr)

    @staticmethod
    def _safe_rmtree(path: Path) -> None:
        try:
            for p in sorted(path.glob("*"), reverse=True):
                if p.is_file():
                    p.unlink(missing_ok=True)
                else:
                    p.rmdir()
            path.rmdir()
        except OSError:
            pass

    def _build_prompt(self, s0_path: Path, pred_paths: dict[int, Path]) -> str:
        # Use absolute paths with forward slashes — `claude` resolves them
        # the same on Windows + WSL + Linux.
        def _norm(p: Path) -> str:
            return str(p.resolve()).replace("\\", "/")

        action_lines = []
        for action_int in sorted(pred_paths.keys()):
            name = ACTION_NAMES.get(action_int, f"action_{action_int}")
            action_lines.append(
                f"  - Action {action_int} ({name}): {_norm(pred_paths[action_int])}"
            )
        action_list = "\n".join(action_lines)
        action_ints = sorted(pred_paths.keys())
        action_ints_str = ", ".join(str(a) for a in action_ints)

        return (
            "You are labeling training data for a behavior-cloning policy.\n\n"
            "Read these images using the Read tool:\n"
            f"  - Current observation s0: {_norm(s0_path)}\n"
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

    def _call_claude(self, prompt: str) -> str:
        try:
            result = subprocess.run(
                [
                    self.claude_cli,
                    "-p", "-",
                    "--model", self.model,
                    "--effort", self.effort,
                    "--allowedTools", "Read",
                    "--output-format", "text",
                ],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                shell=True,
            )
        except subprocess.TimeoutExpired:
            raise LabelerError(f"claude CLI timed out after {self.timeout_s}s")
        except FileNotFoundError as e:
            raise LabelerError(f"claude CLI not found at {self.claude_cli}: {e}")
        return (result.stdout or "").strip()

    @staticmethod
    def _parse_response(response: str, candidates: list[int]) -> tuple[int, str]:
        # Find the first JSON object in the response. Claude sometimes adds
        # surrounding prose despite the prompt; tolerate it.
        match = re.search(r"\{[^{}]*\"action\"[^{}]*\}", response, re.DOTALL)
        if not match:
            raise LabelerError(
                f"no JSON action object in response: {response[:200]!r}"
            )
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError as e:
            raise LabelerError(f"JSON parse failed: {e}; response: {response[:200]!r}")

        action_raw = data.get("action")
        if action_raw is None:
            raise LabelerError(f"missing 'action' field; response: {response[:200]!r}")
        try:
            action = int(action_raw)
        except (TypeError, ValueError):
            raise LabelerError(f"non-integer action {action_raw!r}")

        if action not in candidates:
            raise LabelerError(
                f"action {action} not in candidate set {candidates}"
            )

        reasoning = str(data.get("reasoning", "")).strip()
        return action, reasoning
