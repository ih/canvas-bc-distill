"""Shared plumbing for Claude-CLI-driven labelers.

Holds the subprocess invocation, JSON response parsing, temp-dir lifecycle,
and PNG write helper that all `claude`-backed labelers share. Concrete
labelers subclass `_BaseClaudeLabeler` and supply two pieces:

  - a `_build_prompt(...)` that produces the prompt string, and
  - a `label(...)` entry point that drives `_run(prompt, candidates)`.

The WM-mediated labeler and the direct (no-WM) labeler differ only in
prompt construction and which images are written to disk for Claude to
Read; everything below is identical.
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


def _find_claude_cli() -> str:
    """Locate the `claude` CLI on the current machine.

    Mirrors canvas-robot-control's discovery logic so labelers work out of
    the box on the same dev box that runs the live scorer.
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


class RateLimitError(LabelerError):
    """Raised when the Claude CLI signals a usage/rate limit.

    Unlike LabelerError, callers should stop the build immediately rather
    than retry — the limit won't clear within a retry window.

    Attributes:
        resets_at: The reset time string from the CLI, e.g.
            ``"1:30pm (America/Los_Angeles)"``, or None if unparseable.
    """

    def __init__(self, message: str, resets_at: Optional[str] = None):
        super().__init__(message)
        self.resets_at = resets_at


class _BaseClaudeLabeler:
    """Common state + IO for Claude-CLI labelers.

    Subclasses implement their own `label(...)` and `_build_prompt(...)`
    and call into `_run(prompt, candidates)` to execute the CLI and parse
    the JSON response.
    """

    DEFAULT_TIMEOUT_S = 180
    DEFAULT_MODEL = "opus"
    DEFAULT_EFFORT = "max"
    DEFAULT_RETRIES = 1

    def __init__(
        self,
        temp_dir: str = "local/labeler_tmp",
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        retries: int = DEFAULT_RETRIES,
        claude_cli: Optional[str] = None,
    ):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.effort = effort
        self.timeout_s = float(timeout_s)
        self.retries = max(0, int(retries))
        self.claude_cli = claude_cli or _find_claude_cli()

    def _make_task_dir(self) -> Path:
        run_id = uuid.uuid4().hex[:12]
        run_dir = self.temp_dir / f"task_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _run(self, prompt: str, candidates: list[int]) -> dict:
        """Invoke the CLI, parse, return `{action, reasoning, raw_response, wallclock_s}`.

        Retries up to `self.retries` times on `LabelerError` (timeout, missing
        JSON, etc.). `RateLimitError` propagates immediately — no retry.
        The wallclock returned is the cumulative time across attempts so the
        resulting summary reflects true cost.
        """
        last_err: Optional[LabelerError] = None
        cumulative_s = 0.0
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                response = self._call_claude(prompt)
                cumulative_s += time.time() - t0
                action, reasoning = self._parse_response(response, candidates)
                return {
                    "action": action,
                    "reasoning": reasoning,
                    "raw_response": response,
                    "wallclock_s": cumulative_s,
                    "attempts": attempt + 1,
                }
            except RateLimitError:
                raise
            except LabelerError as e:
                cumulative_s += time.time() - t0
                last_err = e
                continue
        assert last_err is not None  # loop ran at least once
        raise LabelerError(f"{last_err} (after {self.retries + 1} attempts)")

    _RATE_LIMIT_PATTERNS = [
        "hit your limit",
        "rate limit",
        "rate_limit",
        "usage limit",
        "quota exceeded",
        "too many requests",
        "exceeded your",
        "limit reached",
    ]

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

        combined = ((result.stdout or "") + " " + (result.stderr or "")).lower()
        for pattern in self._RATE_LIMIT_PATTERNS:
            if pattern in combined:
                resets_at = self._parse_reset_time(
                    (result.stdout or "") + " " + (result.stderr or "")
                )
                raise RateLimitError(
                    f"Claude CLI hit a usage/rate limit (matched {pattern!r}). "
                    f"resets_at={resets_at!r}",
                    resets_at=resets_at,
                )
        return (result.stdout or "").strip()

    _RESET_RE = re.compile(
        r"resets?\s+(\d{1,2}:\d{2}\s*(?:am|pm)\s*\([^)]+\))",
        re.IGNORECASE,
    )

    @classmethod
    def _parse_reset_time(cls, text: str) -> Optional[str]:
        m = cls._RESET_RE.search(text)
        return m.group(1).strip() if m else None

    @staticmethod
    def _parse_response(response: str, candidates: list[int]) -> tuple[int, str]:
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

    @staticmethod
    def _write_png(path: Path, rgb: np.ndarray) -> None:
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

    @staticmethod
    def _norm_path(p: Path) -> str:
        """Absolute path with forward slashes — `claude` resolves the same
        on Windows + WSL + Linux."""
        return str(p.resolve()).replace("\\", "/")
