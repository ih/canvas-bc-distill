"""Single-step WM inference for BC dataset generation.

Thin wrapper around the inference primitives that already live in
canvas-world-model's `evaluate.py`. Reuses:

  - `load_model_from_checkpoint` to construct the model + saved_args + meta.
  - `replace_last_separator_action` to swap in candidate actions.
  - `run_inference` to do the forward pass (diffusion path is iterative).
  - `extract_last_frame_visual` to crop the predicted right-frame.
  - `compute_last_frame_patch_mask` for the inference mask.

We construct canvases on the fly from a single observation frame + motor
state, matching the layout `build_canvas` produces for training data:

    canvas = [s0, action_separator(candidate), s0_placeholder]
                  + per-frame motor strips beneath each frame.

The right frame is a placeholder — `run_inference` masks the right-frame
patches and predicts them. The motor strip below the right frame is also
in the masked region for diffusion.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# canvas-world-model is a sibling repo; add its root to sys.path so we can
# import its modules. This is the same pattern the autonomous learner uses.
_CWM_ROOT = Path(__file__).resolve().parents[3] / "canvas-world-model"
if _CWM_ROOT.exists() and str(_CWM_ROOT) not in sys.path:
    sys.path.insert(0, str(_CWM_ROOT))

# Imports from canvas-world-model.
from data.canvas_builder import build_canvas  # noqa: E402
from evaluate import (  # noqa: E402
    extract_last_frame_visual,
    load_model_from_checkpoint,
    replace_last_separator_action,
    run_inference,
    to_display_range,
)
from models.common import compute_last_frame_patch_mask  # noqa: E402
from models.diffusion import NoiseScheduler  # noqa: E402


def _default_meta_search_paths(saved_args: dict, fallback_meta_path: Optional[Path]) -> list[Path]:
    """Candidate paths to look for `dataset_meta.json`.

    The checkpoint records the dataset path it was trained on, but if the
    user has moved the canvas dataset between training and BC build, that
    path may not exist on the current box. We try the saved path first,
    then the explicit fallback if provided.
    """
    candidates: list[Path] = []
    ds = saved_args.get("dataset")
    if ds:
        candidates.append(Path(ds) / "dataset_meta.json")
    if fallback_meta_path is not None:
        candidates.append(fallback_meta_path)
    return candidates


class SingleStepWM:
    """Load a WM checkpoint once, then predict next states for many `s0`.

    Construct with a checkpoint path. Each `predict(s0_rgb, motor_state,
    candidate_actions)` call returns a dict `{action_int: predicted_rgb}`
    where each `predicted_rgb` is a uint8 HxWx3 array of the right-frame
    visual region (no motor strip, no separator).

    Currently supports diffusion checkpoints (the production red_kong_1b
    path). MAE / GPT would slot in here but are not exercised yet.
    """

    def __init__(
        self,
        checkpoint_path: str,
        *,
        model_type: str = "diffusion",
        device: Optional[str] = None,
        meta_path: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_type = model_type

        self.model, self.saved_args, meta = load_model_from_checkpoint(
            model_type, checkpoint_path, self.device
        )

        # If `load_model_from_checkpoint` got a meta but the dataset path
        # has since moved, the caller-provided fallback wins. Otherwise
        # keep what came from the checkpoint's dataset path.
        if meta_path is not None:
            with open(meta_path) as f:
                self.meta = json.load(f)
        else:
            self.meta = meta

        self.patch_size = int(self.saved_args["patch_size"])
        canvas_h, canvas_w = self.meta["canvas_size"]
        self.canvas_h = int(canvas_h)
        self.canvas_w = int(canvas_w)
        self.grid_h = self.canvas_h // self.patch_size
        self.grid_w = self.canvas_w // self.patch_size

        self.frame_h, self.frame_w = self.meta["frame_size"]
        self.sep_width = int(self.meta["separator_width"])
        self.canvas_history_size = int(self.meta["canvas_history_size"])
        self.motor_strip_height = int(self.meta.get("motor_strip_height", 0))

        self.patch_mask = compute_last_frame_patch_mask(
            self.canvas_h,
            self.canvas_w,
            self.patch_size,
            self.canvas_history_size,
            self.sep_width,
            device=self.device,
        )

        # Diffusion needs a noise scheduler. The training defaults live in
        # saved_args; mirror them here.
        if model_type == "diffusion":
            self.noise_scheduler = NoiseScheduler(
                num_train_timesteps=int(self.saved_args.get("num_train_timesteps", 1000)),
                beta_schedule=self.saved_args.get("beta_schedule", "cosine"),
                prediction_type=self.saved_args.get("prediction_type", "sample"),
            )
            self.normalize_mode = "neg_one_one"
        else:
            self.noise_scheduler = None
            self.normalize_mode = "zero_one"

        # Motor normalization comes from meta (locked at training-data build
        # time) — see canvas-autonomous-learner's red_kong_1b.yaml
        # `training.motor_bounds`.
        self._motor_norm_min = np.array(
            self.meta.get("motor_norm_min", []), dtype=np.float32
        )
        self._motor_norm_max = np.array(
            self.meta.get("motor_norm_max", []), dtype=np.float32
        )
        vmm = self.meta.get("motor_vel_norm_max")
        self._motor_vel_norm_max = (
            np.array(vmm, dtype=np.float32) if vmm is not None else None
        )

    @torch.no_grad()
    def predict(
        self,
        s0_rgb: np.ndarray,
        motor_state: Optional[np.ndarray],
        candidate_actions: list[int],
    ) -> dict[int, np.ndarray]:
        """Predict the right-frame visual for each candidate action.

        Args:
            s0_rgb: uint8 HxWx3 (any size — resized to the model's frame_size).
            motor_state: 1D array of joint positions at s0, or None.
            candidate_actions: list of action ints to evaluate.

        Returns:
            Dict mapping each candidate action int to its predicted
            right-frame visual (uint8 HxWx3, at the model's frame_size).
        """
        if not candidate_actions:
            return {}

        # Build the base canvas once. The right-frame placeholder uses s0
        # itself — it'll be masked + denoised by the diffusion path anyway.
        # We use a buffer action (0) for the separator color initially;
        # `replace_last_separator_action` will overwrite it per-candidate.
        frames = [s0_rgb, s0_rgb]
        actions = [{"action": 0}]
        interleaved: list = []
        for i, f in enumerate(frames):
            interleaved.append(f)
            if i < len(actions):
                interleaved.append(actions[i])

        motor_list: Optional[list] = None
        if motor_state is not None and self.motor_strip_height > 0:
            motor_list = [motor_state, motor_state]

        canvas_np = build_canvas(
            interleaved,
            frame_size=(self.frame_h, self.frame_w),
            sep_width=self.sep_width,
            motor_positions=motor_list,
            motor_strip_height=self.motor_strip_height,
            motor_norm_min=self._motor_norm_min,
            motor_norm_max=self._motor_norm_max,
            motor_vel_norm_max=self._motor_vel_norm_max,
            patch_size=self.patch_size,
        )

        # To tensor [1, 3, H, W] in the model's expected normalization range.
        canvas_t = torch.from_numpy(canvas_np).to(self.device).float() / 255.0
        canvas_t = canvas_t.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        if self.normalize_mode == "neg_one_one":
            canvas_t = canvas_t * 2.0 - 1.0

        # Batch the candidate actions together for one fused forward pass.
        # `replace_last_separator_action` clones, so concatenating the
        # per-action modifications gives B = len(candidate_actions).
        modified_batches = []
        for a in candidate_actions:
            modified_batches.append(
                replace_last_separator_action(
                    canvas_t, self.meta, int(a), normalize_mode=self.normalize_mode
                )
            )
        batched = torch.cat(modified_batches, dim=0)  # [N_actions, 3, H, W]

        pred = run_inference(
            self.model,
            self.model_type,
            batched,
            self.patch_mask,
            self.patch_size,
            self.grid_h,
            self.grid_w,
            saved_args=self.saved_args,
            noise_scheduler=self.noise_scheduler,
        )

        pred_disp = to_display_range(pred, self.normalize_mode)  # [N, 3, H, W] in [0,1]
        last_visuals = extract_last_frame_visual(pred_disp, self.meta)  # [N, 3, fH, fW]

        out: dict[int, np.ndarray] = {}
        for i, a in enumerate(candidate_actions):
            img = last_visuals[i].clamp(0.0, 1.0).cpu().numpy()  # [3, fH, fW]
            img = (img.transpose(1, 2, 0) * 255.0).astype(np.uint8)  # HxWx3
            out[int(a)] = img
        return out

    def s0_visual_size(self) -> tuple[int, int]:
        """Return the (H, W) the WM expects for input frames."""
        return (self.frame_h, self.frame_w)
