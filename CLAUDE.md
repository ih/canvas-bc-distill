# Project Instructions

## Purpose

This repo distills Claude's per-frame action choices into a fast feedforward
behavior-cloning (BC) policy. The pipeline:

1. Sample a random frame `s₀` from a canvas-world-model (WM) training corpus.
2. Run the WM forward pass under each candidate action to get predicted next
   states `ŝ₁(a)`.
3. Ask Claude (via the `claude` CLI, subscription-based) which predicted state
   best satisfies the goal (e.g., centers the red Kong).
4. Record `(s₀, a*)` and train a supervised image-to-action classifier on the
   resulting dataset.

The deployed policy is feedforward (ResNet-18) — no WM call, no Claude call at
inference time.

## Python Environment

Always use the `pythonenv-lerobot` virtual environment when running Python
commands. Use the full path to the interpreter:
`C:/Projects/pythonenv-lerobot/Scripts/python`

## Sibling repos (depended on)

- `../canvas-world-model` — the WM model + inference primitives we import
  (`load_model_from_checkpoint`, `replace_last_separator_action`, `run_inference`,
  `extract_last_frame_visual` from `evaluate.py`; `build_canvas` from
  `data/canvas_builder.py`).
- `../canvas-robot-control` — runtime controller that will load the trained BC
  checkpoint. The Claude CLI subprocess pattern is adapted from
  `canvas-robot-control/scorers/claude_code_scorer.py`.
- `../canvas-autonomous-learner` — produces the lerobot datasets we sample
  from (under `runs/<exp>/canvas/...` + the HF lerobot cache).

This repo has no upward dependencies — nothing in the three sibling repos
imports canvas-bc-distill at runtime. The deployed BC controller in
canvas-robot-control loads the checkpoint via a minimal local loader.

## Action space

The WM uses discrete integer actions encoded as colored separator strips in
the canvas:
- `0` — buffer (yellow). NOT a decision action.
- `1` — move+ (green). +step on the policy joint.
- `2` — move- (blue). −step on the policy joint.
- `3` — stay (red). Explicit hold.

BC labels are drawn from `{1, 2, 3}`. Code constants live in
`canvas_bc_distill/actions.py`.
