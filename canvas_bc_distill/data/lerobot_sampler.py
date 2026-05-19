"""Sample (frame, motor_state) pairs from LeRobot v3.0 datasets.

We sample from the same distribution the WM was trained on: the decision
frames of each episode (the frame at which a non-buffer action was chosen).
In the red_kong_1b corpus this is one decision frame per episode.

The sampler reads:
  - `meta/episodes/<chunk>/<file>.parquet` — per-episode metadata
    (`dataset_from_index`, video chunk + file + timestamp).
  - `meta/discrete_action_logs/episode_*.jsonl` — to find decision frames.
  - `data/chunk-*/*.parquet` — for motor state at each global frame index.
  - `videos/observation.images.{camera}/chunk-*/file-*.mp4` — frames.

We import canvas-world-model's `VideoFrameExtractor` to avoid duplicating
PyAV plumbing.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# canvas-world-model is a sibling repo we depend on.
_CWM_ROOT = Path(__file__).resolve().parents[3] / "canvas-world-model"
if _CWM_ROOT.exists() and str(_CWM_ROOT) not in sys.path:
    sys.path.insert(0, str(_CWM_ROOT))

from data.lerobot_loader import VideoFrameExtractor  # noqa: E402

# The "decision frame" of an episode is the frame_index of the FIRST
# non-buffer discrete_action in its log. Episodes in this corpus are
# scripted with one logical action per episode.
_BUFFER_ACTION = 0


@dataclass
class DecisionSample:
    """One sampling candidate — pre-resolved to a concrete (dataset, episode,
    frame_idx)."""

    dataset_path: Path
    dataset_name: str
    episode_index: int
    decision_frame_idx: int  # 0-based within the episode
    discrete_action: int     # what the original episode chose (audit signal)
    camera_keys: tuple[str, ...]


class LeRobotDecisionSampler:
    """Index, then sample with replacement, decision frames across multiple
    datasets.

    Construct with a list of dataset paths, call `index()` once to walk
    every episode's action log, then call `sample(n)` to draw N
    `DecisionSample`s. Frames + motor state are loaded lazily via `load()`
    so the index step does not pay video-decode cost.

    Multi-camera: passing multiple `camera_keys` returns frames stacked
    according to `stack_mode` (default vertical) — matching the WM's
    canvas-world-model `stack_frames` convention. The default
    `("base_0_rgb", "left_wrist_0_rgb")` with vertical stacking matches
    red_kong_1b's training configuration.
    """

    def __init__(
        self,
        dataset_paths: list[str | Path],
        *,
        camera_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb"),
        stack_mode: str = "vertical",
        per_camera_size: Optional[tuple[int, int]] = None,
        seed: Optional[int] = None,
    ):
        self.dataset_paths = [Path(p) for p in dataset_paths]
        if isinstance(camera_keys, str):
            camera_keys = (camera_keys,)
        self.camera_keys = tuple(camera_keys)
        if stack_mode not in {"vertical", "horizontal", "single"}:
            raise ValueError(f"unsupported stack_mode {stack_mode!r}")
        self.stack_mode = stack_mode
        # Optional per-camera resize before stacking; matches
        # canvas-world-model/config.DEFAULT_FRAME_SIZE (224, 224).
        self.per_camera_size = per_camera_size
        self.rng = random.Random(seed)
        self._index: list[DecisionSample] = []
        self._video_cache: dict[tuple[Path, str, int, int], VideoFrameExtractor] = {}
        self._episodes_cache: dict[Path, pd.DataFrame] = {}
        self._fps_cache: dict[Path, float] = {}

    def index(self) -> list[DecisionSample]:
        """Walk every dataset + episode and collect decision frames."""
        self._index.clear()
        for ds_path in self.dataset_paths:
            ds_name = ds_path.name
            log_dir = ds_path / "meta" / "discrete_action_logs"
            if not log_dir.exists():
                continue

            for log_path in sorted(log_dir.glob("episode_*.jsonl")):
                ep_idx = self._episode_idx_from_log_name(log_path.name)
                decision = self._first_real_decision(log_path)
                if decision is None:
                    continue
                frame_idx, action_int = decision
                self._index.append(
                    DecisionSample(
                        dataset_path=ds_path,
                        dataset_name=ds_name,
                        episode_index=ep_idx,
                        decision_frame_idx=frame_idx,
                        discrete_action=action_int,
                        camera_keys=self.camera_keys,
                    )
                )
        return list(self._index)

    @property
    def index_size(self) -> int:
        return len(self._index)

    def sample(self, n: int) -> list[DecisionSample]:
        """Draw `n` samples with replacement from the indexed decision frames."""
        if not self._index:
            raise RuntimeError("Sampler index is empty — call index() first.")
        return [self.rng.choice(self._index) for _ in range(n)]

    def load(self, sample: DecisionSample) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Load `(frame_rgb, motor_state)` for one sample.

        Returns the camera frame at the decision index (uint8 HxWx3 RGB) and
        the motor state vector (float32, 6 joints), or `(frame, None)` if
        motor state cannot be resolved. Video extractors are cached per
        (dataset, chunk, file) since opening + decoding a video is the
        dominant cost.
        """
        episode_row = self._get_episode_row(sample)
        frame = self._read_video_frame(sample, episode_row)
        motor = self._read_motor_state(sample, episode_row)
        return frame, motor

    def close(self) -> None:
        for ext in self._video_cache.values():
            try:
                ext.close()
            except Exception:
                pass
        self._video_cache.clear()

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _episode_idx_from_log_name(name: str) -> int:
        # `episode_000007.jsonl` -> 7
        stem = name.replace("episode_", "").replace(".jsonl", "")
        try:
            return int(stem)
        except ValueError:
            return -1

    @staticmethod
    def _first_real_decision(log_path: Path) -> Optional[tuple[int, int]]:
        """Return (frame_index, discrete_action) of the first non-buffer
        action in the log, or None if there is none."""
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("type") != "action":
                    continue
                a = int(entry.get("discrete_action", 0))
                if a == _BUFFER_ACTION:
                    continue
                fi = entry.get("frame_index")
                if fi is None:
                    continue
                return int(fi), a
        return None

    def _get_episode_row(self, sample: DecisionSample) -> pd.Series:
        episodes = self._load_episodes(sample.dataset_path)
        match = episodes[episodes["episode_index"] == sample.episode_index]
        if match.empty:
            raise RuntimeError(
                f"Episode {sample.episode_index} not in episodes metadata for "
                f"{sample.dataset_path.name}"
            )
        return match.iloc[0]

    def _load_episodes(self, dataset_path: Path) -> pd.DataFrame:
        if dataset_path in self._episodes_cache:
            return self._episodes_cache[dataset_path]
        episodes_dir = dataset_path / "meta" / "episodes"
        if not episodes_dir.exists():
            episodes_path = dataset_path / "meta" / "episodes.parquet"
            if episodes_path.exists():
                df = pd.read_parquet(episodes_path)
            else:
                raise FileNotFoundError(f"No episodes metadata in {dataset_path}")
        else:
            parts = sorted(episodes_dir.rglob("*.parquet"))
            if not parts:
                raise FileNotFoundError(f"No episode parquets in {episodes_dir}")
            df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        self._episodes_cache[dataset_path] = df
        return df

    def _load_info(self, dataset_path: Path) -> dict:
        with open(dataset_path / "meta" / "info.json") as f:
            return json.load(f)

    def _get_fps(self, dataset_path: Path) -> float:
        if dataset_path in self._fps_cache:
            return self._fps_cache[dataset_path]
        info = self._load_info(dataset_path)
        fps = float(info.get("fps", 10.0))
        self._fps_cache[dataset_path] = fps
        return fps

    def _read_video_frame(
        self,
        sample: DecisionSample,
        episode_row: pd.Series,
    ) -> np.ndarray:
        """Read the decision frame from every camera and stack them.

        The stacked output matches the WM's training-time canvas left-frame
        shape (e.g. 448x224 for vertically-stacked 224x224 base + wrist).
        """
        per_camera_frames: list[np.ndarray] = []
        for cam in self.camera_keys:
            chunk_idx = int(episode_row[f"videos/observation.images.{cam}/chunk_index"])
            file_idx = int(episode_row[f"videos/observation.images.{cam}/file_index"])
            from_timestamp = float(
                episode_row[f"videos/observation.images.{cam}/from_timestamp"]
            )
            fps = self._get_fps(sample.dataset_path)
            # Episode's first frame within the video file = from_timestamp * fps.
            # For 10fps recordings this lands exactly on an integer.
            within_file_first = int(round(from_timestamp * fps))
            target_within_file = within_file_first + sample.decision_frame_idx

            ext = self._get_video_extractor(sample.dataset_path, cam, chunk_idx, file_idx)
            frame = ext.get_frame(target_within_file)
            if frame is None:
                raise RuntimeError(
                    f"Could not read frame {target_within_file} from "
                    f"{sample.dataset_path.name} chunk-{chunk_idx:03d} "
                    f"file-{file_idx:03d} (episode {sample.episode_index}, "
                    f"decision_frame_idx={sample.decision_frame_idx}, camera={cam})"
                )
            if self.per_camera_size is not None:
                import cv2

                h, w = self.per_camera_size
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            per_camera_frames.append(frame)

        if len(per_camera_frames) == 1 or self.stack_mode == "single":
            return per_camera_frames[0]
        if self.stack_mode == "vertical":
            return np.vstack(per_camera_frames)
        return np.hstack(per_camera_frames)

    def _read_motor_state(
        self,
        sample: DecisionSample,
        episode_row: pd.Series,
    ) -> Optional[np.ndarray]:
        chunk_idx = int(episode_row["data/chunk_index"])
        file_idx = int(episode_row["data/file_index"])
        dataset_from = int(episode_row["dataset_from_index"])
        global_idx = dataset_from + sample.decision_frame_idx

        parquet_path = (
            sample.dataset_path
            / "data"
            / f"chunk-{chunk_idx:03d}"
            / f"file-{file_idx:03d}.parquet"
        )
        if not parquet_path.exists():
            return None

        df = pd.read_parquet(
            parquet_path,
            columns=["index", "frame_index", "episode_index", "observation.state"],
        )
        match = df[df["index"] == global_idx]
        if match.empty:
            match = df[
                (df["episode_index"] == sample.episode_index)
                & (df["frame_index"] == sample.decision_frame_idx)
            ]
        if match.empty:
            return None

        state = match.iloc[0]["observation.state"]
        if isinstance(state, (list, np.ndarray)):
            return np.asarray(state, dtype=np.float32)
        return None

    def _get_video_extractor(
        self,
        dataset_path: Path,
        camera_key: str,
        chunk_idx: int,
        file_idx: int,
    ) -> VideoFrameExtractor:
        key = (dataset_path, camera_key, chunk_idx, file_idx)
        if key in self._video_cache:
            return self._video_cache[key]
        video_path = (
            dataset_path
            / "videos"
            / f"observation.images.{camera_key}"
            / f"chunk-{chunk_idx:03d}"
            / f"file-{file_idx:03d}.mp4"
        )
        if not video_path.exists():
            raise FileNotFoundError(f"Missing video: {video_path}")
        ext = VideoFrameExtractor(str(video_path))
        self._video_cache[key] = ext
        return ext


def discover_source_datasets(corpus_manifest: str, hf_cache_root: str) -> list[Path]:
    """Read a `dataset_meta.json` from a merged canvas dir and return the
    list of source lerobot datasets it was built from.

    `corpus_manifest` is the path to a `dataset_meta.json` produced by
    `combine_datasets.py`; `source_datasets[i].source_path` holds the
    original lerobot path. If those absolute paths don't exist on the
    current box (e.g. cache moved), we rewrite the prefix to
    `hf_cache_root`.
    """
    manifest = Path(corpus_manifest)
    with open(manifest) as f:
        meta = json.load(f)
    raw_paths = [Path(s["source_path"]) for s in meta.get("source_datasets", [])]

    out: list[Path] = []
    cache_root = Path(hf_cache_root)
    for p in raw_paths:
        if p.exists():
            out.append(p)
            continue
        parts = p.parts
        if "lerobot" in parts:
            i = parts.index("lerobot")
            remapped = cache_root / Path(*parts[i + 1 :])
            if remapped.exists():
                out.append(remapped)
                continue
        matches = list(cache_root.rglob(p.name))
        if matches:
            out.append(matches[0])
    return out
