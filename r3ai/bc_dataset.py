"""Dataset loading, episode splitting, and causal windowing for R3AI Behavioral Cloning.

First-Frame Padding & Within-Episode Windowing Strategy:
--------------------------------------------------------
For each step ``t`` (`0 <= t < T`) inside a single episode of frames ``s_0, ..., s_{T-1}``:
- The 4-frame temporal window has chronological order ``[t - 3, t - 2, t - 1, t]``.
- Episode boundaries are NEVER crossed: any index `< 0` is clamped to `0`
  (left-replicated / edge padding with ``s_0``):
    - ``t = 0`` -> ``[s_0, s_0, s_0, s_0]``
    - ``t = 1`` -> ``[s_0, s_0, s_0, s_1]``
    - ``t = 2`` -> ``[s_0, s_0, s_1, s_2]``
    - ``t >= 3`` -> ``[s_{t-3}, s_{t-2}, s_{t-1}, s_t]``

Why left-replication is used instead of zero-padding:
Joint positions (`q`, `q_des`) and end-effector positions (`ee_pos`) live in
physical coordinates where ``0.0`` is an arbitrary angle/origin; zero-padding at
start frames introduces artificial step discontinuities that distort temporal
velocity inference, whereas left-replicating ``s_0`` keeps initial velocities
smooth (`0` finite difference at `t = 0`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from r3ai.bc_model import ACTION_DIM, NormalizationStats, STATE_DIM, WINDOW_SIZE
from r3ai.lerobot_converter import DEFAULT_REPO_ID, extract_state_and_action
from r3ai.trace_recorder import load_trace_frames, load_trace_metadata


@dataclass(frozen=True)
class EpisodeData:
    """Single chronological episode sequence of states, actions, and labels."""

    episode_index: int
    task: str
    category: str
    states: np.ndarray  # (T, 9) float32
    actions: np.ndarray  # (T, 2) float32
    timestamps: np.ndarray  # (T,) float64
    frame_indices: np.ndarray  # (T,) int64
    divergence_states: tuple[str, ...] = ()
    recovery_states: tuple[str, ...] = ()
    has_disturbance: bool = False


def build_episode_temporal_windows(
    states: np.ndarray,
    *,
    window_size: int = WINDOW_SIZE,
) -> np.ndarray:
    """Construct `(T, window_size, state_dim)` chronological windows within ONE episode.

    Indices `< 0` are left-clamped to frame `0` (edge replication) and never cross
    into adjacent episodes.
    """
    arr = np.asarray(states, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D episode states (T, D), got {arr.shape}.")
    num_frames, feat_dim = arr.shape
    if num_frames == 0:
        raise ValueError("Cannot build temporal windows for an empty episode.")
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}.")

    windows = np.empty((num_frames, window_size, feat_dim), dtype=np.float32)
    for t in range(num_frames):
        idxs = [max(0, t - (window_size - 1 - k)) for k in range(window_size)]
        windows[t] = arr[idxs]
    return windows


def load_lerobot_episodes(
    dataset_dir: str | Path = "lerobot_dataset",
    *,
    repo_id: str = DEFAULT_REPO_ID,
) -> tuple[list[EpisodeData], dict[str, Any]]:
    """Read all episodes directly from local `LeRobotDataset` in strict chronological order."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dst_dir = Path(dataset_dir)
    if not dst_dir.exists():
        raise FileNotFoundError(f"LeRobotDataset directory not found: {dst_dir}")

    dataset = LeRobotDataset(repo_id=repo_id, root=dst_dir, download_videos=False)
    if dataset.meta.episodes is None or len(dataset.meta.episodes) == 0:
        raise ValueError(f"No episode metadata found in {dst_dir}")

    ep_table = dataset.meta.episodes
    sorted_meta_rows = sorted(
        (ep_table[i] for i in range(len(ep_table))),
        key=lambda row: int(row["episode_index"]),
    )

    episodes: list[EpisodeData] = []
    for row in sorted_meta_rows:
        ep_idx = int(row["episode_index"])
        start_idx = int(row["dataset_from_index"])
        end_idx = int(row["dataset_to_index"])
        if end_idx <= start_idx:
            raise ValueError(f"Episode {ep_idx} has empty range [{start_idx}, {end_idx}).")

        ep_states: list[np.ndarray] = []
        ep_actions: list[np.ndarray] = []
        ep_timestamps: list[float] = []
        ep_frame_indices: list[int] = []
        ep_tasks: set[str] = set()

        for global_idx in range(start_idx, end_idx):
            sample = dataset[global_idx]
            sample_ep = int(sample["episode_index"].item())
            if sample_ep != ep_idx:
                raise ValueError(
                    f"Episode boundary violation at index {global_idx}: {sample_ep} != {ep_idx}"
                )
            ep_states.append(sample["observation.state"].detach().cpu().numpy().astype(np.float32))
            ep_actions.append(sample["action"].detach().cpu().numpy().astype(np.float32))
            ep_timestamps.append(float(sample["timestamp"].item()))
            ep_frame_indices.append(int(sample["frame_index"].item()))
            ep_tasks.add(str(sample["task"]))

        frame_idx_arr = np.asarray(ep_frame_indices, dtype=np.int64)
        expected_frames = np.arange(len(ep_frame_indices), dtype=np.int64)
        if not np.array_equal(frame_idx_arr, expected_frames):
            raise ValueError(f"Episode {ep_idx} frame indices are not strictly 0..T-1.")

        ts_arr = np.asarray(ep_timestamps, dtype=np.float64)
        if np.any(np.diff(ts_arr) <= 0.0):
            raise ValueError(f"Episode {ep_idx} timestamps are not strictly increasing.")

        task_str = sorted(ep_tasks)[0]
        episodes.append(
            EpisodeData(
                episode_index=ep_idx,
                task=task_str,
                category=task_str,
                states=np.stack(ep_states, axis=0),
                actions=np.stack(ep_actions, axis=0),
                timestamps=ts_arr,
                frame_indices=frame_idx_arr,
            )
        )

    info = {
        "repo_id": repo_id,
        "dataset_dir": str(dst_dir),
        "fps": int(dataset.fps),
        "num_episodes": len(episodes),
        "num_frames": sum(ep.states.shape[0] for ep in episodes),
    }
    return episodes, info


def split_episodes_stratified(
    episodes: list[EpisodeData],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[EpisodeData], list[EpisodeData]]:
    """Split complete episodes into disjoint train and validation lists, stratified by task.

    Tasks with only 1 episode stay in training so validation never steals rare tasks
    out of training. Multi-episode tasks allocate ``max(1, round(n * val_fraction))``
    complete episodes to validation reproducibly using ``seed``.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    if len(episodes) < 2:
        raise ValueError("Need at least 2 episodes to split train and validation.")

    by_task: dict[str, list[EpisodeData]] = defaultdict(list)
    for ep in episodes:
        by_task[ep.task].append(ep)

    rng = np.random.default_rng(seed)
    train_eps: list[EpisodeData] = []
    val_eps: list[EpisodeData] = []

    for task in sorted(by_task.keys()):
        group = sorted(by_task[task], key=lambda e: e.episode_index)
        n = len(group)
        if n == 1:
            train_eps.extend(group)
            continue

        n_val = max(1, int(round(n * val_fraction)))
        n_val = min(n_val, n - 1)
        perm = rng.permutation(n)
        val_set = set(int(i) for i in perm[:n_val])
        for idx, ep in enumerate(group):
            if idx in val_set:
                val_eps.append(ep)
            else:
                train_eps.append(ep)

    if not val_eps:
        # Fallback if all tasks had size 1: hold out last episode.
        train_sorted = sorted(train_eps, key=lambda e: e.episode_index)
        val_eps = [train_sorted[-1]]
        train_eps = train_sorted[:-1]

    train_eps.sort(key=lambda e: e.episode_index)
    val_eps.sort(key=lambda e: e.episode_index)

    train_ids = {e.episode_index for e in train_eps}
    val_ids = {e.episode_index for e in val_eps}
    if train_ids & val_ids:
        raise RuntimeError("Episode overlap detected between train and validation splits.")

    return train_eps, val_eps


def prepare_windowed_arrays(
    episodes: list[EpisodeData],
    *,
    window_size: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble raw `(N, window_size, 9)` windows, `(N, 9)` states, `(N, 2)` actions, and ep IDs."""
    all_windows: list[np.ndarray] = []
    all_raw_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_ids: list[np.ndarray] = []

    for ep in episodes:
        wins = build_episode_temporal_windows(ep.states, window_size=window_size)
        all_windows.append(wins)
        all_raw_states.append(ep.states)
        all_actions.append(ep.actions)
        all_ep_ids.append(np.full((ep.states.shape[0],), ep.episode_index, dtype=np.int64))

    return (
        np.concatenate(all_windows, axis=0),
        np.concatenate(all_raw_states, axis=0),
        np.concatenate(all_actions, axis=0),
        np.concatenate(all_ep_ids, axis=0),
    )


class BCWindowDataset(Dataset):
    """PyTorch Dataset returning normalized `(36,)` state windows and `(2,)` actions."""

    def __init__(
        self,
        episodes: list[EpisodeData],
        norm_stats: NormalizationStats,
        *,
        window_size: int = WINDOW_SIZE,
    ) -> None:
        raw_windows, _, raw_actions, ep_ids = prepare_windowed_arrays(
            episodes, window_size=window_size
        )
        norm_x = norm_stats.normalize_state_windows(raw_windows)
        norm_y = norm_stats.normalize_actions(raw_actions)

        if not np.all(np.isfinite(norm_x)) or not np.all(np.isfinite(norm_y)):
            raise ValueError("Non-finite value encountered after normalization.")

        self.x = torch.from_numpy(norm_x)  # (N, 36) float32
        self.y = torch.from_numpy(norm_y)  # (N, 2) float32
        self.raw_actions = raw_actions.astype(np.float32)
        self.episode_ids = ep_ids
        self.episodes = list(episodes)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def load_eval_trace_episodes(
    eval_traces_dir: str | Path = "traces_eval",
) -> list[EpisodeData]:
    """Load held-out evaluation JSONL traces strictly read-only without mixing into training."""
    src_dir = Path(eval_traces_dir)
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(f"Evaluation trace directory not found: {src_dir}")

    jsonl_files = sorted(src_dir.glob("episode_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No episode_*.jsonl files found in {src_dir}")

    episodes: list[EpisodeData] = []
    for jsonl_path in jsonl_files:
        meta_path = jsonl_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing evaluation metadata: {meta_path}")
        meta = load_trace_metadata(meta_path)
        frames = load_trace_frames(jsonl_path)
        if not frames:
            raise ValueError(f"Evaluation episode has no frames: {jsonl_path}")

        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        timestamps: list[float] = []
        frame_indices: list[int] = []
        div_states: list[str] = []
        rec_states: list[str] = []

        for expected_idx, fr in enumerate(frames):
            if int(fr["frame_index"]) != expected_idx:
                raise ValueError(
                    f"{jsonl_path}: non-chronological frame_index {fr['frame_index']} != {expected_idx}"
                )
            st, act = extract_state_and_action(fr)
            states.append(st)
            actions.append(act)
            timestamps.append(float(fr["sim_time"]))
            frame_indices.append(int(fr["frame_index"]))
            div_states.append(str(fr.get("divergence_state", "UNKNOWN")))
            rec_states.append(str(fr.get("recovery_state", "UNKNOWN")))

        ts_arr = np.asarray(timestamps, dtype=np.float64)
        if np.any(np.diff(ts_arr) <= 0.0):
            raise ValueError(f"{jsonl_path}: timestamps are not strictly increasing.")

        episodes.append(
            EpisodeData(
                episode_index=int(meta["episode_index"]),
                task=str(meta.get("task_description", "")),
                category=str(meta.get("episode_category", "unknown")),
                states=np.stack(states, axis=0).astype(np.float32),
                actions=np.stack(actions, axis=0).astype(np.float32),
                timestamps=ts_arr,
                frame_indices=np.asarray(frame_indices, dtype=np.int64),
                divergence_states=tuple(div_states),
                recovery_states=tuple(rec_states),
                has_disturbance=len(meta.get("disturbance_config", [])) > 0,
            )
        )

    episodes.sort(key=lambda ep: ep.episode_index)
    return episodes
