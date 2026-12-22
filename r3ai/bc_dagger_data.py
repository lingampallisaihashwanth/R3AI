"""Dataset loading, episode-level splitting, and 70/30 mixing for DAgger BC v2 (Milestone 10C)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from r3ai.bc_dataset import build_episode_temporal_windows
from r3ai.bc_model import ACTION_DIM, NormalizationStats, STATE_DIM, WINDOW_SIZE
from r3ai.lerobot_converter import extract_state_and_action
from r3ai.trace_recorder import load_trace_frames, load_trace_metadata

CTRL_BOUND_RAD = 2.25


@dataclass(frozen=True)
class AggregatedEpisodeData:
    """Validated episode sequence holding exact `(T, 4, 9)` windows and teacher actions."""

    source: str  # "original" | "dagger"
    episode_index: int
    episode_key: str
    task: str
    category: str
    states: np.ndarray  # (T, 9) float32
    windows: np.ndarray  # (T, 4, 9) float32
    actions: np.ndarray  # (T, 2) float32
    timestamps: np.ndarray  # (T,) float64
    frame_indices: np.ndarray  # (T,) int64
    divergence_states: tuple[str, ...]
    recovery_states: tuple[str, ...]
    has_disturbance: bool = False
    seed: int | None = None


def load_and_verify_original_episodes(
    traces_dir: str | Path = "traces",
) -> tuple[list[AggregatedEpisodeData], dict[str, Any]]:
    """Inspect and load original `traces/` episodes with left-replicated 4-frame windows."""
    src_dir = Path(traces_dir)
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(f"Original traces directory not found: {src_dir}")

    jsonl_files = sorted(src_dir.glob("episode_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No episode_*.jsonl files in {src_dir}")

    episodes: list[AggregatedEpisodeData] = []
    categories: dict[str, int] = defaultdict(int)
    supervisor_counts: dict[str, int] = defaultdict(int)

    for jsonl_path in jsonl_files:
        meta_path = jsonl_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {meta_path}")
        meta = load_trace_metadata(meta_path)
        frames = load_trace_frames(jsonl_path)
        if not frames:
            raise ValueError(f"Empty trace file: {jsonl_path}")

        ep_idx = int(meta["episode_index"])
        cat = str(meta.get("episode_category", "nominal"))
        task = str(meta.get("task_description", ""))
        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        timestamps: list[float] = []
        frame_indices: list[int] = []
        div_states: list[str] = []
        rec_states: list[str] = []

        for expected_idx, fr in enumerate(frames):
            if int(fr["episode_index"]) != ep_idx:
                raise ValueError(f"{jsonl_path}: episode_index mismatch at frame {expected_idx}")
            if int(fr["frame_index"]) != expected_idx:
                raise ValueError(f"{jsonl_path}: frame_index {fr['frame_index']} != {expected_idx}")
            st, act = extract_state_and_action(fr)
            if not (np.all(np.isfinite(st)) and np.all(np.isfinite(act))):
                raise ValueError(f"{jsonl_path}: non-finite values at frame {expected_idx}")
            if float(np.max(np.abs(act))) > CTRL_BOUND_RAD + 1e-6:
                raise ValueError(f"{jsonl_path}: action exceeds bounds at frame {expected_idx}")

            div_s = str(fr.get("divergence_state", "NORMAL"))
            rec_s = str(fr.get("recovery_state", "NORMAL"))
            supervisor_counts[f"{div_s}/{rec_s}"] += 1

            states.append(st)
            actions.append(act)
            timestamps.append(float(fr["sim_time"]))
            frame_indices.append(int(fr["frame_index"]))
            div_states.append(div_s)
            rec_states.append(rec_s)

        ts_arr = np.asarray(timestamps, dtype=np.float64)
        diffs = np.diff(ts_arr)
        if len(diffs) > 0 and (np.any(diffs <= 0.0) or float(np.max(np.abs(diffs - 0.02))) > 1e-5):
            raise ValueError(f"{jsonl_path}: timestamps violate 50 Hz monotonicity")

        states_arr = np.stack(states, axis=0).astype(np.float32)
        actions_arr = np.stack(actions, axis=0).astype(np.float32)
        windows_arr = build_episode_temporal_windows(states_arr, window_size=WINDOW_SIZE)

        categories[cat] += 1
        episodes.append(
            AggregatedEpisodeData(
                source="original",
                episode_index=ep_idx,
                episode_key=f"orig_{ep_idx:04d}",
                task=task,
                category=cat,
                states=states_arr,
                windows=windows_arr,
                actions=actions_arr,
                timestamps=ts_arr,
                frame_indices=np.asarray(frame_indices, dtype=np.int64),
                divergence_states=tuple(div_states),
                recovery_states=tuple(rec_states),
                has_disturbance=len(meta.get("disturbance_config", [])) > 0,
                seed=meta.get("seed"),
            )
        )

    episodes.sort(key=lambda e: e.episode_index)
    summary = {
        "source": "original",
        "dir": str(src_dir),
        "episodes": len(episodes),
        "frames": int(sum(e.states.shape[0] for e in episodes)),
        "state_dim": STATE_DIM,
        "window_shape": [WINDOW_SIZE, STATE_DIM],
        "action_dim": ACTION_DIM,
        "window_strategy": "within_episode_left_edge_replication",
        "categories": dict(sorted(categories.items())),
        "supervisor_states": dict(sorted(supervisor_counts.items())),
    }
    return episodes, summary


def load_and_verify_dagger_episodes(
    agg_dir: str | Path = "traces_bc_agg",
) -> tuple[list[AggregatedEpisodeData], dict[str, Any]]:
    """Inspect and load DAgger `traces_bc_agg/` preserving exact captured `(4, 9)` windows."""
    src_dir = Path(agg_dir)
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(f"Aggregated DAgger directory not found: {src_dir}")

    jsonl_files = sorted(src_dir.glob("episode_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No episode_*.jsonl files in {src_dir}")

    episodes: list[AggregatedEpisodeData] = []
    categories: dict[str, int] = defaultdict(int)
    supervisor_counts: dict[str, int] = defaultdict(int)
    max_window_tail_err = 0.0

    for jsonl_path in jsonl_files:
        meta_path = jsonl_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {meta_path}")
        meta = load_trace_metadata(meta_path)
        frames = load_trace_frames(jsonl_path)
        if not frames:
            raise ValueError(f"Empty DAgger trace file: {jsonl_path}")

        ep_idx = int(meta["episode_index"])
        cat = str(meta.get("episode_category", "nominal"))
        task = str(meta.get("task_description", ""))

        states: list[np.ndarray] = []
        windows: list[np.ndarray] = []
        expert_actions: list[np.ndarray] = []
        timestamps: list[float] = []
        frame_indices: list[int] = []
        div_states: list[str] = []
        rec_states: list[str] = []

        for expected_idx, fr in enumerate(frames):
            if int(fr["episode_index"]) != ep_idx:
                raise ValueError(f"{jsonl_path}: episode_index mismatch at frame {expected_idx}")
            if int(fr["frame_index"]) != expected_idx:
                raise ValueError(f"{jsonl_path}: frame_index {fr['frame_index']} != {expected_idx}")
            if fr.get("active_writer") != "bc_policy":
                raise ValueError(f"{jsonl_path}: non-BC frame found at index {expected_idx}")
            if not bool(fr.get("is_observation_fresh", False)):
                raise ValueError(f"{jsonl_path}: stale frame found at index {expected_idx}")

            obs = np.asarray(fr["observation_state"], dtype=np.float32)
            win = np.asarray(fr["observation_window"], dtype=np.float32)
            exp_act = np.asarray(fr["expert_action"], dtype=np.float32)

            if obs.shape != (STATE_DIM,):
                raise ValueError(f"{jsonl_path}: bad observation_state shape {obs.shape}")
            if win.shape != (WINDOW_SIZE, STATE_DIM):
                raise ValueError(f"{jsonl_path}: bad observation_window shape {win.shape}")
            if exp_act.shape != (ACTION_DIM,):
                raise ValueError(f"{jsonl_path}: bad expert_action shape {exp_act.shape}")
            if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(win)) and np.all(np.isfinite(exp_act))):
                raise ValueError(f"{jsonl_path}: non-finite values at frame {expected_idx}")
            if float(np.max(np.abs(exp_act))) > CTRL_BOUND_RAD + 1e-6:
                raise ValueError(f"{jsonl_path}: expert_action exceeds limits at frame {expected_idx}")

            tail_err = float(np.max(np.abs(win[-1] - obs)))
            max_window_tail_err = max(max_window_tail_err, tail_err)
            if tail_err > 1e-5:
                raise ValueError(f"{jsonl_path}: window[-1] != observation_state at frame {expected_idx}")
            if expected_idx > 0:
                prev_err = float(np.max(np.abs(win[-2] - states[-1])))
                if prev_err > 1e-5:
                    raise ValueError(f"{jsonl_path}: window[-2] != previous state at frame {expected_idx}")

            div_s = str(fr.get("divergence_state", "NORMAL"))
            rec_s = str(fr.get("recovery_state", "NORMAL"))
            supervisor_counts[f"{div_s}/{rec_s}"] += 1

            states.append(obs)
            windows.append(win)
            expert_actions.append(exp_act)
            timestamps.append(float(fr["sim_time"]))
            frame_indices.append(int(fr["frame_index"]))
            div_states.append(div_s)
            rec_states.append(rec_s)

        ts_arr = np.asarray(timestamps, dtype=np.float64)
        diffs = np.diff(ts_arr)
        if len(diffs) > 0 and (np.any(diffs <= 0.0) or float(np.max(np.abs(diffs - 0.02))) > 1e-5):
            raise ValueError(f"{jsonl_path}: DAgger timestamps violate 50 Hz monotonicity")

        categories[cat] += 1
        episodes.append(
            AggregatedEpisodeData(
                source="dagger",
                episode_index=ep_idx,
                episode_key=f"agg_{ep_idx:04d}",
                task=task,
                category=cat,
                states=np.stack(states, axis=0).astype(np.float32),
                windows=np.stack(windows, axis=0).astype(np.float32),
                actions=np.stack(expert_actions, axis=0).astype(np.float32),
                timestamps=ts_arr,
                frame_indices=np.asarray(frame_indices, dtype=np.int64),
                divergence_states=tuple(div_states),
                recovery_states=tuple(rec_states),
                has_disturbance=False,
                seed=meta.get("seed"),
            )
        )

    episodes.sort(key=lambda e: e.episode_index)
    summary = {
        "source": "dagger",
        "dir": str(src_dir),
        "episodes": len(episodes),
        "frames": int(sum(e.states.shape[0] for e in episodes)),
        "state_dim": STATE_DIM,
        "window_shape": [WINDOW_SIZE, STATE_DIM],
        "action_dim": ACTION_DIM,
        "window_strategy": "exact_captured_4x9_rollout_windows",
        "max_window_tail_err": max_window_tail_err,
        "categories": dict(sorted(categories.items())),
        "supervisor_states": dict(sorted(supervisor_counts.items())),
    }
    return episodes, summary


def _stratified_split_group(
    episodes: list[AggregatedEpisodeData],
    *,
    val_fraction: float,
    seed: int,
    stratify_by: str = "task",
) -> tuple[list[AggregatedEpisodeData], list[AggregatedEpisodeData]]:
    """Split episodes disjointly, keeping singleton strata in training."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    if len(episodes) < 2:
        raise ValueError("Need at least 2 episodes to split train and validation.")

    groups: dict[str, list[AggregatedEpisodeData]] = defaultdict(list)
    for ep in episodes:
        key = ep.category if stratify_by == "category" else ep.task
        groups[key].append(ep)

    rng = np.random.default_rng(seed)
    train_eps: list[AggregatedEpisodeData] = []
    val_eps: list[AggregatedEpisodeData] = []

    for key in sorted(groups.keys()):
        group = sorted(groups[key], key=lambda e: e.episode_index)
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
        sorted_all = sorted(train_eps, key=lambda e: e.episode_index)
        val_eps = [sorted_all[-1]]
        train_eps = sorted_all[:-1]

    train_eps.sort(key=lambda e: e.episode_index)
    val_eps.sort(key=lambda e: e.episode_index)
    return train_eps, val_eps


def split_original_and_dagger_episodes(
    orig_episodes: list[AggregatedEpisodeData],
    agg_episodes: list[AggregatedEpisodeData],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
    eval_traces_dir: str | Path | None = "traces_eval",
) -> dict[str, list[AggregatedEpisodeData]]:
    """Create disjoint stratified train/validation splits preserving Milestone 9B orig val IDs."""
    # Stratify original episodes by `task` (with seed=42) to match exact Milestone 9B split,
    # keeping zero evaluation leakage on the 10 original validation episodes.
    orig_train, orig_val = _stratified_split_group(
        orig_episodes,
        val_fraction=val_fraction,
        seed=seed,
        stratify_by="task",
    )
    # Stratify aggregated DAgger episodes by `episode_category`.
    agg_train, agg_val = _stratified_split_group(
        agg_episodes,
        val_fraction=val_fraction,
        seed=seed,
        stratify_by="category",
    )

    assert not ({e.episode_index for e in orig_train} & {e.episode_index for e in orig_val})
    assert not ({e.episode_index for e in agg_train} & {e.episode_index for e in agg_val})

    if eval_traces_dir is not None and Path(eval_traces_dir).exists():
        eval_seeds = {
            load_trace_metadata(p).get("seed")
            for p in Path(eval_traces_dir).glob("episode_*.meta.json")
        }
        eval_seeds.discard(None)
        train_seeds = {e.seed for e in orig_train + agg_train if e.seed is not None}
        overlap = eval_seeds & train_seeds
        if overlap:
            raise RuntimeError(f"Evaluation seed leakage detected in training split: {overlap}")

    return {
        "orig_train": orig_train,
        "orig_val": orig_val,
        "agg_train": agg_train,
        "agg_val": agg_val,
    }


def concat_episodes_arrays(
    episodes: list[AggregatedEpisodeData],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate `(N, 4, 9)` windows, `(N, 9)` states, and `(N, 2)` actions."""
    if not episodes:
        raise ValueError("Cannot concatenate empty episode list.")
    return (
        np.concatenate([ep.windows for ep in episodes], axis=0),
        np.concatenate([ep.states for ep in episodes], axis=0),
        np.concatenate([ep.actions for ep in episodes], axis=0),
    )


class PreWindowedBCDataset(Dataset):
    """PyTorch Dataset consuming exact pre-built `(T, 4, 9)` windows cleanly per source."""

    def __init__(
        self,
        episodes: list[AggregatedEpisodeData],
        norm_stats: NormalizationStats,
    ) -> None:
        raw_windows, _, raw_actions = concat_episodes_arrays(episodes)
        norm_x = norm_stats.normalize_state_windows(raw_windows)
        norm_y = norm_stats.normalize_actions(raw_actions)
        if not np.all(np.isfinite(norm_x)) or not np.all(np.isfinite(norm_y)):
            raise ValueError("Non-finite value encountered after normalization.")

        self.x = torch.from_numpy(norm_x)  # (N, 36) float32
        self.y = torch.from_numpy(norm_y)  # (N, 2) float32
        self.raw_actions = raw_actions.astype(np.float32)
        self.episodes = list(episodes)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class MixedEpochDataset(Dataset):
    """Epoch-resampled 70% original / 30% DAgger dataset with exact ratio verification."""

    def __init__(
        self,
        orig_dataset: PreWindowedBCDataset,
        agg_dataset: PreWindowedBCDataset,
        *,
        orig_fraction: float = 0.70,
        seed: int = 42,
    ) -> None:
        if not (0.0 < orig_fraction < 1.0):
            raise ValueError(f"orig_fraction must be in (0, 1), got {orig_fraction}.")
        self.orig_dataset = orig_dataset
        self.agg_dataset = agg_dataset
        self.orig_fraction = float(orig_fraction)
        self.base_seed = int(seed)

        n_orig = len(orig_dataset)
        if n_orig == 0 or len(agg_dataset) == 0:
            raise ValueError("Both original and aggregated datasets must be non-empty.")

        # Draw each original sample once per epoch (n_orig draws = 70%),
        # and balanced cyclic/shuffled DAgger draws for the remaining 30%.
        self.n_orig_draws = n_orig
        self.total_draws = int(round(n_orig / self.orig_fraction))
        self.n_agg_draws = self.total_draws - self.n_orig_draws

        self._mixed_x = torch.empty((self.total_draws, orig_dataset.x.shape[1]), dtype=torch.float32)
        self._mixed_y = torch.empty((self.total_draws, orig_dataset.y.shape[1]), dtype=torch.float32)
        self.resample_epoch(epoch=1)

    @property
    def realized_orig_fraction(self) -> float:
        return float(self.n_orig_draws / self.total_draws)

    @property
    def realized_agg_fraction(self) -> float:
        return float(self.n_agg_draws / self.total_draws)

    def resample_epoch(self, epoch: int) -> None:
        """Deterministically rebuild this epoch's 70/30 shuffled sample buffer."""
        rng = np.random.default_rng(self.base_seed + int(epoch) * 1009)
        orig_idx = rng.permutation(len(self.orig_dataset))

        # Balanced cyclic + random remainder sampling for DAgger frames so all recovery frames get equal exposure.
        n_agg = len(self.agg_dataset)
        reps, rem = divmod(self.n_agg_draws, n_agg)
        agg_parts = [rng.permutation(n_agg) for _ in range(reps)]
        if rem > 0:
            agg_parts.append(rng.choice(n_agg, size=rem, replace=False))
        agg_idx = np.concatenate(agg_parts, axis=0)

        x_comb = torch.cat(
            [
                self.orig_dataset.x[torch.from_numpy(orig_idx)],
                self.agg_dataset.x[torch.from_numpy(agg_idx)],
            ],
            dim=0,
        )
        y_comb = torch.cat(
            [
                self.orig_dataset.y[torch.from_numpy(orig_idx)],
                self.agg_dataset.y[torch.from_numpy(agg_idx)],
            ],
            dim=0,
        )
        order = torch.from_numpy(rng.permutation(self.total_draws))
        self._mixed_x.copy_(x_comb[order])
        self._mixed_y.copy_(y_comb[order])

    def __len__(self) -> int:
        return self.total_draws

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._mixed_x[idx], self._mixed_y[idx]
