"""PyTorch V3 models, episode-local adjacent pair datasets, and temporal consistency loss."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from r3ai.bc_v3_runtime import (
    V3_ACTION_DIM,
    V3_STATE_DIM,
    V3_WINDOW_SIZE,
    V3EpisodeData,
    V3NormalizationStats,
)


class V3MLP(nn.Module):
    """4-frame 11-D MLP (`Linear(44,128)->ReLU->Linear(128,128)->ReLU->Linear(128,2)`)."""

    def __init__(self, *, hidden_dim: int = 128) -> None:
        super().__init__()
        self.architecture = "v3_mlp"
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(V3_WINDOW_SIZE * V3_STATE_DIM, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, V3_ACTION_DIM),
        )

    def forward(self, norm_windows: torch.Tensor) -> torch.Tensor:
        if norm_windows.ndim == 3:
            norm_windows = norm_windows.reshape(norm_windows.shape[0], -1)
        return self.net(norm_windows)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ResidualAnchor11DMLP(nn.Module):
    """Predicts physical `desired_joint_positions + learned_residual` in radians."""

    def __init__(self, *, hidden_dim: int = 128) -> None:
        super().__init__()
        self.architecture = "v3_residual_anchor"
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(V3_WINDOW_SIZE * V3_STATE_DIM, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, V3_ACTION_DIM),
        )

    def forward_residual(self, norm_windows: torch.Tensor) -> torch.Tensor:
        if norm_windows.ndim == 3:
            norm_windows = norm_windows.reshape(norm_windows.shape[0], -1)
        return self.net(norm_windows)

    def forward_rad(self, norm_windows: torch.Tensor, raw_qdes_rad: torch.Tensor) -> torch.Tensor:
        return raw_qdes_rad + self.forward_residual(norm_windows)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CausalConv1D11D(nn.Module):
    """Small strictly-causal 1D Conv baseline over `(B, 4, 11)` history (`13,682` params)."""

    def __init__(self, *, channels: int = 48, head_dim: int = 64) -> None:
        super().__init__()
        self.architecture = "v3_causal_conv"
        self.channels = int(channels)
        self.head_dim = int(head_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(V3_STATE_DIM, self.channels, kernel_size=2, padding=0),
            nn.ReLU(),
            nn.Conv1d(self.channels, self.channels, kernel_size=2, padding=0),
            nn.ReLU(),
            nn.Conv1d(self.channels, self.channels, kernel_size=2, padding=0),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(self.channels, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, V3_ACTION_DIM),
        )

    def forward(self, norm_windows: torch.Tensor) -> torch.Tensor:
        if norm_windows.ndim == 2:
            norm_windows = norm_windows.reshape(norm_windows.shape[0], V3_WINDOW_SIZE, V3_STATE_DIM)
        # Transpose to `(B, C=11, T=4)` ordered chronologically [t-3, t-2, t-1, t].
        x = norm_windows.transpose(1, 2)
        feat = self.conv(x).squeeze(-1)  # (B, channels)
        return self.head(feat)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def concat_v3_arrays(
    episodes: list[V3EpisodeData],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not episodes:
        raise ValueError("Cannot concatenate empty V3 episode list.")
    return (
        np.concatenate([e.windows for e in episodes], axis=0),
        np.concatenate([e.states for e in episodes], axis=0),
        np.concatenate([e.actions for e in episodes], axis=0),
    )


def build_episode_adjacent_pairs(
    episodes: list[V3EpisodeData],
    norm_stats: V3NormalizationStats,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble strictly within-episode adjacent pairs `(t, t+1)` with zero boundary crossing."""
    x_t_list: list[np.ndarray] = []
    y_t_list: list[np.ndarray] = []
    qdes_t_list: list[np.ndarray] = []
    x_tp1_list: list[np.ndarray] = []
    y_tp1_list: list[np.ndarray] = []
    qdes_tp1_list: list[np.ndarray] = []

    for ep in episodes:
        n = ep.windows.shape[0]
        if n < 2:
            continue
        norm_x = norm_stats.normalize_windows(ep.windows).reshape(n, V3_WINDOW_SIZE, V3_STATE_DIM)
        norm_y = norm_stats.normalize_actions(ep.actions)
        qdes = ep.states[:, 4:6].astype(np.float32)

        x_t_list.append(norm_x[:-1])
        y_t_list.append(norm_y[:-1])
        qdes_t_list.append(qdes[:-1])
        x_tp1_list.append(norm_x[1:])
        y_tp1_list.append(norm_y[1:])
        qdes_tp1_list.append(qdes[1:])

    return (
        torch.from_numpy(np.concatenate(x_t_list, axis=0)),
        torch.from_numpy(np.concatenate(y_t_list, axis=0)),
        torch.from_numpy(np.concatenate(qdes_t_list, axis=0)),
        torch.from_numpy(np.concatenate(x_tp1_list, axis=0)),
        torch.from_numpy(np.concatenate(y_tp1_list, axis=0)),
        torch.from_numpy(np.concatenate(qdes_tp1_list, axis=0)),
    )


class V3FrameDataset(Dataset):
    """Frame-level 11-D dataset carrying `(4, 11)` normalized inputs, norm actions, and `q_des`."""

    def __init__(self, episodes: list[V3EpisodeData], norm_stats: V3NormalizationStats) -> None:
        raw_w, raw_s, raw_a = concat_v3_arrays(episodes)
        norm_w = norm_stats.normalize_windows(raw_w)  # (N, 4, 11)
        norm_a = norm_stats.normalize_actions(raw_a)
        self.x = torch.from_numpy(norm_w)
        self.y = torch.from_numpy(norm_a)
        self.qdes = torch.from_numpy(raw_s[:, 4:6].astype(np.float32))
        self.raw_actions = torch.from_numpy(raw_a.astype(np.float32))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx], self.qdes[idx], self.raw_actions[idx]


class V3AdjacentPairDataset(Dataset):
    """Adjacent same-episode transition pairs `(t, t+1)` for temporal consistency training."""

    def __init__(self, episodes: list[V3EpisodeData], norm_stats: V3NormalizationStats) -> None:
        (
            self.x_t,
            self.y_t,
            self.qdes_t,
            self.x_tp1,
            self.y_tp1,
            self.qdes_tp1,
        ) = build_episode_adjacent_pairs(episodes, norm_stats)

    def __len__(self) -> int:
        return int(self.x_t.shape[0])

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_t[idx], self.y_t[idx], self.x_tp1[idx], self.y_tp1[idx]


def compute_temporal_consistency_loss(
    pred_t: torch.Tensor,
    true_t: torch.Tensor,
    pred_tp1: torch.Tensor,
    true_tp1: torch.Tensor,
    *,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `L = L_action + lam * L_temporal` over normalized adjacent pairs."""
    mse = nn.functional.mse_loss
    l_action = 0.5 * (mse(pred_t, true_t) + mse(pred_tp1, true_tp1))
    l_temporal = mse(pred_tp1 - pred_t, true_tp1 - true_t)
    return l_action + float(lam) * l_temporal, l_action, l_temporal


class MixedV3Dataset(Dataset):
    """Deterministic 70% original / 30% DAgger epoch mixer for frames or adjacent pairs."""

    def __init__(
        self,
        orig_ds: Dataset,
        agg_ds: Dataset,
        *,
        orig_fraction: float = 0.70,
        seed: int = 42,
    ) -> None:
        self.orig_ds = orig_ds
        self.agg_ds = agg_ds
        self.orig_fraction = float(orig_fraction)
        self.seed = int(seed)
        self.n_orig = len(orig_ds)  # type: ignore[arg-type]
        self.n_agg = len(agg_ds)  # type: ignore[arg-type]
        self.n_orig_draws = self.n_orig
        self.total_draws = int(round(self.n_orig / self.orig_fraction))
        self.n_agg_draws = self.total_draws - self.n_orig_draws
        self._pairs: list[tuple[bool, int]] = []
        self.resample_epoch(1)

    def resample_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        orig_idx = rng.permutation(self.n_orig)
        reps, rem = divmod(self.n_agg_draws, self.n_agg)
        parts = [rng.permutation(self.n_agg) for _ in range(reps)]
        if rem > 0:
            parts.append(rng.choice(self.n_agg, size=rem, replace=False))
        agg_idx = np.concatenate(parts, axis=0)

        combined: list[tuple[bool, int]] = [(True, int(i)) for i in orig_idx] + [
            (False, int(i)) for i in agg_idx
        ]
        order = rng.permutation(len(combined))
        self._pairs = [combined[int(k)] for k in order]

    def __len__(self) -> int:
        return self.total_draws

    def __getitem__(self, idx: int) -> Any:
        is_orig, sub_idx = self._pairs[idx]
        return self.orig_ds[sub_idx] if is_orig else self.agg_ds[sub_idx]


def save_v3_checkpoint(
    out_dir: Path,
    model: nn.Module,
    norm_stats: V3NormalizationStats,
    model_config: dict[str, Any],
    metadata: dict[str, Any],
    history: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> Path:
    """Save V3 checkpoint + stats + history + config + manifest cleanly under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model_config,
        "normalization_stats": norm_stats.to_dict(),
        "metadata": metadata,
    }
    torch.save(payload, ckpt_path)
    (out_dir / "normalization_stats.json").write_text(
        json.dumps(norm_stats.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "training_history.json").write_text(
        json.dumps({"history": history, **metadata}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "model_config.json").write_text(
        json.dumps(model_config, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return ckpt_path
