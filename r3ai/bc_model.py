"""Temporal-window MLP Behavioral Cloning model and normalization utilities for R3AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


WINDOW_SIZE = 4
STATE_DIM = 9
INPUT_DIM = WINDOW_SIZE * STATE_DIM  # 36
HIDDEN_DIM = 128
ACTION_DIM = 2
MIN_STD_EPS = 1e-6


@dataclass(frozen=True)
class BCModelConfig:
    """Configuration for the 4-frame temporal-window BC MLP."""

    window_size: int = WINDOW_SIZE
    state_dim: int = STATE_DIM
    hidden_dim: int = HIDDEN_DIM
    action_dim: int = ACTION_DIM

    @property
    def input_dim(self) -> int:
        """Total flattened input size (`window_size * state_dim`)."""
        return int(self.window_size) * int(self.state_dim)

    def to_dict(self) -> dict[str, int]:
        """Serialize model hyperparameters to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class NormalizationStats:
    """Feature-wise mean/std statistics computed on training episodes only."""

    state_mean: list[float]
    state_std: list[float]
    action_mean: list[float]
    action_std: list[float]

    def __post_init__(self) -> None:
        if len(self.state_mean) != STATE_DIM or len(self.state_std) != STATE_DIM:
            raise ValueError(f"Expected length-{STATE_DIM} state stats.")
        if len(self.action_mean) != ACTION_DIM or len(self.action_std) != ACTION_DIM:
            raise ValueError(f"Expected length-{ACTION_DIM} action stats.")

    @classmethod
    def from_training_arrays(
        cls,
        train_states: np.ndarray,
        train_actions: np.ndarray,
        *,
        min_std: float = MIN_STD_EPS,
    ) -> "NormalizationStats":
        """Fit mean/std from training `(N, 9)` states and `(N, 2)` actions only."""
        states = np.asarray(train_states, dtype=np.float64)
        actions = np.asarray(train_actions, dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != STATE_DIM:
            raise ValueError(f"Expected states shape (N, {STATE_DIM}), got {states.shape}.")
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
            raise ValueError(f"Expected actions shape (N, {ACTION_DIM}), got {actions.shape}.")
        if states.shape[0] == 0:
            raise ValueError("Cannot compute normalization stats on zero training samples.")

        s_mean = states.mean(axis=0)
        s_std = states.std(axis=0)
        # Constant features (such as planar end_effector_y == 0.0) get std=1.0 so
        # normalized outputs remain exact 0.0 instead of dividing by zero.
        s_std = np.where(s_std < min_std, 1.0, s_std)

        a_mean = actions.mean(axis=0)
        a_std = actions.std(axis=0)
        a_std = np.where(a_std < min_std, 1.0, a_std)

        return cls(
            state_mean=s_mean.astype(np.float32).tolist(),
            state_std=s_std.astype(np.float32).tolist(),
            action_mean=a_mean.astype(np.float32).tolist(),
            action_std=a_std.astype(np.float32).tolist(),
        )

    def normalize_state_windows(self, windows: np.ndarray) -> np.ndarray:
        """Normalize `(N, window, 9)` or `(N, 36)` state windows into `(N, 36)` float32."""
        arr = np.asarray(windows, dtype=np.float32)
        mean = np.asarray(self.state_mean, dtype=np.float32)
        std = np.asarray(self.state_std, dtype=np.float32)

        if arr.ndim == 3 and arr.shape[2] == STATE_DIM:
            normed = (arr - mean.reshape(1, 1, STATE_DIM)) / std.reshape(1, 1, STATE_DIM)
            return normed.reshape(arr.shape[0], -1).astype(np.float32)
        if arr.ndim == 2 and arr.shape[1] % STATE_DIM == 0:
            w = arr.shape[1] // STATE_DIM
            reshaped = arr.reshape(arr.shape[0], w, STATE_DIM)
            normed = (reshaped - mean.reshape(1, 1, STATE_DIM)) / std.reshape(1, 1, STATE_DIM)
            return normed.reshape(arr.shape[0], arr.shape[1]).astype(np.float32)
        raise ValueError(f"Unsupported window array shape: {arr.shape}")

    def normalize_actions(self, actions: np.ndarray) -> np.ndarray:
        """Normalize `(N, 2)` actions into zero-mean unit-std float32 targets."""
        arr = np.asarray(actions, dtype=np.float32)
        mean = np.asarray(self.action_mean, dtype=np.float32)
        std = np.asarray(self.action_std, dtype=np.float32)
        return ((arr - mean) / std).astype(np.float32)

    def denormalize_actions(self, norm_actions: np.ndarray) -> np.ndarray:
        """Map normalized `(N, 2)` action predictions back to physical radians."""
        arr = np.asarray(norm_actions, dtype=np.float32)
        mean = np.asarray(self.action_mean, dtype=np.float32)
        std = np.asarray(self.action_std, dtype=np.float32)
        return (arr * std + mean).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize normalization stats to plain Python lists."""
        return asdict(self)


class TemporalBCMLP(nn.Module):
    """Small 4-frame temporal-window MLP predicting 2-D actuator commands."""

    def __init__(self, config: BCModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or BCModelConfig()
        self.net = nn.Sequential(
            nn.Linear(self.config.input_dim, self.config.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.hidden_dim, self.config.action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict normalized actuator commands `(B, 2)` from `(B, 36)` or `(B, 4, 9)` inputs."""
        if x.ndim == 3:
            x = x.reshape(x.shape[0], -1)
        return self.net(x)

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save_bc_checkpoint(
    checkpoint_path: str | Path,
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save local PyTorch model weights, architecture config, and training normalization stats."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.config.to_dict(),
        "normalization_stats": norm_stats.to_dict(),
        "metadata": extra_metadata or {},
    }
    torch.save(payload, out_path)

    stats_path = out_path.with_name("normalization_stats.json")
    stats_path.write_text(json.dumps(norm_stats.to_dict(), indent=2), encoding="utf-8")
    return out_path


def load_bc_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[TemporalBCMLP, NormalizationStats, dict[str, Any]]:
    """Load locally saved TemporalBCMLP weights and training normalization stats."""
    ckpt_path = Path(checkpoint_path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = BCModelConfig(**payload["model_config"])
    model = TemporalBCMLP(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    norm_stats = NormalizationStats(**payload["normalization_stats"])
    metadata = dict(payload.get("metadata", {}))
    return model, norm_stats, metadata
