"""Real-time 50 Hz read-only shadow-mode inference for the trained R3AI BC MLP.

This module executes shadow inference alongside the live MuJoCo simulation
without ever mutating ``data.ctrl``, MuJoCo physics buffers,
``DivergenceMonitor``, or ``RecoveryManager``.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import pickle
import statistics
import time
from typing import Any
import zipfile

import numpy as np


DEFAULT_CHECKPOINT_PATH = Path("artifacts/bc/bc_checkpoint.pt")
DEFAULT_NORM_STATS_PATH = Path("artifacts/bc/normalization_stats.json")


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Safely unpickle a standard PyTorch state_dict checkpoint without importing torch."""

    _STORAGE_DTYPES: dict[tuple[str, str], Any] = {
        ("torch", "FloatStorage"): np.float32,
        ("torch", "DoubleStorage"): np.float64,
        ("torch", "HalfStorage"): np.float16,
        ("torch", "IntStorage"): np.int32,
        ("torch", "LongStorage"): np.int64,
    }

    def __init__(self, file_obj: io.BytesIO, archive: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(file_obj)
        self._archive = archive
        self._prefix = prefix

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self._rebuild_tensor_v2
        if (module, name) in self._STORAGE_DTYPES:
            return self._STORAGE_DTYPES[(module, name)]
        raise pickle.UnpicklingError(f"Disallowed pickle class in checkpoint: {module}.{name}")

    @staticmethod
    def _rebuild_tensor_v2(
        storage: np.ndarray,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        requires_grad: bool,
        backward_hooks: Any,
    ) -> np.ndarray:
        del stride, requires_grad, backward_hooks
        numel = 1
        for dim in size:
            numel *= int(dim)
        sliced = storage[storage_offset : storage_offset + numel]
        return np.array(sliced, dtype=np.float32).reshape(size).copy()

    def persistent_load(self, saved_id: Any) -> np.ndarray:
        if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent storage reference: {saved_id!r}")
        _, dtype_cls, key, _, count = saved_id[:5]
        raw = self._archive.read(f"{self._prefix}/data/{key}")
        return np.frombuffer(raw, dtype=dtype_cls, count=int(count))


@dataclass(frozen=True)
class ShadowNormalizationStats:
    """Normalization mean/std loaded from `normalization_stats.json` and checkpoint."""

    state_mean: np.ndarray  # (9,) float32
    state_std: np.ndarray  # (9,) float32
    action_mean: np.ndarray  # (2,) float32
    action_std: np.ndarray  # (2,) float32

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ShadowNormalizationStats":
        s_mean = np.asarray(raw["state_mean"], dtype=np.float32)
        s_std = np.asarray(raw["state_std"], dtype=np.float32)
        a_mean = np.asarray(raw["action_mean"], dtype=np.float32)
        a_std = np.asarray(raw["action_std"], dtype=np.float32)
        if s_mean.shape != (9,) or s_std.shape != (9,):
            raise ValueError(f"Expected (9,) state stats, got {s_mean.shape}, {s_std.shape}.")
        if a_mean.shape != (2,) or a_std.shape != (2,):
            raise ValueError(f"Expected (2,) action stats, got {a_mean.shape}, {a_std.shape}.")
        return cls(state_mean=s_mean, state_std=s_std, action_mean=a_mean, action_std=a_std)


@dataclass(frozen=True)
class ShadowStepRecord:
    """Single 50 Hz synchronized shadow-mode inference record."""

    episode_index: int
    scenario_category: str
    sim_time: float
    observation_state: list[float]
    teacher_action: list[float]
    predicted_bc_action: list[float]
    abs_error: list[float]
    divergence_state: str
    recovery_state: str
    inference_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-friendly dictionary."""
        return asdict(self)


def load_shadow_weights_and_stats(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    norm_stats_path: str | Path | None = DEFAULT_NORM_STATS_PATH,
) -> tuple[dict[str, np.ndarray], ShadowNormalizationStats, dict[str, Any]]:
    """Load TemporalBCMLP weights and normalization statistics cleanly without requiring torch."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"BC checkpoint not found: {ckpt}")

    with zipfile.ZipFile(ckpt, "r") as zf:
        names = zf.namelist()
        if not names:
            raise ValueError(f"Empty checkpoint archive: {ckpt}")
        prefix = names[0].split("/")[0]
        pkl_bytes = zf.read(f"{prefix}/data.pkl")
        payload = _RestrictedTorchUnpickler(io.BytesIO(pkl_bytes), zf, prefix).load()

    state_dict = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in payload["model_state_dict"].items()
    }
    expected_keys = (
        "net.0.weight",
        "net.0.bias",
        "net.2.weight",
        "net.2.bias",
        "net.4.weight",
        "net.4.bias",
    )
    for key in expected_keys:
        if key not in state_dict:
            raise KeyError(f"Missing expected parameter '{key}' in checkpoint {ckpt}.")

    ckpt_stats = ShadowNormalizationStats.from_dict(payload["normalization_stats"])
    if norm_stats_path is not None:
        stats_file = Path(norm_stats_path)
        if not stats_file.exists():
            raise FileNotFoundError(f"Normalization stats JSON not found: {stats_file}")
        json_raw = json.loads(stats_file.read_text(encoding="utf-8"))
        stats = ShadowNormalizationStats.from_dict(json_raw)
        if not (
            np.allclose(stats.state_mean, ckpt_stats.state_mean, atol=1e-6)
            and np.allclose(stats.state_std, ckpt_stats.state_std, atol=1e-6)
            and np.allclose(stats.action_mean, ckpt_stats.action_mean, atol=1e-6)
            and np.allclose(stats.action_std, ckpt_stats.action_std, atol=1e-6)
        ):
            raise ValueError(
                f"Normalization stats in {stats_file} do not match checkpoint {ckpt}."
            )
    else:
        stats = ckpt_stats

    model_cfg = dict(payload.get("model_config", {}))
    if model_cfg:
        if int(model_cfg.get("window_size", 4)) != 4 or int(model_cfg.get("state_dim", 9)) != 9:
            raise ValueError(f"Unexpected model_config in {ckpt}: {model_cfg}")

    metadata = {
        "model_config": model_cfg,
        "checkpoint_metadata": dict(payload.get("metadata", {})),
    }
    return state_dict, stats, metadata


class ShadowPolicyRunner:
    """Read-only 50 Hz TemporalBCMLP shadow evaluator with causal episode windowing."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        norm_stats_path: str | Path | None = DEFAULT_NORM_STATS_PATH,
        *,
        window_size: int = 4,
    ) -> None:
        if window_size != 4:
            raise ValueError(f"Expected window_size=4, got {window_size}.")
        self.checkpoint_path = Path(checkpoint_path)
        self.norm_stats_path = Path(norm_stats_path) if norm_stats_path is not None else None
        self.window_size = window_size

        weights, stats, metadata = load_shadow_weights_and_stats(
            self.checkpoint_path, self.norm_stats_path
        )
        self._w1_t = np.ascontiguousarray(weights["net.0.weight"].T, dtype=np.float32)  # (36, 128)
        self._b1 = np.ascontiguousarray(weights["net.0.bias"], dtype=np.float32)  # (128,)
        self._w2_t = np.ascontiguousarray(weights["net.2.weight"].T, dtype=np.float32)  # (128, 128)
        self._b2 = np.ascontiguousarray(weights["net.2.bias"], dtype=np.float32)  # (128,)
        self._w3_t = np.ascontiguousarray(weights["net.4.weight"].T, dtype=np.float32)  # (128, 2)
        self._b3 = np.ascontiguousarray(weights["net.4.bias"], dtype=np.float32)  # (2,)
        self.norm_stats = stats
        self.metadata = metadata

        self._history: collections.deque[np.ndarray] = collections.deque(maxlen=self.window_size)
        self._current_episode_index = 0
        self._current_scenario_category = "nominal"
        self._records: list[ShadowStepRecord] = []

    def reset_episode(
        self,
        episode_index: int = 0,
        scenario_category: str = "nominal",
    ) -> None:
        """Clear 4-frame history buffer at an episode boundary (no cross-episode leakage)."""
        self._history.clear()
        self._current_episode_index = int(episode_index)
        self._current_scenario_category = str(scenario_category)

    def clear_records(self) -> None:
        """Clear accumulated telemetry records and reset the window buffer."""
        self._records.clear()
        self._history.clear()

    def current_window(self) -> np.ndarray:
        """Return a copy of the current `(4, 9)` chronological state window."""
        if not self._history:
            raise RuntimeError("No observations recorded yet for current episode.")
        return np.stack(list(self._history), axis=0).astype(np.float32)

    def predict_from_window(self, window_4x9: np.ndarray) -> tuple[np.ndarray, float]:
        """Run normalized MLP inference on `(4, 9)` states; return `(pred_rad, latency_ms)`."""
        arr = np.asarray(window_4x9, dtype=np.float32)
        if arr.shape != (self.window_size, 9):
            raise ValueError(f"Expected window shape (4, 9), got {arr.shape}.")

        t_start = time.perf_counter()
        norm_win = (arr - self.norm_stats.state_mean) / self.norm_stats.state_std
        x = norm_win.reshape(36)
        h1 = np.maximum(0.0, x @ self._w1_t + self._b1)
        h2 = np.maximum(0.0, h1 @ self._w2_t + self._b2)
        norm_out = h2 @ self._w3_t + self._b3
        pred_rad = norm_out * self.norm_stats.action_std + self.norm_stats.action_mean
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        return pred_rad.astype(np.float32), float(latency_ms)

    def observe_and_predict(
        self,
        *,
        sim_time: float,
        observation_state: Sequence[float],
        teacher_action: Sequence[float],
        divergence_state: str,
        recovery_state: str,
    ) -> ShadowStepRecord:
        """Push one 9-D state frame, run 4-frame shadow inference, and append read-only log."""
        state_vec = np.asarray(observation_state, dtype=np.float32)
        teacher_vec = np.asarray(teacher_action, dtype=np.float32)
        if state_vec.shape != (9,):
            raise ValueError(f"Expected observation_state length 9, got {state_vec.shape}.")
        if teacher_vec.shape != (2,):
            raise ValueError(f"Expected teacher_action length 2, got {teacher_vec.shape}.")

        # Match BC training's left-edge replication on the first frame of an episode.
        if not self._history:
            for _ in range(self.window_size):
                self._history.append(state_vec.copy())
        else:
            self._history.append(state_vec.copy())

        window = np.stack(list(self._history), axis=0)
        pred_rad, latency_ms = self.predict_from_window(window)
        abs_err = np.abs(pred_rad - teacher_vec)

        record = ShadowStepRecord(
            episode_index=self._current_episode_index,
            scenario_category=self._current_scenario_category,
            sim_time=float(sim_time),
            observation_state=[float(v) for v in state_vec.tolist()],
            teacher_action=[float(v) for v in teacher_vec.tolist()],
            predicted_bc_action=[float(v) for v in pred_rad.tolist()],
            abs_error=[float(v) for v in abs_err.tolist()],
            divergence_state=str(divergence_state),
            recovery_state=str(recovery_state),
            inference_latency_ms=float(latency_ms),
        )
        self._records.append(record)
        return record

    def get_records(self) -> list[ShadowStepRecord]:
        """Return a shallow copy of recorded shadow inference steps."""
        return list(self._records)


def summarize_shadow_records(records: Sequence[ShadowStepRecord]) -> dict[str, Any]:
    """Compute MAE, RMSE, max error, per-joint stats, and latency percentiles."""
    if not records:
        return {
            "num_frames": 0,
            "num_episodes": 0,
        }

    teachers = np.asarray([r.teacher_action for r in records], dtype=np.float64)
    preds = np.asarray([r.predicted_bc_action for r in records], dtype=np.float64)
    latencies = [float(r.inference_latency_ms) for r in records]
    lat_sorted = sorted(latencies)
    n = len(lat_sorted)

    err = preds - teachers
    abs_err = np.abs(err)
    ep_ids = {(r.episode_index, r.scenario_category) for r in records}

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return float(lat_sorted[idx])

    return {
        "num_frames": len(records),
        "num_episodes": len(ep_ids),
        "mae_rad": float(np.mean(abs_err)),
        "rmse_rad": float(np.sqrt(np.mean(err**2))),
        "max_abs_error_rad": float(np.max(abs_err)),
        "shoulder_mae_rad": float(np.mean(abs_err[:, 0])),
        "elbow_mae_rad": float(np.mean(abs_err[:, 1])),
        "shoulder_rmse_rad": float(np.sqrt(np.mean(err[:, 0] ** 2))),
        "elbow_rmse_rad": float(np.sqrt(np.mean(err[:, 1] ** 2))),
        "shoulder_max_abs_error_rad": float(np.max(abs_err[:, 0])),
        "elbow_max_abs_error_rad": float(np.max(abs_err[:, 1])),
        "latency_mean_ms": float(statistics.fmean(latencies)),
        "latency_median_ms": float(statistics.median(latencies)),
        "latency_p95_ms": _pct(0.95),
        "latency_p99_ms": _pct(0.99),
        "latency_max_ms": float(max(latencies)),
    }
