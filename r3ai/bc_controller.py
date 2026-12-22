"""Feature-gated, supervised closed-loop Behavioural Cloning controller for R3AI.

Important safety design:
- Runs strictly inside MuJoCo simulation when explicitly enabled (disabled by default).
- Never modifies ``RecoveryManager`` or ``DivergenceMonitor`` logic or thresholds.
- Never runs during ``RecoveryManager`` ``SAFE_HOLD`` or ``VALIDATING`` states, during
  initial 4-frame warmup (``t < 0.06 s``), during ``WARNING`` / ``CRITICAL``, or when
  observations/inputs/predictions/bounds/slew/latency checks fail.
- Hands actuator authority immediately back to ``SineWaveController`` (and
  ``RecoveryManager`` when holding) on any violation, ensuring at most one actuator
  writer executes per simulation step.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
import logging
from pathlib import Path
import statistics
import time
from typing import Any

import mujoco
import numpy as np

from r3ai.robot import ACTUATOR_NAMES, JOINT_LIMIT_RAD, JOINT_NAMES
from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    load_shadow_weights_and_stats,
)
from supervisor.divergence_monitor import DivergenceState
from supervisor.recovery_manager import RecoveryState

logger = logging.getLogger("r3ai.bc_controller")


def _now_timestamp() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class BCControlConfig:
    """Configuration and runtime safety limits for supervised BC closed-loop control."""

    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH
    norm_stats_path: str | Path | None = DEFAULT_NORM_STATS_PATH
    window_size: int = 4
    warmup_duration_s: float = 0.06
    warmup_frames: int = 4
    max_inference_latency_ms: float = 5.0
    max_input_abs_z: float = 4.0
    default_ctrl_limit_rad: float = JOINT_LIMIT_RAD
    max_slew_rad: float = 0.25
    require_fresh_observations: bool = True
    latch_fallback_for_episode: bool = True

    def __post_init__(self) -> None:
        if self.window_size != 4:
            raise ValueError(f"window_size must be 4, got {self.window_size}.")
        if self.warmup_frames < 1 or self.warmup_duration_s < 0.0:
            raise ValueError("warmup_frames must be >= 1 and warmup_duration_s >= 0.")
        if self.max_inference_latency_ms <= 0.0:
            raise ValueError("max_inference_latency_ms must be positive.")
        if self.max_input_abs_z <= 0.0:
            raise ValueError("max_input_abs_z must be positive.")
        if self.default_ctrl_limit_rad <= 0.0 or self.max_slew_rad <= 0.0:
            raise ValueError("default_ctrl_limit_rad and max_slew_rad must be positive.")


@dataclass(frozen=True)
class BCControlEvent:
    """Timestamped log record for BC enable, disable, and fallback transitions."""

    sim_time: float
    wall_timestamp: str
    event_type: str  # "ENABLE" | "DISABLE" | "FALLBACK"
    reason: str
    message: str


@dataclass(frozen=True)
class BCControlStepRecord:
    """Telemetry snapshot captured for each 50 Hz supervised BC evaluation tick."""

    sim_time: float
    active_writer: str  # "sine_wave_controller" | "bc_policy" | "recovery_manager"
    bc_enabled: bool
    warmup_complete: bool
    divergence_state: str
    recovery_state: str
    is_observation_fresh: bool
    observation_state: list[float]
    reference_action: list[float] | None
    predicted_bc_action: list[float] | None
    applied_action: list[float]
    inference_latency_ms: float | None
    fallback_triggered: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class BCControlSummary:
    """Aggregate execution, safety, and latency metrics for a BC control run."""

    bc_enabled_steps: int
    teacher_steps: int
    recovery_steps: int
    enable_count: int
    disable_count: int
    fallback_count: int
    saturation_count: int
    latency_mean_ms: float
    latency_median_ms: float
    latency_p95_ms: float
    latency_max_ms: float
    event_count: int


class SupervisedBCController:
    """Stateful 4-frame TemporalBCMLP controller with strict supervisor & fallback gates."""

    def __init__(
        self,
        config: BCControlConfig | None = None,
        *,
        predict_override: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = config or BCControlConfig()
        self._predict_override = predict_override

        weights, stats, metadata = load_shadow_weights_and_stats(
            self.config.checkpoint_path,
            self.config.norm_stats_path,
        )
        self._w1_t = np.ascontiguousarray(weights["net.0.weight"].T, dtype=np.float32)
        self._b1 = np.ascontiguousarray(weights["net.0.bias"], dtype=np.float32)
        self._w2_t = np.ascontiguousarray(weights["net.2.weight"].T, dtype=np.float32)
        self._b2 = np.ascontiguousarray(weights["net.2.bias"], dtype=np.float32)
        self._w3_t = np.ascontiguousarray(weights["net.4.weight"].T, dtype=np.float32)
        self._b3 = np.ascontiguousarray(weights["net.4.bias"], dtype=np.float32)
        self.norm_stats = stats
        self.metadata = metadata

        self._history: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.config.window_size
        )
        self._distinct_frames_observed: int = 0
        self._active: bool = False
        self._latched_fallback: bool = False
        self._active_command: dict[str, float] | None = None
        self._episode_index: int = 0

        self._events: list[BCControlEvent] = []
        self._records: list[BCControlStepRecord] = []
        self._latencies_ms: list[float] = []
        self._enable_count: int = 0
        self._disable_count: int = 0
        self._fallback_count: int = 0
        self._saturation_count: int = 0
        self._writer_counts: dict[str, int] = {
            "sine_wave_controller": 0,
            "bc_policy": 0,
            "recovery_manager": 0,
        }

    @property
    def is_active(self) -> bool:
        """True only when BC is currently authorized to write MuJoCo actuator controls."""
        return self._active and self._active_command is not None

    @property
    def fallback_latched(self) -> bool:
        """True when a runtime safety fault permanently yielded control for the episode."""
        return self._latched_fallback

    def reset_episode(self, episode_index: int = 0) -> None:
        """Clear temporal buffers, status, and logs at a new episode boundary."""
        self._history.clear()
        self._distinct_frames_observed = 0
        self._active = False
        self._latched_fallback = False
        self._active_command = None
        self._episode_index = int(episode_index)
        self._events.clear()
        self._records.clear()
        self._latencies_ms.clear()
        self._enable_count = 0
        self._disable_count = 0
        self._fallback_count = 0
        self._saturation_count = 0
        self._writer_counts = {
            "sine_wave_controller": 0,
            "bc_policy": 0,
            "recovery_manager": 0,
        }

    def push_observation(self, observation_state: Sequence[float]) -> np.ndarray:
        """Append 9-D state using left-edge replication on frame 0 and return `(4, 9)` window."""
        vec = np.asarray(observation_state, dtype=np.float32)
        if vec.shape != (9,):
            raise ValueError(f"Expected 9-D observation_state, got {vec.shape}.")
        if not self._history:
            for _ in range(self.config.window_size):
                self._history.append(vec.copy())
        else:
            self._history.append(vec.copy())
        self._distinct_frames_observed += 1
        return np.stack(list(self._history), axis=0).astype(np.float32)

    def current_window(self) -> np.ndarray:
        """Return a copy of the current `(4, 9)` chronological window."""
        if not self._history:
            raise RuntimeError("No observations recorded yet for current episode.")
        return np.stack(list(self._history), axis=0).astype(np.float32)

    def is_warmup_complete(self, sim_time: float) -> bool:
        """Return True after `warmup_duration_s` (0.06 s) and `warmup_frames` (4) samples."""
        return (
            float(sim_time) >= self.config.warmup_duration_s - 1e-9
            and self._distinct_frames_observed >= self.config.warmup_frames
        )

    def predict_window(self, window_4x9: np.ndarray) -> tuple[np.ndarray, float]:
        """Run TemporalBCMLP forward pass on `(4, 9)` input; return `(pred_rad, latency_ms)`."""
        arr = np.asarray(window_4x9, dtype=np.float32)
        if arr.shape != (self.config.window_size, 9):
            raise ValueError(f"Expected window shape (4, 9), got {arr.shape}.")

        t0 = time.perf_counter()
        if self._predict_override is not None:
            pred_rad = np.asarray(self._predict_override(arr), dtype=np.float32)
        else:
            norm_win = (arr - self.norm_stats.state_mean) / self.norm_stats.state_std
            x = norm_win.reshape(36)
            h1 = np.maximum(0.0, x @ self._w1_t + self._b1)
            h2 = np.maximum(0.0, h1 @ self._w2_t + self._b2)
            norm_out = h2 @ self._w3_t + self._b3
            pred_rad = (norm_out * self.norm_stats.action_std + self.norm_stats.action_mean).astype(
                np.float32
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return pred_rad, float(latency_ms)

    def _emit_event(self, sim_time: float, event_type: str, reason: str, detail: str) -> None:
        msg = f"[{_now_timestamp()} | t={sim_time:6.2f}s] BC {event_type} [{reason}]: {detail}"
        event = BCControlEvent(
            sim_time=float(sim_time),
            wall_timestamp=_now_timestamp(),
            event_type=event_type,
            reason=reason,
            message=msg,
        )
        self._events.append(event)
        if event_type == "ENABLE":
            self._enable_count += 1
            logger.info(msg)
        elif event_type == "DISABLE":
            self._disable_count += 1
            logger.warning(msg)
        elif event_type == "FALLBACK":
            self._fallback_count += 1
            logger.warning(msg)

    def _trigger_fallback(
        self,
        *,
        sim_time: float,
        reason: str,
        detail: str,
        latch: bool = True,
    ) -> None:
        was_active = self._active
        self._active = False
        self._active_command = None
        if latch and self.config.latch_fallback_for_episode:
            self._latched_fallback = True
        if was_active:
            self._emit_event(sim_time, "DISABLE", reason, detail)
        self._emit_event(sim_time, "FALLBACK", reason, detail)

    def notify_recovery_override(self, sim_time: float, recovery_state: RecoveryState) -> None:
        """Force immediate BC disable if RecoveryManager owns actuation."""
        if self._active or self._active_command is not None:
            self._trigger_fallback(
                sim_time=sim_time,
                reason=f"RECOVERY_{recovery_state.value}",
                detail=f"RecoveryManager assumed actuator authority ({recovery_state.value})",
                latch=True,
            )

    def _ctrl_limits(self, model: mujoco.MjModel | None) -> tuple[tuple[float, float], tuple[float, float]]:
        lim = float(self.config.default_ctrl_limit_rad)
        bounds: list[tuple[float, float]] = [(-lim, lim), (-lim, lim)]
        if model is not None:
            for idx, act_name in enumerate(ACTUATOR_NAMES):
                act_m = model.actuator(act_name)
                if bool(act_m.ctrllimited[0]):
                    lo, hi = float(act_m.ctrlrange[0]), float(act_m.ctrlrange[1])
                    bounds[idx] = (max(bounds[idx][0], lo), min(bounds[idx][1], hi))
        return bounds[0], bounds[1]

    def evaluate_step_50hz(
        self,
        *,
        sim_time: float,
        observation_state: Sequence[float],
        prev_applied_ctrl: Sequence[float],
        divergence_state: DivergenceState,
        recovery_state: RecoveryState,
        is_observation_fresh: bool,
        model: mujoco.MjModel | None = None,
        sensor_values: Sequence[float] | None = None,
    ) -> tuple[bool, np.ndarray | None, float | None, str | None]:
        """Update 4-frame history and validate eligibility for BC control at 50 Hz.

        Returns ``(use_bc, validated_action_2d, latency_ms, fallback_reason)``.
        """
        sim_t = float(sim_time)

        # Always check finiteness before pushing into rolling history so NaNs never poison buffer.
        obs_arr = np.asarray(observation_state, dtype=np.float64)
        if obs_arr.shape != (9,) or not np.all(np.isfinite(obs_arr)):
            self._trigger_fallback(
                sim_time=sim_t,
                reason="INVALID_INPUT",
                detail=f"Non-finite or invalid 9-D observation_state: {observation_state!r}",
            )
            return False, None, None, "INVALID_INPUT"

        if sensor_values is not None:
            sens_arr = np.asarray(sensor_values, dtype=np.float64)
            if not np.all(np.isfinite(sens_arr)):
                self._trigger_fallback(
                    sim_time=sim_t,
                    reason="INVALID_SENSOR_INPUT",
                    detail="Non-finite sensor observation detected.",
                )
                return False, None, None, "INVALID_SENSOR_INPUT"

        # Gate 1: RecoveryManager retains strict authority in SAFE_HOLD / VALIDATING.
        if recovery_state != RecoveryState.NORMAL:
            if not self._latched_fallback or self._active:
                self._trigger_fallback(
                    sim_time=sim_t,
                    reason=f"RECOVERY_{recovery_state.value}",
                    detail=f"RecoveryManager state is {recovery_state.value}",
                )
            return False, None, None, f"RECOVERY_{recovery_state.value}"

        # Gate 2: DivergenceMonitor WARNING or CRITICAL disables BC immediately.
        if divergence_state != DivergenceState.NORMAL:
            if not self._latched_fallback or self._active:
                self._trigger_fallback(
                    sim_time=sim_t,
                    reason=f"DIVERGENCE_{divergence_state.value}",
                    detail=f"DivergenceMonitor state is {divergence_state.value}",
                )
            return False, None, None, f"DIVERGENCE_{divergence_state.value}"

        # Gate 3: Observation freshness check.
        if self.config.require_fresh_observations and not is_observation_fresh:
            if not self._latched_fallback or self._active:
                self._trigger_fallback(
                    sim_time=sim_t,
                    reason="STALE_OBSERVATION",
                    detail="Observation freshness check failed; yielding control.",
                )
            return False, None, None, "STALE_OBSERVATION"

        # Record clean frame in chronological 4-frame window.
        window = self.push_observation(obs_arr.astype(np.float32))

        # Gate 4: Initial warmup period (first 0.06 s / 4 frames) uses SineWaveController.
        if not self.is_warmup_complete(sim_t):
            self._active = False
            self._active_command = None
            return False, None, None, None

        # Gate 5: If a safety fault latched fallback for this episode, remain on SineWaveController.
        if self._latched_fallback:
            return False, None, None, "LATCHED_FALLBACK"

        # Gate 6: Input Z-score range validation on observation_state and sensor readings.
        z_obs = np.abs((obs_arr - self.norm_stats.state_mean) / self.norm_stats.state_std)
        max_z = float(np.max(z_obs))
        if max_z > self.config.max_input_abs_z:
            self._trigger_fallback(
                sim_time=sim_t,
                reason="INPUT_OOD_RANGE",
                detail=f"Normalized input |z|={max_z:.2f} exceeds {self.config.max_input_abs_z:.2f}",
            )
            return False, None, None, "INPUT_OOD_RANGE"

        # Run inference and validate timing, shape, finiteness, bounds, and slew.
        pred_raw, latency_ms = self.predict_window(window)
        self._latencies_ms.append(latency_ms)

        if latency_ms > self.config.max_inference_latency_ms:
            self._trigger_fallback(
                sim_time=sim_t,
                reason="LATENCY_VIOLATION",
                detail=(
                    f"Inference latency {latency_ms:.3f} ms exceeded "
                    f"{self.config.max_inference_latency_ms:.3f} ms budget"
                ),
            )
            return False, None, latency_ms, "LATENCY_VIOLATION"

        if pred_raw.shape != (2,) or not np.all(np.isfinite(pred_raw)):
            self._trigger_fallback(
                sim_time=sim_t,
                reason="INVALID_PREDICTION",
                detail=f"Prediction has invalid shape or non-finite values: {pred_raw!r}",
            )
            return False, pred_raw, latency_ms, "INVALID_PREDICTION"

        b0, b1 = self._ctrl_limits(model)
        if not (b0[0] <= float(pred_raw[0]) <= b0[1] and b1[0] <= float(pred_raw[1]) <= b1[1]):
            self._trigger_fallback(
                sim_time=sim_t,
                reason="OUT_OF_BOUNDS_ACTION",
                detail=(
                    f"Predicted ctrl {pred_raw.tolist()} outside bounds "
                    f"shoulder={b0}, elbow={b1}"
                ),
            )
            return False, pred_raw, latency_ms, "OUT_OF_BOUNDS_ACTION"

        prev_arr = np.asarray(prev_applied_ctrl, dtype=np.float64)
        slew = float(np.max(np.abs(pred_raw.astype(np.float64) - prev_arr)))
        if not np.isfinite(slew) or slew > self.config.max_slew_rad:
            self._trigger_fallback(
                sim_time=sim_t,
                reason="SLEW_LIMIT_EXCEEDED",
                detail=f"Command step delta {slew:.4f} rad exceeded {self.config.max_slew_rad:.4f} rad",
            )
            return False, pred_raw, latency_ms, "SLEW_LIMIT_EXCEEDED"

        if not self._active:
            self._emit_event(
                sim_t,
                "ENABLE",
                "SUPERVISED_WARMUP_COMPLETE",
                f"Enabled BC closed-loop control (t={sim_t:.2f}s, frames={self._distinct_frames_observed})",
            )
        self._active = True
        self._active_command = {
            "shoulder": float(pred_raw[0]),
            "elbow": float(pred_raw[1]),
        }
        return True, pred_raw, latency_ms, None

    def apply_active_command(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
        """Write the validated BC actuator commands to MuJoCo `data.ctrl`."""
        if not self.is_active or self._active_command is None:
            raise RuntimeError("apply_active_command called while BC controller is inactive.")

        b0, b1 = self._ctrl_limits(model)
        bounds = {"shoulder": b0, "elbow": b1}
        written: dict[str, float] = {}
        for jnt_name, act_name in zip(JOINT_NAMES, ACTUATOR_NAMES):
            lo, hi = bounds[jnt_name]
            val = float(self._active_command[jnt_name])
            clamped = max(lo, min(hi, val))
            if abs(clamped - lo) <= 1e-6 or abs(clamped - hi) <= 1e-6:
                self._saturation_count += 1
            data.actuator(act_name).ctrl[0] = clamped
            written[jnt_name] = clamped
        return written

    def record_step_telemetry(
        self,
        *,
        active_writer: str,
        sim_time: float,
        warmup_complete: bool,
        divergence_state: str,
        recovery_state: str,
        is_observation_fresh: bool,
        observation_state: Sequence[float],
        reference_action: Sequence[float] | None,
        predicted_bc_action: Sequence[float] | None,
        applied_action: Sequence[float],
        inference_latency_ms: float | None,
        fallback_reason: str | None,
        record_50hz_row: bool,
    ) -> None:
        """Track per-step writer exclusivity and optional 50 Hz step telemetry."""
        self._writer_counts[active_writer] = self._writer_counts.get(active_writer, 0) + 1
        if not record_50hz_row:
            return
        self._records.append(
            BCControlStepRecord(
                sim_time=float(sim_time),
                active_writer=active_writer,
                bc_enabled=(active_writer == "bc_policy"),
                warmup_complete=bool(warmup_complete),
                divergence_state=str(divergence_state),
                recovery_state=str(recovery_state),
                is_observation_fresh=bool(is_observation_fresh),
                observation_state=[float(x) for x in observation_state],
                reference_action=[float(x) for x in reference_action]
                if reference_action is not None
                else None,
                predicted_bc_action=[float(x) for x in predicted_bc_action]
                if predicted_bc_action is not None
                else None,
                applied_action=[float(x) for x in applied_action],
                inference_latency_ms=float(inference_latency_ms)
                if inference_latency_ms is not None
                else None,
                fallback_triggered=fallback_reason is not None and fallback_reason != "LATCHED_FALLBACK",
                fallback_reason=fallback_reason,
            )
        )

    def get_events(self) -> list[BCControlEvent]:
        """Return chronological list of ENABLE / DISABLE / FALLBACK events."""
        return list(self._events)

    def get_records(self) -> list[BCControlStepRecord]:
        """Return 50 Hz control step records."""
        return list(self._records)

    def get_writer_counts(self) -> dict[str, int]:
        """Return per-500Hz-step actuator writer counts."""
        return dict(self._writer_counts)

    def summary(self) -> BCControlSummary:
        """Return aggregate control, fallback, saturation, and latency summary."""
        lats = sorted(self._latencies_ms)
        if lats:
            lat_mean = float(statistics.fmean(lats))
            lat_med = float(statistics.median(lats))
            p95_idx = min(len(lats) - 1, max(0, int(round(0.95 * (len(lats) - 1)))))
            lat_p95 = float(lats[p95_idx])
            lat_max = float(max(lats))
        else:
            lat_mean = lat_med = lat_p95 = lat_max = 0.0

        return BCControlSummary(
            bc_enabled_steps=int(self._writer_counts.get("bc_policy", 0)),
            teacher_steps=int(self._writer_counts.get("sine_wave_controller", 0)),
            recovery_steps=int(self._writer_counts.get("recovery_manager", 0)),
            enable_count=self._enable_count,
            disable_count=self._disable_count,
            fallback_count=self._fallback_count,
            saturation_count=self._saturation_count,
            latency_mean_ms=lat_mean,
            latency_median_ms=lat_med,
            latency_p95_ms=lat_p95,
            latency_max_ms=lat_max,
            event_count=len(self._events),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary and events for JSON reporting."""
        return {
            "config": asdict(self.config),
            "summary": asdict(self.summary()),
            "writer_counts_500hz": self.get_writer_counts(),
            "events": [asdict(e) for e in self._events],
        }
