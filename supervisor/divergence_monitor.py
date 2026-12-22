"""Tracking divergence monitor with noise filtering, freshness checks, and metrics."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import logging
import math
from pathlib import Path
from typing import Protocol

import mujoco

from r3ai.robot import JOINT_NAMES

logger = logging.getLogger("r3ai.supervisor.divergence")


class CommandSource(Protocol):
    """Protocol for controllers exposing commanded joint positions."""

    def commanded_positions(self, sim_time: float | None = None) -> dict[str, float]:
        """Return commanded joint positions (in radians) keyed by joint name."""


class DivergenceState(str, Enum):
    """Overall divergence status levels."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class DivergenceConfig:
    """Thresholds, persistence counts, noise filter, and freshness configuration."""

    warning_threshold_rad: float = 0.12
    critical_threshold_rad: float = 0.32
    consecutive_warning_samples: int = 5
    consecutive_critical_samples: int = 5
    consecutive_recovery_samples: int = 3
    error_filter_window: int = 5
    max_observation_age_s: float = 0.15
    joint_names: tuple[str, ...] = JOINT_NAMES
    max_history: int = 2000
    max_events: int = 500
    log_file: str | Path | None = None

    def __post_init__(self) -> None:
        if self.warning_threshold_rad <= 0.0:
            raise ValueError("warning_threshold_rad must be positive")
        if self.critical_threshold_rad <= self.warning_threshold_rad:
            raise ValueError("critical_threshold_rad must exceed warning_threshold_rad")
        if self.consecutive_warning_samples < 1:
            raise ValueError("consecutive_warning_samples must be >= 1")
        if self.consecutive_critical_samples < 1:
            raise ValueError("consecutive_critical_samples must be >= 1")
        if self.consecutive_recovery_samples < 1:
            raise ValueError("consecutive_recovery_samples must be >= 1")
        if self.error_filter_window < 1:
            raise ValueError("error_filter_window must be >= 1")
        if self.max_observation_age_s < 0.0:
            raise ValueError("max_observation_age_s must be >= 0")
        if not self.joint_names:
            raise ValueError("joint_names must not be empty")
        if self.max_history < 1 or self.max_events < 1:
            raise ValueError("max_history and max_events must be >= 1")


@dataclass(frozen=True)
class DivergenceReading:
    """Single-step tracking error evaluation, freshness check, and divergence state."""

    sim_time: float
    wall_timestamp: str
    observation_timestamp: float
    observation_age_s: float
    is_observation_fresh: bool
    is_stale: bool
    is_out_of_order: bool
    commanded_positions: dict[str, float]
    actual_positions: dict[str, float]
    tracking_errors: dict[str, float]
    abs_errors: dict[str, float]
    filtered_abs_errors: dict[str, float]
    max_abs_error: float
    state: DivergenceState
    warning_streaks: dict[str, int]
    critical_streaks: dict[str, int]
    recovery_streak: int


@dataclass(frozen=True)
class DeviationEvent:
    """Timestamped log entry emitted whenever divergence state changes."""

    sim_time: float
    wall_timestamp: str
    previous_state: DivergenceState
    state: DivergenceState
    max_abs_error: float
    abs_errors: dict[str, float]
    affected_joints: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class DivergenceSummary:
    """Aggregate summary of divergence monitoring and tracking accuracy over a run."""

    sample_count: int
    current_state: DivergenceState
    peak_errors: dict[str, float]
    mean_abs_errors: dict[str, float]
    rms_errors: dict[str, float]
    event_count: int
    warning_transitions: int
    critical_transitions: int
    recovery_transitions: int
    stale_observation_count: int
    out_of_order_observation_count: int


def _now_timestamp() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


class DivergenceMonitor:
    """Detects sustained tracking deviations, noise-filtered errors, and stale observations."""

    def __init__(self, config: DivergenceConfig | None = None) -> None:
        self.config = config or DivergenceConfig()
        self._state = DivergenceState.NORMAL
        self._history: deque[DivergenceReading] = deque(maxlen=self.config.max_history)
        self._events: deque[DeviationEvent] = deque(maxlen=self.config.max_events)

        self._warning_streaks: dict[str, int] = {
            name: 0 for name in self.config.joint_names
        }
        self._critical_streaks: dict[str, int] = {
            name: 0 for name in self.config.joint_names
        }
        self._error_windows: dict[str, deque[float]] = {
            name: deque(maxlen=self.config.error_filter_window)
            for name in self.config.joint_names
        }
        self._peak_errors: dict[str, float] = {
            name: 0.0 for name in self.config.joint_names
        }
        self._sum_abs_errors: dict[str, float] = {
            name: 0.0 for name in self.config.joint_names
        }
        self._sum_sq_errors: dict[str, float] = {
            name: 0.0 for name in self.config.joint_names
        }
        self._finite_sample_counts: dict[str, int] = {
            name: 0 for name in self.config.joint_names
        }

        self._last_obs_timestamp: float | None = None
        self._freshness_fault_streak: int = 0
        self._freshness_window: deque[bool] = deque(
            maxlen=max(10, self.config.consecutive_critical_samples * 2)
        )
        self._stale_observation_count: int = 0
        self._out_of_order_observation_count: int = 0

        self._recovery_streak: int = 0
        self._non_critical_streak: int = 0
        self._sample_count: int = 0
        self._event_count: int = 0
        self._warning_transitions: int = 0
        self._critical_transitions: int = 0
        self._recovery_transitions: int = 0

    @property
    def state(self) -> DivergenceState:
        """Current divergence classification state."""
        return self._state

    def update(
        self,
        sim_time: float,
        commanded_positions: Mapping[str, float],
        actual_positions: Mapping[str, float],
        observation_timestamp: float | None = None,
    ) -> DivergenceReading:
        """Compare commanded vs actual positions, check freshness, and update state."""
        cfg = self.config
        sim_t = float(sim_time)
        obs_ts = float(sim_t if observation_timestamp is None else observation_timestamp)

        is_stale, is_out_of_order, obs_age = self._evaluate_freshness(sim_t, obs_ts)
        is_observation_fresh = not (is_stale or is_out_of_order)

        cmd_copy: dict[str, float] = {}
        act_copy: dict[str, float] = {}
        tracking_errors: dict[str, float] = {}
        abs_errors: dict[str, float] = {}
        filtered_abs_errors: dict[str, float] = {}

        any_raw_above_warning = False
        any_filtered_critical = False
        max_abs_error = 0.0

        for name in cfg.joint_names:
            if name not in commanded_positions:
                raise KeyError(f"Missing commanded position for joint '{name}'")
            if name not in actual_positions:
                raise KeyError(f"Missing actual position for joint '{name}'")

            cmd = float(commanded_positions[name])
            act = float(actual_positions[name])
            cmd_copy[name] = cmd
            act_copy[name] = act

            if not (math.isfinite(cmd) and math.isfinite(act)):
                err = math.nan
                abs_err = math.inf
                filt_abs = math.inf
                any_raw_above_warning = True
                any_filtered_critical = True
                self._critical_streaks[name] += 1
                self._warning_streaks[name] += 1
                self._peak_errors[name] = math.inf
                max_abs_error = math.inf
                self._error_windows[name].clear()
            else:
                err = cmd - act
                abs_err = abs(err)
                self._peak_errors[name] = max(self._peak_errors[name], abs_err)
                self._sum_abs_errors[name] += abs_err
                self._sum_sq_errors[name] += err * err
                self._finite_sample_counts[name] += 1
                max_abs_error = max(max_abs_error, abs_err)

                if abs_err >= cfg.warning_threshold_rad:
                    any_raw_above_warning = True

                win = self._error_windows[name]
                win.append(err)
                filt_abs = abs(sum(win) / len(win))

                if abs_err >= cfg.critical_threshold_rad and filt_abs >= cfg.critical_threshold_rad:
                    any_filtered_critical = True
                    self._critical_streaks[name] += 1
                    self._warning_streaks[name] += 1
                elif abs_err >= cfg.warning_threshold_rad and filt_abs >= cfg.warning_threshold_rad:
                    self._critical_streaks[name] = 0
                    self._warning_streaks[name] += 1
                else:
                    self._critical_streaks[name] = 0
                    self._warning_streaks[name] = 0

            tracking_errors[name] = err
            abs_errors[name] = abs_err
            filtered_abs_errors[name] = filt_abs

        self._freshness_window.append(not is_observation_fresh)
        if not is_observation_fresh:
            self._freshness_fault_streak += 1
            self._recovery_streak = 0
            self._non_critical_streak = 0
        else:
            self._freshness_fault_streak = 0
            if any_raw_above_warning:
                self._recovery_streak = 0
            else:
                self._recovery_streak += 1

            if any_filtered_critical:
                self._non_critical_streak = 0
            else:
                self._non_critical_streak += 1

        prev_state = self._state
        next_state = self._compute_next_state(
            current_state=prev_state,
            any_raw_above_warning=any_raw_above_warning,
            is_observation_fresh=is_observation_fresh,
        )
        wall_ts = _now_timestamp()

        self._state = next_state
        self._sample_count += 1

        if next_state == DivergenceState.NORMAL and prev_state != DivergenceState.NORMAL:
            self._freshness_window.clear()

        if next_state != prev_state:
            self._record_transition(
                sim_time=sim_t,
                wall_timestamp=wall_ts,
                previous_state=prev_state,
                next_state=next_state,
                max_abs_error=max_abs_error,
                abs_errors=filtered_abs_errors,
                is_stale=is_stale,
                is_out_of_order=is_out_of_order,
                observation_age_s=obs_age,
            )

        reading = DivergenceReading(
            sim_time=sim_t,
            wall_timestamp=wall_ts,
            observation_timestamp=obs_ts,
            observation_age_s=obs_age,
            is_observation_fresh=is_observation_fresh,
            is_stale=is_stale,
            is_out_of_order=is_out_of_order,
            commanded_positions=cmd_copy,
            actual_positions=act_copy,
            tracking_errors=tracking_errors,
            abs_errors=abs_errors,
            filtered_abs_errors=filtered_abs_errors,
            max_abs_error=max_abs_error,
            state=next_state,
            warning_streaks=dict(self._warning_streaks),
            critical_streaks=dict(self._critical_streaks),
            recovery_streak=self._recovery_streak,
        )
        self._history.append(reading)
        return reading

    def evaluate_step(
        self,
        controller: CommandSource,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        observation_timestamp: float | None = None,
    ) -> DivergenceReading:
        """Read commanded positions from controller and actual positions from MuJoCo."""
        del model
        sim_time = float(data.time)
        commanded = controller.commanded_positions(sim_time)
        actual = {
            name: float(data.joint(name).qpos[0])
            for name in self.config.joint_names
        }
        return self.update(
            sim_time=sim_time,
            commanded_positions=commanded,
            actual_positions=actual,
            observation_timestamp=observation_timestamp,
        )

    def _evaluate_freshness(
        self,
        sim_time: float,
        obs_timestamp: float,
    ) -> tuple[bool, bool, float]:
        if not math.isfinite(obs_timestamp):
            self._stale_observation_count += 1
            return True, False, math.inf

        obs_age = sim_time - obs_timestamp
        is_stale = (
            obs_age > self.config.max_observation_age_s
            or obs_timestamp > sim_time + 1e-9
        )
        is_out_of_order = (
            self._last_obs_timestamp is not None
            and obs_timestamp < self._last_obs_timestamp - 1e-9
        )

        if self._last_obs_timestamp is None or obs_timestamp > self._last_obs_timestamp:
            self._last_obs_timestamp = obs_timestamp

        if is_stale:
            self._stale_observation_count += 1
        if is_out_of_order:
            self._out_of_order_observation_count += 1

        return is_stale, is_out_of_order, obs_age

    def _compute_next_state(
        self,
        current_state: DivergenceState,
        any_raw_above_warning: bool,
        is_observation_fresh: bool,
    ) -> DivergenceState:
        cfg = self.config
        max_crit_streak = max(self._critical_streaks.values())
        max_warn_streak = max(self._warning_streaks.values())

        window_bad_count = sum(1 for bad in self._freshness_window if bad)
        freshness_critical = (not is_observation_fresh) and (
            self._freshness_fault_streak >= cfg.consecutive_critical_samples
            or window_bad_count >= cfg.consecutive_critical_samples
        )
        freshness_warning = (not is_observation_fresh) and (
            self._freshness_fault_streak >= cfg.consecutive_warning_samples
            or window_bad_count >= cfg.consecutive_warning_samples
        )

        if current_state == DivergenceState.CRITICAL:
            if (
                is_observation_fresh
                and not any_raw_above_warning
                and self._recovery_streak >= cfg.consecutive_recovery_samples
            ):
                return DivergenceState.NORMAL
            if (
                is_observation_fresh
                and self._non_critical_streak >= cfg.consecutive_recovery_samples
                and max_warn_streak >= cfg.consecutive_warning_samples
            ):
                return DivergenceState.WARNING
            return DivergenceState.CRITICAL

        if max_crit_streak >= cfg.consecutive_critical_samples or freshness_critical:
            return DivergenceState.CRITICAL
        if max_warn_streak >= cfg.consecutive_warning_samples or freshness_warning:
            return DivergenceState.WARNING
        if current_state == DivergenceState.WARNING:
            if (
                is_observation_fresh
                and not any_raw_above_warning
                and self._recovery_streak >= cfg.consecutive_recovery_samples
            ):
                return DivergenceState.NORMAL
            return DivergenceState.WARNING
        return DivergenceState.NORMAL

    def _record_transition(
        self,
        sim_time: float,
        wall_timestamp: str,
        previous_state: DivergenceState,
        next_state: DivergenceState,
        max_abs_error: float,
        abs_errors: dict[str, float],
        is_stale: bool,
        is_out_of_order: bool,
        observation_age_s: float,
    ) -> None:
        cfg = self.config
        if next_state == DivergenceState.CRITICAL:
            threshold = cfg.critical_threshold_rad
            self._critical_transitions += 1
        elif next_state == DivergenceState.WARNING:
            threshold = cfg.warning_threshold_rad
            self._warning_transitions += 1
        else:
            threshold = cfg.warning_threshold_rad
            self._recovery_transitions += 1

        if next_state == DivergenceState.NORMAL:
            affected = tuple(
                name for name in cfg.joint_names if abs_errors[name] < threshold
            )
            message = (
                f"[{wall_timestamp} | t={sim_time:6.2f}s] "
                f"Divergence recovered {previous_state.value} -> NORMAL "
                f"(max_err={max_abs_error:.3f} rad)"
            )
        else:
            affected = tuple(
                name
                for name in cfg.joint_names
                if not math.isfinite(abs_errors[name]) or abs_errors[name] >= threshold
            )
            joint_detail = ", ".join(
                f"{name}={abs_errors[name]:.3f} rad" for name in affected
            )
            fault_tags: list[str] = []
            if is_stale:
                fault_tags.append(f"STALE_OBSERVATION age={observation_age_s:.3f}s")
            if is_out_of_order:
                fault_tags.append("OUT_OF_ORDER_OBSERVATION")
            detail_parts = []
            if joint_detail:
                detail_parts.append(f"{joint_detail} (threshold={threshold:.3f} rad)")
            if fault_tags:
                detail_parts.append("; ".join(fault_tags))
            detail_str = " | ".join(detail_parts) if detail_parts else f"max_err={max_abs_error:.3f} rad"
            message = (
                f"[{wall_timestamp} | t={sim_time:6.2f}s] "
                f"Divergence detected {previous_state.value} -> {next_state.value}: "
                f"{detail_str}"
            )

        event = DeviationEvent(
            sim_time=sim_time,
            wall_timestamp=wall_timestamp,
            previous_state=previous_state,
            state=next_state,
            max_abs_error=max_abs_error,
            abs_errors=dict(abs_errors),
            affected_joints=affected,
            message=message,
        )
        self._events.append(event)
        self._event_count += 1

        if next_state == DivergenceState.CRITICAL:
            logger.error(message)
        elif next_state == DivergenceState.WARNING:
            logger.warning(message)
        else:
            logger.info(message)

        if cfg.log_file is not None:
            log_path = Path(cfg.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{message}\n")

    def latest(self) -> DivergenceReading | None:
        """Return the most recent DivergenceReading, or None if no samples recorded."""
        return self._history[-1] if self._history else None

    def get_history(self) -> list[DivergenceReading]:
        """Return a copy of the buffered divergence readings."""
        return list(self._history)

    def get_events(self) -> list[DeviationEvent]:
        """Return a copy of timestamped state-transition / deviation events."""
        return list(self._events)

    def summary(self) -> DivergenceSummary:
        """Return aggregate divergence statistics and tracking accuracy metrics."""
        mean_abs_errors: dict[str, float] = {}
        rms_errors: dict[str, float] = {}
        for name in self.config.joint_names:
            n = self._finite_sample_counts[name]
            if n > 0:
                mean_abs_errors[name] = self._sum_abs_errors[name] / n
                rms_errors[name] = math.sqrt(self._sum_sq_errors[name] / n)
            else:
                mean_abs_errors[name] = 0.0
                rms_errors[name] = 0.0

        return DivergenceSummary(
            sample_count=self._sample_count,
            current_state=self._state,
            peak_errors=dict(self._peak_errors),
            mean_abs_errors=mean_abs_errors,
            rms_errors=rms_errors,
            event_count=self._event_count,
            warning_transitions=self._warning_transitions,
            critical_transitions=self._critical_transitions,
            recovery_transitions=self._recovery_transitions,
            stale_observation_count=self._stale_observation_count,
            out_of_order_observation_count=self._out_of_order_observation_count,
        )

    def format_reading(self, reading: DivergenceReading) -> str:
        """Format a divergence reading into a concise telemetry string."""
        sh_err = reading.tracking_errors.get("shoulder", 0.0)
        el_err = reading.tracking_errors.get("elbow", 0.0)
        fresh_tag = "" if reading.is_observation_fresh else ", STALE"
        return (
            f"div={reading.state.value} "
            f"(err: shoulder={sh_err:+.3f} rad, elbow={el_err:+.3f} rad, "
            f"max={reading.max_abs_error:.3f} rad{fresh_tag})"
        )
