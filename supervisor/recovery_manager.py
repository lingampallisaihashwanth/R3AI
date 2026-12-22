"""Safe-hold and stability-validated recovery manager for R3AI."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import logging
import math
from pathlib import Path

import mujoco

from r3ai.robot import ACTUATOR_NAMES, JOINT_LIMIT_RAD, JOINT_NAMES
from supervisor.divergence_monitor import DeviationEvent, DivergenceState

logger = logging.getLogger("r3ai.supervisor.recovery")


class RecoveryState(str, Enum):
    """Recovery supervisor state machine states."""

    NORMAL = "NORMAL"
    SAFE_HOLD = "SAFE_HOLD"
    VALIDATING = "VALIDATING"
    FAULT_LATCHED = "FAULT_LATCHED"


@dataclass(frozen=True)
class RecoveryConfig:
    """Configuration for safe-hold limits, stability checks, and recovery logging."""

    joint_names: tuple[str, ...] = JOINT_NAMES
    actuator_names: tuple[str, ...] = ACTUATOR_NAMES
    joint_limits: dict[str, tuple[float, float]] | None = None
    actuator_ctrl_limits: dict[str, tuple[float, float]] | None = None
    default_joint_limit_rad: float = JOINT_LIMIT_RAD
    default_ctrl_limit_rad: float = JOINT_LIMIT_RAD
    hold_limit_margin_rad: float = 0.05
    max_command_step_rad: float = 0.05
    max_hold_error_rad: float = 0.12
    max_stable_speed_rad_s: float = 0.15
    min_hold_duration_s: float = 0.50
    required_stable_samples: int = 20
    require_divergence_normal: bool = True
    max_observation_age_s: float = 0.15
    latch_critical_faults: bool = False
    max_critical_before_latch: int | None = None
    max_validation_failures_before_latch: int | None = None
    max_history: int = 2000
    max_events: int = 500
    log_file: str | Path | None = None

    def __post_init__(self) -> None:
        if not self.joint_names:
            raise ValueError("joint_names must not be empty")
        if len(self.actuator_names) != len(self.joint_names):
            raise ValueError("actuator_names must match joint_names length")
        if self.default_joint_limit_rad <= 0.0 or self.default_ctrl_limit_rad <= 0.0:
            raise ValueError("default limits must be positive")
        if self.hold_limit_margin_rad < 0.0:
            raise ValueError("hold_limit_margin_rad must be >= 0")
        if self.max_command_step_rad <= 0.0:
            raise ValueError("max_command_step_rad must be positive")
        if self.max_hold_error_rad <= 0.0 or self.max_stable_speed_rad_s <= 0.0:
            raise ValueError("stability thresholds must be positive")
        if self.min_hold_duration_s < 0.0:
            raise ValueError("min_hold_duration_s must be >= 0")
        if self.required_stable_samples < 1:
            raise ValueError("required_stable_samples must be >= 1")
        if self.max_observation_age_s < 0.0:
            raise ValueError("max_observation_age_s must be >= 0")
        if self.max_critical_before_latch is not None and self.max_critical_before_latch < 1:
            raise ValueError("max_critical_before_latch must be >= 1 when set")
        if (
            self.max_validation_failures_before_latch is not None
            and self.max_validation_failures_before_latch < 1
        ):
            raise ValueError("max_validation_failures_before_latch must be >= 1 when set")
        if self.max_history < 1 or self.max_events < 1:
            raise ValueError("max_history and max_events must be >= 1")

        if self.joint_limits is not None:
            for name in self.joint_names:
                if name not in self.joint_limits:
                    raise ValueError(f"Missing joint_limits entry for '{name}'")
                lo, hi = self.joint_limits[name]
                if lo >= hi:
                    raise ValueError(f"Invalid joint_limits for '{name}': {(lo, hi)}")

        if self.actuator_ctrl_limits is not None:
            for act_name in self.actuator_names:
                if act_name not in self.actuator_ctrl_limits:
                    raise ValueError(f"Missing actuator_ctrl_limits entry for '{act_name}'")
                lo, hi = self.actuator_ctrl_limits[act_name]
                if lo >= hi:
                    raise ValueError(f"Invalid actuator_ctrl_limits for '{act_name}': {(lo, hi)}")


@dataclass(frozen=True)
class StabilityStatus:
    """Result of evaluating robot stability during SAFE_HOLD / VALIDATING."""

    is_stable: bool
    finite_ok: bool
    within_joint_limits: bool
    hold_error_ok: bool
    speed_ok: bool
    divergence_ok: bool
    hold_duration_ok: bool
    freshness_ok: bool
    max_hold_error_rad: float
    max_speed_rad_s: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RecoveryReading:
    """Single-step snapshot of recovery manager state, commands, and stability."""

    sim_time: float
    wall_timestamp: str
    state: RecoveryState
    hold_targets: dict[str, float]
    bounded_commands: dict[str, float]
    stability: StabilityStatus | None
    stable_streak: int
    warning_events_received: int
    critical_events_received: int


@dataclass(frozen=True)
class RecoveryEvent:
    """Timestamped log entry emitted on recovery state transitions or critical triggers."""

    sim_time: float
    wall_timestamp: str
    previous_state: RecoveryState
    state: RecoveryState
    trigger: str
    message: str


@dataclass(frozen=True)
class ResetResult:
    """Outcome of an explicit operator/supervisor reset request from FAULT_LATCHED."""

    accepted: bool
    previous_state: RecoveryState
    state: RecoveryState
    reasons: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class RecoverySummary:
    """Aggregate recovery statistics across a run."""

    sample_count: int
    current_state: RecoveryState
    event_count: int
    safe_hold_entries: int
    recovery_completions: int
    validation_failures: int
    warning_events_received: int
    critical_events_received: int
    fault_latch_entries: int = 0
    reset_requests: int = 0
    reset_rejections: int = 0
    reset_acceptances: int = 0
    is_latched: bool = False


def _now_timestamp() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class RecoveryManager:
    """Supervises DivergenceMonitor events and manages SAFE_HOLD & validated recovery."""

    def __init__(self, config: RecoveryConfig | None = None) -> None:
        self.config = config or RecoveryConfig()
        self._state = RecoveryState.NORMAL
        self._joint_to_actuator = dict(
            zip(self.config.joint_names, self.config.actuator_names, strict=True)
        )

        self._hold_targets: dict[str, float] = {
            name: 0.0 for name in self.config.joint_names
        }
        self._last_commands: dict[str, float] = {
            name: 0.0 for name in self.config.joint_names
        }
        self._hold_entered_time: float | None = None
        self._last_obs_timestamp: float | None = None
        self._stable_streak: int = 0
        self._last_stability: StabilityStatus | None = None

        self._history: deque[RecoveryReading] = deque(maxlen=self.config.max_history)
        self._events: deque[RecoveryEvent] = deque(maxlen=self.config.max_events)
        self._sample_count: int = 0
        self._event_count: int = 0
        self._safe_hold_entries: int = 0
        self._recovery_completions: int = 0
        self._validation_failures: int = 0
        self._warning_events_received: int = 0
        self._critical_events_received: int = 0
        self._fault_latch_entries: int = 0
        self._reset_requests: int = 0
        self._reset_rejections: int = 0
        self._reset_acceptances: int = 0
        self._last_latch_reason: str | None = None
        self._last_reset_rejection_reasons: tuple[str, ...] = ()
        self._last_actual_positions: dict[str, float] | None = None
        self._last_actual_velocities: dict[str, float] | None = None
        self._last_divergence_state: DivergenceState = DivergenceState.NORMAL
        self._last_is_obs_fresh: bool = False

    @property
    def state(self) -> RecoveryState:
        """Current recovery state."""
        return self._state

    @property
    def is_latched(self) -> bool:
        """Return True while locked in FAULT_LATCHED awaiting explicit valid reset."""
        return self._state == RecoveryState.FAULT_LATCHED

    @property
    def is_holding(self) -> bool:
        """Return True whenever RecoveryManager owns actuator commands."""
        return self._state in (
            RecoveryState.SAFE_HOLD,
            RecoveryState.VALIDATING,
            RecoveryState.FAULT_LATCHED,
        )

    def joint_bounds(self, joint_name: str) -> tuple[float, float]:
        """Return configured (min, max) position limits for `joint_name`."""
        if self.config.joint_limits is not None:
            return self.config.joint_limits[joint_name]
        lim = self.config.default_joint_limit_rad
        return (-lim, lim)

    def actuator_bounds(
        self,
        joint_name: str,
        model: mujoco.MjModel | None = None,
    ) -> tuple[float, float]:
        """Return bounded actuator control range (intersecting MuJoCo ctrlrange if given)."""
        act_name = self._joint_to_actuator[joint_name]
        if self.config.actuator_ctrl_limits is not None:
            lo, hi = self.config.actuator_ctrl_limits[act_name]
        else:
            lim = self.config.default_ctrl_limit_rad
            lo, hi = -lim, lim

        if model is not None:
            act_model = model.actuator(act_name)
            if bool(act_model.ctrllimited[0]):
                mj_lo, mj_hi = float(act_model.ctrlrange[0]), float(act_model.ctrlrange[1])
                lo = max(lo, mj_lo)
                hi = min(hi, mj_hi)

        if lo > hi:
            mid = 0.5 * (lo + hi)
            return (mid, mid)
        return (lo, hi)

    def commanded_positions(self, sim_time: float | None = None) -> dict[str, float]:
        """Return active bounded hold commands (CommandSource protocol)."""
        del sim_time
        return dict(self._last_commands)

    def handle_divergence_event(
        self,
        event: DeviationEvent,
        actual_positions: Mapping[str, float] | None = None,
    ) -> None:
        """Process a WARNING or CRITICAL event emitted by DivergenceMonitor."""
        if event.state == DivergenceState.WARNING:
            self._warning_events_received += 1
            if self._state == RecoveryState.VALIDATING:
                self._stable_streak = 0
                next_st = (
                    RecoveryState.FAULT_LATCHED
                    if self._should_latch_critical()
                    else RecoveryState.SAFE_HOLD
                )
                if next_st == RecoveryState.FAULT_LATCHED:
                    self._fault_latch_entries += 1
                    self._last_latch_reason = f"WARNING during validation ({event.message})"
                self._transition(
                    sim_time=event.sim_time,
                    next_state=next_st,
                    trigger="DIVERGENCE_WARNING_DURING_VALIDATION",
                    detail=f"Validation interrupted by WARNING ({event.message})",
                )
            else:
                self._log_notice(
                    f"[{_now_timestamp()} | t={event.sim_time:6.2f}s] "
                    f"RecoveryManager observed WARNING in {self._state.value}: {event.message}"
                )
            return

        if event.state == DivergenceState.CRITICAL:
            self._critical_events_received += 1
            self._activate_safe_hold(
                sim_time=event.sim_time,
                actual_positions=actual_positions,
                trigger="CRITICAL_DIVERGENCE_EVENT",
                detail=f"Critical divergence triggered SAFE_HOLD ({event.message})",
            )

    def update(
        self,
        sim_time: float,
        actual_positions: Mapping[str, float],
        actual_velocities: Mapping[str, float],
        divergence_state: DivergenceState,
        divergence_events: Sequence[DeviationEvent] = (),
        observation_timestamp: float | None = None,
        is_observation_fresh: bool | None = None,
        reset_requested: bool = False,
    ) -> RecoveryReading:
        """Process divergence inputs, monitor stability, handle explicit resets, and update state."""
        sim_t = float(sim_time)
        obs_ts = float(sim_t if observation_timestamp is None else observation_timestamp)
        self._validate_mappings(actual_positions, actual_velocities)
        self._last_actual_positions = {k: float(actual_positions[k]) for k in self.config.joint_names}
        self._last_actual_velocities = {k: float(actual_velocities[k]) for k in self.config.joint_names}
        self._last_divergence_state = divergence_state

        obs_fresh = self._check_and_update_freshness(
            sim_time=sim_t,
            obs_timestamp=obs_ts,
            is_observation_fresh=is_observation_fresh,
        )
        self._last_is_obs_fresh = obs_fresh

        for event in divergence_events:
            self.handle_divergence_event(event, actual_positions=actual_positions)

        # Never ignore an active CRITICAL divergence state even if no new event was passed.
        if divergence_state == DivergenceState.CRITICAL:
            if self._state == RecoveryState.NORMAL:
                self._critical_events_received += 1
                self._activate_safe_hold(
                    sim_time=sim_t,
                    actual_positions=actual_positions,
                    trigger="CRITICAL_DIVERGENCE_STATE",
                    detail="Active CRITICAL divergence state forced SAFE_HOLD",
                )
            else:
                self._stable_streak = 0
                if self._state == RecoveryState.VALIDATING:
                    self._validation_failures += 1
                    next_st = (
                        RecoveryState.FAULT_LATCHED
                        if self._should_latch_critical()
                        else RecoveryState.SAFE_HOLD
                    )
                    if next_st == RecoveryState.FAULT_LATCHED:
                        self._fault_latch_entries += 1
                        self._last_latch_reason = "Active CRITICAL divergence during validation"
                    self._transition(
                        sim_time=sim_t,
                        next_state=next_st,
                        trigger="CRITICAL_DIVERGENCE_STATE",
                        detail="Validation aborted due to active CRITICAL divergence state",
                    )

        stability: StabilityStatus | None = None
        if self._state in (RecoveryState.SAFE_HOLD, RecoveryState.VALIDATING, RecoveryState.FAULT_LATCHED):
            stability = self._evaluate_stability(
                sim_time=sim_t,
                actual_positions=actual_positions,
                actual_velocities=actual_velocities,
                divergence_state=divergence_state,
                obs_timestamp=obs_ts,
                freshness_ok=obs_fresh,
            )
            self._last_stability = stability
            self._step_recovery_state(sim_t, stability)
        else:
            self._last_stability = None
            self._stable_streak = 0
            self._last_commands = {
                name: float(actual_positions[name])
                for name in self.config.joint_names
            }

        if reset_requested:
            self.request_reset(
                sim_time=sim_t,
                actual_positions=actual_positions,
                actual_velocities=actual_velocities,
                divergence_state=divergence_state,
                observation_timestamp=obs_ts,
                is_observation_fresh=obs_fresh,
            )

        commands = (
            self.compute_hold_commands()
            if self.is_holding
            else dict(self._last_commands)
        )

        reading = RecoveryReading(
            sim_time=sim_t,
            wall_timestamp=_now_timestamp(),
            state=self._state,
            hold_targets=dict(self._hold_targets),
            bounded_commands=commands,
            stability=stability,
            stable_streak=self._stable_streak,
            warning_events_received=self._warning_events_received,
            critical_events_received=self._critical_events_received,
        )
        self._history.append(reading)
        self._sample_count += 1
        return reading

    def compute_hold_commands(
        self,
        model: mujoco.MjModel | None = None,
    ) -> dict[str, float]:
        """Compute bounded, slew-rate-limited actuator commands for SAFE_HOLD/VALIDATING."""
        commands: dict[str, float] = {}
        max_step = self.config.max_command_step_rad

        for name in self.config.joint_names:
            j_lo, j_hi = self.joint_bounds(name)
            a_lo, a_hi = self.actuator_bounds(name, model=model)
            lo = max(j_lo, a_lo)
            hi = min(j_hi, a_hi)
            if lo > hi:
                lo, hi = a_lo, a_hi

            target = _clamp(self._hold_targets[name], lo, hi)
            prev = _clamp(self._last_commands.get(name, target), lo, hi)
            delta = _clamp(target - prev, -max_step, max_step)
            cmd = _clamp(prev + delta, lo, hi)
            commands[name] = cmd
            self._last_commands[name] = cmd

        return commands

    def apply_hold_commands(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> dict[str, float]:
        """Write bounded SAFE_HOLD actuator commands directly to MuJoCo."""
        commands = self.compute_hold_commands(model=model)
        for name, cmd in commands.items():
            act_name = self._joint_to_actuator[name]
            data.actuator(act_name).ctrl[0] = cmd
        return commands

    def _should_latch_critical(self) -> bool:
        if self.config.latch_critical_faults:
            return True
        if (
            self.config.max_critical_before_latch is not None
            and self._critical_events_received >= self.config.max_critical_before_latch
        ):
            return True
        if (
            self.config.max_validation_failures_before_latch is not None
            and self._validation_failures >= self.config.max_validation_failures_before_latch
        ):
            return True
        return False

    def latch_fault(
        self,
        *,
        sim_time: float,
        trigger: str = "MANUAL_LATCH",
        detail: str = "Explicit fault latch engaged",
        actual_positions: Mapping[str, float] | None = None,
    ) -> None:
        """Directly latch RecoveryManager into FAULT_LATCHED holding bounded targets."""
        sim_t = float(sim_time)
        self._stable_streak = 0
        self._hold_entered_time = sim_t
        if self._state == RecoveryState.NORMAL:
            pos_src = actual_positions if actual_positions is not None else self._last_actual_positions
            self._latch_hold_targets(pos_src)
            self._safe_hold_entries += 1
        self._last_latch_reason = detail
        if self._state != RecoveryState.FAULT_LATCHED:
            self._fault_latch_entries += 1
            self._transition(
                sim_time=sim_t,
                next_state=RecoveryState.FAULT_LATCHED,
                trigger=trigger,
                detail=detail,
            )
        else:
            self._record_event(
                sim_time=sim_t,
                previous_state=RecoveryState.FAULT_LATCHED,
                next_state=RecoveryState.FAULT_LATCHED,
                trigger=trigger,
                detail=detail,
            )

    def _activate_safe_hold(
        self,
        sim_time: float,
        actual_positions: Mapping[str, float] | None,
        trigger: str,
        detail: str,
    ) -> None:
        self._stable_streak = 0
        latch_now = self._should_latch_critical()
        if self._state == RecoveryState.FAULT_LATCHED:
            self._hold_entered_time = float(sim_time)
            self._record_event(
                sim_time=float(sim_time),
                previous_state=RecoveryState.FAULT_LATCHED,
                next_state=RecoveryState.FAULT_LATCHED,
                trigger=trigger,
                detail=detail,
            )
            return

        if latch_now:
            if self._state == RecoveryState.NORMAL:
                self._latch_hold_targets(actual_positions)
                self._safe_hold_entries += 1
            self._hold_entered_time = float(sim_time)
            self._fault_latch_entries += 1
            self._last_latch_reason = detail
            self._transition(
                sim_time=float(sim_time),
                next_state=RecoveryState.FAULT_LATCHED,
                trigger=trigger,
                detail=f"{detail} (latched; explicit reset required)",
            )
            return

        if self._state == RecoveryState.NORMAL:
            self._hold_entered_time = float(sim_time)
            self._latch_hold_targets(actual_positions)
            self._safe_hold_entries += 1
            self._transition(
                sim_time=float(sim_time),
                next_state=RecoveryState.SAFE_HOLD,
                trigger=trigger,
                detail=detail,
            )
        elif self._state == RecoveryState.VALIDATING:
            self._validation_failures += 1
            self._transition(
                sim_time=float(sim_time),
                next_state=RecoveryState.SAFE_HOLD,
                trigger=trigger,
                detail=detail,
            )
        else:
            # Already in SAFE_HOLD: reset hold timer/streak, never ignore repeated CRITICAL.
            self._hold_entered_time = float(sim_time)
            self._record_event(
                sim_time=float(sim_time),
                previous_state=RecoveryState.SAFE_HOLD,
                next_state=RecoveryState.SAFE_HOLD,
                trigger=trigger,
                detail=detail,
            )

    def request_reset(
        self,
        *,
        sim_time: float,
        actual_positions: Mapping[str, float] | None = None,
        actual_velocities: Mapping[str, float] | None = None,
        divergence_state: DivergenceState | None = None,
        observation_timestamp: float | None = None,
        is_observation_fresh: bool | None = None,
    ) -> ResetResult:
        """Process an explicit reset event; reject while stale, unstable, or faulted."""
        sim_t = float(sim_time)
        self._reset_requests += 1
        prev = self._state

        if self._state != RecoveryState.FAULT_LATCHED:
            msg = f"Reset ignored: manager is in {self._state.value}, not FAULT_LATCHED"
            return ResetResult(
                accepted=False,
                previous_state=prev,
                state=self._state,
                reasons=("not in FAULT_LATCHED state",),
                message=msg,
            )

        pos = actual_positions if actual_positions is not None else self._last_actual_positions
        vel = actual_velocities if actual_velocities is not None else self._last_actual_velocities
        div_st = divergence_state if divergence_state is not None else self._last_divergence_state
        obs_ts = (
            float(observation_timestamp)
            if observation_timestamp is not None
            else (float(self._last_obs_timestamp) if self._last_obs_timestamp is not None else math.nan)
        )
        fresh_flag = is_observation_fresh if observation_timestamp is not None else self._last_is_obs_fresh

        if pos is None or vel is None:
            reasons = ("missing robot state telemetry for reset verification",)
            self._reset_rejections += 1
            self._last_reset_rejection_reasons = reasons
            msg = f"Reset rejected in FAULT_LATCHED: {'; '.join(reasons)}"
            self._record_event(
                sim_time=sim_t,
                previous_state=RecoveryState.FAULT_LATCHED,
                next_state=RecoveryState.FAULT_LATCHED,
                trigger="RESET_REJECTED",
                detail=msg,
            )
            return ResetResult(False, prev, self._state, reasons, msg)

        self._validate_mappings(pos, vel)
        freshness_ok = self._check_and_update_freshness(
            sim_time=sim_t,
            obs_timestamp=obs_ts,
            is_observation_fresh=fresh_flag,
        )
        stability = self._evaluate_stability(
            sim_time=sim_t,
            actual_positions=pos,
            actual_velocities=vel,
            divergence_state=div_st,
            obs_timestamp=obs_ts,
            freshness_ok=freshness_ok,
        )
        self._last_stability = stability

        if not stability.is_stable:
            reasons = stability.reasons or ("reset safety checks failed",)
            self._reset_rejections += 1
            self._last_reset_rejection_reasons = reasons
            msg = f"Reset rejected: {'; '.join(reasons)}"
            self._record_event(
                sim_time=sim_t,
                previous_state=RecoveryState.FAULT_LATCHED,
                next_state=RecoveryState.FAULT_LATCHED,
                trigger="RESET_REJECTED",
                detail=msg,
            )
            return ResetResult(False, prev, self._state, reasons, msg)

        self._reset_acceptances += 1
        self._last_reset_rejection_reasons = ()
        if self._stable_streak >= self.config.required_stable_samples:
            self._recovery_completions += 1
            msg = (
                f"Explicit reset accepted after {self._stable_streak} stable samples; "
                "returning to NORMAL"
            )
            self._transition(
                sim_time=sim_t,
                next_state=RecoveryState.NORMAL,
                trigger="EXPLICIT_RESET",
                detail=msg,
            )
            return ResetResult(True, prev, self._state, (), msg)

        self._stable_streak = max(1, self._stable_streak)
        msg = "Explicit reset accepted; entering VALIDATING stability verification"
        self._transition(
            sim_time=sim_t,
            next_state=RecoveryState.VALIDATING,
            trigger="EXPLICIT_RESET_VALIDATING",
            detail=msg,
        )
        return ResetResult(True, prev, self._state, (), msg)

    def _latch_hold_targets(self, actual_positions: Mapping[str, float] | None) -> None:
        for name in self.config.joint_names:
            j_lo, j_hi = self.joint_bounds(name)
            a_lo, a_hi = self.actuator_bounds(name)
            lo = max(j_lo, a_lo)
            hi = min(j_hi, a_hi)
            if lo > hi:
                lo, hi = a_lo, a_hi

            margin = min(self.config.hold_limit_margin_rad, 0.25 * (hi - lo))
            hold_lo = lo + margin
            hold_hi = hi - margin

            raw = (
                float(actual_positions[name])
                if actual_positions is not None and name in actual_positions
                else self._last_commands.get(name, 0.0)
            )
            safe_val = _clamp(raw if math.isfinite(raw) else 0.0, hold_lo, hold_hi)
            self._hold_targets[name] = safe_val
            self._last_commands[name] = _clamp(safe_val, lo, hi)

    def _check_and_update_freshness(
        self,
        sim_time: float,
        obs_timestamp: float,
        is_observation_fresh: bool | None,
    ) -> bool:
        if not math.isfinite(obs_timestamp):
            return False
        age_ok = (sim_time - obs_timestamp) <= self.config.max_observation_age_s and (
            obs_timestamp <= sim_time + 1e-9
        )
        order_ok = (
            self._last_obs_timestamp is None
            or obs_timestamp >= self._last_obs_timestamp - 1e-9
        )
        if self._last_obs_timestamp is None or obs_timestamp > self._last_obs_timestamp:
            self._last_obs_timestamp = obs_timestamp
        monitor_ok = True if is_observation_fresh is None else bool(is_observation_fresh)
        return age_ok and order_ok and monitor_ok

    def _evaluate_stability(
        self,
        sim_time: float,
        actual_positions: Mapping[str, float],
        actual_velocities: Mapping[str, float],
        divergence_state: DivergenceState,
        obs_timestamp: float,
        freshness_ok: bool,
    ) -> StabilityStatus:
        cfg = self.config
        finite_ok = True
        within_joint_limits = True
        hold_error_ok = True
        speed_ok = True
        max_hold_error = 0.0
        max_speed = 0.0
        reasons: list[str] = []

        for name in cfg.joint_names:
            pos = float(actual_positions[name])
            vel = float(actual_velocities[name])

            if not (math.isfinite(pos) and math.isfinite(vel)):
                finite_ok = False
                max_hold_error = math.inf
                max_speed = math.inf
                reasons.append(f"non-finite state on '{name}'")
                continue

            j_lo, j_hi = self.joint_bounds(name)
            if pos < j_lo or pos > j_hi:
                within_joint_limits = False
                reasons.append(f"'{name}' pos {pos:+.3f} outside [{j_lo:+.3f}, {j_hi:+.3f}]")

            hold_err = abs(self._hold_targets[name] - pos)
            max_hold_error = max(max_hold_error, hold_err)
            if hold_err > cfg.max_hold_error_rad:
                hold_error_ok = False
                reasons.append(
                    f"'{name}' hold_err {hold_err:.3f} > {cfg.max_hold_error_rad:.3f} rad"
                )

            speed = abs(vel)
            max_speed = max(max_speed, speed)
            if speed > cfg.max_stable_speed_rad_s:
                speed_ok = False
                reasons.append(
                    f"'{name}' speed {speed:.3f} > {cfg.max_stable_speed_rad_s:.3f} rad/s"
                )

        divergence_ok = (
            divergence_state == DivergenceState.NORMAL
            if cfg.require_divergence_normal
            else divergence_state != DivergenceState.CRITICAL
        )
        if not divergence_ok:
            reasons.append(f"divergence_state is {divergence_state.value}")

        entered_t = sim_time if self._hold_entered_time is None else self._hold_entered_time
        hold_duration_ok = (sim_time - entered_t) >= cfg.min_hold_duration_s
        if not hold_duration_ok:
            reasons.append(
                f"hold_elapsed {sim_time - entered_t:.2f}s < {cfg.min_hold_duration_s:.2f}s"
            )

        if not freshness_ok:
            reasons.append(f"stale or out-of-order observation (obs_t={obs_timestamp:.3f}s, sim_t={sim_time:.3f}s)")

        is_stable = (
            finite_ok
            and within_joint_limits
            and hold_error_ok
            and speed_ok
            and divergence_ok
            and hold_duration_ok
            and freshness_ok
        )
        return StabilityStatus(
            is_stable=is_stable,
            finite_ok=finite_ok,
            within_joint_limits=within_joint_limits,
            hold_error_ok=hold_error_ok,
            speed_ok=speed_ok,
            divergence_ok=divergence_ok,
            hold_duration_ok=hold_duration_ok,
            freshness_ok=freshness_ok,
            max_hold_error_rad=max_hold_error,
            max_speed_rad_s=max_speed,
            reasons=tuple(reasons),
        )

    def _step_recovery_state(self, sim_time: float, stability: StabilityStatus) -> None:
        if self._state == RecoveryState.FAULT_LATCHED:
            # Latched faults NEVER clear automatically; track stable streak for reset eligibility only.
            self._stable_streak = (self._stable_streak + 1) if stability.is_stable else 0
            return

        if self._state == RecoveryState.SAFE_HOLD:
            if stability.is_stable:
                self._stable_streak = 1
                if self._stable_streak >= self.config.required_stable_samples:
                    self._recovery_completions += 1
                    self._transition(
                        sim_time=sim_time,
                        next_state=RecoveryState.NORMAL,
                        trigger="STABILITY_VALIDATED",
                        detail="Stability checks passed; returning to NORMAL",
                    )
                else:
                    self._transition(
                        sim_time=sim_time,
                        next_state=RecoveryState.VALIDATING,
                        trigger="STABILITY_ENTRY",
                        detail="Robot stabilized in SAFE_HOLD; validating stability window",
                    )
            else:
                self._stable_streak = 0
            return

        if self._state == RecoveryState.VALIDATING:
            if not stability.is_stable:
                self._stable_streak = 0
                self._validation_failures += 1
                reason_text = "; ".join(stability.reasons) or "stability check failed"
                if self._should_latch_critical():
                    self._fault_latch_entries += 1
                    self._last_latch_reason = reason_text
                    self._transition(
                        sim_time=sim_time,
                        next_state=RecoveryState.FAULT_LATCHED,
                        trigger="UNSTABLE_DURING_VALIDATION",
                        detail=f"Stability check failed ({reason_text}); latching FAULT_LATCHED",
                    )
                else:
                    self._transition(
                        sim_time=sim_time,
                        next_state=RecoveryState.SAFE_HOLD,
                        trigger="UNSTABLE_DURING_VALIDATION",
                        detail=f"Stability check failed ({reason_text}); returning to SAFE_HOLD",
                    )
                return

            self._stable_streak += 1
            if self._stable_streak >= self.config.required_stable_samples:
                self._recovery_completions += 1
                self._transition(
                    sim_time=sim_time,
                    next_state=RecoveryState.NORMAL,
                    trigger="STABILITY_VALIDATED",
                    detail=(
                        f"Passed {self._stable_streak} consecutive stability checks; "
                        "returning to NORMAL"
                    ),
                )

    def _transition(
        self,
        sim_time: float,
        next_state: RecoveryState,
        trigger: str,
        detail: str,
    ) -> None:
        prev_state = self._state
        self._state = next_state
        self._record_event(
            sim_time=sim_time,
            previous_state=prev_state,
            next_state=next_state,
            trigger=trigger,
            detail=detail,
        )

    def _record_event(
        self,
        sim_time: float,
        previous_state: RecoveryState,
        next_state: RecoveryState,
        trigger: str,
        detail: str,
    ) -> None:
        wall_ts = _now_timestamp()
        targets_str = ", ".join(
            f"{name}={self._hold_targets[name]:+.3f} rad"
            for name in self.config.joint_names
        )
        message = (
            f"[{wall_ts} | t={sim_time:6.2f}s] "
            f"Recovery {previous_state.value} -> {next_state.value} "
            f"[{trigger}]: {detail} (hold_targets: {targets_str})"
        )
        event = RecoveryEvent(
            sim_time=sim_time,
            wall_timestamp=wall_ts,
            previous_state=previous_state,
            state=next_state,
            trigger=trigger,
            message=message,
        )
        self._events.append(event)
        self._event_count += 1

        if next_state in (RecoveryState.SAFE_HOLD, RecoveryState.FAULT_LATCHED):
            logger.warning(message)
        else:
            logger.info(message)

        self._append_log_file(message)

    def _log_notice(self, message: str) -> None:
        logger.warning(message)
        self._append_log_file(message)

    def _append_log_file(self, message: str) -> None:
        if self.config.log_file is not None:
            log_path = Path(self.config.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{message}\n")

    def _validate_mappings(
        self,
        actual_positions: Mapping[str, float],
        actual_velocities: Mapping[str, float],
    ) -> None:
        for name in self.config.joint_names:
            if name not in actual_positions:
                raise KeyError(f"Missing actual position for joint '{name}'")
            if name not in actual_velocities:
                raise KeyError(f"Missing actual velocity for joint '{name}'")

    def latest(self) -> RecoveryReading | None:
        """Return the latest RecoveryReading, or None if not yet updated."""
        return self._history[-1] if self._history else None

    def get_history(self) -> list[RecoveryReading]:
        """Return a copy of the buffered recovery history."""
        return list(self._history)

    def get_events(self) -> list[RecoveryEvent]:
        """Return a copy of timestamped recovery transition events."""
        return list(self._events)

    def summary(self) -> RecoverySummary:
        """Return aggregate recovery statistics."""
        return RecoverySummary(
            sample_count=self._sample_count,
            current_state=self._state,
            event_count=self._event_count,
            safe_hold_entries=self._safe_hold_entries,
            recovery_completions=self._recovery_completions,
            validation_failures=self._validation_failures,
            warning_events_received=self._warning_events_received,
            critical_events_received=self._critical_events_received,
            fault_latch_entries=self._fault_latch_entries,
            reset_requests=self._reset_requests,
            reset_rejections=self._reset_rejections,
            reset_acceptances=self._reset_acceptances,
            is_latched=self.is_latched,
        )

    def format_reading(self, reading: RecoveryReading) -> str:
        """Format a concise recovery status snippet for telemetry."""
        if reading.state == RecoveryState.NORMAL:
            return "rec=NORMAL"
        return (
            f"rec={reading.state.value} "
            f"(stable={reading.stable_streak}/{self.config.required_stable_samples})"
        )
