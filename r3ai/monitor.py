"""Basic passive state monitoring system for Milestone 1 telemetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from r3ai.robot import JOINT_LIMIT_RAD, JOINT_NAMES
from r3ai.state import RobotState


@dataclass(frozen=True)
class MonitorAlert:
    """Informational alert raised when a monitored signal crosses a basic threshold."""

    sim_time: float
    code: str
    message: str


@dataclass(frozen=True)
class MonitorSummary:
    """Aggregate telemetry summary across monitored samples."""

    sample_count: int
    start_time: float
    latest_time: float
    min_positions: dict[str, float]
    max_positions: dict[str, float]
    peak_speeds: dict[str, float]
    alert_count: int
    status: str


class StateMonitor:
    """Tracks bounded robot state history and checks basic physical telemetry bounds."""

    def __init__(
        self,
        max_history: int = 2000,
        joint_limit_rad: float = JOINT_LIMIT_RAD,
        max_speed_rad_s: float = 15.0,
    ) -> None:
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        self.max_history = max_history
        self.joint_limit_rad = joint_limit_rad
        self.max_speed_rad_s = max_speed_rad_s

        self._history: deque[RobotState] = deque(maxlen=max_history)
        self._alerts: deque[MonitorAlert] = deque(maxlen=200)
        self._total_samples: int = 0
        self._total_alerts: int = 0
        self._start_time: float | None = None
        self._min_pos: dict[str, float] = {name: math.inf for name in JOINT_NAMES}
        self._max_pos: dict[str, float] = {name: -math.inf for name in JOINT_NAMES}
        self._peak_speed: dict[str, float] = {name: 0.0 for name in JOINT_NAMES}

    def record(self, state: RobotState) -> list[MonitorAlert]:
        """Record a RobotState snapshot and return any new passive threshold alerts."""
        self._history.append(state)
        self._total_samples += 1
        if self._start_time is None:
            self._start_time = state.sim_time

        new_alerts: list[MonitorAlert] = []

        for name in JOINT_NAMES:
            pos = state.joint_positions[name]
            vel = state.joint_velocities[name]

            if not (math.isfinite(pos) and math.isfinite(vel)):
                new_alerts.append(
                    MonitorAlert(
                        sim_time=state.sim_time,
                        code="NON_FINITE_STATE",
                        message=f"Joint '{name}' reported non-finite state (pos={pos}, vel={vel})",
                    )
                )
                continue

            self._min_pos[name] = min(self._min_pos[name], pos)
            self._max_pos[name] = max(self._max_pos[name], pos)
            speed = abs(vel)
            self._peak_speed[name] = max(self._peak_speed[name], speed)

            if abs(pos) > self.joint_limit_rad + 0.05:
                new_alerts.append(
                    MonitorAlert(
                        sim_time=state.sim_time,
                        code="JOINT_LIMIT_EXCEEDED",
                        message=f"Joint '{name}' position {pos:+.3f} rad exceeds limit +/-{self.joint_limit_rad:.3f} rad",
                    )
                )
            if speed > self.max_speed_rad_s:
                new_alerts.append(
                    MonitorAlert(
                        sim_time=state.sim_time,
                        code="HIGH_JOINT_SPEED",
                        message=f"Joint '{name}' speed {speed:.3f} rad/s exceeds {self.max_speed_rad_s:.2f} rad/s",
                    )
                )

        if not all(math.isfinite(v) for v in state.end_effector_pos):
            new_alerts.append(
                MonitorAlert(
                    sim_time=state.sim_time,
                    code="NON_FINITE_EE",
                    message=f"End-effector position is non-finite: {state.end_effector_pos}",
                )
            )

        for alert in new_alerts:
            self._alerts.append(alert)
            self._total_alerts += 1

        return new_alerts

    def latest(self) -> RobotState | None:
        """Return the most recently recorded state, or None if empty."""
        return self._history[-1] if self._history else None

    def get_history(self) -> list[RobotState]:
        """Return a list copy of the currently buffered state history."""
        return list(self._history)

    def get_alerts(self) -> list[MonitorAlert]:
        """Return a list copy of recent alerts."""
        return list(self._alerts)

    def summary(self) -> MonitorSummary:
        """Return aggregate telemetry statistics."""
        latest_state = self.latest()
        if latest_state is None or self._start_time is None:
            return MonitorSummary(
                sample_count=0,
                start_time=0.0,
                latest_time=0.0,
                min_positions={name: 0.0 for name in JOINT_NAMES},
                max_positions={name: 0.0 for name in JOINT_NAMES},
                peak_speeds={name: 0.0 for name in JOINT_NAMES},
                alert_count=self._total_alerts,
                status="EMPTY",
            )

        return MonitorSummary(
            sample_count=self._total_samples,
            start_time=self._start_time,
            latest_time=latest_state.sim_time,
            min_positions=dict(self._min_pos),
            max_positions=dict(self._max_pos),
            peak_speeds=dict(self._peak_speed),
            alert_count=self._total_alerts,
            status="WARN" if self._total_alerts > 0 else "OK",
        )

    def format_state(self, state: RobotState) -> str:
        """Format a single RobotState into a concise telemetry line."""
        sh_p = state.joint_positions["shoulder"]
        sh_v = state.joint_velocities["shoulder"]
        el_p = state.joint_positions["elbow"]
        el_v = state.joint_velocities["elbow"]
        ee_x, ee_y, ee_z = state.end_effector_pos
        status = "WARN" if self._total_alerts > 0 else "OK"
        return (
            f"[t={state.sim_time:6.2f}s] "
            f"shoulder(pos={sh_p:+.3f} rad, vel={sh_v:+.3f} rad/s) | "
            f"elbow(pos={el_p:+.3f} rad, vel={el_v:+.3f} rad/s) | "
            f"ee=({ee_x:+.3f}, {ee_y:+.3f}, {ee_z:+.3f}) m | "
            f"status={status}"
        )
