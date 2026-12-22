"""Milestone 11A smooth reference trajectory generators sharing BaseReferenceTrajectoryController."""

from __future__ import annotations

from collections.abc import Sequence
import math

import mujoco
import numpy as np

from r3ai.controller import (
    BaseReferenceTrajectoryController,
    EpisodeStartState,
    SineWaveController,
    TrajectoryTarget,
)
from r3ai.robot import END_EFFECTOR_SITE, JOINT_LIMIT_RAD, JOINT_NAMES, compile_arm_model

TRAJECTORY_FAMILY_NAMES: tuple[str, ...] = (
    "sinusoidal_tracking",
    "point_to_point_smooth",
    "hold_position_tracking",
    "piecewise_smooth_movement",
    "coordinated_two_joint",
)


def _quintic_min_jerk(elapsed: float, duration: float) -> tuple[float, float]:
    """Return `(h(s), dh/dt)` for $C^2$ quintic minimum-jerk interpolation on `[0, duration]`."""
    if duration <= 0.0:
        return 1.0, 0.0
    if elapsed <= 0.0:
        return 0.0, 0.0
    if elapsed >= duration:
        return 1.0, 0.0
    s = elapsed / duration
    s2 = s * s
    s3 = s2 * s
    s4 = s3 * s
    s5 = s4 * s
    h = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
    dh_dt = (30.0 * s2 - 60.0 * s3 + 30.0 * s4) / duration
    return h, dh_dt


def _validate_joint_pair(pair: Sequence[float], label: str) -> tuple[float, float]:
    if len(pair) != 2:
        raise ValueError(f"{label} must have length 2, got {len(pair)}")
    sh, el = float(pair[0]), float(pair[1])
    if not (math.isfinite(sh) and math.isfinite(el)):
        raise ValueError(f"{label} must be finite: {pair}")
    if abs(sh) > JOINT_LIMIT_RAD or abs(el) > JOINT_LIMIT_RAD:
        raise ValueError(f"{label} exceeds JOINT_LIMIT_RAD ({JOINT_LIMIT_RAD}): {pair}")
    return sh, el


class PointToPointSmoothController(BaseReferenceTrajectoryController):
    """Smooth $C^2$ quintic point-to-point motion with pre-hold and post-hold segments."""

    reference_task_id: str = "point_to_point_smooth"

    def __init__(
        self,
        start_qpos: tuple[float, float],
        goal_qpos: tuple[float, float],
        *,
        start_delay_s: float = 0.25,
        move_duration_s: float = 2.0,
        enable_feedforward: bool = True,
    ) -> None:
        super().__init__(enable_feedforward=enable_feedforward)
        self.start_qpos = _validate_joint_pair(start_qpos, "start_qpos")
        self.goal_qpos = _validate_joint_pair(goal_qpos, "goal_qpos")
        self.start_delay_s = max(0.0, float(start_delay_s))
        if move_duration_s <= 0.0:
            raise ValueError("move_duration_s must be positive")
        self.move_duration_s = float(move_duration_s)

    def clone(self) -> PointToPointSmoothController:
        return PointToPointSmoothController(
            start_qpos=self.start_qpos,
            goal_qpos=self.goal_qpos,
            start_delay_s=self.start_delay_s,
            move_duration_s=self.move_duration_s,
            enable_feedforward=self.enable_feedforward,
        )

    def _raw_pos_and_vel(self, sim_time: float) -> tuple[float, float, float, float]:
        elapsed = float(sim_time) - self.start_delay_s
        h, h_dot = _quintic_min_jerk(elapsed, self.move_duration_s)
        dq0 = self.goal_qpos[0] - self.start_qpos[0]
        dq1 = self.goal_qpos[1] - self.start_qpos[1]
        return (
            self.start_qpos[0] + h * dq0,
            self.start_qpos[1] + h * dq1,
            h_dot * dq0,
            h_dot * dq1,
        )


class HoldPositionController(BaseReferenceTrajectoryController):
    """Stationary constant-target position hold with exact zero reference velocity."""

    reference_task_id: str = "hold_position_tracking"

    def __init__(
        self,
        hold_qpos: tuple[float, float],
        *,
        enable_feedforward: bool = True,
    ) -> None:
        super().__init__(enable_feedforward=enable_feedforward)
        self.hold_qpos = _validate_joint_pair(hold_qpos, "hold_qpos")

    def clone(self) -> HoldPositionController:
        return HoldPositionController(
            hold_qpos=self.hold_qpos,
            enable_feedforward=self.enable_feedforward,
        )

    def _raw_pos_and_vel(self, sim_time: float) -> tuple[float, float, float, float]:
        del sim_time
        return (self.hold_qpos[0], self.hold_qpos[1], 0.0, 0.0)


class PiecewiseSmoothController(BaseReferenceTrajectoryController):
    """Multi-waypoint sequence of $C^2$ quintic transitions separated by smooth dwells."""

    reference_task_id: str = "piecewise_smooth_movement"

    def __init__(
        self,
        waypoints: Sequence[tuple[float, float]],
        *,
        move_durations_s: Sequence[float],
        dwell_durations_s: Sequence[float] | None = None,
        enable_feedforward: bool = True,
    ) -> None:
        super().__init__(enable_feedforward=enable_feedforward)
        if len(waypoints) < 2:
            raise ValueError("PiecewiseSmoothController requires at least 2 waypoints")
        clean_wp = tuple(_validate_joint_pair(wp, f"waypoints[{i}]") for i, wp in enumerate(waypoints))
        if len(move_durations_s) != len(clean_wp) - 1:
            raise ValueError("move_durations_s length must be len(waypoints) - 1")
        clean_moves = tuple(float(d) for d in move_durations_s)
        if any(d <= 0.0 for d in clean_moves):
            raise ValueError("All move_durations_s must be positive")
        if dwell_durations_s is None:
            clean_dwells = tuple(0.25 for _ in clean_wp)
        else:
            if len(dwell_durations_s) != len(clean_wp):
                raise ValueError("dwell_durations_s length must equal len(waypoints)")
            clean_dwells = tuple(max(0.0, float(d)) for d in dwell_durations_s)

        self.waypoints = clean_wp
        self.move_durations_s = clean_moves
        self.dwell_durations_s = clean_dwells

        # Build timeline: [(t_start, t_end, p_start, p_end), ...].
        segments: list[tuple[float, float, tuple[float, float], tuple[float, float]]] = []
        t_cur = 0.0
        for idx, wp in enumerate(clean_wp):
            d_dwell = clean_dwells[idx]
            if d_dwell > 0.0:
                segments.append((t_cur, t_cur + d_dwell, wp, wp))
                t_cur += d_dwell
            if idx < len(clean_wp) - 1:
                d_move = clean_moves[idx]
                segments.append((t_cur, t_cur + d_move, wp, clean_wp[idx + 1]))
                t_cur += d_move
        self._segments = tuple(segments)

    def clone(self) -> PiecewiseSmoothController:
        return PiecewiseSmoothController(
            waypoints=self.waypoints,
            move_durations_s=self.move_durations_s,
            dwell_durations_s=self.dwell_durations_s,
            enable_feedforward=self.enable_feedforward,
        )

    def _raw_pos_and_vel(self, sim_time: float) -> tuple[float, float, float, float]:
        t = float(sim_time)
        if t <= 0.0:
            return (self.waypoints[0][0], self.waypoints[0][1], 0.0, 0.0)
        for t0, t1, p0, p1 in self._segments:
            if t <= t1:
                if p0 == p1:
                    return (p0[0], p0[1], 0.0, 0.0)
                h, h_dot = _quintic_min_jerk(t - t0, t1 - t0)
                dq0 = p1[0] - p0[0]
                dq1 = p1[1] - p0[1]
                return (
                    p0[0] + h * dq0,
                    p0[1] + h * dq1,
                    h_dot * dq0,
                    h_dot * dq1,
                )
        last = self.waypoints[-1]
        return (last[0], last[1], 0.0, 0.0)


class CoordinatedJointController(BaseReferenceTrajectoryController):
    """Phase-locked coordinated two-joint trajectories (harmonic 1:1 or 1:2 coupling)."""

    reference_task_id: str = "coordinated_two_joint"

    def __init__(
        self,
        *,
        shoulder_center: float = 0.0,
        elbow_center: float = -0.60,
        shoulder_amplitude: float = 0.55,
        elbow_amplitude: float = 0.55,
        base_freq_hz: float = 0.35,
        elbow_freq_multiplier: int = 1,
        common_phase_rad: float = 0.0,
        coupling_phase_offset_rad: float = 0.5 * math.pi,
        enable_feedforward: bool = True,
    ) -> None:
        super().__init__(enable_feedforward=enable_feedforward)
        if elbow_freq_multiplier not in (1, 2):
            raise ValueError("elbow_freq_multiplier must be 1 or 2")
        if base_freq_hz <= 0.0:
            raise ValueError("base_freq_hz must be positive")
        self.shoulder_center = float(shoulder_center)
        self.elbow_center = float(elbow_center)
        self.shoulder_amplitude = float(shoulder_amplitude)
        self.elbow_amplitude = float(elbow_amplitude)
        self.base_freq_hz = float(base_freq_hz)
        self.elbow_freq_multiplier = int(elbow_freq_multiplier)
        self.common_phase_rad = float(common_phase_rad)
        self.coupling_phase_offset_rad = float(coupling_phase_offset_rad)

    def clone(self) -> CoordinatedJointController:
        return CoordinatedJointController(
            shoulder_center=self.shoulder_center,
            elbow_center=self.elbow_center,
            shoulder_amplitude=self.shoulder_amplitude,
            elbow_amplitude=self.elbow_amplitude,
            base_freq_hz=self.base_freq_hz,
            elbow_freq_multiplier=self.elbow_freq_multiplier,
            common_phase_rad=self.common_phase_rad,
            coupling_phase_offset_rad=self.coupling_phase_offset_rad,
            enable_feedforward=self.enable_feedforward,
        )

    def _raw_pos_and_vel(self, sim_time: float) -> tuple[float, float, float, float]:
        w0 = 2.0 * math.pi * self.base_freq_hz
        w1 = float(self.elbow_freq_multiplier) * w0
        arg0 = w0 * float(sim_time) + self.common_phase_rad
        arg1 = w1 * float(sim_time) + self.common_phase_rad + self.coupling_phase_offset_rad
        pos0 = self.shoulder_center + self.shoulder_amplitude * math.sin(arg0)
        pos1 = self.elbow_center + self.elbow_amplitude * math.sin(arg1)
        vel0 = self.shoulder_amplitude * w0 * math.cos(arg0)
        vel1 = self.elbow_amplitude * w1 * math.cos(arg1)
        return pos0, pos1, vel0, vel1


def compute_reference_trajectory_points(
    controller: BaseReferenceTrajectoryController,
    sim_times: Sequence[float],
    initial_qpos: tuple[float, float] | None = None,
    corrective_blend_duration_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(N, 2)` desired joint angles and `(N, 3)` EE positions for any reference controller."""
    model, data = compile_arm_model(reset_to_home=True, initial_qpos=initial_qpos)
    ref_ctrl = controller.clone()
    if corrective_blend_duration_s > 0.0:
        init_map = {name: float(data.joint(name).qpos[0]) for name in JOINT_NAMES}
        ref_ctrl.begin_blend_from(
            init_map,
            sim_time=0.0,
            blend_duration_s=corrective_blend_duration_s,
        )
    q_des = np.zeros((len(sim_times), 2), dtype=np.float64)
    ee_des = np.zeros((len(sim_times), 3), dtype=np.float64)
    for idx, t_s in enumerate(sim_times):
        target = ref_ctrl.target_at(float(t_s))
        q_des[idx, 0] = target.shoulder_rad
        q_des[idx, 1] = target.elbow_rad
        data.joint("shoulder").qpos[0] = target.shoulder_rad
        data.joint("elbow").qpos[0] = target.elbow_rad
        mujoco.mj_kinematics(model, data)
        ee_des[idx, :] = np.asarray(data.site(END_EFFECTOR_SITE).xpos, dtype=np.float64)
    return q_des, ee_des


__all__ = [
    "BaseReferenceTrajectoryController",
    "CoordinatedJointController",
    "EpisodeStartState",
    "HoldPositionController",
    "PiecewiseSmoothController",
    "PointToPointSmoothController",
    "SineWaveController",
    "TRAJECTORY_FAMILY_NAMES",
    "TrajectoryTarget",
    "compute_reference_trajectory_points",
]
