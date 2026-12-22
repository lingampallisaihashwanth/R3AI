"""Trajectory controller base interface and sinusoidal controller with feedforward."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
import math

import mujoco

from r3ai.robot import JOINT_LIMIT_RAD


@dataclass(frozen=True)
class TrajectoryTarget:
    """Target joint values (radians for position, rad/s for velocity)."""

    shoulder_rad: float
    elbow_rad: float


@dataclass(frozen=True)
class EpisodeStartState:
    """Initial reference/robot joint configuration at the start of an episode."""

    joint_positions: tuple[float, float]
    joint_velocities: tuple[float, float] = (0.0, 0.0)
    sim_time_s: float = 0.0


class BaseReferenceTrajectoryController(ABC):
    """Common reference trajectory interface exposing positions, velocities, task ID & start state."""

    reference_task_id: str = "base_reference"

    def __init__(self, *, enable_feedforward: bool = True) -> None:
        self.enable_feedforward = enable_feedforward
        self._last_target: TrajectoryTarget | None = None
        self._blend_start_time: float | None = None
        self._blend_duration_s: float = 0.0
        self._blend_start_target: TrajectoryTarget | None = None

    @abstractmethod
    def _raw_pos_and_vel(self, sim_time: float) -> tuple[float, float, float, float]:
        """Return analytical `(pos_sh, pos_el, vel_sh, vel_el)` at `sim_time`."""

    @abstractmethod
    def clone(self) -> BaseReferenceTrajectoryController:
        """Return a fresh, unblended copy with identical trajectory configuration."""

    @property
    def episode_start_state(self) -> EpisodeStartState:
        """Return nominal `(q_0, qd_0)` at `t = 0.0` (or blend start when active)."""
        pos0 = self.desired_joint_positions(0.0)
        vel0 = self.desired_joint_velocities(0.0)
        return EpisodeStartState(
            joint_positions=pos0,
            joint_velocities=vel0,
            sim_time_s=0.0,
        )

    def begin_blend_from(
        self,
        positions: Mapping[str, float],
        sim_time: float,
        blend_duration_s: float = 1.0,
    ) -> None:
        """Smoothly blend from `positions` back onto the nominal reference trajectory."""
        self._blend_start_target = TrajectoryTarget(
            shoulder_rad=max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, float(positions["shoulder"]))),
            elbow_rad=max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, float(positions["elbow"]))),
        )
        self._blend_start_time = float(sim_time)
        self._blend_duration_s = max(0.0, float(blend_duration_s))

    def target_at(self, sim_time: float) -> TrajectoryTarget:
        """Compute clamped target angles at simulation time `sim_time`."""
        pos_sh, pos_el, _, _ = self._raw_pos_and_vel(sim_time)

        if (
            self._blend_start_target is not None
            and self._blend_start_time is not None
            and self._blend_duration_s > 0.0
            and sim_time >= self._blend_start_time
        ):
            elapsed = sim_time - self._blend_start_time
            if elapsed < self._blend_duration_s:
                alpha = 0.5 * (1.0 - math.cos(math.pi * (elapsed / self._blend_duration_s)))
                pos_sh = self._blend_start_target.shoulder_rad + alpha * (
                    pos_sh - self._blend_start_target.shoulder_rad
                )
                pos_el = self._blend_start_target.elbow_rad + alpha * (
                    pos_el - self._blend_start_target.elbow_rad
                )

        pos_sh = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, pos_sh))
        pos_el = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, pos_el))
        return TrajectoryTarget(shoulder_rad=pos_sh, elbow_rad=pos_el)

    def target_velocity_at(self, sim_time: float) -> TrajectoryTarget:
        """Compute analytical target joint velocities (rad/s) at `sim_time`."""
        pos_sh, pos_el, vel_sh, vel_el = self._raw_pos_and_vel(sim_time)

        if (
            self._blend_start_target is not None
            and self._blend_start_time is not None
            and self._blend_duration_s > 0.0
            and sim_time >= self._blend_start_time
        ):
            elapsed = sim_time - self._blend_start_time
            if elapsed < self._blend_duration_s:
                phase = math.pi * (elapsed / self._blend_duration_s)
                alpha = 0.5 * (1.0 - math.cos(phase))
                alpha_dot = 0.5 * (math.pi / self._blend_duration_s) * math.sin(phase)
                vel_sh = alpha_dot * (pos_sh - self._blend_start_target.shoulder_rad) + alpha * vel_sh
                vel_el = alpha_dot * (pos_el - self._blend_start_target.elbow_rad) + alpha * vel_el

        return TrajectoryTarget(shoulder_rad=vel_sh, elbow_rad=vel_el)

    def desired_joint_positions(self, t: float) -> tuple[float, float]:
        """Return desired `(shoulder_rad, elbow_rad)` at time `t`."""
        target = self.target_at(float(t))
        return (float(target.shoulder_rad), float(target.elbow_rad))

    def desired_joint_velocities(self, t: float) -> tuple[float, float]:
        """Return analytical desired `(shoulder_rad_s, elbow_rad_s)` at time `t`."""
        vel = self.target_velocity_at(float(t))
        return (float(vel.shoulder_rad), float(vel.elbow_rad))

    def commanded_positions(self, sim_time: float | None = None) -> dict[str, float]:
        """Return the latest desired trajectory positions (or evaluate at `sim_time`)."""
        target = self._last_target
        if target is None:
            target = self.target_at(0.0 if sim_time is None else sim_time)
        return {
            "shoulder": target.shoulder_rad,
            "elbow": target.elbow_rad,
        }

    def compute_action(
        self,
        data: mujoco.MjData,
        model: mujoco.MjModel | None = None,
    ) -> tuple[TrajectoryTarget, list[float]]:
        """Compute teacher `[shoulder_ctrl, elbow_ctrl]` without mutating `self` or `data`."""
        sim_time = float(data.time)
        target = self.target_at(sim_time)

        if not self.enable_feedforward or model is None:
            return target, [float(target.shoulder_rad), float(target.elbow_rad)]

        vel_target = self.target_velocity_at(sim_time)
        pairs = (
            ("shoulder", "shoulder_servo", target.shoulder_rad, vel_target.shoulder_rad),
            ("elbow", "elbow_servo", target.elbow_rad, vel_target.elbow_rad),
        )
        actions: list[float] = []
        for jnt_name, act_name, q_des, qd_des in pairs:
            act_m = model.actuator(act_name)
            jnt_m = model.joint(jnt_name)
            kp = float(act_m.gainprm[0])
            kv = max(0.0, -float(act_m.biasprm[2]))
            damping = float(jnt_m.damping[0])
            bias_torque = float(data.joint(jnt_name).qfrc_bias[0])

            if kp > 0.0:
                ctrl_val = q_des + ((kv + damping) * qd_des + bias_torque) / kp
            else:
                ctrl_val = q_des

            if bool(act_m.ctrllimited[0]):
                lo, hi = float(act_m.ctrlrange[0]), float(act_m.ctrlrange[1])
                ctrl_val = max(lo, min(hi, ctrl_val))
            else:
                ctrl_val = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, ctrl_val))

            actions.append(float(ctrl_val))

        return target, actions

    def compute_action_for_state(
        self,
        model: mujoco.MjModel,
        qpos: tuple[float, float] | list[float],
        qvel: tuple[float, float] | list[float],
        sim_time: float,
        scratch_data: mujoco.MjData | None = None,
    ) -> list[float]:
        """Compute teacher action for arbitrary `(qpos, qvel, sim_time)` using scratch MjData."""
        if len(qpos) != 2 or len(qvel) != 2:
            raise ValueError("qpos and qvel must each have length 2.")
        sdata = scratch_data if scratch_data is not None else mujoco.MjData(model)
        sdata.time = float(sim_time)
        sdata.joint("shoulder").qpos[0] = float(qpos[0])
        sdata.joint("elbow").qpos[0] = float(qpos[1])
        sdata.joint("shoulder").qvel[0] = float(qvel[0])
        sdata.joint("elbow").qvel[0] = float(qvel[1])
        mujoco.mj_forward(model, sdata)
        _, actions = self.compute_action(sdata, model=model)
        return actions

    def apply(
        self,
        data: mujoco.MjData,
        model: mujoco.MjModel | None = None,
    ) -> TrajectoryTarget:
        """Write position targets (with optional velocity/gravity FF) to MuJoCo actuators."""
        target, actions = self.compute_action(data, model=model)
        self._last_target = target
        data.actuator("shoulder_servo").ctrl[0] = actions[0]
        data.actuator("elbow_servo").ctrl[0] = actions[1]
        return target


class SineWaveController(BaseReferenceTrajectoryController):
    """Generates smooth sinusoidal targets with optional velocity/gravity feedforward."""

    reference_task_id: str = "sinusoidal_tracking"

    def __init__(
        self,
        shoulder_center: float = 0.35,
        shoulder_amplitude: float = 0.75,
        shoulder_freq_hz: float = 0.35,
        elbow_center: float = -0.70,
        elbow_amplitude: float = 0.65,
        elbow_freq_hz: float = 0.55,
        enable_feedforward: bool = True,
        shoulder_phase_rad: float = 0.0,
        elbow_phase_rad: float = 0.0,
    ) -> None:
        super().__init__(enable_feedforward=enable_feedforward)
        self.shoulder_center = shoulder_center
        self.shoulder_amplitude = shoulder_amplitude
        self.shoulder_freq_hz = shoulder_freq_hz
        self.elbow_center = elbow_center
        self.elbow_amplitude = elbow_amplitude
        self.elbow_freq_hz = elbow_freq_hz
        self.shoulder_phase_rad = shoulder_phase_rad
        self.elbow_phase_rad = elbow_phase_rad

    def clone(self) -> SineWaveController:
        return SineWaveController(
            shoulder_center=self.shoulder_center,
            shoulder_amplitude=self.shoulder_amplitude,
            shoulder_freq_hz=self.shoulder_freq_hz,
            elbow_center=self.elbow_center,
            elbow_amplitude=self.elbow_amplitude,
            elbow_freq_hz=self.elbow_freq_hz,
            enable_feedforward=self.enable_feedforward,
            shoulder_phase_rad=self.shoulder_phase_rad,
            elbow_phase_rad=self.elbow_phase_rad,
        )

    def _raw_pos_and_vel(self, sim_time: float) -> tuple[float, float, float, float]:
        w_sh = 2.0 * math.pi * self.shoulder_freq_hz
        w_el = 2.0 * math.pi * self.elbow_freq_hz
        arg_sh = w_sh * sim_time + self.shoulder_phase_rad
        arg_el = w_el * sim_time + self.elbow_phase_rad

        pos_sh = self.shoulder_center + self.shoulder_amplitude * math.sin(arg_sh)
        pos_el = self.elbow_center + self.elbow_amplitude * math.sin(arg_el)
        vel_sh = self.shoulder_amplitude * w_sh * math.cos(arg_sh)
        vel_el = self.elbow_amplitude * w_el * math.cos(arg_el)
        return pos_sh, pos_el, vel_sh, vel_el
