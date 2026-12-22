"""State reader for the two-joint robotic arm using MuJoCo named access."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco

from r3ai.robot import ACTUATOR_NAMES, END_EFFECTOR_SITE, JOINT_NAMES


@dataclass(frozen=True)
class RobotState:
    """Snapshot of robot joint positions, velocities, controls, and end-effector pose."""

    sim_time: float
    joint_positions: dict[str, float]
    joint_velocities: dict[str, float]
    end_effector_pos: tuple[float, float, float]
    ctrl_targets: dict[str, float]


def read_robot_state(model: mujoco.MjModel, data: mujoco.MjData) -> RobotState:
    """Read copied position, velocity, and end-effector telemetry from MjData."""
    del model  # Kept in signature for consistency with MuJoCo state utilities.

    joint_positions = {
        name: float(data.joint(name).qpos[0])
        for name in JOINT_NAMES
    }
    joint_velocities = {
        name: float(data.joint(name).qvel[0])
        for name in JOINT_NAMES
    }
    ctrl_targets = {
        name: float(data.actuator(name).ctrl[0])
        for name in ACTUATOR_NAMES
    }

    ee_xyz = data.site(END_EFFECTOR_SITE).xpos.copy()
    end_effector_pos = (float(ee_xyz[0]), float(ee_xyz[1]), float(ee_xyz[2]))

    return RobotState(
        sim_time=float(data.time),
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        end_effector_pos=end_effector_pos,
        ctrl_targets=ctrl_targets,
    )
