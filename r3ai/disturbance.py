"""Controlled external torque disturbances for testing divergence and recovery."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco

from r3ai.robot import JOINT_NAMES


@dataclass(frozen=True)
class DisturbanceConfig:
    """Timed external joint torque pulse used to induce a controlled tracking deviation."""

    joint_name: str = "shoulder"
    start_time_s: float = 1.5
    duration_s: float = 1.2
    torque_nm: float = 45.0

    def __post_init__(self) -> None:
        if self.joint_name not in JOINT_NAMES:
            raise ValueError(f"Unknown joint '{self.joint_name}'; expected one of {JOINT_NAMES}")
        if self.start_time_s < 0.0:
            raise ValueError("start_time_s must be >= 0")
        if self.duration_s < 0.0:
            raise ValueError("duration_s must be >= 0")


class SimulatedDisturbance:
    """Applies a temporary external torque in MuJoCo during [start, start + duration)."""

    def __init__(self, config: DisturbanceConfig) -> None:
        self.config = config

    def is_active(self, sim_time: float) -> bool:
        """Return True while the disturbance window is active."""
        end_time = self.config.start_time_s + self.config.duration_s
        return self.config.start_time_s <= sim_time < end_time

    def apply(self, data: mujoco.MjData) -> float:
        """Apply or clear the external torque on the configured MuJoCo joint."""
        torque = self.config.torque_nm if self.is_active(float(data.time)) else 0.0
        data.joint(self.config.joint_name).qfrc_applied[0] = torque
        return torque


class MultiDisturbance:
    """Applies one or more timed external torque pulses across MuJoCo joints."""

    def __init__(self, configs: Sequence[DisturbanceConfig]) -> None:
        self.configs: tuple[DisturbanceConfig, ...] = tuple(configs)

    def apply(self, data: mujoco.MjData) -> dict[str, float]:
        """Sum active torques per joint and write to MuJoCo `qfrc_applied`."""
        sim_time = float(data.time)
        torques: dict[str, float] = {name: 0.0 for name in JOINT_NAMES}

        for cfg in self.configs:
            end_time = cfg.start_time_s + cfg.duration_s
            if cfg.start_time_s <= sim_time < end_time:
                torques[cfg.joint_name] += cfg.torque_nm

        for name, torque in torques.items():
            data.joint(name).qfrc_applied[0] = torque

        return torques
