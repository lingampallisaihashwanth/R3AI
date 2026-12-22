"""Simulation-only sensor fault injection (noise, delay, and out-of-order timestamps)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import random

from r3ai.robot import JOINT_NAMES


@dataclass(frozen=True)
class SensorFaultConfig:
    """Configuration for simulated sensor noise, observation delay, and ordering faults."""

    noise_std_pos_rad: float = 0.0
    noise_std_vel_rad_s: float = 0.0
    noise_bias_pos_rad: float = 0.0
    noise_start_time_s: float = 0.0
    noise_duration_s: float = 0.0
    delay_steps: int = 0
    delay_start_time_s: float = 0.0
    delay_duration_s: float | None = None
    out_of_order_start_time_s: float = 0.0
    out_of_order_duration_s: float = 0.0
    out_of_order_lag_steps: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        if self.noise_std_pos_rad < 0.0 or self.noise_std_vel_rad_s < 0.0:
            raise ValueError("noise_std values must be >= 0")
        if self.noise_start_time_s < 0.0 or self.noise_duration_s < 0.0:
            raise ValueError("noise timing must be >= 0")
        if self.delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        if self.delay_start_time_s < 0.0:
            raise ValueError("delay_start_time_s must be >= 0")
        if self.delay_duration_s is not None and self.delay_duration_s < 0.0:
            raise ValueError("delay_duration_s must be >= 0")
        if self.out_of_order_start_time_s < 0.0 or self.out_of_order_duration_s < 0.0:
            raise ValueError("out_of_order timing must be >= 0")
        if self.out_of_order_lag_steps < 1:
            raise ValueError("out_of_order_lag_steps must be >= 1")


class SimulatedSensorFaults:
    """Injects reproducible sensor noise, observation delay, and out-of-order timestamps."""

    def __init__(self, config: SensorFaultConfig) -> None:
        self.config = config
        self._rng = random.Random(config.seed)
        max_lag = max(config.delay_steps, config.out_of_order_lag_steps)
        self._buffer: deque[tuple[float, dict[str, float], dict[str, float]]] = deque(
            maxlen=max(1, max_lag + 1)
        )
        self._sample_index: int = 0

    def is_delay_active(self, sim_time: float) -> bool:
        """Return True while observation delay fault is active."""
        cfg = self.config
        if cfg.delay_steps <= 0 or sim_time < cfg.delay_start_time_s:
            return False
        if cfg.delay_duration_s is None:
            return True
        return sim_time < (cfg.delay_start_time_s + cfg.delay_duration_s)

    def is_out_of_order_active(self, sim_time: float) -> bool:
        """Return True while out-of-order observation injection is active."""
        cfg = self.config
        if cfg.out_of_order_duration_s <= 0.0:
            return False
        return cfg.out_of_order_start_time_s <= sim_time < (
            cfg.out_of_order_start_time_s + cfg.out_of_order_duration_s
        )

    def is_noise_active(self, sim_time: float) -> bool:
        """Return True while sensor noise fault is active."""
        cfg = self.config
        if cfg.noise_duration_s <= 0.0:
            return False
        return cfg.noise_start_time_s <= sim_time < (cfg.noise_start_time_s + cfg.noise_duration_s)

    def observe_with_timestamp(
        self,
        sim_time: float,
        true_positions: Mapping[str, float],
        true_velocities: Mapping[str, float],
    ) -> tuple[float, dict[str, float], dict[str, float]]:
        """Return fault-injected (obs_timestamp, positions, velocities) without mutating MuJoCo."""
        pos_copy = {name: float(true_positions[name]) for name in JOINT_NAMES}
        vel_copy = {name: float(true_velocities[name]) for name in JOINT_NAMES}
        self._buffer.append((float(sim_time), pos_copy, vel_copy))
        self._sample_index += 1

        if (
            self.is_out_of_order_active(sim_time)
            and self._sample_index % 2 == 0
            and len(self._buffer) > self.config.out_of_order_lag_steps
        ):
            idx = len(self._buffer) - 1 - self.config.out_of_order_lag_steps
            obs_time, old_pos, old_vel = self._buffer[idx]
            obs_pos = dict(old_pos)
            obs_vel = dict(old_vel)
        elif self.is_delay_active(sim_time) and len(self._buffer) > self.config.delay_steps:
            idx = len(self._buffer) - 1 - self.config.delay_steps
            obs_time, old_pos, old_vel = self._buffer[idx]
            obs_pos = dict(old_pos)
            obs_vel = dict(old_vel)
        else:
            obs_time = float(sim_time)
            obs_pos = dict(pos_copy)
            obs_vel = dict(vel_copy)

        if self.is_noise_active(sim_time):
            cfg = self.config
            for name in JOINT_NAMES:
                if cfg.noise_std_pos_rad > 0.0:
                    obs_pos[name] += self._rng.gauss(0.0, cfg.noise_std_pos_rad)
                if cfg.noise_bias_pos_rad != 0.0:
                    obs_pos[name] += cfg.noise_bias_pos_rad
                if cfg.noise_std_vel_rad_s > 0.0:
                    obs_vel[name] += self._rng.gauss(0.0, cfg.noise_std_vel_rad_s)

        return obs_time, obs_pos, obs_vel

    def observe(
        self,
        sim_time: float,
        true_positions: Mapping[str, float],
        true_velocities: Mapping[str, float],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Backward-compatible wrapper returning (positions, velocities)."""
        _, obs_pos, obs_vel = self.observe_with_timestamp(
            sim_time, true_positions, true_velocities
        )
        return obs_pos, obs_vel
