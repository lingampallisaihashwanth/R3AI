"""Milestone 4: Reliability and fault testing across all 8 required scenarios."""

from __future__ import annotations

import math
from pathlib import Path

from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.monitor import StateMonitor
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState


def test_scenario_1_normal_robot_operation() -> None:
    """Normal motion produces zero divergence/recovery events and stays within limits."""
    state_mon = StateMonitor()
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=6.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
        ),
        monitor=state_mon,
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    assert state_mon.summary().status == "OK"
    assert state_mon.summary().alert_count == 0
    assert div_mon.summary().current_state == DivergenceState.NORMAL
    assert div_mon.summary().event_count == 0
    assert rec_mon.summary().current_state == RecoveryState.NORMAL
    assert rec_mon.summary().safe_hold_entries == 0

    for s in state_mon.get_history():
        for pos in s.joint_positions.values():
            assert abs(pos) <= JOINT_LIMIT_RAD


def test_scenario_2_small_and_large_external_disturbances() -> None:
    """Small disturbances warn without SAFE_HOLD; large disturbances trigger SAFE_HOLD and recover."""
    # 2A: Small disturbance -> WARNING only, no unnecessary SAFE_HOLD.
    div_small = DivergenceMonitor()
    rec_small = RecoveryManager()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=4.5,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.0,
                duration_s=1.2,
                torque_nm=20.0,
            ),
        ),
        divergence_monitor=div_small,
        recovery_manager=rec_small,
    )

    assert div_small.summary().warning_transitions >= 1
    assert div_small.summary().critical_transitions == 0
    assert div_small.summary().current_state == DivergenceState.NORMAL
    assert rec_small.summary().warning_events_received >= 1
    assert rec_small.summary().safe_hold_entries == 0
    assert rec_small.summary().current_state == RecoveryState.NORMAL

    # 2B: Large disturbance -> CRITICAL -> SAFE_HOLD -> validated NORMAL.
    div_large = DivergenceMonitor()
    rec_large = RecoveryManager()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=5.5,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.0,
                duration_s=1.2,
                torque_nm=48.0,
            ),
        ),
        divergence_monitor=div_large,
        recovery_manager=rec_large,
    )

    assert div_large.summary().critical_transitions >= 1
    assert rec_large.summary().safe_hold_entries >= 1
    assert rec_large.summary().recovery_completions >= 1
    assert rec_large.summary().current_state == RecoveryState.NORMAL


def test_scenario_3_disturbances_affecting_both_joints() -> None:
    """Simultaneous shoulder and elbow disturbances trigger SAFE_HOLD and recover within bounds."""
    state_mon = StateMonitor()
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=6.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbances=(
                DisturbanceConfig(
                    joint_name="shoulder",
                    start_time_s=1.0,
                    duration_s=1.2,
                    torque_nm=45.0,
                ),
                DisturbanceConfig(
                    joint_name="elbow",
                    start_time_s=1.0,
                    duration_s=1.2,
                    torque_nm=-42.0,
                ),
            ),
        ),
        monitor=state_mon,
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    div_summary = div_mon.summary()
    rec_summary = rec_mon.summary()
    assert div_summary.peak_errors["shoulder"] >= 0.25
    assert div_summary.peak_errors["elbow"] >= 0.50
    assert div_summary.critical_transitions >= 1
    assert rec_summary.safe_hold_entries >= 1
    assert rec_summary.recovery_completions >= 1
    assert rec_summary.current_state == RecoveryState.NORMAL

    for s in state_mon.get_history():
        for pos in s.joint_positions.values():
            assert abs(pos) <= JOINT_LIMIT_RAD + 0.05


def test_scenario_4_persistent_disturbance_blocks_recovery() -> None:
    """Persistent large disturbance holds SAFE_HOLD and never declares recovery complete."""
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=5.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.0,
                duration_s=4.5,
                torque_nm=48.0,
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    rec_summary = rec_mon.summary()
    assert rec_summary.safe_hold_entries >= 1
    assert rec_summary.recovery_completions == 0
    assert rec_summary.current_state == RecoveryState.SAFE_HOLD


def test_scenario_5_sudden_sensor_noise() -> None:
    """Brief sensor glitch avoids false recovery; sustained noisy fault triggers SAFE_HOLD and recovers."""
    # 5A: Momentary 0.04s sensor noise burst -> no unnecessary SAFE_HOLD.
    div_brief = DivergenceMonitor()
    rec_brief = RecoveryManager()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=3.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            sensor_faults=SensorFaultConfig(
                noise_std_pos_rad=0.60,
                noise_bias_pos_rad=0.80,
                noise_start_time_s=1.0,
                noise_duration_s=0.04,
                seed=7,
            ),
        ),
        divergence_monitor=div_brief,
        recovery_manager=rec_brief,
    )
    assert rec_brief.summary().safe_hold_entries == 0
    assert rec_brief.summary().current_state == RecoveryState.NORMAL

    # 5B: Sustained sudden sensor bias + noise -> triggers SAFE_HOLD, blocks completion during noise, recovers after.
    div_sustained = DivergenceMonitor()
    rec_sustained = RecoveryManager()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=5.5,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            sensor_faults=SensorFaultConfig(
                noise_std_pos_rad=0.12,
                noise_std_vel_rad_s=0.35,
                noise_bias_pos_rad=0.65,
                noise_start_time_s=1.0,
                noise_duration_s=1.2,
                seed=11,
            ),
        ),
        divergence_monitor=div_sustained,
        recovery_manager=rec_sustained,
    )
    assert div_sustained.summary().critical_transitions >= 1
    assert rec_sustained.summary().safe_hold_entries >= 1
    # Verify recovery did not complete while sensor fault was active (t < 2.2s).
    completions = [
        e for e in rec_sustained.get_events() if e.state == RecoveryState.NORMAL
    ]
    assert len(completions) >= 1
    assert all(e.sim_time >= 2.2 for e in completions)
    assert rec_sustained.summary().current_state == RecoveryState.NORMAL


def test_scenario_6_delayed_sensor_observations() -> None:
    """Large temporary observation delay triggers SAFE_HOLD and recovers once delay clears."""
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=6.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            sensor_faults=SensorFaultConfig(
                delay_steps=18,  # 0.36s lag at 50 Hz
                delay_start_time_s=1.0,
                delay_duration_s=1.2,
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    assert div_mon.summary().critical_transitions >= 1
    assert rec_mon.summary().safe_hold_entries >= 1
    assert rec_mon.summary().recovery_completions >= 1
    assert rec_mon.summary().current_state == RecoveryState.NORMAL


def test_scenario_7_repeated_disturbances_during_recovery() -> None:
    """A second disturbance striking during recovery validation aborts validation and re-holds."""
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=7.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbances=(
                DisturbanceConfig(
                    joint_name="shoulder",
                    start_time_s=1.0,
                    duration_s=0.8,
                    torque_nm=48.0,
                ),
                DisturbanceConfig(
                    joint_name="shoulder",
                    start_time_s=2.45,
                    duration_s=0.8,
                    torque_nm=-48.0,
                ),
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    rec_summary = rec_mon.summary()
    assert rec_summary.safe_hold_entries >= 1
    assert rec_summary.validation_failures >= 1
    assert rec_summary.recovery_completions >= 1
    assert rec_summary.current_state == RecoveryState.NORMAL

    # Ensure recovery did NOT finish before the second disturbance cleared at t=3.25s.
    completions = [e for e in rec_mon.get_events() if e.state == RecoveryState.NORMAL]
    assert all(e.sim_time >= 3.25 for e in completions)


def test_scenario_8_recovery_failure_validation_and_logging(tmp_path: Path) -> None:
    """Non-finite faults, unstable velocities, and limit violations block recovery and log all events."""
    div_log = tmp_path / "div_events.log"
    rec_log = tmp_path / "rec_events.log"

    div_mon = DivergenceMonitor(DivergenceConfig(log_file=div_log, consecutive_critical_samples=2))
    rec_mon = RecoveryManager(
        RecoveryConfig(
            log_file=rec_log,
            min_hold_duration_s=0.10,
            required_stable_samples=3,
            max_hold_error_rad=0.10,
            max_stable_speed_rad_s=0.15,
        )
    )

    # Trigger CRITICAL via sustained large error.
    for i in range(2):
        t = i * 0.02
        d_read = div_mon.update(
            sim_time=t,
            commanded_positions={"shoulder": 0.90, "elbow": 0.0},
            actual_positions={"shoulder": 0.10, "elbow": 0.0},
        )
        new_events = div_mon.get_events()[-1:] if d_read.state == DivergenceState.CRITICAL else []
        rec_mon.update(
            sim_time=t,
            actual_positions={"shoulder": 0.10, "elbow": 0.0},
            actual_velocities={"shoulder": 0.0, "elbow": 0.0},
            divergence_state=d_read.state,
            divergence_events=new_events,
        )
    assert rec_mon.state == RecoveryState.SAFE_HOLD

    # Inject NaN velocity while in SAFE_HOLD -> must stay in SAFE_HOLD (never complete).
    r_nan = rec_mon.update(
        sim_time=0.20,
        actual_positions={"shoulder": 0.10, "elbow": 0.0},
        actual_velocities={"shoulder": math.nan, "elbow": 0.0},
        divergence_state=DivergenceState.NORMAL,
    )
    assert r_nan.state == RecoveryState.SAFE_HOLD
    assert r_nan.stability is not None
    assert not r_nan.stability.finite_ok

    # Enter VALIDATING with 1 stable sample, then fail with excessive hold error.
    r_val = rec_mon.update(
        sim_time=0.22,
        actual_positions={"shoulder": 0.11, "elbow": 0.0},
        actual_velocities={"shoulder": 0.02, "elbow": 0.0},
        divergence_state=DivergenceState.NORMAL,
    )
    assert r_val.state == RecoveryState.VALIDATING

    r_fail = rec_mon.update(
        sim_time=0.24,
        actual_positions={"shoulder": 0.35, "elbow": 0.0},
        actual_velocities={"shoulder": 0.02, "elbow": 0.0},
        divergence_state=DivergenceState.NORMAL,
    )
    assert r_fail.state == RecoveryState.SAFE_HOLD
    assert rec_mon.summary().validation_failures == 1
    assert rec_mon.summary().recovery_completions == 0

    # Finally pass 3 consecutive stable checks -> returns to NORMAL.
    for t in (0.26, 0.28, 0.30):
        rec_mon.update(
            sim_time=t,
            actual_positions={"shoulder": 0.10, "elbow": 0.0},
            actual_velocities={"shoulder": 0.01, "elbow": 0.0},
            divergence_state=DivergenceState.NORMAL,
        )
    assert rec_mon.state == RecoveryState.NORMAL
    assert rec_mon.summary().recovery_completions == 1

    assert div_log.exists() and "CRITICAL" in div_log.read_text(encoding="utf-8")
    rec_text = rec_log.read_text(encoding="utf-8")
    assert "SAFE_HOLD" in rec_text
    assert "VALIDATING" in rec_text
    assert "UNSTABLE_DURING_VALIDATION" in rec_text
    assert "STABILITY_VALIDATED" in rec_text
