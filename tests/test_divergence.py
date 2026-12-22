"""Automated tests for Milestone 2: Divergence Monitoring."""

from __future__ import annotations

import math
from pathlib import Path

from r3ai.disturbance import DisturbanceConfig
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import (
    DivergenceConfig,
    DivergenceMonitor,
    DivergenceState,
)


def test_tracking_errors_calculated_correctly() -> None:
    monitor = DivergenceMonitor()
    reading = monitor.update(
        sim_time=0.25,
        commanded_positions={"shoulder": 0.60, "elbow": -0.40},
        actual_positions={"shoulder": 0.45, "elbow": -0.30},
    )

    assert math.isclose(reading.tracking_errors["shoulder"], 0.15, rel_tol=1e-9)
    assert math.isclose(reading.tracking_errors["elbow"], -0.10, rel_tol=1e-9)
    assert math.isclose(reading.abs_errors["shoulder"], 0.15, rel_tol=1e-9)
    assert math.isclose(reading.abs_errors["elbow"], 0.10, rel_tol=1e-9)
    assert math.isclose(reading.max_abs_error, 0.15, rel_tol=1e-9)
    assert reading.state == DivergenceState.NORMAL


def test_normal_movement_stays_normal_in_simulation() -> None:
    div_monitor = DivergenceMonitor()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=3.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
        ),
        divergence_monitor=div_monitor,
    )

    summary = div_monitor.summary()
    assert summary.sample_count >= 140
    assert summary.current_state == DivergenceState.NORMAL
    assert summary.event_count == 0
    assert summary.peak_errors["shoulder"] < 0.25
    assert summary.peak_errors["elbow"] < 0.25


def test_temporary_spike_does_not_trigger_false_alarm() -> None:
    cfg = DivergenceConfig(
        warning_threshold_rad=0.25,
        critical_threshold_rad=0.50,
        consecutive_warning_samples=5,
        consecutive_critical_samples=5,
        consecutive_recovery_samples=3,
    )
    monitor = DivergenceMonitor(cfg)

    # 4 temporary critical-magnitude samples (< 5 required) followed by normal tracking.
    for i in range(4):
        reading = monitor.update(
            sim_time=i * 0.02,
            commanded_positions={"shoulder": 0.80, "elbow": 0.0},
            actual_positions={"shoulder": 0.10, "elbow": 0.0},
        )
        assert reading.state == DivergenceState.NORMAL

    reading = monitor.update(
        sim_time=0.08,
        commanded_positions={"shoulder": 0.10, "elbow": 0.0},
        actual_positions={"shoulder": 0.05, "elbow": 0.0},
    )
    assert reading.state == DivergenceState.NORMAL
    assert monitor.summary().event_count == 0


def test_small_sustained_deviation_triggers_warning() -> None:
    cfg = DivergenceConfig(
        warning_threshold_rad=0.25,
        critical_threshold_rad=0.50,
        consecutive_warning_samples=4,
        consecutive_critical_samples=4,
        consecutive_recovery_samples=2,
    )
    monitor = DivergenceMonitor(cfg)

    for i in range(3):
        r = monitor.update(
            sim_time=i * 0.02,
            commanded_positions={"shoulder": 0.35, "elbow": 0.0},
            actual_positions={"shoulder": 0.0, "elbow": 0.0},
        )
        assert r.state == DivergenceState.NORMAL

    r4 = monitor.update(
        sim_time=0.06,
        commanded_positions={"shoulder": 0.35, "elbow": 0.0},
        actual_positions={"shoulder": 0.0, "elbow": 0.0},
    )
    assert r4.state == DivergenceState.WARNING

    events = monitor.get_events()
    assert len(events) == 1
    assert events[0].previous_state == DivergenceState.NORMAL
    assert events[0].state == DivergenceState.WARNING
    assert events[0].affected_joints == ("shoulder",)
    assert math.isclose(events[0].sim_time, 0.06)
    assert monitor.summary().critical_transitions == 0


def test_large_sustained_deviation_triggers_critical_and_writes_log(tmp_path: Path) -> None:
    log_path = tmp_path / "divergence.log"
    cfg = DivergenceConfig(
        warning_threshold_rad=0.25,
        critical_threshold_rad=0.50,
        consecutive_warning_samples=3,
        consecutive_critical_samples=5,
        consecutive_recovery_samples=2,
        log_file=log_path,
    )
    monitor = DivergenceMonitor(cfg)

    states_seen: list[DivergenceState] = []
    for i in range(6):
        reading = monitor.update(
            sim_time=i * 0.02,
            commanded_positions={"shoulder": 0.0, "elbow": 0.70},
            actual_positions={"shoulder": 0.0, "elbow": 0.0},
        )
        states_seen.append(reading.state)

    assert DivergenceState.WARNING in states_seen
    assert states_seen[-1] == DivergenceState.CRITICAL

    events = monitor.get_events()
    assert events[-1].state == DivergenceState.CRITICAL
    assert events[-1].affected_joints == ("elbow",)
    assert log_path.exists()
    log_text = log_path.read_text(encoding="utf-8")
    assert "CRITICAL" in log_text
    assert "elbow=" in log_text


def test_recovery_from_critical_and_warning_to_normal() -> None:
    cfg = DivergenceConfig(
        warning_threshold_rad=0.25,
        critical_threshold_rad=0.50,
        consecutive_warning_samples=3,
        consecutive_critical_samples=3,
        consecutive_recovery_samples=3,
    )
    monitor = DivergenceMonitor(cfg)

    # Enter CRITICAL.
    for i in range(3):
        monitor.update(
            sim_time=i * 0.02,
            commanded_positions={"shoulder": 0.80, "elbow": 0.0},
            actual_positions={"shoulder": 0.0, "elbow": 0.0},
        )
    assert monitor.state == DivergenceState.CRITICAL

    # 2 normal samples are not enough yet when consecutive_recovery_samples=3.
    for i in range(3, 5):
        r = monitor.update(
            sim_time=i * 0.02,
            commanded_positions={"shoulder": 0.05, "elbow": 0.0},
            actual_positions={"shoulder": 0.0, "elbow": 0.0},
        )
        assert r.state == DivergenceState.CRITICAL

    # 3rd consecutive normal sample completes recovery to NORMAL.
    r_rec = monitor.update(
        sim_time=0.10,
        commanded_positions={"shoulder": 0.05, "elbow": 0.0},
        actual_positions={"shoulder": 0.0, "elbow": 0.0},
    )
    assert r_rec.state == DivergenceState.NORMAL
    summary = monitor.summary()
    assert summary.recovery_transitions == 1


def test_simulation_small_disturbance_triggers_warning_and_recovers() -> None:
    div_monitor = DivergenceMonitor()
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
        divergence_monitor=div_monitor,
    )

    summary = div_monitor.summary()
    assert summary.warning_transitions >= 1
    assert summary.critical_transitions == 0
    assert summary.recovery_transitions >= 1
    assert summary.current_state == DivergenceState.NORMAL


def test_simulation_large_disturbance_triggers_critical_and_recovers() -> None:
    div_monitor = DivergenceMonitor()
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
                duration_s=1.2,
                torque_nm=48.0,
            ),
        ),
        divergence_monitor=div_monitor,
    )

    summary = div_monitor.summary()
    assert summary.critical_transitions >= 1
    assert summary.recovery_transitions >= 1
    assert summary.current_state == DivergenceState.NORMAL
    assert any(e.state == DivergenceState.CRITICAL for e in div_monitor.get_events())


def test_brief_simulated_disturbance_avoids_false_alarm() -> None:
    div_monitor = DivergenceMonitor()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=3.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.0,
                duration_s=0.04,
                torque_nm=45.0,
            ),
        ),
        divergence_monitor=div_monitor,
    )

    summary = div_monitor.summary()
    assert summary.event_count == 0
    assert summary.current_state == DivergenceState.NORMAL
