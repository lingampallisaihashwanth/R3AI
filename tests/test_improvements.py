"""Automated tests for Milestone 4 improvements: sensor delay, sensor noise, tracking accuracy."""

from __future__ import annotations

import math

from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState


def test_stale_observation_detected_and_blocks_recovery() -> None:
    """Stale observation timestamps are flagged and prevent recovery completion."""
    div_mon = DivergenceMonitor(
        DivergenceConfig(max_observation_age_s=0.10, consecutive_critical_samples=3)
    )
    rec_mon = RecoveryManager(
        RecoveryConfig(
            max_observation_age_s=0.10,
            min_hold_duration_s=0.05,
            required_stable_samples=3,
        )
    )

    # Feed 3 stale samples (0.30s old) even though positions match targets.
    for i in range(3):
        sim_t = 1.0 + i * 0.02
        obs_t = sim_t - 0.30
        d_read = div_mon.update(
            sim_time=sim_t,
            commanded_positions={"shoulder": 0.40, "elbow": -0.40},
            actual_positions={"shoulder": 0.40, "elbow": -0.40},
            observation_timestamp=obs_t,
        )
        assert d_read.is_stale
        assert not d_read.is_observation_fresh
        new_events = div_mon.get_events()[-1:] if d_read.state == DivergenceState.CRITICAL else []
        rec_mon.update(
            sim_time=sim_t,
            actual_positions={"shoulder": 0.40, "elbow": -0.40},
            actual_velocities={"shoulder": 0.0, "elbow": 0.0},
            divergence_state=d_read.state,
            divergence_events=new_events,
            observation_timestamp=obs_t,
            is_observation_fresh=d_read.is_observation_fresh,
        )

    assert div_mon.state == DivergenceState.CRITICAL
    assert div_mon.summary().stale_observation_count == 3
    assert rec_mon.state == RecoveryState.SAFE_HOLD

    # Keep feeding stale observations with zero velocity & zero error -> MUST NOT recover.
    for i in range(10):
        sim_t = 1.10 + i * 0.02
        obs_t = sim_t - 0.30
        d_read = div_mon.update(
            sim_time=sim_t,
            commanded_positions={"shoulder": 0.40, "elbow": -0.40},
            actual_positions={"shoulder": 0.40, "elbow": -0.40},
            observation_timestamp=obs_t,
        )
        r_read = rec_mon.update(
            sim_time=sim_t,
            actual_positions={"shoulder": 0.40, "elbow": -0.40},
            actual_velocities={"shoulder": 0.0, "elbow": 0.0},
            divergence_state=d_read.state,
            observation_timestamp=obs_t,
            is_observation_fresh=d_read.is_observation_fresh,
        )
        assert r_read.state == RecoveryState.SAFE_HOLD
        assert r_read.stability is not None and not r_read.stability.freshness_ok

    assert rec_mon.summary().recovery_completions == 0

    # Once fresh observations resume (3 to recover DivergenceMonitor + 2 more for 3 stable samples), recovery completes.
    for i in range(5):
        sim_t = 1.32 + i * 0.02
        d_read = div_mon.update(
            sim_time=sim_t,
            commanded_positions={"shoulder": 0.40, "elbow": -0.40},
            actual_positions={"shoulder": 0.40, "elbow": -0.40},
            observation_timestamp=sim_t,
        )
        rec_mon.update(
            sim_time=sim_t,
            actual_positions={"shoulder": 0.40, "elbow": -0.40},
            actual_velocities={"shoulder": 0.0, "elbow": 0.0},
            divergence_state=d_read.state,
            observation_timestamp=sim_t,
            is_observation_fresh=d_read.is_observation_fresh,
        )

    assert div_mon.state == DivergenceState.NORMAL
    assert rec_mon.state == RecoveryState.NORMAL
    assert rec_mon.summary().recovery_completions == 1


def test_out_of_order_observations_detected_in_simulation() -> None:
    """Out-of-order observation timestamps trigger SAFE_HOLD and recover once ordering restores."""
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=5.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            sensor_faults=SensorFaultConfig(
                out_of_order_start_time_s=1.0,
                out_of_order_duration_s=1.2,
                out_of_order_lag_steps=4,
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    div_summary = div_mon.summary()
    rec_summary = rec_mon.summary()
    assert div_summary.out_of_order_observation_count >= 5
    assert div_summary.critical_transitions >= 1
    assert rec_summary.safe_hold_entries >= 1
    assert rec_summary.recovery_completions >= 1
    assert rec_summary.current_state == RecoveryState.NORMAL


def test_persistent_delay_eliminates_hold_resume_cycling() -> None:
    """Persistent sensor delay holds SAFE_HOLD once and never declares recovery complete."""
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
                delay_steps=18,  # 0.36s lag > max_observation_age_s=0.15s
                delay_start_time_s=1.0,
                delay_duration_s=None,
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    div_summary = div_mon.summary()
    rec_summary = rec_mon.summary()
    assert div_summary.stale_observation_count >= 100
    assert rec_summary.safe_hold_entries == 1
    assert rec_summary.recovery_completions == 0
    assert rec_summary.current_state == RecoveryState.SAFE_HOLD


def test_zero_mean_sensor_noise_does_not_trigger_unnecessary_recovery() -> None:
    """Temporary zero-mean measurement noise avoids unnecessary SAFE_HOLD cycles."""
    # Unit test with alternating +/-0.55 rad noise jitter.
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()
    for i in range(40):
        t = i * 0.02
        jitter = 0.55 if i % 2 == 0 else -0.55
        d_read = div_mon.update(
            sim_time=t,
            commanded_positions={"shoulder": 0.20, "elbow": -0.30},
            actual_positions={"shoulder": 0.20 + jitter, "elbow": -0.30 - jitter},
        )
        r_read = rec_mon.update(
            sim_time=t,
            actual_positions={"shoulder": 0.20 + jitter, "elbow": -0.30 - jitter},
            actual_velocities={"shoulder": 0.0, "elbow": 0.0},
            divergence_state=d_read.state,
            divergence_events=[],
        )
        assert d_read.state == DivergenceState.NORMAL
        assert r_read.state == RecoveryState.NORMAL

    # Full MuJoCo simulation with 1.2s of sudden zero-mean Gaussian sensor noise.
    div_sim = DivergenceMonitor()
    rec_sim = RecoveryManager()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=5.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            sensor_faults=SensorFaultConfig(
                noise_std_pos_rad=0.55,
                noise_std_vel_rad_s=0.35,
                noise_bias_pos_rad=0.0,
                noise_start_time_s=1.0,
                noise_duration_s=1.2,
                seed=11,
            ),
        ),
        divergence_monitor=div_sim,
        recovery_manager=rec_sim,
    )
    assert rec_sim.summary().safe_hold_entries == 0
    assert rec_sim.summary().current_state == RecoveryState.NORMAL


def test_feedforward_improves_tracking_accuracy_and_metrics_match_history() -> None:
    """Feedforward cuts normal tracking error and summary RMS/MAE match recorded history."""
    div_no_ff = DivergenceMonitor()
    run_simulation(
        SimulationConfig(show_viewer=False, duration_s=5.0, realtime=False, verbose=False),
        controller=SineWaveController(enable_feedforward=False),
        divergence_monitor=div_no_ff,
    )

    div_ff = DivergenceMonitor()
    run_simulation(
        SimulationConfig(show_viewer=False, duration_s=5.0, realtime=False, verbose=False),
        controller=SineWaveController(enable_feedforward=True),
        divergence_monitor=div_ff,
    )

    s_no_ff = div_no_ff.summary()
    s_ff = div_ff.summary()

    # Verify RMS & MAE summary computation matches raw history directly.
    hist = div_ff.get_history()
    expected_mae_sh = sum(r.abs_errors["shoulder"] for r in hist) / len(hist)
    expected_rms_sh = math.sqrt(sum(r.tracking_errors["shoulder"] ** 2 for r in hist) / len(hist))
    assert math.isclose(s_ff.mean_abs_errors["shoulder"], expected_mae_sh, rel_tol=1e-9)
    assert math.isclose(s_ff.rms_errors["shoulder"], expected_rms_sh, rel_tol=1e-9)

    # Feedforward should substantially improve normal tracking accuracy.
    assert s_ff.peak_errors["shoulder"] < 0.05
    assert s_ff.rms_errors["shoulder"] < 0.02
    assert s_ff.peak_errors["shoulder"] < s_no_ff.peak_errors["shoulder"] * 0.35
    assert s_ff.rms_errors["shoulder"] < s_no_ff.rms_errors["shoulder"] * 0.20


def test_tighter_monitoring_catches_moderate_disturbance_without_hiding_failures() -> None:
    """Improved tracking + tighter thresholds catch +16 Nm disturbance as WARNING without false alarms."""
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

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
                torque_nm=16.0,
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    assert div_mon.summary().warning_transitions >= 1
    assert div_mon.summary().critical_transitions == 0
    assert rec_mon.summary().safe_hold_entries == 0
    assert div_mon.summary().current_state == DivergenceState.NORMAL
