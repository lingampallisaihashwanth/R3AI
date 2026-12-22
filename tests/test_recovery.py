"""Automated tests for Milestone 3: Recovery Manager."""

from __future__ import annotations

import math
from pathlib import Path

from r3ai.disturbance import DisturbanceConfig
from r3ai.monitor import StateMonitor
from r3ai.robot import JOINT_LIMIT_RAD, compile_arm_model
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import (
    DeviationEvent,
    DivergenceMonitor,
    DivergenceState,
)
from supervisor.recovery_manager import (
    RecoveryConfig,
    RecoveryManager,
    RecoveryState,
)


def _make_event(sim_time: float, state: DivergenceState, joint: str = "shoulder") -> DeviationEvent:
    prev = DivergenceState.NORMAL if state == DivergenceState.WARNING else DivergenceState.WARNING
    return DeviationEvent(
        sim_time=sim_time,
        wall_timestamp="2026-12-17T10:50:00.000",
        previous_state=prev,
        state=state,
        max_abs_error=0.60 if state == DivergenceState.CRITICAL else 0.30,
        abs_errors={"shoulder": 0.60 if joint == "shoulder" else 0.05, "elbow": 0.60 if joint == "elbow" else 0.05},
        affected_joints=(joint,),
        message=f"Test {state.value} event on {joint}",
    )


def test_warning_observed_without_safe_hold_and_critical_activates_safe_hold() -> None:
    manager = RecoveryManager(
        RecoveryConfig(min_hold_duration_s=0.1, required_stable_samples=3)
    )

    # WARNING event is tracked without entering SAFE_HOLD.
    r_warn = manager.update(
        sim_time=0.50,
        actual_positions={"shoulder": 0.40, "elbow": -0.50},
        actual_velocities={"shoulder": 0.50, "elbow": -0.30},
        divergence_state=DivergenceState.WARNING,
        divergence_events=[_make_event(0.50, DivergenceState.WARNING)],
    )
    assert r_warn.state == RecoveryState.NORMAL
    assert r_warn.warning_events_received == 1
    assert r_warn.critical_events_received == 0

    # CRITICAL event immediately enters SAFE_HOLD.
    r_crit = manager.update(
        sim_time=0.60,
        actual_positions={"shoulder": 0.80, "elbow": -0.50},
        actual_velocities={"shoulder": 1.20, "elbow": -0.10},
        divergence_state=DivergenceState.CRITICAL,
        divergence_events=[_make_event(0.60, DivergenceState.CRITICAL)],
    )
    assert r_crit.state == RecoveryState.SAFE_HOLD
    assert r_crit.critical_events_received == 1
    assert math.isclose(r_crit.hold_targets["shoulder"], 0.80)
    assert math.isclose(r_crit.hold_targets["elbow"], -0.50)

    # CRITICAL state is never ignored even without an explicit event object.
    manager2 = RecoveryManager()
    r2 = manager2.update(
        sim_time=0.10,
        actual_positions={"shoulder": 0.20, "elbow": -0.20},
        actual_velocities={"shoulder": 0.0, "elbow": 0.0},
        divergence_state=DivergenceState.CRITICAL,
    )
    assert r2.state == RecoveryState.SAFE_HOLD
    assert manager2.summary().safe_hold_entries == 1


def test_safe_hold_commands_respect_joint_and_actuator_limits() -> None:
    cfg = RecoveryConfig(
        joint_limits={"shoulder": (-1.5, 1.5), "elbow": (-1.2, 1.2)},
        actuator_ctrl_limits={"shoulder_servo": (-1.4, 1.4), "elbow_servo": (-1.1, 1.1)},
        max_command_step_rad=0.05,
    )
    manager = RecoveryManager(cfg)
    model, data = compile_arm_model(reset_to_home=True)

    # Trigger SAFE_HOLD while actual positions exceed configured limits.
    reading = manager.update(
        sim_time=1.00,
        actual_positions={"shoulder": 2.10, "elbow": -1.90},
        actual_velocities={"shoulder": 0.0, "elbow": 0.0},
        divergence_state=DivergenceState.CRITICAL,
        divergence_events=[_make_event(1.00, DivergenceState.CRITICAL)],
    )

    assert reading.state == RecoveryState.SAFE_HOLD
    # Latched hold targets and actuator commands must stay within tighter bounds.
    assert reading.hold_targets["shoulder"] <= 1.4
    assert reading.hold_targets["elbow"] >= -1.1

    cmds = manager.apply_hold_commands(model, data)
    assert -1.4 <= cmds["shoulder"] <= 1.4
    assert -1.1 <= cmds["elbow"] <= 1.1
    assert math.isclose(float(data.actuator("shoulder_servo").ctrl[0]), cmds["shoulder"])
    assert math.isclose(float(data.actuator("elbow_servo").ctrl[0]), cmds["elbow"])


def test_unstable_behavior_prevents_recovery_completion() -> None:
    cfg = RecoveryConfig(
        max_hold_error_rad=0.10,
        max_stable_speed_rad_s=0.15,
        min_hold_duration_s=0.20,
        required_stable_samples=4,
    )
    manager = RecoveryManager(cfg)

    manager.update(
        sim_time=0.0,
        actual_positions={"shoulder": 0.50, "elbow": -0.50},
        actual_velocities={"shoulder": 0.0, "elbow": 0.0},
        divergence_state=DivergenceState.CRITICAL,
        divergence_events=[_make_event(0.0, DivergenceState.CRITICAL)],
    )
    assert manager.state == RecoveryState.SAFE_HOLD

    # Enter VALIDATING once min_hold_duration_s has passed and arm is stable.
    r1 = manager.update(
        sim_time=0.25,
        actual_positions={"shoulder": 0.52, "elbow": -0.51},
        actual_velocities={"shoulder": 0.02, "elbow": -0.02},
        divergence_state=DivergenceState.NORMAL,
    )
    assert r1.state == RecoveryState.VALIDATING
    assert r1.stable_streak == 1

    # High speed interrupts validation -> drops back to SAFE_HOLD and resets streak.
    r_unstable = manager.update(
        sim_time=0.27,
        actual_positions={"shoulder": 0.52, "elbow": -0.51},
        actual_velocities={"shoulder": 0.45, "elbow": 0.01},
        divergence_state=DivergenceState.NORMAL,
    )
    assert r_unstable.state == RecoveryState.SAFE_HOLD
    assert r_unstable.stable_streak == 0
    assert manager.summary().validation_failures == 1
    assert manager.summary().recovery_completions == 0


def test_stability_validation_completes_recovery_and_logs_transitions(tmp_path: Path) -> None:
    log_path = tmp_path / "recovery.log"
    cfg = RecoveryConfig(
        max_hold_error_rad=0.10,
        max_stable_speed_rad_s=0.15,
        min_hold_duration_s=0.10,
        required_stable_samples=3,
        log_file=log_path,
    )
    manager = RecoveryManager(cfg)

    manager.update(
        sim_time=1.00,
        actual_positions={"shoulder": 0.40, "elbow": -0.40},
        actual_velocities={"shoulder": 0.80, "elbow": -0.50},
        divergence_state=DivergenceState.CRITICAL,
        divergence_events=[_make_event(1.00, DivergenceState.CRITICAL)],
    )
    assert manager.state == RecoveryState.SAFE_HOLD

    # 3 consecutive stable samples after min_hold_duration_s -> VALIDATING -> NORMAL.
    for idx, t in enumerate((1.12, 1.14, 1.16), start=1):
        r = manager.update(
            sim_time=t,
            actual_positions={"shoulder": 0.41, "elbow": -0.41},
            actual_velocities={"shoulder": 0.01, "elbow": -0.01},
            divergence_state=DivergenceState.NORMAL,
        )
        if idx < 3:
            assert r.state == RecoveryState.VALIDATING
        else:
            assert r.state == RecoveryState.NORMAL

    summary = manager.summary()
    assert summary.safe_hold_entries == 1
    assert summary.recovery_completions == 1
    assert summary.current_state == RecoveryState.NORMAL

    events = manager.get_events()
    transitions = [(e.previous_state, e.state) for e in events]
    assert (RecoveryState.NORMAL, RecoveryState.SAFE_HOLD) in transitions
    assert (RecoveryState.SAFE_HOLD, RecoveryState.VALIDATING) in transitions
    assert (RecoveryState.VALIDATING, RecoveryState.NORMAL) in transitions

    assert log_path.exists()
    log_text = log_path.read_text(encoding="utf-8")
    assert "SAFE_HOLD" in log_text
    assert "VALIDATING" in log_text
    assert "NORMAL" in log_text


def test_simulation_critical_disturbance_activates_safe_hold_and_recovers() -> None:
    state_mon = StateMonitor()
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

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
        monitor=state_mon,
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    rec_summary = rec_mon.summary()
    div_summary = div_mon.summary()
    assert rec_summary.safe_hold_entries >= 1
    assert rec_summary.recovery_completions >= 1
    assert rec_summary.current_state == RecoveryState.NORMAL
    assert div_summary.current_state == DivergenceState.NORMAL

    # Verify all joint positions and recovery actuator commands stayed within bounds.
    for state in state_mon.get_history():
        for pos in state.joint_positions.values():
            assert abs(pos) <= JOINT_LIMIT_RAD + 0.05

    for reading in rec_mon.get_history():
        for cmd in reading.bounded_commands.values():
            assert abs(cmd) <= JOINT_LIMIT_RAD


def test_simulation_persistent_disturbance_blocks_recovery() -> None:
    div_mon = DivergenceMonitor()
    rec_mon = RecoveryManager()

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=4.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.0,
                duration_s=3.5,
                torque_nm=48.0,
            ),
        ),
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
    )

    rec_summary = rec_mon.summary()
    assert rec_summary.safe_hold_entries >= 1
    assert rec_summary.recovery_completions == 0
    assert rec_summary.current_state in (RecoveryState.SAFE_HOLD, RecoveryState.VALIDATING)
