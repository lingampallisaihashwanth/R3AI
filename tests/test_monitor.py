"""Tests for state reading and the basic passive StateMonitor."""

from __future__ import annotations

import math

import mujoco

from r3ai.controller import SineWaveController
from r3ai.monitor import StateMonitor
from r3ai.robot import compile_arm_model
from r3ai.state import RobotState, read_robot_state


def test_read_robot_state_copies_buffers_independently() -> None:
    model, data = compile_arm_model(reset_to_home=True)
    controller = SineWaveController()

    state_t0 = read_robot_state(model, data)
    for _ in range(100):
        controller.apply(data)
        mujoco.mj_step(model, data)
    state_t1 = read_robot_state(model, data)

    assert state_t0.sim_time == 0.0
    assert state_t1.sim_time > 0.1
    assert state_t0.joint_positions["shoulder"] != state_t1.joint_positions["shoulder"]
    assert state_t0.end_effector_pos != state_t1.end_effector_pos


def test_state_monitor_bounded_history_and_summary() -> None:
    monitor = StateMonitor(max_history=5)
    for i in range(12):
        state = RobotState(
            sim_time=i * 0.1,
            joint_positions={"shoulder": 0.1 * i, "elbow": -0.05 * i},
            joint_velocities={"shoulder": 0.5, "elbow": -0.25},
            end_effector_pos=(0.2, 0.0, 1.0),
            ctrl_targets={"shoulder_servo": 0.0, "elbow_servo": 0.0},
        )
        alerts = monitor.record(state)
        assert alerts == []

    history = monitor.get_history()
    assert len(history) == 5
    assert math.isclose(history[0].sim_time, 0.7)

    summary = monitor.summary()
    assert summary.sample_count == 12
    assert math.isclose(summary.start_time, 0.0)
    assert math.isclose(summary.latest_time, 1.1)
    assert math.isclose(summary.min_positions["shoulder"], 0.0)
    assert math.isclose(summary.max_positions["shoulder"], 1.1)
    assert math.isclose(summary.peak_speeds["shoulder"], 0.5)
    assert summary.alert_count == 0
    assert summary.status == "OK"


def test_state_monitor_flags_threshold_and_non_finite_alerts() -> None:
    monitor = StateMonitor(joint_limit_rad=2.0, max_speed_rad_s=10.0)

    bad_state = RobotState(
        sim_time=1.0,
        joint_positions={"shoulder": 2.5, "elbow": math.nan},
        joint_velocities={"shoulder": 12.0, "elbow": 0.0},
        end_effector_pos=(0.0, 0.0, 1.0),
        ctrl_targets={"shoulder_servo": 0.0, "elbow_servo": 0.0},
    )
    alerts = monitor.record(bad_state)
    codes = {a.code for a in alerts}

    assert codes == {"JOINT_LIMIT_EXCEEDED", "HIGH_JOINT_SPEED", "NON_FINITE_STATE"}
    summary = monitor.summary()
    assert summary.status == "WARN"
    assert summary.alert_count == 3
