"""Automated tests for Milestone 5: Persistent Simulation Trace Recorder."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import pytest

from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.robot import ACTUATOR_NAMES, JOINT_LIMIT_RAD, JOINT_NAMES, compile_arm_model
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import (
    TraceRecorder,
    load_trace_frames,
    load_trace_metadata,
)

REQUIRED_FRAME_KEYS = {
    "episode_index",
    "frame_index",
    "sim_time",
    "joint_positions",
    "joint_velocities",
    "desired_joint_positions",
    "end_effector_pos",
    "applied_action",
    "divergence_state",
    "recovery_state",
    "is_observation_fresh",
}

REQUIRED_META_KEYS = {
    "task_description",
    "physics_frequency_hz",
    "recording_frequency_hz",
    "initial_joint_positions",
    "controller_config",
    "disturbance_config",
    "episode_termination_reason",
}


def test_sampling_frequency_timestamp_alignment_and_jsonl_validity(tmp_path: Path) -> None:
    """50 Hz recording aligns cleanly with 500 Hz physics and produces valid JSONL + metadata."""
    trace_dir = tmp_path / "traces"
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=2.0,
            monitor_hz=50.0,
            recording_hz=50.0,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=trace_dir,
            task_description="test sinusoidal trajectory tracking",
        )
    )

    jsonl_path = trace_dir / "episode_0000.jsonl"
    meta_path = trace_dir / "episode_0000.meta.json"
    assert jsonl_path.exists()
    assert meta_path.exists()

    frames = load_trace_frames(jsonl_path)
    meta = load_trace_metadata(meta_path)

    # 2.0s at 50 Hz -> 100 frames (t = 0.00, 0.02, ..., 1.98)
    assert len(frames) == 100
    assert meta["num_frames"] == 100
    assert meta["complete"] is True
    assert REQUIRED_META_KEYS.issubset(meta.keys())
    assert math.isclose(meta["physics_frequency_hz"], 500.0, rel_tol=1e-9)
    assert math.isclose(meta["recording_frequency_hz"], 50.0, rel_tol=1e-9)
    assert meta["episode_termination_reason"] == "completed"
    assert meta["task_description"] == "test sinusoidal trajectory tracking"
    assert len(meta["initial_joint_positions"]) == 2

    for idx, frame in enumerate(frames):
        assert REQUIRED_FRAME_KEYS.issubset(frame.keys())
        assert frame["episode_index"] == 0
        assert frame["frame_index"] == idx
        assert math.isclose(frame["sim_time"], idx * 0.02, abs_tol=1e-9)
        assert len(frame["joint_positions"]) == 2
        assert len(frame["joint_velocities"]) == 2
        assert len(frame["desired_joint_positions"]) == 2
        assert len(frame["end_effector_pos"]) == 3
        assert len(frame["applied_action"]) == 2
        assert all(math.isfinite(v) for v in frame["joint_positions"])
        assert all(math.isfinite(v) for v in frame["joint_velocities"])
        assert all(math.isfinite(v) for v in frame["applied_action"])
        assert frame["divergence_state"] == "NORMAL"
        assert frame["recovery_state"] == "NORMAL"
        assert frame["is_observation_fresh"] is True


def test_pre_step_state_action_synchronization_not_s_t_plus_1(tmp_path: Path) -> None:
    """Verify frame captures s(t) and exact applied MuJoCo ctrl a(t) BEFORE mj_step()."""
    trace_dir = tmp_path / "traces"
    controller = SineWaveController(enable_feedforward=True)
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=0.4,
            monitor_hz=50.0,
            recording_hz=50.0,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=trace_dir,
        ),
        controller=controller,
    )

    frames = load_trace_frames(trace_dir / "episode_0000.jsonl")
    f0 = frames[0]

    # At t=0.0, pre-mj_step state must match exact home keyframe [0.35, -0.70] and zero velocity.
    assert math.isclose(f0["sim_time"], 0.0, abs_tol=1e-12)
    assert math.isclose(f0["joint_positions"][0], 0.35, abs_tol=1e-12)
    assert math.isclose(f0["joint_positions"][1], -0.70, abs_tol=1e-12)
    assert math.isclose(f0["joint_velocities"][0], 0.0, abs_tol=1e-12)
    assert math.isclose(f0["joint_velocities"][1], 0.0, abs_tol=1e-12)

    # Independently step MuJoCo identically up to step 51 (t=0.10s) and verify pre-mj_step match to 1e-12.
    model, data = compile_arm_model(reset_to_home=True)
    probe_ctrl = SineWaveController(enable_feedforward=True)
    for _ in range(50):
        probe_ctrl.apply(data, model=model)
        mujoco.mj_step(model, data)

    # At step 51 (t=0.10s), apply control and inspect BEFORE mj_step().
    probe_ctrl.apply(data, model=model)
    sample_frame = frames[5]
    assert math.isclose(sample_frame["sim_time"], float(data.time), abs_tol=1e-12)
    for i, j_name in enumerate(JOINT_NAMES):
        assert math.isclose(sample_frame["joint_positions"][i], float(data.joint(j_name).qpos[0]), abs_tol=1e-12)
        assert math.isclose(sample_frame["joint_velocities"][i], float(data.joint(j_name).qvel[0]), abs_tol=1e-12)
    for i, a_name in enumerate(ACTUATOR_NAMES):
        assert math.isclose(sample_frame["applied_action"][i], float(data.actuator(a_name).ctrl[0]), abs_tol=1e-12)

    # Step once more and confirm recorded state is strictly s(t), NOT s(t+1).
    mujoco.mj_step(model, data)
    assert not math.isclose(sample_frame["sim_time"], float(data.time), abs_tol=1e-6)
    assert not math.isclose(sample_frame["joint_positions"][0], float(data.joint("shoulder").qpos[0]), abs_tol=1e-6)


def test_episode_boundaries_and_auto_increment(tmp_path: Path) -> None:
    """Multiple simulation runs produce separate JSONL episodes with clean boundaries."""
    trace_dir = tmp_path / "traces"
    for ep_task in ("episode zero task", "episode one task"):
        run_simulation(
            SimulationConfig(
                show_viewer=False,
                duration_s=0.5,
                monitor_hz=50.0,
                recording_hz=50.0,
                realtime=False,
                verbose=False,
                enable_trace_recording=True,
                trace_dir=trace_dir,
                task_description=ep_task,
            )
        )

    ep0 = load_trace_frames(trace_dir / "episode_0000.jsonl")
    ep1 = load_trace_frames(trace_dir / "episode_0001.jsonl")
    m0 = load_trace_metadata(trace_dir / "episode_0000.meta.json")
    m1 = load_trace_metadata(trace_dir / "episode_0001.meta.json")

    assert len(ep0) == 25 and len(ep1) == 25
    assert all(f["episode_index"] == 0 for f in ep0)
    assert all(f["episode_index"] == 1 for f in ep1)
    assert [f["frame_index"] for f in ep0] == list(range(25))
    assert [f["frame_index"] for f in ep1] == list(range(25))
    assert m0["episode_index"] == 0 and m0["task_description"] == "episode zero task"
    assert m1["episode_index"] == 1 and m1["task_description"] == "episode one task"


def test_disturbance_episode_records_actual_hold_actions_and_supervisor_states(tmp_path: Path) -> None:
    """During SAFE_HOLD, recorded applied_action reflects actual bounded recovery commands."""
    trace_dir = tmp_path / "traces"
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=4.5,
            monitor_hz=50.0,
            recording_hz=50.0,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=trace_dir,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.0,
                duration_s=1.2,
                torque_nm=48.0,
            ),
        )
    )

    frames = load_trace_frames(trace_dir / "episode_0000.jsonl")
    meta = load_trace_metadata(trace_dir / "episode_0000.meta.json")

    assert len(meta["disturbance_config"]) == 1
    assert any(f["divergence_state"] == "CRITICAL" for f in frames)
    hold_frames = [f for f in frames if f["recovery_state"] == "SAFE_HOLD"]
    assert len(hold_frames) >= 10
    for f in frames:
        assert all(abs(a) <= JOINT_LIMIT_RAD + 1e-9 for a in f["applied_action"])


def test_incomplete_episode_handled_safely_on_interruption(tmp_path: Path) -> None:
    """Incomplete/aborted episodes flush valid JSONL frames and mark metadata incomplete."""
    trace_dir = tmp_path / "traces"
    with TraceRecorder(output_dir=trace_dir, recording_hz=50.0) as recorder:
        recorder.start_episode(
            task_description="aborted episode",
            physics_frequency_hz=500.0,
            initial_joint_positions=[0.35, -0.70],
            controller_config={"type": "SineWaveController"},
            disturbance_config=[],
        )
        for i in range(5):
            recorder.record_frame(
                sim_time=i * 0.02,
                joint_positions=[0.35, -0.70],
                joint_velocities=[0.0, 0.0],
                desired_joint_positions=[0.35, -0.70],
                end_effector_pos=[0.017, 0.0, 1.411],
                applied_action=[0.35, -0.70],
                divergence_state="NORMAL",
                recovery_state="NORMAL",
                is_observation_fresh=True,
            )
        # Exit context without calling finalize_episode()

    frames = load_trace_frames(trace_dir / "episode_0000.jsonl")
    meta = load_trace_metadata(trace_dir / "episode_0000.meta.json")
    assert len(frames) == 5
    assert meta["complete"] is False
    assert meta["episode_termination_reason"] == "incomplete"
    assert meta["num_frames"] == 5


def test_non_divisible_recording_frequency_raises(tmp_path: Path) -> None:
    """Reject recording_hz that does not evenly divide physics_hz."""
    recorder = TraceRecorder(output_dir=tmp_path / "traces", recording_hz=33.0)
    with pytest.raises(ValueError, match="evenly divide"):
        recorder.start_episode(
            task_description="bad rate",
            physics_frequency_hz=500.0,
            initial_joint_positions=[0.35, -0.70],
            controller_config={},
            disturbance_config=[],
        )
