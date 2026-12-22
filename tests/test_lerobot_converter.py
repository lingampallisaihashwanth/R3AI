"""Tests for Milestone 8 R3AI -> LeRobotDataset converter and validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from r3ai.lerobot_converter import (
    ACTION_NAMES,
    DEFAULT_FPS,
    DEFAULT_REPO_ID,
    LEROBOT_FEATURES,
    OBSERVATION_STATE_NAMES,
    convert_traces_to_lerobot,
    extract_state_and_action,
    load_source_episodes,
    validate_lerobot_dataset,
)


def _write_synthetic_episode(
    trace_dir: Path,
    *,
    episode_index: int,
    num_frames: int,
    task_description: str,
    phase_offset: float,
) -> None:
    """Create a valid 50 Hz synthetic R3AI trace episode (.jsonl + .meta.json)."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    stem = f"episode_{episode_index:04d}"
    jsonl_path = trace_dir / f"{stem}.jsonl"
    meta_path = trace_dir / f"{stem}.meta.json"

    frames = []
    for k in range(num_frames):
        sim_time = k / float(DEFAULT_FPS)
        q0 = float(0.4 * np.sin(sim_time + phase_offset))
        q1 = float(-0.6 + 0.3 * np.cos(sim_time + phase_offset))
        qd0 = float(0.4 * np.cos(sim_time + phase_offset))
        qd1 = float(-0.3 * np.sin(sim_time + phase_offset))
        qdes0 = float(0.42 * np.sin(sim_time + phase_offset))
        qdes1 = float(-0.58 + 0.3 * np.cos(sim_time + phase_offset))
        ee = [0.25 + 0.1 * q0, 0.0, 0.35 + 0.1 * q1]
        ctrl = [float(np.clip(qdes0 + 0.05 * qd0, -2.25, 2.25)), float(np.clip(qdes1 + 0.04 * qd1, -2.25, 2.25))]
        frames.append(
            {
                "episode_index": episode_index,
                "frame_index": k,
                "sim_time": sim_time,
                "joint_positions": [q0, q1],
                "joint_velocities": [qd0, qd1],
                "desired_joint_positions": [qdes0, qdes1],
                "end_effector_pos": ee,
                "applied_action": ctrl,
                "divergence_state": "NORMAL",
                "recovery_state": "NORMAL",
                "is_observation_fresh": True,
            }
        )

    jsonl_path.write_text("\n".join(json.dumps(row) for row in frames) + "\n", encoding="utf-8")
    meta = {
        "episode_index": episode_index,
        "task_description": task_description,
        "physics_frequency_hz": 500.0,
        "recording_frequency_hz": float(DEFAULT_FPS),
        "initial_joint_positions": frames[0]["joint_positions"],
        "controller_config": {"type": "SineWaveController"},
        "disturbance_config": [],
        "episode_termination_reason": "completed",
        "complete": True,
        "num_frames": num_frames,
        "duration_s": (num_frames - 1) / float(DEFAULT_FPS),
        "trace_file": f"{stem}.jsonl",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def test_feature_schema_matches_milestone8_spec() -> None:
    """Feature names, shapes, and float32 dtypes match the finalized Milestone 8 schema."""
    assert OBSERVATION_STATE_NAMES == [
        "shoulder_position",
        "elbow_position",
        "shoulder_velocity",
        "elbow_velocity",
        "desired_shoulder_position",
        "desired_elbow_position",
        "end_effector_x",
        "end_effector_y",
        "end_effector_z",
    ]
    assert ACTION_NAMES == ["shoulder_actuator_ctrl", "elbow_actuator_ctrl"]
    assert LEROBOT_FEATURES["observation.state"]["dtype"] == "float32"
    assert LEROBOT_FEATURES["observation.state"]["shape"] == (9,)
    assert LEROBOT_FEATURES["action"]["dtype"] == "float32"
    assert LEROBOT_FEATURES["action"]["shape"] == (2,)


def test_extract_state_and_action_order_and_validation() -> None:
    """State/action packing preserves exact order, float32 dtype, and rejects invalid inputs."""
    sample = {
        "joint_positions": [0.1, -0.2],
        "joint_velocities": [0.3, -0.4],
        "desired_joint_positions": [0.15, -0.18],
        "end_effector_pos": [0.4, 0.0, 0.5],
        "applied_action": [0.16, -0.19],
    }
    state, action = extract_state_and_action(sample)
    assert state.dtype == np.float32
    assert action.dtype == np.float32
    assert state.shape == (9,)
    assert action.shape == (2,)
    np.testing.assert_allclose(state, [0.1, -0.2, 0.3, -0.4, 0.15, -0.18, 0.4, 0.0, 0.5], rtol=0, atol=1e-6)
    np.testing.assert_allclose(action, [0.16, -0.19], rtol=0, atol=1e-6)

    with pytest.raises(ValueError, match="Non-finite"):
        bad_nan = dict(sample, applied_action=[float("nan"), 0.0])
        extract_state_and_action(bad_nan)

    with pytest.raises(ValueError, match="exceeds actuator ctrl limit"):
        bad_bound = dict(sample, applied_action=[3.0, 0.0])
        extract_state_and_action(bad_bound)


def test_eval_directory_rejected_from_training_source(tmp_path: Path) -> None:
    """Directories named *eval* are blocked from being loaded/converted as training data."""
    eval_dir = tmp_path / "traces_eval"
    _write_synthetic_episode(
        eval_dir,
        episode_index=0,
        num_frames=5,
        task_description="held-out evaluation",
        phase_offset=0.0,
    )
    with pytest.raises(ValueError, match="evaluation directory"):
        load_source_episodes(eval_dir)


def test_convert_and_validate_synthetic_roundtrip(tmp_path: Path) -> None:
    """End-to-end conversion and validation on synthetic multi-episode traces."""
    pytest.importorskip("lerobot")

    src_dir = tmp_path / "traces"
    out_dir = tmp_path / "lerobot_out"
    _write_synthetic_episode(
        src_dir,
        episode_index=0,
        num_frames=12,
        task_description="task alpha",
        phase_offset=0.0,
    )
    _write_synthetic_episode(
        src_dir,
        episode_index=1,
        num_frames=15,
        task_description="task beta",
        phase_offset=0.7,
    )

    conv = convert_traces_to_lerobot(src_dir, out_dir, repo_id="local/test_r3ai")
    assert conv.fps == 50
    assert conv.use_videos is False
    assert conv.num_episodes == 2
    assert conv.num_frames == 27
    assert conv.tasks == ["task alpha", "task beta"]
    assert (out_dir / "meta" / "info.json").exists()
    assert (out_dir / "meta" / "stats.json").exists()
    assert (out_dir / "meta" / "tasks.parquet").exists()
    assert not (out_dir / "videos").exists()

    with pytest.raises(FileExistsError):
        convert_traces_to_lerobot(src_dir, out_dir, repo_id="local/test_r3ai", overwrite=False)

    val = validate_lerobot_dataset(src_dir, out_dir, repo_id="local/test_r3ai")
    assert val.passed is True, f"Validation errors: {val.errors}"
    assert val.num_episodes == 2
    assert val.num_frames == 27
    assert val.nan_or_inf_count == 0
    assert val.max_state_abs_diff < 1e-6
    assert val.max_action_abs_diff < 1e-6
    assert val.max_timestamp_abs_diff < 1e-4


def test_converter_blocks_eval_source_dir(tmp_path: Path) -> None:
    """Converter enforces strict separation between training and traces_eval."""
    pytest.importorskip("lerobot")

    eval_dir = tmp_path / "traces_eval"
    _write_synthetic_episode(
        eval_dir,
        episode_index=0,
        num_frames=6,
        task_description="held-out trajectory",
        phase_offset=0.2,
    )
    with pytest.raises(ValueError, match="evaluation directory"):
        convert_traces_to_lerobot(eval_dir, tmp_path / "lerobot_eval_blocked")


def test_converted_r3ai_training_dataset_matches_traces() -> None:
    """Validate the converted local R3AI training dataset against traces/ (45 eps, 10,159 frames)."""
    pytest.importorskip("lerobot")

    project_root = Path(__file__).resolve().parents[1]
    traces_dir = project_root / "traces"
    dataset_dir = project_root / "lerobot_dataset"
    if not traces_dir.exists() or not dataset_dir.exists():
        pytest.skip("Converted local dataset or traces/ directory not present.")

    val = validate_lerobot_dataset(traces_dir, dataset_dir, repo_id=DEFAULT_REPO_ID)
    assert val.passed is True, f"Validation errors: {val.errors}"
    assert val.num_episodes == 45
    assert val.num_frames == 10159
    assert val.fps == 50
    assert val.use_videos is False
    assert val.nan_or_inf_count == 0
    assert val.max_state_abs_diff < 1e-6
    assert val.max_action_abs_diff < 1e-6
    assert val.max_timestamp_abs_diff < 1e-4
    assert "held-out trajectory generalization evaluation" not in val.tasks
