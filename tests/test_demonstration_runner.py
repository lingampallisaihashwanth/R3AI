"""Tests for Milestone 7: Reproducible Demonstration Generation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from demonstration_runner import generate_demonstrations
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import load_trace_frames, load_trace_metadata


def test_demonstration_generation_is_reproducible_and_isolated(tmp_path: Path) -> None:
    """Same seeds yield identical frames; train and eval directories remain isolated."""
    res1 = generate_demonstrations(
        train_dir=tmp_path / "run1_train",
        eval_dir=tmp_path / "run1_eval",
        n_multi_start=2,
        n_varied_trajectory=2,
        n_corrective=2,
        n_eval=3,
        verbose=False,
    )
    res2 = generate_demonstrations(
        train_dir=tmp_path / "run2_train",
        eval_dir=tmp_path / "run2_eval",
        n_multi_start=2,
        n_varied_trajectory=2,
        n_corrective=2,
        n_eval=3,
        verbose=False,
    )

    assert len(res1.train_episodes) == 6
    assert len(res1.eval_episodes) == 3
    assert res1.train_audit.integrity_passed is True
    assert res1.eval_audit.integrity_passed is True

    # Compare every frame across runs for exact seed reproducibility.
    for idx in range(6):
        f1 = load_trace_frames(tmp_path / "run1_train" / f"episode_{idx:04d}.jsonl")
        f2 = load_trace_frames(tmp_path / "run2_train" / f"episode_{idx:04d}.jsonl")
        assert f1 == f2

    # Check required Milestone 7 metadata fields and category separation.
    for idx in range(6):
        meta = load_trace_metadata(tmp_path / "run1_train" / f"episode_{idx:04d}.meta.json")
        assert meta["seed"] is not None
        assert meta["episode_category"] in {"multi_start", "varied_trajectory", "corrective_movement"}
        assert "shoulder_phase_rad" in meta["trajectory_parameters"]
        assert "planned_duration_s" in meta["trajectory_parameters"]
        assert meta["episode_termination_reason"] == "completed"

    for idx in range(3):
        eval_meta = load_trace_metadata(tmp_path / "run1_eval" / f"episode_{idx:04d}.meta.json")
        assert eval_meta["episode_category"].startswith("eval_")


def test_corrective_episodes_converge_without_false_recovery(tmp_path: Path) -> None:
    """Corrective episodes start off-trajectory and smoothly converge cleanly."""
    res = generate_demonstrations(
        train_dir=tmp_path / "train",
        eval_dir=tmp_path / "eval",
        n_multi_start=0,
        n_varied_trajectory=0,
        n_corrective=3,
        n_eval=0,
        verbose=False,
    )

    assert len(res.train_episodes) == 3
    for meta in res.train_episodes:
        frames = load_trace_frames(tmp_path / "train" / meta.trace_file)
        assert meta.episode_category == "corrective_movement"
        assert all(f["divergence_state"] == "NORMAL" for f in frames)
        assert all(f["recovery_state"] == "NORMAL" for f in frames)
        # Verify final joint position converges near desired trajectory.
        last = frames[-1]
        for i in range(2):
            assert abs(last["joint_positions"][i] - last["desired_joint_positions"][i]) < 0.05


def test_does_not_overwrite_existing_episodes_and_rejects_same_eval_dir(tmp_path: Path) -> None:
    """Existing episode_0000.jsonl must be preserved; train_dir and eval_dir must differ."""
    train_dir = tmp_path / "traces"
    eval_dir = tmp_path / "traces_eval"

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=0.4,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=train_dir,
            task_description="pre-existing episode",
        )
    )
    original_content = (train_dir / "episode_0000.jsonl").read_text(encoding="utf-8")

    generate_demonstrations(
        train_dir=train_dir,
        eval_dir=eval_dir,
        n_multi_start=1,
        n_varied_trajectory=1,
        n_corrective=0,
        n_eval=1,
        verbose=False,
    )

    assert (train_dir / "episode_0000.jsonl").read_text(encoding="utf-8") == original_content
    assert (train_dir / "episode_0001.jsonl").exists()
    assert (train_dir / "episode_0002.jsonl").exists()

    with pytest.raises(ValueError, match="separate"):
        generate_demonstrations(train_dir=train_dir, eval_dir=train_dir, verbose=False)
