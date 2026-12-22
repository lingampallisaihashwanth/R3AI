"""Tests for Milestone 10B non-mutating expert oracle, DAgger collection, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from r3ai.controller import SineWaveController
from r3ai.dagger_pipeline import (
    DEFAULT_DAGGER_DIR,
    DaggerScenarioSpec,
    collect_dagger_dataset,
    validate_dagger_dataset,
    verify_expert_oracle_non_mutating,
)
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = PROJECT_ROOT / DEFAULT_CHECKPOINT_PATH
STATS_PATH = PROJECT_ROOT / DEFAULT_NORM_STATS_PATH


def test_expert_oracle_is_non_mutating_and_bit_exact() -> None:
    """SineWaveController.compute_action matches apply() identically without mutating state."""
    result = verify_expert_oracle_non_mutating()
    assert result["verified"] is True
    assert result["physics_steps_checked"] == 2000
    assert result["arbitrary_states_checked"] == 100
    assert result["max_live_compute_vs_apply_diff"] == 0.0
    assert result["max_scratch_state_vs_apply_diff"] == 0.0


@pytest.mark.parametrize("protected_name", ["traces", "traces_eval", "lerobot_dataset"])
def test_collection_refuses_protected_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protected_name: str
) -> None:
    """DAgger collection must never overwrite traces/, traces_eval/, or lerobot_dataset/."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="protected directory"):
        collect_dagger_dataset(
            output_dir=tmp_path / protected_name,
            checkpoint_path=CKPT_PATH,
            norm_stats_path=STATS_PATH,
            scenarios=[],
        )


def test_collect_and_validate_synthetic_dagger_subset(tmp_path: Path) -> None:
    """Collect 2 small DAgger episodes into tmp_path and validate all quality & label checks."""
    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    base = SineWaveController()
    specs = [
        DaggerScenarioSpec(
            episode_index=0,
            seed=20000,
            category="nominal",
            controller_params={
                "type": "SineWaveController",
                "shoulder_center": base.shoulder_center,
                "shoulder_amplitude": base.shoulder_amplitude,
                "shoulder_freq_hz": base.shoulder_freq_hz,
                "shoulder_phase_rad": base.shoulder_phase_rad,
                "elbow_center": base.elbow_center,
                "elbow_amplitude": base.elbow_amplitude,
                "elbow_freq_hz": base.elbow_freq_hz,
                "elbow_phase_rad": base.elbow_phase_rad,
                "enable_feedforward": base.enable_feedforward,
            },
            initial_qpos=None,
            duration_s=1.6,
        ),
        DaggerScenarioSpec(
            episode_index=1,
            seed=20001,
            category="multi_start",
            controller_params={
                "type": "SineWaveController",
                "shoulder_center": 0.1,
                "shoulder_amplitude": 0.45,
                "shoulder_freq_hz": 0.35,
                "shoulder_phase_rad": 1.57,
                "elbow_center": -0.6,
                "elbow_amplitude": 0.45,
                "elbow_freq_hz": 0.45,
                "elbow_phase_rad": 1.57,
                "enable_feedforward": True,
            },
            initial_qpos=(0.40, -0.35),
            duration_s=1.6,
        ),
    ]

    agg_out = tmp_path / "traces_bc_agg_test"
    col_res = collect_dagger_dataset(
        output_dir=agg_out,
        checkpoint_path=CKPT_PATH,
        norm_stats_path=STATS_PATH,
        scenarios=specs,
        clean=True,
    )
    assert col_res["episodes_collected"] == 2
    assert col_res["total_bc_frames"] > 10

    val_res = validate_dagger_dataset(
        agg_dir=agg_out,
        orig_traces_dir=PROJECT_ROOT / "traces",
        norm_stats_path=STATS_PATH,
    )
    assert val_res["valid"] is True
    assert val_res["episodes"] == 2
    assert val_res["duplicate_observation_states"] == 0
    assert val_res["max_desired_pos_diff_rad"] < 1e-6
    assert val_res["max_expert_vs_fresh_fwd_diff_rad"] < 0.005
    assert val_res["max_window_continuity_diff"] < 1e-5


def test_workspace_traces_bc_agg_if_present() -> None:
    """Validate actual workspace traces_bc_agg/ while confirming traces/ and traces_eval/ intact."""
    agg_dir = PROJECT_ROOT / DEFAULT_DAGGER_DIR
    if not agg_dir.exists() or not any(agg_dir.glob("episode_*.jsonl")):
        pytest.skip("traces_bc_agg/ not generated yet.")

    traces_eps = sorted((PROJECT_ROOT / "traces").glob("episode_*.jsonl"))
    eval_eps = sorted((PROJECT_ROOT / "traces_eval").glob("episode_*.jsonl"))
    assert len(traces_eps) >= 45
    assert len(eval_eps) >= 8
    assert all((PROJECT_ROOT / "traces" / f"episode_{i:04d}.jsonl").exists() for i in range(45))
    assert all((PROJECT_ROOT / "traces_eval" / f"episode_{i:04d}.jsonl").exists() for i in range(8))

    val_res = validate_dagger_dataset(
        agg_dir=agg_dir,
        orig_traces_dir=PROJECT_ROOT / "traces",
        norm_stats_path=STATS_PATH,
    )
    assert val_res["valid"] is True
    assert val_res["episodes"] >= 30
    assert val_res["total_frames"] >= 500
    assert val_res["duplicate_observation_states"] == 0
    assert val_res["max_desired_pos_diff_rad"] < 1e-6
    assert val_res["max_expert_vs_fresh_fwd_diff_rad"] < 0.005
