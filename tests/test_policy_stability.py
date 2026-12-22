"""Automated tests for Milestone 10E policy stability analysis and shadow smoothing."""

from __future__ import annotations

from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from r3ai.dagger_robustness import V2_CKPT_PATH, V2_STATS_PATH
from r3ai.policy_stability import (
    DEFAULT_STABILITY_JSON,
    ELEVEN_D_SCHEMA_NAMES,
    analyze_all_30_slew_events,
    verify_desired_velocity_exactness,
)
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH
from supervisor.divergence_monitor import DivergenceConfig
from supervisor.recovery_manager import RecoveryConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIG_CKPT = PROJECT_ROOT / DEFAULT_CHECKPOINT_PATH
ORIG_STATS = PROJECT_ROOT / DEFAULT_NORM_STATS_PATH
V2_CKPT = PROJECT_ROOT / V2_CKPT_PATH
V2_STATS = PROJECT_ROOT / V2_STATS_PATH


def test_desired_velocity_feedforward_is_exact_and_11d_schema_valid() -> None:
    """target_velocity_at() matches SineWaveController.apply() exactly without FD lag."""
    res = verify_desired_velocity_exactness()
    assert res["exact_match_max_err_rad"] < 1e-12
    assert res["backward_fd_50hz_lag_err_max_rad_s"] > 0.05
    assert res["steps_verified"] == 800
    assert len(ELEVEN_D_SCHEMA_NAMES) == 11
    assert res["proposed_11d_schema"] == list(ELEVEN_D_SCHEMA_NAMES)


def test_safety_thresholds_and_artifacts_preserved() -> None:
    """DivergenceConfig, RecoveryConfig, and existing datasets/checkpoints remain untouched."""
    div_cfg = DivergenceConfig()
    rec_cfg = RecoveryConfig()
    assert div_cfg.warning_threshold_rad == pytest.approx(0.12)
    assert div_cfg.critical_threshold_rad == pytest.approx(0.32)
    assert rec_cfg.default_ctrl_limit_rad == pytest.approx(2.25)
    assert len(list((PROJECT_ROOT / "traces").glob("episode_*.jsonl"))) >= 45
    assert all((PROJECT_ROOT / "traces" / f"episode_{i:04d}.jsonl").exists() for i in range(45))
    assert len(list((PROJECT_ROOT / "traces_bc_agg").glob("episode_*.jsonl"))) == 40
    assert len(list((PROJECT_ROOT / "traces_eval").glob("episode_*.jsonl"))) >= 8
    assert all((PROJECT_ROOT / "traces_eval" / f"episode_{i:04d}.jsonl").exists() for i in range(8))


def test_stability_study_results_and_30_slew_events_if_present() -> None:
    """Verify full 30-event slew analysis and shadow smoothing study metrics when executed."""
    study_path = PROJECT_ROOT / DEFAULT_STABILITY_JSON
    if not V2_CKPT.exists() or not ORIG_CKPT.exists():
        pytest.skip("Trained BC checkpoints not present.")
    if not study_path.exists():
        # Run live slew verification at least for exact 30 events if JSON absent.
        slew_res = analyze_all_30_slew_events(v2_ckpt=V2_CKPT, v2_stats=V2_STATS)
        assert slew_res["total_slew_events"] == 30
        return

    import json

    data = json.loads(study_path.read_text(encoding="utf-8"))
    s1 = data["step1_slew_oscillation_analysis"]
    assert s1["total_slew_events"] == 30
    assert s1["m10c_count"] == 14
    assert s1["m10d_count"] == 16
    for ev in s1["events"]:
        assert len(ev["observation_history_4x9"]) == 4
        assert len(ev["desired_joint_velocities"]) == 2
        assert len(ev["teacher_action"]) == 2
        assert ev["max_abs_bc_delta"] > 0.25

    s3 = data["step3_temporal_consistency"]
    assert set(("teacher", "original_bc", "dagger_bc_v2")).issubset(s3.keys())
    s5 = data["step5_shadow_smoothing"]["candidates"]
    assert "v2_raw" in s5 and "ema_0.70" in s5 and "ema_0.50" in s5
