"""Milestone 10G tests: v3_c freeze manifest, 60-scenario isolation, segregation & safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from r3ai.bc_v3_qualification import (
    DEFAULT_QUAL_MANIFEST_JSON,
    DEFAULT_QUAL_RESULTS_JSON,
    V3_C_DIR,
    BCV3ControlConfig,
    SupervisedBCV3Controller,
    build_qualification_scenarios,
    build_v3_c_freeze_manifest,
    collect_all_prior_seeds,
    evaluate_qualification_arm,
    run_generalization_audit,
)
from r3ai.bc_v3_runtime import V3_SCHEMA_NAMES, V3_STATE_DIM, V3_WINDOW_SIZE
from r3ai.robot import JOINT_LIMIT_RAD
from supervisor.divergence_monitor import DivergenceConfig
from supervisor.recovery_manager import RecoveryConfig


def test_v3_c_freeze_manifest_hashes_and_schema() -> None:
    manifest = build_v3_c_freeze_manifest(V3_C_DIR)
    assert manifest["model_name"] == "v3_c"
    assert manifest["architecture"] == "v3_residual_anchor"
    assert tuple(manifest["input_schema"]) == V3_SCHEMA_NAMES
    assert manifest["state_dim"] == V3_STATE_DIM == 11
    assert manifest["window_size"] == V3_WINDOW_SIZE == 4
    assert manifest["flattened_input_dim"] == 44
    assert manifest["parameter_count"] == 22530

    thresholds = manifest["frozen_safety_thresholds"]
    assert thresholds["joint_and_ctrl_limit_rad"] == JOINT_LIMIT_RAD == 2.25
    assert thresholds["max_slew_rad"] == 0.25
    assert thresholds["warning_threshold_rad"] == DivergenceConfig().warning_threshold_rad == 0.12
    assert thresholds["critical_threshold_rad"] == DivergenceConfig().critical_threshold_rad == 0.32
    assert thresholds["max_observation_age_s"] == DivergenceConfig().max_observation_age_s == 0.15
    assert thresholds["recovery_max_hold_error_rad"] == RecoveryConfig().max_hold_error_rad == 0.12

    if DEFAULT_QUAL_MANIFEST_JSON.exists():
        saved = json.loads(DEFAULT_QUAL_MANIFEST_JSON.read_text(encoding="utf-8"))
        assert saved["hashes_sha256"] == manifest["hashes_sha256"]


def test_qualification_scenario_counts_and_disjoint_seeds() -> None:
    specs = build_qualification_scenarios(Path("."))
    assert len(specs) == 60
    by_cat: dict[str, int] = {}
    for s in specs:
        by_cat[s.category] = by_cat.get(s.category, 0) + 1
    assert by_cat == {
        "nominal": 20,
        "multi_start": 10,
        "varied_trajectory": 10,
        "corrective_movement": 5,
        "small_disturbance": 5,
        "large_disturbance": 5,
        "sensor_fault": 5,
    }
    long_nom = [s for s in specs if s.category == "nominal" and s.duration_s >= 15.0]
    assert len(long_nom) == 5

    prior = collect_all_prior_seeds(Path("."))
    q_seeds = [s.seed for s in specs]
    assert len(set(q_seeds)) == 60
    assert not (set(q_seeds) & prior)


def test_writer_segregation_supervisor_priority_and_fault_safety() -> None:
    specs = build_qualification_scenarios(Path("."))
    # Representative 5 scenarios: nominal(0), corrective(40), large_dist(50), stale_delay(57), delay+dist(59).
    subset = [specs[0], specs[40], specs[50], specs[57], specs[59]]

    res = evaluate_qualification_arm(
        subset,
        arm_name="BC_v3_C",
        bc_obj_factory=lambda: SupervisedBCV3Controller(
            BCV3ControlConfig(
                checkpoint_path=V3_C_DIR / "checkpoint.pt",
                norm_stats_path=V3_C_DIR / "normalization_stats.json",
            )
        ),
    )

    safety = res["safety_checks"]
    assert safety["unsafe_recovery_writes"] == 0
    assert safety["invalid_ctrl_detected"] is False
    assert safety["slew_violations_applied"] == 0
    assert safety["single_writer_step_mismatch_episodes"] == 0

    seg = res["segregated_by_writer"]
    assert seg["bc_policy"]["frames"] > 0
    assert seg["sine_wave_controller"]["frames"] > 0
    assert seg["recovery_manager"]["frames"] > 0
    assert seg["bc_policy"]["action_deltas"]["reversal_frequency"] == 0.0

    # Verify stale observation delay (57) and delay+disturbance (59) triggered safe fallback & recovery.
    ep_by_seed = {ep["seed"]: ep for ep in res["per_episode"]}
    assert ep_by_seed[50000]["fallbacks"] == []
    assert ep_by_seed[50300]["fallbacks"] == []
    assert ep_by_seed[50500]["safe_hold_entries"] >= 1
    assert ep_by_seed[50500]["recovery_completions"] >= 1
    assert ep_by_seed[50602]["fallbacks"] == ["STALE_OBSERVATION"]
    assert ep_by_seed[50602]["stale_observation_ticks"] > 0
    assert ep_by_seed[50604]["safe_hold_entries"] >= 1
    assert ep_by_seed[50604]["recovery_completions"] >= 1


def test_generalization_audit_and_saved_results_integrity() -> None:
    audit = run_generalization_audit(
        v3_c_ckpt=V3_C_DIR / "checkpoint.pt",
        v3_c_stats=V3_C_DIR / "normalization_stats.json",
        project_root=Path("."),
    )
    by_name = {p["probe"]: p for p in audit["probes"]}
    assert by_name["low_amplitude_0.18rad"]["bc_uptime_pct"] == 100.0
    assert by_name["high_frequency_0.65Hz"]["bc_uptime_pct"] == 100.0
    # Extreme 0.95 Hz reference exceeds training z-score envelope -> clean INPUT_OOD_RANGE gate.
    assert by_name["extreme_ood_freq_0.95Hz"]["bc_uptime_pct"] == 0.0
    assert by_name["extreme_ood_freq_0.95Hz"]["fallbacks"] == ["INPUT_OOD_RANGE"]

    if DEFAULT_QUAL_RESULTS_JSON.exists():
        saved = json.loads(DEFAULT_QUAL_RESULTS_JSON.read_text(encoding="utf-8"))
        manifest = build_v3_c_freeze_manifest(V3_C_DIR)
        assert saved["post_run_hash_verified"] is True
        assert saved["num_scenarios"] == 60
        assert saved["model_freeze_manifest"]["hashes_sha256"] == manifest["hashes_sha256"]
