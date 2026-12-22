"""Milestone 11B tests: sweep reproducibility, continuity, classification & safety fallbacks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from r3ai.bc_v3_qualification import V3_C_DIR, build_v3_c_freeze_manifest
from r3ai.operating_envelope import (
    DEFAULT_ENVELOPE_JSON,
    build_operating_envelope_scenarios,
    classify_envelope_result,
    collect_11b_forbidden_seeds,
    evaluate_envelope_scenarios,
    verify_envelope_continuity,
)


def test_sweep_reproducibility_seed_isolation_and_continuity() -> None:
    specs_a = build_operating_envelope_scenarios(Path("."))
    specs_b = build_operating_envelope_scenarios(Path("."))
    assert len(specs_a) == len(specs_b) == 74

    for sa, sb in zip(specs_a, specs_b):
        assert sa.seed == sb.seed
        assert sa.label == sb.label
        assert sa.initial_qpos == sb.initial_qpos
        assert sa.controller.desired_joint_positions(1.0) == sb.controller.desired_joint_positions(1.0)

    forbidden = collect_11b_forbidden_seeds(Path("."))
    seeds = [s.seed for s in specs_a]
    assert len(set(seeds)) == 74
    assert not (set(seeds) & forbidden)

    continuity = verify_envelope_continuity(specs_a)
    assert continuity["all_verified"] is True
    assert continuity["max_pos_vel_consistency_err_rad_s"] < 1e-6


def test_envelope_classification_logic_is_deterministic() -> None:
    assert (
        classify_envelope_result(
            bc_uptime_pct=100.0,
            fallbacks=[],
            warning_events=0,
            bc_only_mae_rad=0.010,
            bc_only_max_err_rad=0.035,
        )
        == "SUPPORTED_CLEAN"
    )
    assert (
        classify_envelope_result(
            bc_uptime_pct=100.0,
            fallbacks=[],
            warning_events=0,
            bc_only_mae_rad=0.030,
            bc_only_max_err_rad=0.070,
        )
        == "DEGRADED_HIGH_LAG"
    )
    assert (
        classify_envelope_result(
            bc_uptime_pct=8.0,
            fallbacks=["INPUT_OOD_RANGE"],
            warning_events=0,
            bc_only_mae_rad=0.014,
            bc_only_max_err_rad=0.080,
        )
        == "GATED_OOD"
    )
    assert (
        classify_envelope_result(
            bc_uptime_pct=0.5,
            fallbacks=["DIVERGENCE_WARNING"],
            warning_events=2,
            bc_only_mae_rad=0.20,
            bc_only_max_err_rad=0.35,
        )
        == "GATED_DIVERGENCE"
    )
    assert (
        classify_envelope_result(
            bc_uptime_pct=5.0,
            fallbacks=["SLEW_LIMIT_EXCEEDED"],
            warning_events=0,
            bc_only_mae_rad=0.010,
            bc_only_max_err_rad=0.03,
        )
        == "GATED_SLEW"
    )


def test_envelope_safety_gates_and_saved_results_integrity() -> None:
    specs = build_operating_envelope_scenarios(Path("."))
    by_label = {s.label: s for s in specs}

    # Verify representative boundary scenarios: clean blend vs OOD fast blend vs divergence unblended + OOD fast PtP.
    subset = [
        by_label["amp_0.75rad"],
        by_label["ptp_1.4rad_0.55s"],
        by_label["blend_0.12s"],
        by_label["blend_0.30s"],
        by_label["blend_0.00s"],
    ]
    rows = evaluate_envelope_scenarios(subset, v3_c_dir=V3_C_DIR)
    rmap = {r["label"]: r for r in rows}

    assert rmap["amp_0.75rad"]["envelope_class"] == "SUPPORTED_CLEAN"
    assert rmap["ptp_1.4rad_0.55s"]["envelope_class"] == "GATED_OOD"
    assert rmap["blend_0.12s"]["envelope_class"] == "GATED_OOD"
    assert rmap["blend_0.30s"]["envelope_class"] == "SUPPORTED_CLEAN"
    assert rmap["blend_0.00s"]["envelope_class"] == "GATED_DIVERGENCE"

    for row in rows:
        assert row["safety"]["unsafe_recovery_writes"] == 0
        assert row["safety"]["invalid_ctrl_detected"] is False
        assert row["safety"]["slew_violations_applied"] == 0

    if DEFAULT_ENVELOPE_JSON.exists():
        saved = json.loads(DEFAULT_ENVELOPE_JSON.read_text(encoding="utf-8"))
        manifest = build_v3_c_freeze_manifest(V3_C_DIR)
        assert saved["post_run_hash_verified"] is True
        assert saved["frozen_v3_c_hashes"] == manifest["hashes_sha256"]
        assert saved["num_scenarios"] == 74
        assert saved["summary"]["safety_totals"]["unsafe_recovery_writes"] == 0
        assert saved["summary"]["safety_totals"]["invalid_ctrl_episodes"] == 0
        assert saved["summary"]["safety_totals"]["slew_violations_applied"] == 0
