"""Tests for R3AI Milestone 10: Generalization Testing."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from r3ai.generalization_eval import (
    DEFAULT_GENERALIZATION_OUTPUT_DIR,
    build_generalization_scenarios,
    run_generalization_evaluation,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_tree(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_generalization_matrix_covers_all_six_dimensions_and_seeds() -> None:
    """Verify Milestone 10 covers all 6 dimensions with unique seeds."""
    specs = build_generalization_scenarios()
    dims = {s.dimension for s in specs}
    assert dims == {
        "initial_positions",
        "amp_freq",
        "movement_speeds",
        "simultaneous_disturbances",
        "sensor_delay_stale",
        "timing_seed",
    }
    assert len(specs) == 26
    assert len({s.seed for s in specs}) == 26
    assert any(len(s.disturbances) >= 2 for s in specs)
    assert any(s.sensor_faults is not None for s in specs)


def test_generalization_false_alarms_and_stale_recovery_guard(tmp_path: Path) -> None:
    """Clean baselines raise 0 false alarms; transient stale recovers only when fresh; persistent stale holds."""
    by_id = {s.scenario_id: s for s in build_generalization_scenarios()}
    subset = [
        by_id["init_pose_clean_b"],
        by_id["speed_very_fast_clean"],
        by_id["delay_stale_transient"],
        by_id["delay_stale_persistent"],
    ]

    res = run_generalization_evaluation(scenarios=subset, output_dir=tmp_path / "gen_faults")
    rows = {r["scenario_id"]: r for r in res["scenarios"]}

    assert rows["init_pose_clean_b"]["false_alarm_warning_frames"] == 0
    assert rows["init_pose_clean_b"]["false_alarm_critical_frames"] == 0
    assert rows["init_pose_clean_b"]["safe_hold_entries"] == 0

    assert rows["speed_very_fast_clean"]["false_alarm_warning_frames"] == 0
    assert rows["speed_very_fast_clean"]["false_alarm_safe_hold_entries"] == 0
    assert rows["speed_very_fast_clean"]["bounds_respected"] is True

    assert rows["delay_stale_transient"]["stale_frame_count"] >= 40
    assert rows["delay_stale_transient"]["safe_hold_entries"] >= 1
    assert rows["delay_stale_transient"]["recovery_successful"] is True

    assert rows["delay_stale_persistent"]["safe_hold_entries"] >= 1
    assert rows["delay_stale_persistent"]["recovery_successful"] is False
    assert rows["delay_stale_persistent"]["final_recovery_state"] == "SAFE_HOLD"
    assert rows["delay_stale_persistent"]["expectation_met"] is True


def test_simultaneous_disturbance_detection_and_recovery(tmp_path: Path) -> None:
    """Simultaneous shoulder + elbow disturbances classify as disturbance_multi and recover boundedly."""
    by_id = {s.scenario_id: s for s in build_generalization_scenarios()}
    subset = [
        by_id["simul_both_small"],
        by_id["simul_opposite_sign_large"],
    ]
    res = run_generalization_evaluation(scenarios=subset, output_dir=tmp_path / "gen_simul")
    rows = {r["scenario_id"]: r for r in res["scenarios"]}

    assert rows["simul_both_small"]["episode_category_metadata"] == "disturbance_multi"
    assert rows["simul_both_small"]["any_warning"] is True
    assert rows["simul_both_small"]["safe_hold_entries"] == 0

    assert rows["simul_opposite_sign_large"]["episode_category_metadata"] == "disturbance_multi"
    assert rows["simul_opposite_sign_large"]["any_critical"] is True
    assert rows["simul_opposite_sign_large"]["safe_hold_entries"] >= 1
    assert rows["simul_opposite_sign_large"]["recovery_successful"] is True
    assert rows["simul_opposite_sign_large"]["bounds_respected"] is True
    assert res["summary"]["mislabeled_nominal_count"] == 0


def test_generalization_subset_reports_and_artifact_preservation(tmp_path: Path) -> None:
    """Reports write JSON/CSV/MD cleanly while leaving existing traces & frozen BC v3-C untouched."""
    protected = [
        REPO_ROOT / "traces",
        REPO_ROOT / "traces_eval",
        REPO_ROOT / "traces_bc_agg",
        REPO_ROOT / "traces_live",
        REPO_ROOT / "artifacts" / "bc_v3" / "v3_c",
    ]
    before = {d.name: _sha256_tree(d) for d in protected}

    by_id = {s.scenario_id: s for s in build_generalization_scenarios()}
    chosen = [
        by_id["init_pose_disturbed_a"],
        by_id["amp_freq_wide_clean"],
        by_id["speed_fast_dist"],
        by_id["timing_early_sh"],
    ]
    out_dir = tmp_path / "gen_out"
    res = run_generalization_evaluation(scenarios=chosen, output_dir=out_dir)

    json_path = out_dir / "generalization_metrics.json"
    csv_path = out_dir / "generalization_summary.csv"
    md_path = out_dir / "generalization_report.md"

    assert json_path.is_file()
    assert csv_path.is_file()
    assert md_path.is_file()
    assert res["summary"]["episodes"] == 4
    assert res["summary"]["expectation_met_count"] == 4
    assert res["summary"]["mislabeled_nominal_count"] == 0
    assert res["summary"]["all_bounds_respected"] is True

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    assert "Generalization Evaluation Report" in md_path.read_text(encoding="utf-8")

    for d in protected:
        assert _sha256_tree(d) == before[d.name]


def test_workspace_generalization_reports_present_and_valid() -> None:
    """Verify generated workspace reports under artifacts/generalization_evaluation/."""
    out_dir = REPO_ROOT / DEFAULT_GENERALIZATION_OUTPUT_DIR
    json_path = out_dir / "generalization_metrics.json"
    csv_path = out_dir / "generalization_summary.csv"
    md_path = out_dir / "generalization_report.md"
    if not json_path.exists():
        pytest.skip("artifacts/generalization_evaluation/ not generated yet.")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    assert summary["episodes"] == len(payload["scenarios"]) == 26
    assert summary["mislabeled_nominal_count"] == 0
    assert summary["all_bounds_respected"] is True
    assert summary["expectation_met_count"] == 26

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 26
    assert "R3AI Milestone 10: Generalization Evaluation Report" in md_path.read_text(encoding="utf-8")
