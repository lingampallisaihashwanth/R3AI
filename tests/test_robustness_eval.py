"""Tests for R3AI Milestone 9: Robustness and Generalization Testing."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import pytest

from evaluate_recovery import evaluate_recovery_directory
import main as r3ai_main
from r3ai.disturbance import DisturbanceConfig
from r3ai.robustness_eval import (
    DEFAULT_ROBUSTNESS_OUTPUT_DIR,
    build_robustness_scenarios,
    run_robustness_evaluation,
)
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import classify_episode_category, load_trace_metadata


REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_tree(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_disturbance_episode_metadata_classification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Future recorded disturbance episodes must never be mislabeled 'nominal'."""
    assert classify_episode_category([], "nominal") == "nominal"
    assert classify_episode_category([{"joint_name": "shoulder", "torque_nm": 0.0}], "nominal") == "nominal"
    assert (
        classify_episode_category([{"joint_name": "shoulder", "torque_nm": 20.0}], "nominal")
        == "disturbance_shoulder_small"
    )
    assert (
        classify_episode_category([{"joint_name": "shoulder", "torque_nm": 48.0}], "nominal")
        == "disturbance_shoulder_large"
    )
    assert (
        classify_episode_category([{"joint_name": "elbow", "torque_nm": -14.0}], "nominal")
        == "disturbance_elbow_small"
    )
    assert (
        classify_episode_category([{"joint_name": "elbow", "torque_nm": 34.0}], "nominal")
        == "disturbance_elbow_large"
    )
    assert (
        classify_episode_category(
            [{"joint_name": "shoulder", "torque_nm": 20.0}, {"joint_name": "elbow", "torque_nm": 15.0}],
            "nominal",
        )
        == "disturbance_multi"
    )
    assert (
        classify_episode_category(
            [{"joint_name": "shoulder", "torque_nm": 48.0}],
            "eval_large_disturbance",
        )
        == "eval_large_disturbance"
    )

    # Verify SimulationConfig(..., episode_category="nominal") + disturbance resolves properly.
    trace_dir_sim = tmp_path / "sim_traces"
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=1.5,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=trace_dir_sim,
            disturbance=DisturbanceConfig(joint_name="shoulder", start_time_s=0.4, duration_s=0.5, torque_nm=48.0),
        )
    )
    meta_sim = load_trace_metadata(trace_dir_sim / "episode_0000.meta.json")
    assert meta_sim["episode_category"] == "disturbance_shoulder_large"

    # Verify CLI main.py --disturbance --record-trace classifies metadata correctly too.
    trace_dir_cli = tmp_path / "cli_traces"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--headless",
            "--fast",
            "--quiet",
            "--duration",
            "1.5",
            "--disturbance",
            "--disturbance-preset",
            "small",
            "--disturbance-joint",
            "elbow",
            "--disturbance-start",
            "0.4",
            "--disturbance-duration",
            "0.5",
            "--record-trace",
            "--trace-dir",
            str(trace_dir_cli),
        ],
    )
    r3ai_main.main()
    meta_cli = load_trace_metadata(trace_dir_cli / "episode_0000.meta.json")
    assert meta_cli["episode_category"] == "disturbance_elbow_small"

    ev = evaluate_recovery_directory(traces_dir=trace_dir_cli, output_dir=tmp_path / "cli_eval")
    assert not any(f["code"] == "DISTURBANCE_MISLABELED_NOMINAL" for f in ev["validation_findings"])


def test_robustness_matrix_coverage_and_seed_determinism(tmp_path: Path) -> None:
    """Robustness sweep covers shoulder/elbow, small/large, durations, starts & deterministic seeds."""
    specs = build_robustness_scenarios()
    assert len(specs) == 24
    assert {s.joint_name for s in specs} == {"shoulder", "elbow"}
    assert {s.severity for s in specs} == {"small", "large"}
    assert len({s.disturbance_duration_s for s in specs}) >= 4
    assert len({s.disturbance_start_s for s in specs}) >= 4
    assert len({s.seed for s in specs}) == len(specs)

    subset = [specs[0], specs[9]]  # shoulder_small_s0 + elbow_large_s0
    r1 = run_robustness_evaluation(scenarios=subset, output_dir=tmp_path / "run1")
    r2 = run_robustness_evaluation(scenarios=subset, output_dir=tmp_path / "run2")

    for s1, s2 in zip(r1["scenarios"], r2["scenarios"], strict=True):
        s1_clean = {k: v for k, v in s1.items() if k != "created_at_wall_time"}
        s2_clean = {k: v for k, v in s2.items() if k != "created_at_wall_time"}
        assert s1_clean == s2_clean


def test_robustness_subset_outputs_and_artifact_preservation(tmp_path: Path) -> None:
    """Controlled small/large disturbances on both joints generate valid reports without mutating existing traces."""
    protected_dirs = [
        REPO_ROOT / "traces",
        REPO_ROOT / "traces_eval",
        REPO_ROOT / "traces_bc_agg",
        REPO_ROOT / "traces_live",
        REPO_ROOT / "artifacts" / "bc_v3" / "v3_c",
    ]
    before_hashes = {d.name: _sha256_tree(d) for d in protected_dirs}

    all_specs = {s.scenario_id: s for s in build_robustness_scenarios()}
    chosen = [
        all_specs["shoulder_small_s0"],
        all_specs["shoulder_large_s0"],
        all_specs["elbow_small_s0"],
        all_specs["elbow_large_s0"],
    ]

    out_dir = tmp_path / "robustness_out"
    res = run_robustness_evaluation(scenarios=chosen, output_dir=out_dir)

    json_path = out_dir / "robustness_metrics.json"
    csv_path = out_dir / "robustness_summary.csv"
    md_path = out_dir / "robustness_report.md"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert md_path.is_file()

    s = res["summary"]
    assert s["episodes"] == 4
    assert s["critical_triggered"] == 2
    assert s["safe_hold_triggered"] == 2
    assert s["successful_recoveries"] == 2
    assert s["failed_recoveries"] == 0
    assert s["warning_only_episodes"] == 2
    assert s["mislabeled_nominal_count"] == 0
    assert s["validation_error_count"] == 0
    assert s["all_bounds_respected"] is True

    by_id = {row["scenario_id"]: row for row in res["scenarios"]}
    assert by_id["shoulder_small_s0"]["recovery_status"] == "WARNING_ONLY_NO_SAFE_HOLD"
    assert by_id["elbow_small_s0"]["recovery_status"] == "WARNING_ONLY_NO_SAFE_HOLD"
    assert by_id["shoulder_large_s0"]["recovery_status"] == "SUCCESS"
    assert by_id["elbow_large_s0"]["recovery_status"] == "SUCCESS"

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4
    assert "Robustness and Generalization Evaluation Report" in md_path.read_text(encoding="utf-8")

    for d in protected_dirs:
        assert _sha256_tree(d) == before_hashes[d.name]


def test_workspace_robustness_reports_present_and_valid() -> None:
    """Verify generated workspace reports under artifacts/robustness_evaluation/ are intact and consistent."""
    out_dir = REPO_ROOT / DEFAULT_ROBUSTNESS_OUTPUT_DIR
    json_path = out_dir / "robustness_metrics.json"
    csv_path = out_dir / "robustness_summary.csv"
    md_path = out_dir / "robustness_report.md"
    if not json_path.exists():
        pytest.skip("artifacts/robustness_evaluation/ not generated yet.")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    assert summary["episodes"] == len(payload["scenarios"]) == 24
    assert summary["mislabeled_nominal_count"] == 0
    assert summary["validation_error_count"] == 0
    assert summary["all_bounds_respected"] is True

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert "R3AI Milestone 9: Robustness and Generalization Evaluation Report" in md_path.read_text(encoding="utf-8")
