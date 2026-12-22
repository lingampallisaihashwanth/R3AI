"""Tests for R3AI Milestone 11: Sim-to-Real Readiness Assessment."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from r3ai.sim_to_real_readiness import (
    DEFAULT_SIM_TO_REAL_OUTPUT_DIR,
    audit_codebase_readiness,
    build_risk_register,
    run_sim_to_real_assessment,
    run_sim_to_real_fault_stress,
)
from supervisor.divergence_monitor import DivergenceConfig
from supervisor.recovery_manager import RecoveryConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_tree(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_codebase_audit_flags_missing_hardware_hooks_and_preserves_thresholds() -> None:
    """Static codebase audit accurately reports simulation-only gaps & unmodified safety thresholds."""
    audit = audit_codebase_readiness(root=REPO_ROOT)

    assert audit["has_hardware_abstraction"] is False
    assert audit["has_ros2_integration"] is False
    assert audit["has_physical_estop"] is False
    assert audit["has_hardware_watchdog"] is False
    assert audit["hw_ros_estop_symbol_hits"] == 0
    assert len(audit["mujoco_coupled_modules"]) >= 8

    div_cfg = DivergenceConfig()
    rec_cfg = RecoveryConfig()
    assert audit["divergence_thresholds"]["warning_threshold_rad"] == pytest.approx(div_cfg.warning_threshold_rad)
    assert audit["divergence_thresholds"]["critical_threshold_rad"] == pytest.approx(div_cfg.critical_threshold_rad)
    assert audit["divergence_thresholds"]["max_observation_age_s"] == pytest.approx(div_cfg.max_observation_age_s)
    assert audit["recovery_thresholds"]["min_hold_duration_s"] == pytest.approx(rec_cfg.min_hold_duration_s)
    assert audit["recovery_thresholds"]["required_stable_samples"] == rec_cfg.required_stable_samples


def test_sim_to_real_fault_stress_behaviors() -> None:
    """Verify comm freeze hold, burst drop recovery, noise immunity, repeated hold & BC v3-C stall fallback."""
    rows = run_sim_to_real_fault_stress(root=REPO_ROOT)
    by_id = {r["scenario_id"]: r for r in rows}

    assert len(rows) == 8
    assert all(r["bounds_respected"] is True for r in rows)

    # Persistent comm packet freeze holds SAFE_HOLD and never falsely completes recovery.
    assert by_id["sr02_comm_freeze_persistent"]["safe_hold_entries"] == 1
    assert by_id["sr02_comm_freeze_persistent"]["recovery_completions"] == 0
    assert by_id["sr02_comm_freeze_persistent"]["final_recovery_state"] == "SAFE_HOLD"

    # Transient packet freeze drops into SAFE_HOLD and recovers cleanly after stream restoration.
    assert by_id["sr03_comm_drop_burst_recover"]["safe_hold_entries"] == 1
    assert by_id["sr03_comm_drop_burst_recover"]["recovery_completed"] is True
    assert by_id["sr03_comm_drop_burst_recover"]["final_recovery_state"] == "NORMAL"

    # Temporary Gaussian sensor noise avoids unnecessary SAFE_HOLD entries.
    assert by_id["sr04_sensor_noise_temporary"]["safe_hold_entries"] == 0
    assert by_id["sr04_sensor_noise_temporary"]["final_recovery_state"] == "NORMAL"

    # Repeated disturbance during validation aborts validation before eventually succeeding.
    assert by_id["sr07_repeated_disturbance_recovery"]["validation_failures"] >= 1
    assert by_id["sr07_repeated_disturbance_recovery"]["recovery_completed"] is True

    # Frozen BC v3-C immediately yields on stale comm stall and RecoveryManager takes SAFE_HOLD authority.
    assert by_id["sr08_bc_v3_c_comm_stall_fallback"]["bc_fallback_count"] >= 1
    assert by_id["sr08_bc_v3_c_comm_stall_fallback"]["safe_hold_entries"] >= 1
    assert by_id["sr08_bc_v3_c_comm_stall_fallback"]["recovery_completed"] is True


def test_readiness_reports_written_and_existing_artifacts_preserved(tmp_path: Path) -> None:
    """All 5 readiness outputs write cleanly without mutating existing traces or frozen BC v3-C."""
    protected = [
        REPO_ROOT / "traces",
        REPO_ROOT / "traces_eval",
        REPO_ROOT / "traces_bc_agg",
        REPO_ROOT / "traces_live",
        REPO_ROOT / "artifacts" / "bc_v3" / "v3_c",
    ]
    before = {d.name: _sha256_tree(d) for d in protected}

    out_dir = tmp_path / "sim_to_real_out"
    res = run_sim_to_real_assessment(output_dir=out_dir, root=REPO_ROOT)

    s = res["summary"]
    assert s["physical_hardware_connected"] is False
    assert s["safety_certification_claimed"] is False
    assert s["thresholds_modified"] is False
    assert s["dimensions_total"] == 7
    assert s["dimensions_ready"] == 0
    assert s["overall_status"] == "CONDITIONAL_HIL_STAGING_ONLY"
    assert s["stress_all_bounds_respected"] is True

    risks = build_risk_register()
    assert len(risks) >= 8
    assert any(r.risk_level == "CRITICAL" for r in risks)

    for fname in (
        "sim_to_real_metrics.json",
        "fault_stress_summary.csv",
        "risk_register.csv",
        "sim_to_real_readiness_report.md",
        "integration_roadmap.md",
    ):
        assert (out_dir / fname).is_file()

    with (out_dir / "fault_stress_summary.csv").open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 8
    with (out_dir / "risk_register.csv").open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(risks)

    report_text = (out_dir / "sim_to_real_readiness_report.md").read_text(encoding="utf-8")
    assert "does **not** claim or constitute real-world functional safety certification" in report_text

    for d in protected:
        assert _sha256_tree(d) == before[d.name]


def test_workspace_sim_to_real_artifacts_present_and_valid() -> None:
    """Verify generated artifacts under artifacts/sim_to_real_readiness/ are valid & consistent."""
    out_dir = REPO_ROOT / DEFAULT_SIM_TO_REAL_OUTPUT_DIR
    json_path = out_dir / "sim_to_real_metrics.json"
    if not json_path.exists():
        pytest.skip("artifacts/sim_to_real_readiness/ not generated yet.")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["dimensions_total"] == 7
    assert payload["summary"]["stress_scenarios_run"] == 8
    assert payload["summary"]["physical_hardware_connected"] is False
    assert payload["summary"]["safety_certification_claimed"] is False
    assert (out_dir / "risk_register.csv").is_file()
    assert (out_dir / "fault_stress_summary.csv").is_file()
    assert (out_dir / "sim_to_real_readiness_report.md").is_file()
    assert (out_dir / "integration_roadmap.md").is_file()
