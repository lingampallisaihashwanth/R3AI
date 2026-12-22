"""Automated verification tests for FAULT_LATCHED explicit-reset workflow."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from r3ai.reset_validation import (
    DEFAULT_RESET_VALIDATION_OUTPUT_DIR,
    run_reset_validation,
)
from supervisor.divergence_monitor import DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_tree(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_reset_validation_all_six_criteria_in_mujoco(tmp_path: Path) -> None:
    """Verify all 6 explicit-reset criteria & preserve existing trace archives + frozen BC v3-C."""
    protected = [
        REPO_ROOT / "traces",
        REPO_ROOT / "traces_eval",
        REPO_ROOT / "traces_bc_agg",
        REPO_ROOT / "traces_live",
        REPO_ROOT / "artifacts" / "bc_v3" / "v3_c",
    ]
    before = {d.name: _sha256_tree(d) for d in protected}

    out_dir = tmp_path / "reset_val_out"
    res = run_reset_validation(output_dir=out_dir, root=REPO_ROOT)

    s = res["summary"]
    assert s["checks_total"] == 4
    assert s["checks_passed"] == 4
    assert s["all_passed"] is True
    assert s["total_reset_rejections"] >= 8
    assert s["total_reset_acceptances"] >= 1
    assert s["physical_hardware_connected"] is False
    assert s["safety_certification_claimed"] is False

    by_id = {c["check_id"]: c for c in res["checks"]}
    assert by_id["rv01_reject_while_critical"]["passed"] is True
    assert by_id["rv02_reject_while_stale_and_ooo"]["passed"] is True
    assert by_id["rv03_reject_while_pos_or_vel_unsafe"]["passed"] is True
    e2e = by_id["rv04_05_06_mujoco_full_reset_and_anti_override"]
    assert e2e["passed"] is True
    assert e2e["ctrl_override_writes"] == 0
    assert e2e["bc_override_writes"] == 0
    assert e2e["rec_hold_writes_while_latched"] > 0
    assert e2e["final_state"] == "NORMAL"
    assert e2e["bounds_respected"] is True

    assert (out_dir / "reset_validation_metrics.json").is_file()
    assert (out_dir / "reset_validation_summary.csv").is_file()
    assert (out_dir / "reset_validation_report.md").is_file()

    for d in protected:
        assert _sha256_tree(d) == before[d.name]


def test_reset_rejects_custom_tight_joint_limits_and_elbow_velocity() -> None:
    """Explicit reset enforces custom joint_limits and rejects elbow overspeed cleanly."""
    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=True,
            joint_limits={"shoulder": (-1.0, 1.0), "elbow": (-1.0, 1.0)},
            min_hold_duration_s=0.05,
            required_stable_samples=2,
            max_stable_speed_rad_s=0.15,
        )
    )
    pos = {"shoulder": 0.40, "elbow": -0.40}
    zero_vel = {"shoulder": 0.0, "elbow": 0.0}
    rec.update(0.10, pos, zero_vel, DivergenceState.CRITICAL, observation_timestamp=0.10, is_observation_fresh=True)

    # Custom joint limit violation on shoulder (+1.10 > +1.00)
    r_lim = rec.request_reset(
        sim_time=0.40,
        actual_positions={"shoulder": 1.10, "elbow": -0.40},
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.40,
        is_observation_fresh=True,
    )
    assert not r_lim.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # Elbow speed violation (-0.30 rad/s, |vel| > 0.15 rad/s)
    r_el_vel = rec.request_reset(
        sim_time=0.42,
        actual_positions=pos,
        actual_velocities={"shoulder": 0.0, "elbow": -0.30},
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.42,
        is_observation_fresh=True,
    )
    assert not r_el_vel.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # After 2 clean fresh settled frames, explicit reset accepts -> NORMAL.
    rec.update(0.44, pos, zero_vel, DivergenceState.NORMAL, observation_timestamp=0.44, is_observation_fresh=True)
    rec.update(0.46, pos, zero_vel, DivergenceState.NORMAL, observation_timestamp=0.46, is_observation_fresh=True)
    r_ok = rec.request_reset(
        sim_time=0.48,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.48,
        is_observation_fresh=True,
    )
    assert r_ok.accepted is True
    assert rec.state == RecoveryState.NORMAL


def test_workspace_reset_validation_reports_present_and_valid() -> None:
    """Verify generated artifacts under artifacts/reset_validation/."""
    out_dir = REPO_ROOT / DEFAULT_RESET_VALIDATION_OUTPUT_DIR
    json_path = out_dir / "reset_validation_metrics.json"
    if not json_path.exists():
        pytest.skip("artifacts/reset_validation/ not generated yet.")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["all_passed"] is True
    assert payload["summary"]["checks_passed"] == 4
    with (out_dir / "reset_validation_summary.csv").open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    assert "Explicit-Reset Validation Report" in (out_dir / "reset_validation_report.md").read_text(encoding="utf-8")
