"""Automated transition, rejection, anti-override & regression tests (Milestone 11.5)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import pytest

import main as r3ai_main
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.robot import ACTUATOR_NAMES, JOINT_NAMES, compile_arm_model
from r3ai.safety_hardening import (
    DEFAULT_SAFETY_HARDENING_OUTPUT_DIR,
    run_safety_hardening_evaluation,
)
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import load_trace_frames
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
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


def test_fault_latched_blocks_automatic_recovery_even_when_settled() -> None:
    """Once latched in FAULT_LATCHED, arbitrary clean NORMAL updates never auto-unlock it."""
    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=True,
            min_hold_duration_s=0.10,
            required_stable_samples=3,
        )
    )
    pos = {"shoulder": 0.40, "elbow": -0.60}
    zero_vel = {"shoulder": 0.0, "elbow": 0.0}

    r0 = rec.update(0.20, pos, zero_vel, DivergenceState.CRITICAL, observation_timestamp=0.20, is_observation_fresh=True)
    assert r0.state == RecoveryState.FAULT_LATCHED
    assert rec.is_latched is True
    assert rec.is_holding is True

    # Feed 50 clean, settled, fresh NORMAL updates -> MUST remain FAULT_LATCHED.
    for i in range(1, 51):
        t = 0.20 + i * 0.02
        r = rec.update(
            t,
            pos,
            zero_vel,
            DivergenceState.NORMAL,
            observation_timestamp=t,
            is_observation_fresh=True,
        )
        assert r.state == RecoveryState.FAULT_LATCHED
        assert rec.is_holding is True

    assert rec.summary().recovery_completions == 0


def test_reset_rejected_on_stale_ooo_critical_and_unstable_conditions() -> None:
    """Explicit reset is rejected when telemetry is stale, out-of-order, faulted, or unstable."""
    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=True,
            min_hold_duration_s=0.20,
            required_stable_samples=3,
            max_observation_age_s=0.10,
        )
    )
    pos = {"shoulder": 0.30, "elbow": -0.50}
    zero_vel = {"shoulder": 0.0, "elbow": 0.0}

    rec.update(1.00, pos, zero_vel, DivergenceState.CRITICAL, observation_timestamp=1.00, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED

    # 1. Rejected before min_hold_duration_s has elapsed.
    res_early = rec.request_reset(
        sim_time=1.05,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.05,
        is_observation_fresh=True,
    )
    assert not res_early.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # 2. Rejected when CRITICAL fault remains active.
    res_crit = rec.request_reset(
        sim_time=1.40,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.CRITICAL,
        observation_timestamp=1.40,
        is_observation_fresh=True,
    )
    assert not res_crit.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # 3. Rejected when WARNING divergence remains (require_divergence_normal=True).
    res_warn = rec.request_reset(
        sim_time=1.42,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.WARNING,
        observation_timestamp=1.42,
        is_observation_fresh=True,
    )
    assert not res_warn.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # 4. Rejected when observation timestamp is stale (age = 0.25s > 0.10s).
    res_stale = rec.request_reset(
        sim_time=1.45,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.20,
        is_observation_fresh=False,
    )
    assert not res_stale.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # 5. Rejected when observation timestamp goes out-of-order (1.30 < last 1.42).
    res_ooo = rec.request_reset(
        sim_time=1.46,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.30,
        is_observation_fresh=True,
    )
    assert not res_ooo.accepted and rec.state == RecoveryState.FAULT_LATCHED

    # 6. Rejected when speed is still unstable (> max_stable_speed_rad_s).
    res_fast = rec.request_reset(
        sim_time=1.48,
        actual_positions=pos,
        actual_velocities={"shoulder": 0.90, "elbow": 0.0},
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.48,
        is_observation_fresh=True,
    )
    assert not res_fast.accepted and rec.state == RecoveryState.FAULT_LATCHED
    assert rec.summary().reset_rejections == 6

    # 7. Accepted once fresh, settled, and NORMAL.
    res_ok = rec.request_reset(
        sim_time=1.50,
        actual_positions=pos,
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.50,
        is_observation_fresh=True,
    )
    assert res_ok.accepted is True
    assert rec.state in (RecoveryState.VALIDATING, RecoveryState.NORMAL)
    assert rec.summary().reset_acceptances == 1


def test_explicit_reset_validating_path_and_validation_relatch() -> None:
    """Early accepted reset enters VALIDATING and re-latches on renewed fault before completion."""
    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=True,
            min_hold_duration_s=0.10,
            required_stable_samples=4,
        )
    )
    pos = {"shoulder": 0.25, "elbow": -0.45}
    vel = {"shoulder": 0.0, "elbow": 0.0}

    rec.update(0.50, pos, vel, DivergenceState.CRITICAL, observation_timestamp=0.50, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED

    # Advance past min_hold_duration while still unstable (fast speed) -> streak stays 0.
    rec.update(0.65, pos, {"shoulder": 0.80, "elbow": 0.0}, DivergenceState.NORMAL, observation_timestamp=0.65, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED

    # Now calm & reset immediately -> only 1 stable sample so enters VALIDATING (not skipping required_stable_samples!).
    res = rec.request_reset(
        sim_time=0.70,
        actual_positions=pos,
        actual_velocities=vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.70,
        is_observation_fresh=True,
    )
    assert res.accepted is True
    assert rec.state == RecoveryState.VALIDATING

    # Renewed CRITICAL during VALIDATING must re-latch to FAULT_LATCHED (not SAFE_HOLD).
    r_fail = rec.update(0.72, pos, vel, DivergenceState.CRITICAL, observation_timestamp=0.72, is_observation_fresh=True)
    assert r_fail.state == RecoveryState.FAULT_LATCHED

    # Accumulate all 4 clean samples cleanly, then reset -> direct NORMAL transition.
    for k in range(5):
        t = 0.85 + k * 0.02
        rec.update(t, pos, vel, DivergenceState.NORMAL, observation_timestamp=t, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED  # Still latched prior to reset!
    res2 = rec.request_reset(
        sim_time=0.95,
        actual_positions=pos,
        actual_velocities=vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.95,
        is_observation_fresh=True,
    )
    assert res2.accepted is True
    assert rec.state == RecoveryState.NORMAL


def test_repeated_faults_and_manual_latch_escalation() -> None:
    """Repeated criticals escalate automatic SAFE_HOLD into FAULT_LATCHED; direct latch_fault works."""
    from supervisor.divergence_monitor import DeviationEvent

    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=False,
            max_critical_before_latch=2,
            min_hold_duration_s=0.05,
            required_stable_samples=2,
        )
    )
    pos = {"shoulder": 0.20, "elbow": -0.30}
    vel = {"shoulder": 0.0, "elbow": 0.0}

    # First fault: enters SAFE_HOLD (not latched yet) and recovers automatically.
    ev1 = DeviationEvent(
        sim_time=0.50,
        wall_timestamp="t1",
        previous_state=DivergenceState.WARNING,
        state=DivergenceState.CRITICAL,
        max_abs_error=0.4,
        abs_errors={"shoulder": 0.4, "elbow": 0.0},
        affected_joints=("shoulder",),
        message="crit 1",
    )
    rec.update(0.50, pos, vel, DivergenceState.CRITICAL, divergence_events=[ev1], observation_timestamp=0.50, is_observation_fresh=True)
    assert rec.state == RecoveryState.SAFE_HOLD
    for t in (0.58, 0.60, 0.62):
        rec.update(t, pos, vel, DivergenceState.NORMAL, observation_timestamp=t, is_observation_fresh=True)
    assert rec.state == RecoveryState.NORMAL

    # Second CRITICAL fault: hits max_critical_before_latch=2 -> escalates directly to FAULT_LATCHED!
    ev2 = DeviationEvent(
        sim_time=1.00,
        wall_timestamp="t2",
        previous_state=DivergenceState.NORMAL,
        state=DivergenceState.CRITICAL,
        max_abs_error=0.45,
        abs_errors={"shoulder": 0.45, "elbow": 0.0},
        affected_joints=("shoulder",),
        message="crit 2",
    )
    rec.update(1.00, pos, vel, DivergenceState.CRITICAL, divergence_events=[ev2], observation_timestamp=1.00, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED

    # Stays latched despite clean updates.
    for t in (1.10, 1.12, 1.14, 1.16):
        rec.update(t, pos, vel, DivergenceState.NORMAL, observation_timestamp=t, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED

    # Explicit reset restores NORMAL.
    res = rec.request_reset(sim_time=1.18, actual_positions=pos, actual_velocities=vel, divergence_state=DivergenceState.NORMAL, observation_timestamp=1.18, is_observation_fresh=True)
    assert res.accepted is True and rec.state == RecoveryState.NORMAL

    # Direct latch_fault(...) works too.
    rec.latch_fault(sim_time=2.00, trigger="TEST_LATCH", detail="Simulated E-Stop test", actual_positions=pos)
    assert rec.state == RecoveryState.FAULT_LATCHED


def test_normal_control_and_cli_latch_flag_cannot_override_fault_latched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal controller, BC v3-C, and --latch-faults CLI respect single-writer lockout in FAULT_LATCHED."""
    protected = [
        REPO_ROOT / "traces",
        REPO_ROOT / "traces_eval",
        REPO_ROOT / "traces_bc_agg",
        REPO_ROOT / "traces_live",
        REPO_ROOT / "artifacts" / "bc_v3" / "v3_c",
    ]
    before = {d.name: _sha256_tree(d) for d in protected}

    rec = RecoveryManager(RecoveryConfig(latch_critical_faults=True))
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=4.5,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig("shoulder", 1.0, 0.8, 48.0),
        ),
        recovery_manager=rec,
    )
    assert rec.state == RecoveryState.FAULT_LATCHED
    assert rec.summary().recovery_completions == 0

    # Test CLI --latch-faults writes trace cleanly with FAULT_LATCHED frames.
    cli_traces = tmp_path / "latch_cli_traces"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--headless",
            "--fast",
            "--quiet",
            "--duration",
            "3.5",
            "--disturbance",
            "--disturbance-start",
            "1.0",
            "--disturbance-duration",
            "1.2",
            "--latch-faults",
            "--record-trace",
            "--trace-dir",
            str(cli_traces),
        ],
    )
    r3ai_main.main()
    frames = load_trace_frames(cli_traces / "episode_0000.jsonl")
    assert any(f["recovery_state"] == "FAULT_LATCHED" for f in frames)
    assert frames[-1]["recovery_state"] == "FAULT_LATCHED"

    # Run full evaluation helper into tmp_path and confirm zero override violations.
    out_eval = tmp_path / "hardening_eval"
    res = run_safety_hardening_evaluation(output_dir=out_eval, root=REPO_ROOT)
    assert res["summary"]["total_override_violations"] == 0
    assert res["summary"]["all_bounds_respected"] is True
    assert res["summary"]["total_reset_rejections"] >= 3
    assert (out_eval / "safety_state_evaluation_report.md").is_file()

    for d in protected:
        assert _sha256_tree(d) == before[d.name]


def test_workspace_safety_hardening_reports_valid() -> None:
    """Verify workspace artifacts/safety_hardening/ outputs are consistent & complete."""
    out_dir = REPO_ROOT / DEFAULT_SAFETY_HARDENING_OUTPUT_DIR
    json_path = out_dir / "safety_hardening_metrics.json"
    if not json_path.exists():
        pytest.skip("artifacts/safety_hardening/ not generated yet.")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    s = payload["summary"]
    assert s["scenarios_total"] == len(payload["scenarios"]) == 8
    assert s["total_override_violations"] == 0
    assert s["all_bounds_respected"] is True
    assert s["total_reset_rejections"] >= 3
    assert (out_dir / "safety_hardening_summary.csv").is_file()
    assert (out_dir / "safety_state_evaluation_report.md").is_file()
    with (out_dir / "safety_hardening_summary.csv").open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 8
