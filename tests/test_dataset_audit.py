"""Tests for Milestone 6: Dataset Quality Audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

from r3ai.controller import SineWaveController
from r3ai.dataset_audit import audit_traces_dir
from r3ai.simulation import SimulationConfig, run_simulation


def test_audit_flags_corrupted_jsonl_nan_limits_and_incomplete_episode(tmp_path: Path) -> None:
    """Audit catches NaNs, actuator limit violations, timing drift, and incomplete episodes."""
    trace_dir = tmp_path / "traces"
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=0.4,
            monitor_hz=50.0,
            recording_hz=50.0,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=trace_dir,
        )
    )

    clean_report = audit_traces_dir(trace_dir)
    assert clean_report.integrity_passed is True
    assert clean_report.complete_episodes == 1
    assert clean_report.readiness_status == "NOT READY"  # Only 1 episode -> insufficient diversity

    # Inject a corrupted frame line (out-of-bounds action, timing jump, and NaN).
    jsonl_path = trace_dir / "episode_0000.jsonl"
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    bad_frame = json.loads(lines[-1])
    bad_frame["sim_time"] = 9.99  # breaks 50 Hz consistency
    bad_frame["applied_action"] = [5.0, math.nan]  # breaks limit & finite check
    lines[-1] = json.dumps(bad_frame)
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bad_report = audit_traces_dir(trace_dir)
    assert bad_report.integrity_passed is False
    ep = bad_report.episodes[0]
    assert ep.sampling_hz_consistent is False
    assert ep.no_missing_or_nan is False
    assert ep.actuator_limits_ok is False
    assert bad_report.readiness_status == "NOT READY"


def test_audit_reports_ready_only_when_diverse_and_sufficient(tmp_path: Path) -> None:
    """Audit marks READY when integrity passes and minimum episode/diversity criteria are met."""
    trace_dir = tmp_path / "traces"
    for i in range(4):
        ctrl = SineWaveController(
            shoulder_center=0.2 + 0.1 * i,
            elbow_center=-0.6 + 0.1 * i,
        )
        run_simulation(
            SimulationConfig(
                show_viewer=False,
                duration_s=0.6,
                monitor_hz=50.0,
                recording_hz=50.0,
                realtime=False,
                verbose=False,
                enable_trace_recording=True,
                trace_dir=trace_dir,
                task_description=f"track variant {i}",
            ),
            controller=ctrl,
        )

    # Note: home keyframe always resets qpos to [0.35, -0.70] -> 1 unique start state!
    # So strict unique_initial_states >= 3 must still report NOT READY here.
    report_same_init = audit_traces_dir(
        trace_dir,
        min_episodes_for_ready=4,
        min_unique_initial_states=3,
        min_total_frames=100,
    )
    assert report_same_init.integrity_passed is True
    assert report_same_init.readiness_status == "NOT READY"
    assert any("initial-state" in r for r in report_same_init.readiness_reasons)

    # When min_unique_initial_states=1 (for unit check), READY is reached.
    report_ok = audit_traces_dir(
        trace_dir,
        min_episodes_for_ready=4,
        min_unique_initial_states=1,
        min_total_frames=100,
    )
    assert report_ok.readiness_status == "READY"


def test_audit_actual_workspace_traces_integrity() -> None:
    """Audit the real recorded traces/ directory in the R3AI workspace."""
    workspace_traces = Path(__file__).resolve().parent.parent / "traces"
    report = audit_traces_dir(workspace_traces)
    assert report.num_episodes >= 1
    assert report.integrity_passed is True
    assert report.total_frames >= 100
