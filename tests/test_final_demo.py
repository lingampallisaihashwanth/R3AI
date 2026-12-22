"""Automated tests for R3AI Milestone 12: Final End-to-End Research Demonstration."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from r3ai.final_demo import DEFAULT_FINAL_DEMO_OUTPUT_DIR, run_final_demonstration
from r3ai.trace_recorder import load_trace_frames, load_trace_metadata

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_tree(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_final_demo_end_to_end_reproducibility_and_artifact_preservation(tmp_path: Path) -> None:
    """Re-running final demo is deterministic, satisfies all 8 steps, and preserves existing artifacts."""
    protected = [
        REPO_ROOT / "traces",
        REPO_ROOT / "traces_eval",
        REPO_ROOT / "traces_bc_agg",
        REPO_ROOT / "traces_live",
        REPO_ROOT / "artifacts" / "bc_v3" / "v3_c",
    ]
    before = {d.name: _sha256_tree(d) for d in protected}

    out1 = tmp_path / "demo1"
    out2 = tmp_path / "demo2"
    r1 = run_final_demonstration(output_dir=out1, root=REPO_ROOT)
    r2 = run_final_demonstration(output_dir=out2, root=REPO_ROOT)

    s = r1["summary"]
    assert s["num_frames"] == 401
    assert s["duration_s"] == pytest.approx(8.0, abs=1e-4)
    assert s["mislabeled_nominal"] == 0
    assert s["episode_category"] == "disturbance_multi"
    assert s["safe_hold_entries"] >= 2
    assert s["fault_latch_entries"] == 1
    assert s["reset_requests"] == 2
    assert s["reset_rejections"] == 1
    assert s["reset_acceptances"] == 1
    assert s["final_recovery_state"] == "NORMAL"
    assert s["override_writes_while_holding"] == 0
    assert s["bounds_respected"] is True
    assert s["physical_hardware_connected"] is False
    assert s["safety_certification_claimed"] is False

    # Confirm exact state-machine sequence covers both SAFE_HOLD and FAULT_LATCHED cleanly.
    assert r1["summary"]["recovery_states_sequence"] == [
        "NORMAL",
        "SAFE_HOLD",
        "VALIDATING",
        "NORMAL",
        "FAULT_LATCHED",
        "NORMAL",
    ]
    assert set(r1["summary"]["divergence_states_sequence"]) >= {"NORMAL", "WARNING", "CRITICAL"}

    # Determinism check across traces and phase metrics.
    assert r1["phases"] == r2["phases"]
    f1 = load_trace_frames(out1 / "traces" / "episode_0000.jsonl")
    f2 = load_trace_frames(out2 / "traces" / "episode_0000.jsonl")
    assert f1 == f2
    m1 = load_trace_metadata(out1 / "traces" / "episode_0000.meta.json")
    assert m1["complete"] is True and m1["num_frames"] == 401

    # Verify logs & all report files exist and are non-empty.
    for rel in (
        "traces/episode_0000.jsonl",
        "traces/episode_0000.meta.json",
        "traces/divergence.log",
        "traces/recovery.log",
        "final_demo_metrics.json",
        "final_demo_phase_summary.csv",
        "milestone_benchmarks_summary.csv",
        "ARCHITECTURE.md",
        "EXPERIMENT_SUMMARY.md",
        "FINAL_RESEARCH_REPORT.md",
    ):
        assert (out1 / rel).is_file() and (out1 / rel).stat().st_size > 0

    for d in protected:
        assert _sha256_tree(d) == before[d.name]


def test_workspace_final_demonstration_artifacts_present_and_valid() -> None:
    """Verify generated artifacts/final_demonstration/ reports & synchronized traces exist cleanly."""
    out_dir = REPO_ROOT / DEFAULT_FINAL_DEMO_OUTPUT_DIR
    json_path = out_dir / "final_demo_metrics.json"
    if not json_path.exists():
        pytest.skip("artifacts/final_demonstration/ not generated yet.")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    s = payload["summary"]
    assert s["num_frames"] == 401
    assert s["reset_rejections"] == 1 and s["reset_acceptances"] == 1
    assert s["final_recovery_state"] == "NORMAL"
    assert s["bounds_respected"] is True

    with (out_dir / "final_demo_phase_summary.csv").open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 5
    report_txt = (out_dir / "FINAL_RESEARCH_REPORT.md").read_text(encoding="utf-8")
    assert "No physical robot hardware was connected" in report_txt
    assert "mermaid" in (out_dir / "ARCHITECTURE.md").read_text(encoding="utf-8")
