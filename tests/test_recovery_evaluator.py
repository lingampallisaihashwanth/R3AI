"""Tests for Milestone 8: Read-only Automated Recovery Performance Evaluator."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

import evaluate_recovery


REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_tree(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _write_synthetic_episode(
    traces_dir: Path,
    *,
    episode_index: int,
    created_at_wall_time: str,
    sim_times: list[float],
    q_act_fn,
    q_des_fn,
    div_state_fn,
    rec_state_fn,
    episode_category: str = "nominal",
    disturbance_config: list[dict] | None = None,
    complete: bool = True,
    termination_reason: str = "completed",
    override_num_frames: int | None = None,
    write_meta: bool = True,
    write_jsonl: bool = True,
) -> tuple[Path, Path]:
    traces_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = traces_dir / f"episode_{episode_index:04d}.jsonl"
    meta_path = traces_dir / f"episode_{episode_index:04d}.meta.json"

    if write_jsonl:
        lines: list[str] = []
        for idx, t in enumerate(sim_times):
            q_act = [float(x) for x in q_act_fn(t, idx)]
            q_des = [float(x) for x in q_des_fn(t, idx)]
            row = {
                "episode_index": episode_index,
                "frame_index": idx,
                "sim_time": round(float(t), 6),
                "joint_positions": q_act,
                "joint_velocities": [0.0, 0.0],
                "desired_joint_positions": q_des,
                "end_effector_pos": [0.3, 0.0, 0.2],
                "applied_action": q_des,
                "divergence_state": str(div_state_fn(t, idx)),
                "recovery_state": str(rec_state_fn(t, idx)),
                "is_observation_fresh": True,
            }
            lines.append(json.dumps(row))
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if write_meta:
        meta = {
            "episode_index": episode_index,
            "task": "Synthetic recovery test trajectory",
            "episode_category": episode_category,
            "seed": 100 + episode_index,
            "physics_hz": 500.0,
            "recording_hz": 50.0,
            "initial_joint_positions": [0.0, 0.0],
            "controller_config": {"kp": [180.0, 120.0]},
            "trajectory_params": {"type": "synthetic"},
            "disturbance_config": disturbance_config if disturbance_config is not None else [],
            "episode_termination_reason": termination_reason,
            "num_frames": override_num_frames if override_num_frames is not None else len(sim_times),
            "duration_s": float(sim_times[-1] - sim_times[0]) if len(sim_times) >= 2 else 0.0,
            "complete": complete,
            "trace_file": jsonl_path.name,
            "created_at_wall_time": created_at_wall_time,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return jsonl_path, meta_path


def test_normal_episode_metrics_and_zero_false_recovery(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    out_dir = tmp_path / "out"
    times = [round(i * 0.02, 4) for i in range(51)]  # 0.00 .. 1.00 s

    # Constant known error: shoulder err = 0.01 rad, elbow err = -0.02 rad
    _write_synthetic_episode(
        traces_dir,
        episode_index=0,
        created_at_wall_time="2026-12-23T01:00:00.000",
        sim_times=times,
        q_act_fn=lambda t, i: [0.01, -0.02],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "NORMAL",
        rec_state_fn=lambda t, i: "NORMAL",
        episode_category="nominal",
    )
    (traces_dir / "divergence.log").write_text("", encoding="utf-8")
    (traces_dir / "recovery.log").write_text("", encoding="utf-8")

    res = evaluate_recovery.evaluate_recovery_directory(traces_dir=traces_dir, output_dir=out_dir)
    s = res["summary"]
    ep = res["episodes"][0]

    assert s["total_episodes"] == 1
    assert s["normal_episodes"] == 1
    assert s["disturbance_or_recovery_episodes"] == 0
    assert s["validation_error_count"] == 0
    assert s["validation_warning_count"] == 0

    assert ep["recovery_status"] == "NOT_REQUIRED"
    assert ep["recovery_successful"] is None
    assert ep["safe_hold_entries"] == 0
    assert ep["disturbance_to_warning_latency_s"] is None
    assert ep["disturbance_to_critical_latency_s"] is None
    assert ep["critical_to_safe_hold_latency_s"] is None
    assert ep["safe_hold_duration_s"] is None
    assert ep["stability_validation_duration_s"] is None
    assert ep["total_safe_hold_to_normal_time_s"] is None
    assert ep["peak_shoulder_error_rad"] == pytest.approx(0.01, abs=1e-6)
    assert ep["peak_elbow_error_rad"] == pytest.approx(0.02, abs=1e-6)
    assert ep["rms_shoulder_error_rad"] == pytest.approx(0.01, abs=1e-6)
    assert ep["rms_elbow_error_rad"] == pytest.approx(0.02, abs=1e-6)
    expected_joint_rms = math.sqrt((0.01**2 + 0.02**2) / 2.0)
    assert ep["rms_tracking_error_rad"] == pytest.approx(expected_joint_rms, abs=1e-6)


def test_successful_recovery_all_ten_metrics_and_repeated_entries(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    out_dir = tmp_path / "out"
    times = [round(i * 0.02, 4) for i in range(151)]  # 0.00 .. 3.00 s

    # Episode 0 timeline (sim_time):
    # - Disturbance start in metadata: t = 1.00 s
    # - WARNING: t = 1.10 .. 1.18 (latency = 0.10 s)
    # - CRITICAL: t = 1.20 .. 1.40 (latency = 0.20 s)
    # - SAFE_HOLD: t = 1.22 .. 1.72 (CRIT->HOLD = 0.02 s; duration = 0.50 s)
    # - VALIDATING: t = 1.72 .. 2.02 (duration = 0.30 s)
    # - Return to NORMAL: t = 2.02 s (total SAFE_HOLD->NORMAL = 0.80 s)
    def div_ep0(t: float, _i: int) -> str:
        if 1.10 <= t < 1.20:
            return "WARNING"
        if 1.20 <= t < 1.45:
            return "CRITICAL"
        if 1.45 <= t < 1.70:
            return "WARNING"
        return "NORMAL"

    def rec_ep0(t: float, _i: int) -> str:
        if 1.22 <= t < 1.72:
            return "SAFE_HOLD"
        if 1.72 <= t < 2.02:
            return "VALIDATING"
        return "NORMAL"

    def q_act_ep0(t: float, _i: int) -> list[float]:
        if abs(t - 1.24) < 1e-6:
            return [0.45, -0.15]
        return [0.02, 0.01]

    _write_synthetic_episode(
        traces_dir,
        episode_index=0,
        created_at_wall_time="2026-12-23T02:00:00.000",
        sim_times=times,
        q_act_fn=q_act_ep0,
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=div_ep0,
        rec_state_fn=rec_ep0,
        episode_category="disturbance_single",
        disturbance_config=[{"joint_name": "shoulder", "start_time_s": 1.0, "duration_s": 0.5, "torque_nm": 45.0}],
    )

    # Episode 1: two SAFE_HOLD entries (e.g., validation interrupted back to SAFE_HOLD), then successful recovery.
    def div_ep1(t: float, _i: int) -> str:
        if 0.60 <= t < 0.70:
            return "WARNING"
        if 0.70 <= t < 0.90 or 1.40 <= t < 1.50:
            return "CRITICAL"
        return "NORMAL"

    def rec_ep1(t: float, _i: int) -> str:
        if 0.70 <= t < 1.10:
            return "SAFE_HOLD"
        if 1.10 <= t < 1.40:
            return "VALIDATING"
        if 1.40 <= t < 1.80:
            return "SAFE_HOLD"
        if 1.80 <= t < 2.10:
            return "VALIDATING"
        return "NORMAL"

    _write_synthetic_episode(
        traces_dir,
        episode_index=1,
        created_at_wall_time="2026-12-23T02:01:00.000",
        sim_times=times,
        q_act_fn=lambda t, i: [0.10, -0.05] if abs(t - 0.75) < 1e-6 else [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=div_ep1,
        rec_state_fn=rec_ep1,
        episode_category="disturbance_repeated",
        disturbance_config=[{"joint_name": "shoulder", "start_time_s": 0.5, "duration_s": 1.0, "torque_nm": 40.0}],
    )

    # Wall-clock logs intentionally place 2 lines in ep 0 window and 1 line in ep 1 window.
    (traces_dir / "divergence.log").write_text(
        "[2026-12-23T02:00:01.100 | t=  1.100s] Divergence detected NORMAL -> WARNING (peak joint='shoulder')\n"
        "[2026-12-23T02:00:01.200 | t=  1.200s] Divergence detected WARNING -> CRITICAL (peak joint='shoulder')\n"
        "[2026-12-23T02:01:00.600 | t=  0.600s] Divergence detected NORMAL -> WARNING (peak joint='shoulder')\n",
        encoding="utf-8",
    )
    (traces_dir / "recovery.log").write_text(
        "[2026-12-23T02:00:01.220 | t=  1.220s] Recovery NORMAL -> SAFE_HOLD [CRITICAL_DIVERGENCE] reason='Critical'\n"
        "[2026-12-23T02:00:02.020 | t=  2.020s] Recovery VALIDATING -> NORMAL [RECOVERY_COMPLETE] reason='Done'\n"
        "[2026-12-23T02:01:00.700 | t=  0.700s] Recovery NORMAL -> SAFE_HOLD [CRITICAL_DIVERGENCE] reason='Critical'\n"
        "[2026-12-23T02:01:02.100 | t=  2.100s] Recovery VALIDATING -> NORMAL [RECOVERY_COMPLETE] reason='Done'\n",
        encoding="utf-8",
    )

    res = evaluate_recovery.evaluate_recovery_directory(traces_dir=traces_dir, output_dir=out_dir)
    ep0, ep1 = res["episodes"]

    assert ep0["disturbance_to_warning_latency_s"] == pytest.approx(0.10, abs=1e-6)
    assert ep0["disturbance_to_critical_latency_s"] == pytest.approx(0.20, abs=1e-6)
    assert ep0["critical_to_safe_hold_latency_s"] == pytest.approx(0.02, abs=1e-6)
    assert ep0["safe_hold_duration_s"] == pytest.approx(0.50, abs=1e-6)
    assert ep0["stability_validation_duration_s"] == pytest.approx(0.30, abs=1e-6)
    assert ep0["total_safe_hold_to_normal_time_s"] == pytest.approx(0.80, abs=1e-6)
    assert ep0["peak_shoulder_error_rad"] == pytest.approx(0.45, abs=1e-6)
    assert ep0["peak_elbow_error_rad"] == pytest.approx(0.15, abs=1e-6)
    assert ep0["safe_hold_entries"] == 1
    assert ep0["recovery_successful"] is True
    assert ep0["recovery_status"] == "SUCCESS"
    assert ep0["associated_divergence_log_events"] == 2
    assert ep0["associated_recovery_log_events"] == 2

    # Ep 1 checks wall-clock separation + multi-entry sums: SAFE_HOLD (0.4+0.4=0.8), final VALIDATING (0.3), total (2.1-0.7=1.4)
    assert ep1["safe_hold_entries"] == 2
    assert ep1["safe_hold_duration_s"] == pytest.approx(0.80, abs=1e-6)
    assert ep1["stability_validation_duration_s"] == pytest.approx(0.30, abs=1e-6)
    assert ep1["total_time_in_validating_s"] == pytest.approx(0.60, abs=1e-6)
    assert ep1["total_safe_hold_to_normal_time_s"] == pytest.approx(1.40, abs=1e-6)
    assert ep1["recovery_successful"] is True
    assert ep1["associated_divergence_log_events"] == 1
    assert ep1["associated_recovery_log_events"] == 2


def test_failed_recovery_cases_never_marked_successful(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    out_dir = tmp_path / "out"
    times = [round(i * 0.02, 4) for i in range(51)]  # 0..1.0 s

    # Case 0: Enters SAFE_HOLD and never returns to NORMAL.
    _write_synthetic_episode(
        traces_dir,
        episode_index=0,
        created_at_wall_time="2026-12-23T03:00:00.000",
        sim_times=times,
        q_act_fn=lambda t, i: [0.35, 0.0] if t >= 0.40 else [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "CRITICAL" if t >= 0.40 else "NORMAL",
        rec_state_fn=lambda t, i: "SAFE_HOLD" if t >= 0.42 else "NORMAL",
        episode_category="disturbance",
        disturbance_config=[{"joint_name": "shoulder", "start_time_s": 0.30, "duration_s": 0.70, "torque_nm": 60.0}],
    )

    # Case 1: Reaches CRITICAL without ever entering SAFE_HOLD.
    _write_synthetic_episode(
        traces_dir,
        episode_index=1,
        created_at_wall_time="2026-12-23T03:01:00.000",
        sim_times=times,
        q_act_fn=lambda t, i: [0.35, 0.0] if t >= 0.50 else [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "CRITICAL" if t >= 0.50 else "NORMAL",
        rec_state_fn=lambda t, i: "NORMAL",
        episode_category="disturbance",
        disturbance_config=[{"joint_name": "shoulder", "start_time_s": 0.40, "duration_s": 0.40, "torque_nm": 55.0}],
    )
    (traces_dir / "divergence.log").write_text("", encoding="utf-8")
    (traces_dir / "recovery.log").write_text("", encoding="utf-8")

    res = evaluate_recovery.evaluate_recovery_directory(traces_dir=traces_dir, output_dir=out_dir)
    s = res["summary"]
    ep0, ep1 = res["episodes"]

    assert ep0["recovery_successful"] is False
    assert ep0["recovery_status"] == "FAILED"
    assert ep0["total_safe_hold_to_normal_time_s"] is None

    assert ep1["recovery_successful"] is False
    assert ep1["recovery_status"] == "FAILED"
    assert ep1["safe_hold_entries"] == 0

    assert s["failed_recoveries"] == 2
    assert s["successful_recoveries"] == 0
    assert s["recovery_success_rate_pct"] == 0.0

    codes = [f["code"] for f in res["validation_findings"]]
    assert codes.count("MISSING_RECOVERY_TRANSITIONS") == 2


def test_incorrect_metadata_detection(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    out_dir = tmp_path / "out"
    times = [round(i * 0.02, 4) for i in range(21)]

    _write_synthetic_episode(
        traces_dir,
        episode_index=0,
        created_at_wall_time="2026-12-23T04:00:00.000",
        sim_times=times,
        q_act_fn=lambda t, i: [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "CRITICAL" if 0.20 <= t < 0.30 else "NORMAL",
        rec_state_fn=lambda t, i: "SAFE_HOLD" if 0.20 <= t < 0.30 else ("VALIDATING" if 0.30 <= t < 0.36 else "NORMAL"),
        episode_category="nominal",  # Incorrect label!
        disturbance_config=[{"joint_name": "shoulder", "start_time_s": 0.16, "duration_s": 0.1, "torque_nm": 48.0}],
        complete=False,  # Incomplete flag!
        termination_reason="aborted",
        override_num_frames=999,  # Frame count mismatch!
    )
    (traces_dir / "divergence.log").write_text("", encoding="utf-8")
    (traces_dir / "recovery.log").write_text("", encoding="utf-8")

    res = evaluate_recovery.evaluate_recovery_directory(traces_dir=traces_dir, output_dir=out_dir)
    codes = {f["code"] for f in res["validation_findings"]}
    assert "DISTURBANCE_MISLABELED_NOMINAL" in codes
    assert "FRAME_COUNT_MISMATCH" in codes
    assert "INCOMPLETE_RECORDING" in codes
    assert res["summary"]["validation_error_count"] >= 2


def test_missing_logs_still_evaluates_jsonl_metrics(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    out_dir = tmp_path / "out"
    times = [round(i * 0.02, 4) for i in range(41)]  # 0..0.8 s

    _write_synthetic_episode(
        traces_dir,
        episode_index=0,
        created_at_wall_time="2026-12-23T05:00:00.000",
        sim_times=times,
        q_act_fn=lambda t, i: [0.25, 0.0] if 0.22 <= t <= 0.40 else [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "WARNING" if 0.22 <= t < 0.26 else ("CRITICAL" if 0.26 <= t < 0.36 else "NORMAL"),
        rec_state_fn=lambda t, i: "SAFE_HOLD" if 0.26 <= t < 0.46 else ("VALIDATING" if 0.46 <= t < 0.60 else "NORMAL"),
        episode_category="disturbance",
        disturbance_config=[{"joint_name": "shoulder", "start_time_s": 0.20, "duration_s": 0.20, "torque_nm": 45.0}],
    )
    # Intentionally omit divergence.log and recovery.log!

    res = evaluate_recovery.evaluate_recovery_directory(traces_dir=traces_dir, output_dir=out_dir)
    ep0 = res["episodes"][0]
    missing_warnings = [f for f in res["validation_findings"] if f["code"] == "MISSING_LOG_FILE"]

    assert len(missing_warnings) == 2
    assert ep0["disturbance_to_warning_latency_s"] == pytest.approx(0.02, abs=1e-6)
    assert ep0["disturbance_to_critical_latency_s"] == pytest.approx(0.06, abs=1e-6)
    assert ep0["safe_hold_duration_s"] == pytest.approx(0.20, abs=1e-6)
    assert ep0["stability_validation_duration_s"] == pytest.approx(0.14, abs=1e-6)
    assert ep0["recovery_successful"] is True


def test_invalid_traces_and_orphan_metadata_detection(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    out_dir = tmp_path / "out"

    # Episode 0: malformed JSON line + non-monotonic timestamp + invalid joint vector
    jsonl0, _ = _write_synthetic_episode(
        traces_dir,
        episode_index=0,
        created_at_wall_time="2026-12-23T06:00:00.000",
        sim_times=[0.0, 0.02, 0.04],
        q_act_fn=lambda t, i: [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "NORMAL",
        rec_state_fn=lambda t, i: "NORMAL",
        override_num_frames=3,
    )
    bad_rows = [
        "{not valid json",
        json.dumps(
            {
                "episode_index": 0,
                "frame_index": 0,
                "sim_time": 0.05,
                "joint_positions": [0.0, 0.0],
                "desired_joint_positions": [0.0, 0.0],
                "divergence_state": "NORMAL",
                "recovery_state": "NORMAL",
            }
        ),
        json.dumps(
            {
                "episode_index": 0,
                "frame_index": 1,
                "sim_time": 0.01,  # Non-monotonic!
                "joint_positions": [0.0, 0.0],
                "desired_joint_positions": [0.0, 0.0],
                "divergence_state": "NORMAL",
                "recovery_state": "NORMAL",
            }
        ),
        json.dumps(
            {
                "episode_index": 0,
                "frame_index": 2,
                "sim_time": 0.08,
                "joint_positions": [0.0, None],  # Invalid non-finite / null vector!
                "desired_joint_positions": [0.0, 0.0],
                "divergence_state": "NORMAL",
                "recovery_state": "NORMAL",
            }
        ),
    ]
    jsonl0.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")

    # Episode 1: meta present, trace JSONL missing
    _write_synthetic_episode(
        traces_dir,
        episode_index=1,
        created_at_wall_time="2026-12-23T06:01:00.000",
        sim_times=[0.0],
        q_act_fn=lambda t, i: [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "NORMAL",
        rec_state_fn=lambda t, i: "NORMAL",
        write_jsonl=False,
    )

    # Episode 2: trace JSONL present, meta missing
    _write_synthetic_episode(
        traces_dir,
        episode_index=2,
        created_at_wall_time="2026-12-23T06:02:00.000",
        sim_times=[0.0, 0.02],
        q_act_fn=lambda t, i: [0.0, 0.0],
        q_des_fn=lambda t, i: [0.0, 0.0],
        div_state_fn=lambda t, i: "NORMAL",
        rec_state_fn=lambda t, i: "NORMAL",
        write_meta=False,
    )
    (traces_dir / "divergence.log").write_text("", encoding="utf-8")
    (traces_dir / "recovery.log").write_text("", encoding="utf-8")

    res = evaluate_recovery.evaluate_recovery_directory(traces_dir=traces_dir, output_dir=out_dir)
    codes = {f["code"] for f in res["validation_findings"]}
    assert "MALFORMED_JSONL_LINE" in codes
    assert "NON_MONOTONIC_TIMESTAMPS" in codes
    assert "INVALID_FRAME_VALUES" in codes
    assert "MISSING_TRACE_FILE" in codes
    assert "MISSING_METADATA_FILE" in codes


def test_real_traces_live_readonly_and_cli_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traces_live = REPO_ROOT / "traces_live"
    if not traces_live.exists():
        pytest.skip("traces_live directory not present")

    v3_c_dir = REPO_ROOT / "artifacts" / "bc_v3" / "v3_c"
    before_traces = _sha256_tree(traces_live)
    before_v3c = _sha256_tree(v3_c_dir)

    out_dir = tmp_path / "recovery_eval_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_recovery.py",
            "--traces-dir",
            str(traces_live),
            "--output-dir",
            str(out_dir),
        ],
    )
    evaluate_recovery.main()

    json_path = out_dir / "recovery_metrics.json"
    csv_path = out_dir / "recovery_summary.csv"
    md_path = out_dir / "recovery_report.md"

    assert json_path.is_file()
    assert csv_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    episodes = payload["episodes"]
    assert summary["total_episodes"] == len(list(traces_live.glob("episode_*.meta.json")))
    assert summary["successful_recoveries"] == 2
    assert summary["failed_recoveries"] == 0
    assert summary["recovery_success_rate_pct"] == 100.0
    assert all(ep["recovery_successful"] is True for ep in episodes)
    assert any(f["code"] == "DISTURBANCE_MISLABELED_NOMINAL" for f in payload["validation_findings"])

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(episodes)

    md_text = md_path.read_text(encoding="utf-8")
    assert "Automated Recovery Performance Evaluation Report" in md_text
    assert "DISTURBANCE_MISLABELED_NOMINAL" in md_text

    # Read-only guarantee on experiment inputs & frozen BC v3-C artifacts
    assert _sha256_tree(traces_live) == before_traces
    assert _sha256_tree(v3_c_dir) == before_v3c
