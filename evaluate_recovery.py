"""R3AI Milestone 8: Read-only Automated Recovery Performance Evaluator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import fmean
from typing import Any

from r3ai.trace_recorder import load_trace_metadata

DEFAULT_TRACES_DIR = Path("traces_live")
DEFAULT_OUTPUT_DIR = Path("artifacts/recovery_evaluation")

_LOG_LINE_RE = re.compile(
    r"^\[(?P<wall_ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s*\|\s*t=\s*(?P<sim_t>[-+]?\d+(?:\.\d+)?)\s*s\]\s*(?P<body>.+)$"
)
_DIV_TRANSITION_RE = re.compile(
    r"^Divergence\s+(?:detected|recovered)\s+(?P<prev>[A-Z_]+)\s*->\s*(?P<next>[A-Z_]+)"
)
_REC_TRANSITION_RE = re.compile(
    r"^Recovery\s+(?P<prev>[A-Z_]+)\s*->\s*(?P<next>[A-Z_]+)\s+\[(?P<trigger>[A-Z0-9_]+)\]"
)


@dataclass(frozen=True)
class ValidationFinding:
    """Single non-destructive dataset validation issue."""

    severity: str  # "error" | "warning"
    code: str
    episode_index: int | None
    message: str


@dataclass(frozen=True)
class ParsedLogEvent:
    """Single parsed line from divergence.log or recovery.log."""

    source_log: str
    line_number: int
    wall_timestamp: str
    wall_dt: datetime
    sim_time: float
    event_kind: str
    prev_state: str | None
    next_state: str | None
    trigger: str | None
    raw_line: str


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def parse_supervisor_log(log_path: Path, source_log: str) -> tuple[list[ParsedLogEvent], list[ValidationFinding]]:
    """Parse timestamped supervisor log lines without raising on malformed lines."""
    events: list[ParsedLogEvent] = []
    findings: list[ValidationFinding] = []
    if not log_path.exists():
        findings.append(
            ValidationFinding(
                severity="warning",
                code="MISSING_LOG_FILE",
                episode_index=None,
                message=f"Optional log file not found: {log_path}",
            )
        )
        return events, findings

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        m = _LOG_LINE_RE.match(stripped)
        if m is None:
            findings.append(
                ValidationFinding(
                    severity="warning",
                    code="UNPARSEABLE_LOG_LINE",
                    episode_index=None,
                    message=f"{source_log}:{lineno} unparseable format: {stripped[:80]}",
                )
            )
            continue

        wall_ts = m.group("wall_ts")
        wall_dt = _parse_iso_dt(wall_ts)
        if wall_dt is None:
            findings.append(
                ValidationFinding(
                    severity="warning",
                    code="INVALID_LOG_WALL_TIMESTAMP",
                    episode_index=None,
                    message=f"{source_log}:{lineno} invalid ISO wall timestamp '{wall_ts}'",
                )
            )
            continue

        sim_t = float(m.group("sim_t"))
        body = m.group("body").strip()
        prev_st: str | None = None
        next_st: str | None = None
        trigger: str | None = None
        kind = "NOTICE"

        if source_log == "divergence.log":
            dm = _DIV_TRANSITION_RE.match(body)
            if dm is not None:
                prev_st = dm.group("prev")
                next_st = dm.group("next")
                kind = f"DIVERGENCE_{next_st}"
        elif source_log == "recovery.log":
            rm = _REC_TRANSITION_RE.match(body)
            if rm is not None:
                prev_st = rm.group("prev")
                next_st = rm.group("next")
                trigger = rm.group("trigger")
                kind = f"RECOVERY_{next_st}"
            elif "RecoveryManager observed WARNING" in body:
                kind = "RECOVERY_OBSERVED_WARNING"

        events.append(
            ParsedLogEvent(
                source_log=source_log,
                line_number=lineno,
                wall_timestamp=wall_ts,
                wall_dt=wall_dt,
                sim_time=sim_t,
                event_kind=kind,
                prev_state=prev_st,
                next_state=next_st,
                trigger=trigger,
                raw_line=stripped,
            )
        )
    return events, findings


def _load_and_validate_jsonl_frames(
    jsonl_path: Path,
    episode_index: int | None,
    expected_recording_hz: float | None,
) -> tuple[list[dict[str, Any]], list[ValidationFinding]]:
    """Read and validate JSONL frames safely without altering input files."""
    frames: list[dict[str, Any]] = []
    findings: list[ValidationFinding] = []
    if not jsonl_path.exists():
        findings.append(
            ValidationFinding(
                severity="error",
                code="MISSING_TRACE_FILE",
                episode_index=episode_index,
                message=f"Trace file does not exist: {jsonl_path}",
            )
        )
        return frames, findings

    prev_sim_t: float | None = None
    expected_dt = (1.0 / expected_recording_hz) if (expected_recording_hz and expected_recording_hz > 0.0) else None
    non_monotonic_count = 0
    invalid_vec_count = 0
    malformed_lines = 0
    frame_idx_mismatch = 0
    ep_idx_mismatch = 0

    with jsonl_path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                malformed_lines += 1
                if malformed_lines <= 3:
                    findings.append(
                        ValidationFinding(
                            severity="error",
                            code="MALFORMED_JSONL_LINE",
                            episode_index=episode_index,
                            message=f"{jsonl_path.name}:{lineno} invalid JSON ({exc.msg})",
                        )
                    )
                continue

            if not isinstance(row, dict):
                malformed_lines += 1
                continue

            sim_t = row.get("sim_time")
            q_act = row.get("joint_positions")
            q_des = row.get("desired_joint_positions")
            if (
                not isinstance(sim_t, (int, float))
                or not math.isfinite(float(sim_t))
                or float(sim_t) < 0.0
            ):
                invalid_vec_count += 1
                findings.append(
                    ValidationFinding(
                        severity="error",
                        code="INVALID_TIMESTAMP",
                        episode_index=episode_index,
                        message=f"{jsonl_path.name}:{lineno} invalid sim_time={sim_t!r}",
                    )
                )
                continue

            sim_t_f = float(sim_t)
            if prev_sim_t is not None and sim_t_f <= prev_sim_t:
                non_monotonic_count += 1
            elif expected_dt is not None and prev_sim_t is not None:
                step_dt = sim_t_f - prev_sim_t
                if step_dt > expected_dt * 1.75:
                    findings.append(
                        ValidationFinding(
                            severity="warning",
                            code="SAMPLING_GAP",
                            episode_index=episode_index,
                            message=(
                                f"{jsonl_path.name}:{lineno} sim_time gap {step_dt:.4f}s "
                                f"(expected ~{expected_dt:.4f}s)"
                            ),
                        )
                    )
            prev_sim_t = sim_t_f

            if (
                not isinstance(q_act, list)
                or len(q_act) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in q_act)
                or not isinstance(q_des, list)
                or len(q_des) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in q_des)
            ):
                invalid_vec_count += 1
                continue

            exp_frame_idx = len(frames)
            if row.get("frame_index") != exp_frame_idx:
                frame_idx_mismatch += 1
            if episode_index is not None and row.get("episode_index") != episode_index:
                ep_idx_mismatch += 1

            frames.append(row)

    if malformed_lines > 3:
        findings.append(
            ValidationFinding(
                severity="error",
                code="MALFORMED_JSONL_SUMMARY",
                episode_index=episode_index,
                message=f"{jsonl_path.name} had {malformed_lines} malformed JSONL lines total.",
            )
        )
    if non_monotonic_count > 0:
        findings.append(
            ValidationFinding(
                severity="error",
                code="NON_MONOTONIC_TIMESTAMPS",
                episode_index=episode_index,
                message=f"{jsonl_path.name} contains {non_monotonic_count} non-monotonic/duplicate timestamps.",
            )
        )
    if invalid_vec_count > 0:
        findings.append(
            ValidationFinding(
                severity="error",
                code="INVALID_FRAME_VALUES",
                episode_index=episode_index,
                message=f"{jsonl_path.name} contains {invalid_vec_count} frames with missing/non-finite fields.",
            )
        )
    if frame_idx_mismatch > 0:
        findings.append(
            ValidationFinding(
                severity="warning",
                code="NON_CONTIGUOUS_FRAME_INDEX",
                episode_index=episode_index,
                message=f"{jsonl_path.name} has {frame_idx_mismatch} out-of-sequence frame_index values.",
            )
        )
    if ep_idx_mismatch > 0:
        findings.append(
            ValidationFinding(
                severity="error",
                code="EPISODE_INDEX_MISMATCH",
                episode_index=episode_index,
                message=f"{jsonl_path.name} has {ep_idx_mismatch} frames with mismatched episode_index.",
            )
        )
    if not frames:
        findings.append(
            ValidationFinding(
                severity="error",
                code="EMPTY_TRACE_FILE",
                episode_index=episode_index,
                message=f"{jsonl_path.name} contains zero valid frames.",
            )
        )

    return frames, findings


def _associate_logs_by_wall_clock(
    episode_entries: list[dict[str, Any]],
    log_events: Sequence[ParsedLogEvent],
) -> tuple[dict[int, list[ParsedLogEvent]], list[ValidationFinding]]:
    """Associate log events with episodes strictly via wall-clock episode windows."""
    associated: dict[int, list[ParsedLogEvent]] = {e["episode_index"]: [] for e in episode_entries}
    findings: list[ValidationFinding] = []

    dated = [e for e in episode_entries if e["created_at_dt"] is not None]
    dated.sort(key=lambda e: (e["created_at_dt"], e["episode_index"]))
    if not dated or not log_events:
        return associated, findings

    orphan_count = 0
    for ev in log_events:
        matched_ep: int | None = None
        for idx, ep in enumerate(dated):
            t_start = ep["created_at_dt"]
            t_end = dated[idx + 1]["created_at_dt"] if idx + 1 < len(dated) else None
            if ev.wall_dt >= t_start and (t_end is None or ev.wall_dt < t_end):
                matched_ep = int(ep["episode_index"])
                break
        if matched_ep is None:
            orphan_count += 1
        else:
            associated[matched_ep].append(ev)

    if orphan_count > 0:
        findings.append(
            ValidationFinding(
                severity="warning",
                code="ORPHAN_LOG_EVENTS",
                episode_index=None,
                message=f"{orphan_count} log line(s) preceded the earliest episode wall-clock timestamp.",
            )
        )
    return associated, findings


def _evaluate_episode_metrics(
    meta: dict[str, Any],
    frames: list[dict[str, Any]],
    ep_logs: Sequence[ParsedLogEvent],
) -> tuple[dict[str, Any], list[ValidationFinding]]:
    """Compute all 10 required metrics & transition checks using simulation timestamps only."""
    ep_idx = int(meta["episode_index"])
    findings: list[ValidationFinding] = []

    dist_cfgs = meta.get("disturbance_config") or []
    has_disturbance = bool(dist_cfgs) and any(
        abs(float(d.get("torque_nm", 0.0))) > 0.0 for d in dist_cfgs if isinstance(d, dict)
    )
    ep_category = str(meta.get("episode_category", ""))
    if has_disturbance and ep_category == "nominal":
        findings.append(
            ValidationFinding(
                severity="warning",
                code="DISTURBANCE_MISLABELED_NOMINAL",
                episode_index=ep_idx,
                message=(
                    f"Episode {ep_idx} has disturbance_config={dist_cfgs} "
                    f"but metadata episode_category='nominal'."
                ),
            )
        )

    complete_flag = meta.get("complete")
    term_reason = str(meta.get("episode_termination_reason", ""))
    if complete_flag is not True or term_reason != "completed":
        findings.append(
            ValidationFinding(
                severity="error",
                code="INCOMPLETE_RECORDING",
                episode_index=ep_idx,
                message=(
                    f"Episode {ep_idx} recording incomplete: complete={complete_flag}, "
                    f"termination_reason='{term_reason}'."
                ),
            )
        )

    meta_frames = meta.get("num_frames")
    if isinstance(meta_frames, int) and meta_frames != len(frames):
        findings.append(
            ValidationFinding(
                severity="error",
                code="FRAME_COUNT_MISMATCH",
                episode_index=ep_idx,
                message=f"Episode {ep_idx} metadata num_frames={meta_frames} != parsed JSONL frames={len(frames)}.",
            )
        )

    # Error calculations strictly from JSONL (actual - desired).
    if frames:
        sq_sh = 0.0
        sq_el = 0.0
        peak_sh = 0.0
        peak_el = 0.0
        for row in frames:
            err_sh = float(row["joint_positions"][0]) - float(row["desired_joint_positions"][0])
            err_el = float(row["joint_positions"][1]) - float(row["desired_joint_positions"][1])
            peak_sh = max(peak_sh, abs(err_sh))
            peak_el = max(peak_el, abs(err_el))
            sq_sh += err_sh * err_sh
            sq_el += err_el * err_el
        n_f = len(frames)
        rms_sh = math.sqrt(sq_sh / n_f)
        rms_el = math.sqrt(sq_el / n_f)
        rms_all = math.sqrt((sq_sh + sq_el) / (2 * n_f))
    else:
        peak_sh = peak_el = rms_sh = rms_el = rms_all = None  # type: ignore[assignment]

    dist_start_s: float | None = None
    if dist_cfgs:
        starts = [float(d["start_time_s"]) for d in dist_cfgs if isinstance(d, dict) and "start_time_s" in d]
        if starts:
            dist_start_s = min(starts)

    # Extract state transition timelines from JSONL simulation timestamps.
    first_warning_t: float | None = None
    first_critical_t: float | None = None
    any_critical = False
    safe_hold_entries = 0
    first_safe_hold_enter_t: float | None = None
    first_validating_enter_t: float | None = None
    final_recovery_normal_t: float | None = None
    total_time_in_safe_hold_s = 0.0
    total_time_in_validating_s = 0.0
    completed_safe_hold_dur_s: float | None = None
    completed_validation_dur_s: float | None = None

    prev_rec_state: str | None = None
    prev_div_state: str | None = None
    cur_hold_enter_t: float | None = None
    cur_val_enter_t: float | None = None
    div_window_start = -1e-9 if dist_start_s is None else (dist_start_s - 1e-9)

    for idx, row in enumerate(frames):
        sim_t = float(row["sim_time"])
        div_st = str(row.get("divergence_state", "UNKNOWN"))
        rec_st = str(row.get("recovery_state", "UNKNOWN"))

        if idx + 1 < len(frames):
            dt_next = max(0.0, float(frames[idx + 1]["sim_time"]) - sim_t)
        elif idx > 0:
            dt_next = max(0.0, sim_t - float(frames[idx - 1]["sim_time"]))
        else:
            dt_next = 0.0

        if rec_st == "SAFE_HOLD":
            total_time_in_safe_hold_s += dt_next
        elif rec_st == "VALIDATING":
            total_time_in_validating_s += dt_next

        if div_st == "CRITICAL":
            any_critical = True

        if sim_t >= div_window_start:
            if first_warning_t is None and div_st == "WARNING":
                first_warning_t = sim_t
            if first_critical_t is None and div_st == "CRITICAL":
                first_critical_t = sim_t

        if rec_st != prev_rec_state:
            if rec_st == "SAFE_HOLD":
                safe_hold_entries += 1
                if first_safe_hold_enter_t is None:
                    first_safe_hold_enter_t = sim_t
                cur_hold_enter_t = sim_t
                cur_val_enter_t = None
            elif prev_rec_state == "SAFE_HOLD":
                if cur_hold_enter_t is not None:
                    completed_safe_hold_dur_s = (completed_safe_hold_dur_s or 0.0) + (sim_t - cur_hold_enter_t)
                if rec_st == "VALIDATING":
                    if first_validating_enter_t is None:
                        first_validating_enter_t = sim_t
                    cur_val_enter_t = sim_t
                elif rec_st == "NORMAL":
                    final_recovery_normal_t = sim_t
                    cur_hold_enter_t = None
            elif rec_st == "VALIDATING" and prev_rec_state == "NORMAL":
                if first_validating_enter_t is None:
                    first_validating_enter_t = sim_t
                cur_val_enter_t = sim_t
            elif prev_rec_state == "VALIDATING" and rec_st == "NORMAL":
                if cur_val_enter_t is not None:
                    completed_validation_dur_s = sim_t - cur_val_enter_t
                final_recovery_normal_t = sim_t
                cur_hold_enter_t = None
                cur_val_enter_t = None

        prev_rec_state = rec_st
        prev_div_state = div_st

    # Supplement / cross-check event timestamps from wall-clock-associated logs if present.
    div_logs = [e for e in ep_logs if e.source_log == "divergence.log"]
    rec_logs = [e for e in ep_logs if e.source_log == "recovery.log"]
    safe_hold_retriggers_in_log = sum(
        1 for e in rec_logs if e.prev_state == "SAFE_HOLD" and e.next_state == "SAFE_HOLD"
    )

    if first_safe_hold_enter_t is None:
        # Check if log shows SAFE_HOLD even when JSONL lacked it, or vice versa.
        if any(e.next_state == "SAFE_HOLD" for e in rec_logs):
            findings.append(
                ValidationFinding(
                    severity="warning",
                    code="LOG_TRACE_STATE_MISMATCH",
                    episode_index=ep_idx,
                    message=f"Episode {ep_idx} recovery.log contains SAFE_HOLD not observed in JSONL trace.",
                )
            )

    last_rec_state = str(frames[-1].get("recovery_state", "UNKNOWN")) if frames else "UNKNOWN"
    last_div_state = str(frames[-1].get("divergence_state", "UNKNOWN")) if frames else "UNKNOWN"

    # Compute the 10 latencies/durations cleanly using simulation timestamps.
    dist_to_warn = (
        round(first_warning_t - dist_start_s, 6)
        if (dist_start_s is not None and first_warning_t is not None)
        else None
    )
    dist_to_crit = (
        round(first_critical_t - dist_start_s, 6)
        if (dist_start_s is not None and first_critical_t is not None)
        else None
    )

    first_hold_after_crit: float | None = first_safe_hold_enter_t
    if first_critical_t is not None:
        # First SAFE_HOLD entry at or after CRITICAL detection.
        prev_r: str | None = None
        first_hold_after_crit = None
        for row in frames:
            st_r = str(row.get("recovery_state", ""))
            st_t = float(row["sim_time"])
            if st_r == "SAFE_HOLD" and prev_r != "SAFE_HOLD" and st_t >= first_critical_t - 1e-9:
                first_hold_after_crit = st_t
                break
            prev_r = st_r
    crit_to_hold = (
        round(first_hold_after_crit - first_critical_t, 6)
        if (first_critical_t is not None and first_hold_after_crit is not None)
        else None
    )

    total_hold_to_normal = (
        round(final_recovery_normal_t - first_safe_hold_enter_t, 6)
        if (first_safe_hold_enter_t is not None and final_recovery_normal_t is not None)
        else None
    )

    # Determine recovery status & detect missing recovery transitions.
    if not has_disturbance and not any_critical and safe_hold_entries == 0:
        recovery_status = "NOT_REQUIRED"
        recovery_successful: bool | None = None
    elif any_critical and safe_hold_entries == 0:
        recovery_status = "FAILED"
        recovery_successful = False
        findings.append(
            ValidationFinding(
                severity="error",
                code="MISSING_RECOVERY_TRANSITIONS",
                episode_index=ep_idx,
                message=f"Episode {ep_idx} reached CRITICAL divergence without entering SAFE_HOLD.",
            )
        )
    elif safe_hold_entries > 0 and (
        final_recovery_normal_t is None or last_rec_state != "NORMAL" or complete_flag is not True
    ):
        recovery_status = "FAILED"
        recovery_successful = False
        findings.append(
            ValidationFinding(
                severity="error",
                code="MISSING_RECOVERY_TRANSITIONS",
                episode_index=ep_idx,
                message=(
                    f"Episode {ep_idx} entered SAFE_HOLD (entries={safe_hold_entries}) "
                    f"but failed to return cleanly to NORMAL (final recovery_state='{last_rec_state}', complete={complete_flag})."
                ),
            )
        )
    elif safe_hold_entries > 0 and final_recovery_normal_t is not None and last_rec_state == "NORMAL":
        recovery_status = "SUCCESS"
        recovery_successful = True
    elif has_disturbance and not any_critical and safe_hold_entries == 0:
        # Small disturbance remained WARNING-only or sub-threshold without critical SAFE_HOLD trigger.
        recovery_status = "WARNING_ONLY_NO_SAFE_HOLD" if first_warning_t is not None else "NO_TRIGGER"
        recovery_successful = None
        if not div_logs and first_warning_t is None:
            findings.append(
                ValidationFinding(
                    severity="warning",
                    code="DISTURBANCE_NO_DETECTION",
                    episode_index=ep_idx,
                    message=f"Episode {ep_idx} configured disturbance caused neither WARNING nor CRITICAL.",
                )
            )
    else:
        recovery_status = "FAILED"
        recovery_successful = False

    if safe_hold_entries > 0 and first_validating_enter_t is None and recovery_successful:
        findings.append(
            ValidationFinding(
                severity="warning",
                code="MISSING_VALIDATING_PHASE",
                episode_index=ep_idx,
                message=f"Episode {ep_idx} returned from SAFE_HOLD to NORMAL without VALIDATING phase.",
            )
        )

    metrics = {
        "episode_index": ep_idx,
        "trace_file": str(meta.get("trace_file", f"episode_{ep_idx:04d}.jsonl")),
        "episode_category_metadata": ep_category,
        "has_disturbance_config": has_disturbance,
        "disturbance_start_s": dist_start_s,
        "complete": bool(complete_flag is True),
        "termination_reason": term_reason,
        "num_frames": len(frames),
        "duration_s": float(frames[-1]["sim_time"] - frames[0]["sim_time"]) if len(frames) >= 2 else 0.0,
        "created_at_wall_time": meta.get("created_at_wall_time"),
        # 10 core metrics:
        "disturbance_to_warning_latency_s": dist_to_warn,
        "disturbance_to_critical_latency_s": dist_to_crit,
        "critical_to_safe_hold_latency_s": crit_to_hold,
        "safe_hold_duration_s": round(completed_safe_hold_dur_s, 6) if completed_safe_hold_dur_s is not None else None,
        "stability_validation_duration_s": (
            round(completed_validation_dur_s, 6) if completed_validation_dur_s is not None else None
        ),
        "total_safe_hold_to_normal_time_s": total_hold_to_normal,
        "peak_shoulder_error_rad": round(peak_sh, 6) if peak_sh is not None else None,
        "peak_elbow_error_rad": round(peak_el, 6) if peak_el is not None else None,
        "rms_shoulder_error_rad": round(rms_sh, 6) if rms_sh is not None else None,
        "rms_elbow_error_rad": round(rms_el, 6) if rms_el is not None else None,
        "rms_tracking_error_rad": round(rms_all, 6) if rms_all is not None else None,
        "safe_hold_entries": safe_hold_entries,
        "recovery_successful": recovery_successful,
        "recovery_status": recovery_status,
        # Auxiliary details & log audit:
        "total_time_in_safe_hold_s": round(total_time_in_safe_hold_s, 6),
        "total_time_in_validating_s": round(total_time_in_validating_s, 6),
        "first_warning_sim_time_s": first_warning_t,
        "first_critical_sim_time_s": first_critical_t,
        "first_safe_hold_sim_time_s": first_safe_hold_enter_t,
        "first_validating_sim_time_s": first_validating_enter_t,
        "recovery_normal_sim_time_s": final_recovery_normal_t,
        "final_divergence_state": last_div_state,
        "final_recovery_state": last_rec_state,
        "associated_divergence_log_events": len(div_logs),
        "associated_recovery_log_events": len(rec_logs),
        "safe_hold_log_retriggers": safe_hold_retriggers_in_log,
        "validation_issue_count": len(findings),
    }
    return metrics, findings


def _safe_mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(float(fmean(clean)), 6) if clean else None


def _build_aggregate_summary(episodes: Sequence[dict[str, Any]], findings: Sequence[ValidationFinding]) -> dict[str, Any]:
    dist_eps = [e for e in episodes if e["has_disturbance_config"] or e["safe_hold_entries"] > 0]
    normal_eps = [e for e in episodes if e["recovery_status"] == "NOT_REQUIRED"]
    success_eps = [e for e in episodes if e["recovery_successful"] is True]
    failed_eps = [e for e in episodes if e["recovery_successful"] is False]

    return {
        "total_episodes": len(episodes),
        "normal_episodes": len(normal_eps),
        "disturbance_or_recovery_episodes": len(dist_eps),
        "successful_recoveries": len(success_eps),
        "failed_recoveries": len(failed_eps),
        "recovery_success_rate_pct": (
            round(100.0 * len(success_eps) / max(1, len(success_eps) + len(failed_eps)), 2)
            if (len(success_eps) + len(failed_eps)) > 0
            else None
        ),
        "total_safe_hold_entries": sum(int(e["safe_hold_entries"]) for e in episodes),
        "mean_disturbance_to_warning_latency_s": _safe_mean(
            [e["disturbance_to_warning_latency_s"] for e in episodes]
        ),
        "mean_disturbance_to_critical_latency_s": _safe_mean(
            [e["disturbance_to_critical_latency_s"] for e in episodes]
        ),
        "mean_critical_to_safe_hold_latency_s": _safe_mean(
            [e["critical_to_safe_hold_latency_s"] for e in episodes]
        ),
        "mean_safe_hold_duration_s": _safe_mean([e["safe_hold_duration_s"] for e in episodes]),
        "mean_stability_validation_duration_s": _safe_mean(
            [e["stability_validation_duration_s"] for e in episodes]
        ),
        "mean_total_safe_hold_to_normal_time_s": _safe_mean(
            [e["total_safe_hold_to_normal_time_s"] for e in episodes]
        ),
        "max_peak_shoulder_error_rad": max(
            (float(e["peak_shoulder_error_rad"]) for e in episodes if e["peak_shoulder_error_rad"] is not None),
            default=None,
        ),
        "max_peak_elbow_error_rad": max(
            (float(e["peak_elbow_error_rad"]) for e in episodes if e["peak_elbow_error_rad"] is not None),
            default=None,
        ),
        "mean_rms_tracking_error_rad": _safe_mean([e["rms_tracking_error_rad"] for e in episodes]),
        "validation_error_count": sum(1 for f in findings if f.severity == "error"),
        "validation_warning_count": sum(1 for f in findings if f.severity == "warning"),
    }


def _write_summary_csv(csv_path: Path, episodes: Sequence[dict[str, Any]]) -> None:
    fieldnames = [
        "episode_index",
        "trace_file",
        "episode_category_metadata",
        "has_disturbance_config",
        "complete",
        "num_frames",
        "disturbance_to_warning_latency_s",
        "disturbance_to_critical_latency_s",
        "critical_to_safe_hold_latency_s",
        "safe_hold_duration_s",
        "stability_validation_duration_s",
        "total_safe_hold_to_normal_time_s",
        "peak_shoulder_error_rad",
        "peak_elbow_error_rad",
        "rms_shoulder_error_rad",
        "rms_elbow_error_rad",
        "rms_tracking_error_rad",
        "safe_hold_entries",
        "recovery_successful",
        "recovery_status",
        "associated_divergence_log_events",
        "associated_recovery_log_events",
        "validation_issue_count",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ep in episodes:
            writer.writerow({k: ep.get(k) for k in fieldnames})


def _fmt(val: float | None, unit: str = "s", digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{digits}f} {unit}".strip()


def _write_markdown_report(
    report_path: Path,
    *,
    traces_dir: Path,
    summary: dict[str, Any],
    episodes: Sequence[dict[str, Any]],
    findings: Sequence[ValidationFinding],
) -> None:
    lines: list[str] = [
        "# R3AI Automated Recovery Performance Evaluation Report",
        "",
        f"- **Input Traces Directory**: `{traces_dir.as_posix()}` (strictly read-only)",
        f"- **Total Episodes Evaluated**: `{summary['total_episodes']}` "
        f"(`{summary['disturbance_or_recovery_episodes']}` disturbance/recovery, `{summary['normal_episodes']}` normal)",
        f"- **Recovery Outcomes**: `{summary['successful_recoveries']}` succeeded, "
        f"`{summary['failed_recoveries']}` failed "
        f"(Success rate: `{summary['recovery_success_rate_pct']}%`)"
        if summary["recovery_success_rate_pct"] is not None
        else f"- **Recovery Outcomes**: `{summary['successful_recoveries']}` succeeded, `{summary['failed_recoveries']}` failed",
        f"- **Validation Findings**: `{summary['validation_error_count']}` errors, "
        f"`{summary['validation_warning_count']}` warnings",
        "",
        "---",
        "",
        "## 1. Aggregate Recovery Performance Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Mean Disturbance -> WARNING Latency | {_fmt(summary['mean_disturbance_to_warning_latency_s'], 's', 3)} |",
        f"| Mean Disturbance -> CRITICAL Latency | {_fmt(summary['mean_disturbance_to_critical_latency_s'], 's', 3)} |",
        f"| Mean CRITICAL -> SAFE_HOLD Latency | {_fmt(summary['mean_critical_to_safe_hold_latency_s'], 's', 3)} |",
        f"| Mean SAFE_HOLD Duration | {_fmt(summary['mean_safe_hold_duration_s'], 's', 3)} |",
        f"| Mean Stability Validation Duration | {_fmt(summary['mean_stability_validation_duration_s'], 's', 3)} |",
        f"| Mean Total SAFE_HOLD -> NORMAL Time | {_fmt(summary['mean_total_safe_hold_to_normal_time_s'], 's', 3)} |",
        f"| Max Peak Shoulder Error | {_fmt(summary['max_peak_shoulder_error_rad'], 'rad', 6)} |",
        f"| Max Peak Elbow Error | {_fmt(summary['max_peak_elbow_error_rad'], 'rad', 6)} |",
        f"| Mean Combined RMS Tracking Error | {_fmt(summary['mean_rms_tracking_error_rad'], 'rad', 6)} |",
        f"| Total SAFE_HOLD Entries | `{summary['total_safe_hold_entries']}` |",
        "",
        "---",
        "",
        "## 2. Per-Episode Recovery Metrics (Simulation Timestamps)",
        "",
        "| Ep | Metadata Label | Dist->WARN | Dist->CRIT | CRIT->HOLD | SAFE_HOLD Dur | Validation Dur | Total Rec Time | Peak Sh / El (rad) | RMS Err (rad) | Hold Entries | Status | Log Events (Div/Rec) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for e in episodes:
        pk_sh = "—" if e["peak_shoulder_error_rad"] is None else f"{e['peak_shoulder_error_rad']:.4f}"
        pk_el = "—" if e["peak_elbow_error_rad"] is None else f"{e['peak_elbow_error_rad']:.4f}"
        lines.append(
            f"| `{e['episode_index']}` | `{e['episode_category_metadata']}` "
            f"| {_fmt(e['disturbance_to_warning_latency_s'], 's', 2)} "
            f"| {_fmt(e['disturbance_to_critical_latency_s'], 's', 2)} "
            f"| {_fmt(e['critical_to_safe_hold_latency_s'], 's', 2)} "
            f"| {_fmt(e['safe_hold_duration_s'], 's', 2)} "
            f"| {_fmt(e['stability_validation_duration_s'], 's', 2)} "
            f"| {_fmt(e['total_safe_hold_to_normal_time_s'], 's', 2)} "
            f"| `{pk_sh} / {pk_el}` "
            f"| {_fmt(e['rms_tracking_error_rad'], 'rad', 6)} "
            f"| `{e['safe_hold_entries']}` "
            f"| **{e['recovery_status']}** "
            f"| `{e['associated_divergence_log_events']} / {e['associated_recovery_log_events']}` |"
        )

    lines.extend(["", "---", "", "## 3. Dataset Validation Findings", ""])
    if not findings:
        lines.append("No dataset validation errors or warnings detected.")
    else:
        lines.append("| Severity | Code | Episode | Description |")
        lines.append("|---|---|---:|---|")
        for f in findings:
            ep_str = "global" if f.episode_index is None else f"`{f.episode_index}`"
            lines.append(f"| **{f.severity.upper()}** | `{f.code}` | {ep_str} | {f.message} |")

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_recovery_directory(
    traces_dir: str | Path = DEFAULT_TRACES_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Read-only evaluation of JSONL traces, metadata, and supervisor logs."""
    t_dir = Path(traces_dir)
    o_dir = Path(output_dir)
    if not t_dir.exists():
        raise FileNotFoundError(f"Traces directory not found: {t_dir}")

    all_findings: list[ValidationFinding] = []

    div_events, div_log_findings = parse_supervisor_log(t_dir / "divergence.log", "divergence.log")
    rec_events, rec_log_findings = parse_supervisor_log(t_dir / "recovery.log", "recovery.log")
    all_findings.extend(div_log_findings)
    all_findings.extend(rec_log_findings)

    # Discover every episode_*.jsonl and episode_*.meta.json cleanly.
    meta_files = sorted(t_dir.glob("episode_*.meta.json"))
    jsonl_files = sorted(t_dir.glob("episode_*.jsonl"))
    episode_entries: list[dict[str, Any]] = []
    seen_traces: set[str] = set()

    for mp in meta_files:
        try:
            meta = load_trace_metadata(mp)
        except Exception as exc:
            all_findings.append(
                ValidationFinding(
                    severity="error",
                    code="INVALID_METADATA_JSON",
                    episode_index=None,
                    message=f"Could not parse {mp.name}: {exc}",
                )
            )
            continue

        ep_idx = meta.get("episode_index")
        if not isinstance(ep_idx, int):
            all_findings.append(
                ValidationFinding(
                    severity="error",
                    code="MISSING_EPISODE_INDEX",
                    episode_index=None,
                    message=f"Metadata {mp.name} missing integer episode_index.",
                )
            )
            continue

        trace_name = str(meta.get("trace_file") or f"episode_{ep_idx:04d}.jsonl")
        seen_traces.add(trace_name)
        tp = t_dir / trace_name
        created_dt = _parse_iso_dt(meta.get("created_at_wall_time"))
        if created_dt is None:
            all_findings.append(
                ValidationFinding(
                    severity="warning",
                    code="INVALID_WALL_CLOCK_TIMESTAMP",
                    episode_index=ep_idx,
                    message=f"{mp.name} missing valid ISO created_at_wall_time for log association.",
                )
            )
        rec_hz = meta.get("recording_frequency_hz")
        frames, trace_findings = _load_and_validate_jsonl_frames(
            tp,
            episode_index=ep_idx,
            expected_recording_hz=float(rec_hz) if isinstance(rec_hz, (int, float)) else None,
        )
        all_findings.extend(trace_findings)
        episode_entries.append(
            {
                "episode_index": ep_idx,
                "meta": meta,
                "frames": frames,
                "created_at_dt": created_dt,
            }
        )

    for jp in jsonl_files:
        if jp.name not in seen_traces:
            all_findings.append(
                ValidationFinding(
                    severity="error",
                    code="MISSING_METADATA_FILE",
                    episode_index=None,
                    message=f"Trace file {jp.name} has no matching .meta.json file.",
                )
            )

    episode_entries.sort(key=lambda e: e["episode_index"])
    associated_div, assoc_div_findings = _associate_logs_by_wall_clock(episode_entries, div_events)
    associated_rec, assoc_rec_findings = _associate_logs_by_wall_clock(episode_entries, rec_events)
    all_findings.extend(assoc_div_findings)
    all_findings.extend(assoc_rec_findings)

    episode_metrics: list[dict[str, Any]] = []
    for entry in episode_entries:
        ep_idx = int(entry["episode_index"])
        ep_logs = sorted(
            associated_div.get(ep_idx, []) + associated_rec.get(ep_idx, []),
            key=lambda e: (e.wall_dt, e.sim_time, e.line_number),
        )
        ep_m, ep_findings = _evaluate_episode_metrics(entry["meta"], entry["frames"], ep_logs)
        all_findings.extend(ep_findings)
        ep_m["validation_issue_count"] = sum(
            1 for f in all_findings if f.episode_index == ep_idx
        )
        episode_metrics.append(ep_m)

    summary = _build_aggregate_summary(episode_metrics, all_findings)

    o_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path = o_dir / "recovery_metrics.json"
    summary_csv_path = o_dir / "recovery_summary.csv"
    report_md_path = o_dir / "recovery_report.md"

    payload: dict[str, Any] = {
        "traces_dir": t_dir.as_posix(),
        "output_dir": o_dir.as_posix(),
        "summary": summary,
        "episodes": episode_metrics,
        "validation_findings": [asdict(f) for f in all_findings],
    }
    metrics_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_summary_csv(summary_csv_path, episode_metrics)
    _write_markdown_report(
        report_md_path,
        traces_dir=t_dir,
        summary=summary,
        episodes=episode_metrics,
        findings=all_findings,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Recovery Performance Evaluator (read-only analysis of JSONL traces & logs).",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=DEFAULT_TRACES_DIR,
        help="Input directory containing episode_*.jsonl, episode_*.meta.json, divergence.log, recovery.log.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write recovery_metrics.json, recovery_summary.csv, and recovery_report.md.",
    )
    args = parser.parse_args()

    result = evaluate_recovery_directory(traces_dir=args.traces_dir, output_dir=args.output_dir)
    s = result["summary"]
    print(f"=== Recovery Performance Evaluation Complete ({s['total_episodes']} episodes) ===")
    print(
        f"Recoveries: {s['successful_recoveries']} succeeded, {s['failed_recoveries']} failed | "
        f"Validation: {s['validation_error_count']} errors, {s['validation_warning_count']} warnings"
    )
    print(
        f"Mean Latencies (s): Dist->WARN={s['mean_disturbance_to_warning_latency_s']} | "
        f"Dist->CRIT={s['mean_disturbance_to_critical_latency_s']} | "
        f"CRIT->HOLD={s['mean_critical_to_safe_hold_latency_s']}"
    )
    print(
        f"Mean Durations (s): SAFE_HOLD={s['mean_safe_hold_duration_s']} | "
        f"VALIDATING={s['mean_stability_validation_duration_s']} | "
        f"Total HOLD->NORMAL={s['mean_total_safe_hold_to_normal_time_s']}"
    )


if __name__ == "__main__":
    main()
