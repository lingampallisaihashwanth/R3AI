"""Dataset quality, integrity, synchronization, and diversity audit for R3AI traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

from r3ai.robot import JOINT_LIMIT_RAD

_REQUIRED_FRAME_KEYS: tuple[str, ...] = (
    "episode_index",
    "frame_index",
    "sim_time",
    "joint_positions",
    "joint_velocities",
    "desired_joint_positions",
    "end_effector_pos",
    "applied_action",
    "divergence_state",
    "recovery_state",
    "is_observation_fresh",
)

_VECTOR_DIMS: dict[str, int] = {
    "joint_positions": 2,
    "joint_velocities": 2,
    "desired_joint_positions": 2,
    "end_effector_pos": 3,
    "applied_action": 2,
}

_REQUIRED_META_KEYS: tuple[str, ...] = (
    "task_description",
    "physics_frequency_hz",
    "recording_frequency_hz",
    "initial_joint_positions",
    "controller_config",
    "disturbance_config",
    "episode_termination_reason",
)

_TRACE_FILE_RE = re.compile(r"^episode_(\d+)\.jsonl$")


@dataclass(frozen=True)
class EpisodeAuditResult:
    """Integrity, synchronization, and feature-range summary for one episode."""

    episode_index: int
    trace_file: str
    meta_file: str | None
    num_frames: int
    duration_s: float
    jsonl_valid: bool
    metadata_present: bool
    metadata_consistent: bool
    complete: bool
    termination_reason: str
    timestamps_monotonic: bool
    sampling_hz_consistent: bool
    max_dt_error_s: float
    sync_pre_step_valid: bool
    dimensions_valid: bool
    no_missing_or_nan: bool
    actuator_limits_ok: bool
    divergence_counts: dict[str, int]
    recovery_counts: dict[str, int]
    fresh_count: int
    stale_count: int
    feature_ranges: dict[str, dict[str, list[float]]]
    issues: list[str]

    @property
    def integrity_ok(self) -> bool:
        """Return True if all integrity and synchronization checks passed for this episode."""
        return (
            self.jsonl_valid
            and self.metadata_present
            and self.metadata_consistent
            and self.complete
            and self.timestamps_monotonic
            and self.sampling_hz_consistent
            and self.sync_pre_step_valid
            and self.dimensions_valid
            and self.no_missing_or_nan
            and self.actuator_limits_ok
        )


@dataclass(frozen=True)
class DatasetAuditReport:
    """Aggregate audit report across all recorded episodes in a trace directory."""

    trace_dir: str
    num_episodes: int
    complete_episodes: int
    incomplete_episodes: int
    total_frames: int
    total_duration_s: float
    integrity_passed: bool
    readiness_status: str
    readiness_reasons: list[str]
    unique_initial_states: int
    unique_tasks: list[str]
    unique_controller_configs: int
    global_feature_ranges: dict[str, dict[str, list[float]]]
    global_divergence_counts: dict[str, int]
    global_recovery_counts: dict[str, int]
    episodes: list[EpisodeAuditResult]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the audit report."""
        return asdict(self)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _compute_feature_ranges(
    frames: list[dict[str, Any]],
) -> dict[str, dict[str, list[float]]]:
    ranges: dict[str, dict[str, list[float]]] = {}
    for feat, dim in _VECTOR_DIMS.items():
        mins = [math.inf] * dim
        maxs = [-math.inf] * dim
        count = 0
        for frame in frames:
            vec = frame.get(feat)
            if not isinstance(vec, list) or len(vec) != dim:
                continue
            if not all(_is_finite_number(v) for v in vec):
                continue
            count += 1
            for i, v in enumerate(vec):
                fv = float(v)
                mins[i] = min(mins[i], fv)
                maxs[i] = max(maxs[i], fv)
        if count > 0:
            spans = [maxs[i] - mins[i] for i in range(dim)]
            ranges[feat] = {"min": mins, "max": maxs, "span": spans}
        else:
            ranges[feat] = {"min": [], "max": [], "span": []}
    return ranges


def audit_episode(
    jsonl_path: Path,
    *,
    expected_hz: float = 50.0,
    ctrl_limit_rad: float = JOINT_LIMIT_RAD,
) -> tuple[EpisodeAuditResult, dict[str, Any] | None]:
    """Audit a single JSONL trace file and its companion `.meta.json` file."""
    match = _TRACE_FILE_RE.match(jsonl_path.name)
    file_ep_idx = int(match.group(1)) if match else -1

    meta_path = jsonl_path.with_suffix(".meta.json")
    metadata_present = meta_path.exists()
    meta: dict[str, Any] | None = None
    issues: list[str] = []

    if metadata_present:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(f"Invalid metadata JSON ({meta_path.name}): {exc}")
            metadata_present = False
    else:
        issues.append(f"Missing companion metadata file: {meta_path.name}")

    frames: list[dict[str, Any]] = []
    jsonl_valid = True
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                jsonl_valid = False
                issues.append(f"Invalid JSON at line {line_no}: {exc}")
                continue
            if not isinstance(obj, dict):
                jsonl_valid = False
                issues.append(f"Line {line_no} is not a JSON object")
                continue
            frames.append(obj)

    num_frames = len(frames)
    if num_frames == 0:
        issues.append("Episode contains zero frames")

    no_missing_or_nan = True
    dimensions_valid = True
    actuator_limits_ok = True
    timestamps_monotonic = True
    sampling_hz_consistent = True
    max_dt_error_s = 0.0
    sync_pre_step_valid = num_frames > 0

    div_counts: dict[str, int] = {"NORMAL": 0, "WARNING": 0, "CRITICAL": 0}
    rec_counts: dict[str, int] = {"NORMAL": 0, "SAFE_HOLD": 0, "VALIDATING": 0}
    fresh_count = 0
    stale_count = 0

    expected_dt = 1.0 / expected_hz
    prev_time: float | None = None

    for idx, frame in enumerate(frames):
        missing = [k for k in _REQUIRED_FRAME_KEYS if k not in frame]
        if missing:
            no_missing_or_nan = False
            issues.append(f"Frame {idx} missing keys: {missing}")
            continue

        if frame.get("frame_index") != idx:
            sync_pre_step_valid = False
            issues.append(f"Frame {idx} has non-contiguous frame_index={frame.get('frame_index')}")

        if file_ep_idx >= 0 and frame.get("episode_index") != file_ep_idx:
            issues.append(
                f"Frame {idx} episode_index={frame.get('episode_index')} != filename index {file_ep_idx}"
            )
            sync_pre_step_valid = False

        sim_t = frame["sim_time"]
        if not _is_finite_number(sim_t):
            no_missing_or_nan = False
            timestamps_monotonic = False
            sampling_hz_consistent = False
            issues.append(f"Frame {idx} has non-finite sim_time={sim_t}")
        else:
            ft = float(sim_t)
            if idx == 0 and abs(ft - 0.0) > 1e-6:
                sync_pre_step_valid = False
                issues.append(f"Frame 0 sim_time={ft} != 0.0 (pre-step start mismatch)")
            if prev_time is not None:
                if ft <= prev_time:
                    timestamps_monotonic = False
                    issues.append(f"Frame {idx} sim_time {ft} <= previous {prev_time}")
                dt_err = abs((ft - prev_time) - expected_dt)
                max_dt_error_s = max(max_dt_error_s, dt_err)
                if dt_err > 1e-4:
                    sampling_hz_consistent = False
            prev_time = ft

        for vec_key, expected_dim in _VECTOR_DIMS.items():
            vec = frame[vec_key]
            if not isinstance(vec, list) or len(vec) != expected_dim:
                dimensions_valid = False
                issues.append(f"Frame {idx} '{vec_key}' invalid dimension: {vec}")
            elif not all(_is_finite_number(v) for v in vec):
                no_missing_or_nan = False
                issues.append(f"Frame {idx} '{vec_key}' contains non-finite values: {vec}")

        act_vec = frame["applied_action"]
        if isinstance(act_vec, list) and len(act_vec) == 2:
            if any((not _is_finite_number(v)) or abs(float(v)) > ctrl_limit_rad + 1e-9 for v in act_vec):
                actuator_limits_ok = False
                issues.append(f"Frame {idx} applied_action {act_vec} exceeds +/-{ctrl_limit_rad} or is non-finite")

        d_state = str(frame["divergence_state"])
        div_counts[d_state] = div_counts.get(d_state, 0) + 1
        r_state = str(frame["recovery_state"])
        rec_counts[r_state] = rec_counts.get(r_state, 0) + 1

        if bool(frame["is_observation_fresh"]):
            fresh_count += 1
        else:
            stale_count += 1

    if not sampling_hz_consistent:
        issues.append(f"Sampling interval deviated from {expected_dt:.4f}s (max_err={max_dt_error_s:.6f}s)")

    metadata_consistent = False
    complete = False
    termination_reason = "missing_metadata"
    if meta is not None:
        missing_meta = [k for k in _REQUIRED_META_KEYS if k not in meta]
        if missing_meta:
            issues.append(f"Metadata missing required keys: {missing_meta}")
        else:
            complete = bool(meta.get("complete", False))
            termination_reason = str(meta.get("episode_termination_reason", "unknown"))
            metadata_consistent = (
                meta.get("episode_index") == file_ep_idx
                and meta.get("num_frames") == num_frames
                and meta.get("trace_file") == jsonl_path.name
                and math.isclose(float(meta.get("recording_frequency_hz", 0.0)), expected_hz, rel_tol=1e-6)
                and len(meta.get("initial_joint_positions", [])) == 2
            )
            if not metadata_consistent:
                issues.append("Metadata fields disagree with trace file contents")
            if not complete:
                issues.append(f"Episode marked incomplete (reason={termination_reason})")

            # Verify pre-mj_step synchronization at frame 0 against initial_joint_positions.
            if num_frames > 0 and isinstance(meta.get("initial_joint_positions"), list) and len(meta["initial_joint_positions"]) == 2:
                f0_q = frames[0].get("joint_positions")
                init_q = meta["initial_joint_positions"]
                if isinstance(f0_q, list) and len(f0_q) == 2 and all(_is_finite_number(v) for v in f0_q):
                    if not all(math.isclose(float(f0_q[i]), float(init_q[i]), abs_tol=1e-9) for i in range(2)):
                        sync_pre_step_valid = False
                        issues.append(f"Frame 0 joint_positions {f0_q} != initial_joint_positions {init_q}")

    duration_s = (
        float(frames[-1]["sim_time"]) - float(frames[0]["sim_time"])
        if num_frames >= 2 and _is_finite_number(frames[0].get("sim_time")) and _is_finite_number(frames[-1].get("sim_time"))
        else 0.0
    )

    result = EpisodeAuditResult(
        episode_index=file_ep_idx,
        trace_file=jsonl_path.name,
        meta_file=meta_path.name if metadata_present else None,
        num_frames=num_frames,
        duration_s=duration_s,
        jsonl_valid=jsonl_valid,
        metadata_present=metadata_present,
        metadata_consistent=metadata_consistent,
        complete=complete,
        termination_reason=termination_reason,
        timestamps_monotonic=timestamps_monotonic,
        sampling_hz_consistent=sampling_hz_consistent,
        max_dt_error_s=max_dt_error_s,
        sync_pre_step_valid=sync_pre_step_valid,
        dimensions_valid=dimensions_valid,
        no_missing_or_nan=no_missing_or_nan,
        actuator_limits_ok=actuator_limits_ok,
        divergence_counts=div_counts,
        recovery_counts=rec_counts,
        fresh_count=fresh_count,
        stale_count=stale_count,
        feature_ranges=_compute_feature_ranges(frames),
        issues=issues,
    )
    return result, meta


def audit_traces_dir(
    trace_dir: str | Path = "traces",
    *,
    expected_hz: float = 50.0,
    ctrl_limit_rad: float = JOINT_LIMIT_RAD,
    min_episodes_for_ready: int = 10,
    min_unique_initial_states: int = 3,
    min_total_frames: int = 1000,
) -> DatasetAuditReport:
    """Audit all recorded JSONL traces in `trace_dir` for integrity and IL readiness."""
    root = Path(trace_dir)
    if not root.exists():
        return DatasetAuditReport(
            trace_dir=str(root),
            num_episodes=0,
            complete_episodes=0,
            incomplete_episodes=0,
            total_frames=0,
            total_duration_s=0.0,
            integrity_passed=False,
            readiness_status="NOT READY",
            readiness_reasons=[f"Trace directory does not exist: {root}"],
            unique_initial_states=0,
            unique_tasks=[],
            unique_controller_configs=0,
            global_feature_ranges={},
            global_divergence_counts={"NORMAL": 0, "WARNING": 0, "CRITICAL": 0},
            global_recovery_counts={"NORMAL": 0, "SAFE_HOLD": 0, "VALIDATING": 0},
            episodes=[],
        )

    jsonl_files = sorted(
        p for p in root.iterdir() if p.is_file() and _TRACE_FILE_RE.match(p.name)
    )

    episodes: list[EpisodeAuditResult] = []
    metas: list[dict[str, Any]] = []
    for path in jsonl_files:
        ep_res, meta = audit_episode(
            path, expected_hz=expected_hz, ctrl_limit_rad=ctrl_limit_rad
        )
        episodes.append(ep_res)
        if meta is not None:
            metas.append(meta)

    num_episodes = len(episodes)
    complete_episodes = sum(1 for e in episodes if e.complete)
    incomplete_episodes = num_episodes - complete_episodes
    total_frames = sum(e.num_frames for e in episodes)
    total_duration_s = sum(e.duration_s for e in episodes)
    integrity_passed = num_episodes > 0 and all(e.integrity_ok for e in episodes)

    unique_inits = {
        tuple(round(float(x), 4) for x in m["initial_joint_positions"])
        for m in metas
        if isinstance(m.get("initial_joint_positions"), list)
    }
    unique_tasks = sorted({str(m["task_description"]) for m in metas if "task_description" in m})
    unique_ctrls = {
        json.dumps(m["controller_config"], sort_keys=True)
        for m in metas
        if isinstance(m.get("controller_config"), dict)
    }

    global_div: dict[str, int] = {"NORMAL": 0, "WARNING": 0, "CRITICAL": 0}
    global_rec: dict[str, int] = {"NORMAL": 0, "SAFE_HOLD": 0, "VALIDATING": 0}
    for ep in episodes:
        for k, v in ep.divergence_counts.items():
            global_div[k] = global_div.get(k, 0) + v
        for k, v in ep.recovery_counts.items():
            global_rec[k] = global_rec.get(k, 0) + v

    global_ranges: dict[str, dict[str, list[float]]] = {}
    for feat, dim in _VECTOR_DIMS.items():
        mins = [math.inf] * dim
        maxs = [-math.inf] * dim
        has_any = False
        for ep in episodes:
            fr = ep.feature_ranges.get(feat, {})
            if fr.get("min") and fr.get("max"):
                has_any = True
                for i in range(dim):
                    mins[i] = min(mins[i], fr["min"][i])
                    maxs[i] = max(maxs[i], fr["max"][i])
        if has_any:
            global_ranges[feat] = {
                "min": mins,
                "max": maxs,
                "span": [maxs[i] - mins[i] for i in range(dim)],
            }
        else:
            global_ranges[feat] = {"min": [], "max": [], "span": []}

    readiness_reasons: list[str] = []
    if num_episodes == 0:
        readiness_reasons.append("No recorded episodes found.")
    if not integrity_passed:
        readiness_reasons.append("One or more episodes failed data integrity checks.")
    if complete_episodes < min_episodes_for_ready:
        readiness_reasons.append(
            f"Insufficient episode count: {complete_episodes} complete episode(s) < {min_episodes_for_ready} required."
        )
    if total_frames < min_total_frames:
        readiness_reasons.append(
            f"Insufficient total frames: {total_frames} frames < {min_total_frames} required."
        )
    if len(unique_inits) < min_unique_initial_states:
        readiness_reasons.append(
            f"Insufficient initial-state variation: {len(unique_inits)} unique start state(s) < {min_unique_initial_states} required."
        )
    if len(unique_ctrls) <= 1 and len(unique_tasks) <= 1:
        readiness_reasons.append(
            "Insufficient trajectory/task diversity: only 1 fixed open-loop controller configuration and 1 task recorded."
        )

    readiness_status = "READY" if not readiness_reasons else "NOT READY"

    return DatasetAuditReport(
        trace_dir=str(root),
        num_episodes=num_episodes,
        complete_episodes=complete_episodes,
        incomplete_episodes=incomplete_episodes,
        total_frames=total_frames,
        total_duration_s=total_duration_s,
        integrity_passed=integrity_passed,
        readiness_status=readiness_status,
        readiness_reasons=readiness_reasons,
        unique_initial_states=len(unique_inits),
        unique_tasks=unique_tasks,
        unique_controller_configs=len(unique_ctrls),
        global_feature_ranges=global_ranges,
        global_divergence_counts=global_div,
        global_recovery_counts=global_rec,
        episodes=episodes,
    )
