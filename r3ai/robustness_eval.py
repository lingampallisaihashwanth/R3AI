"""R3AI Milestone 9: Controlled Disturbance Robustness and Generalization Evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import shutil
from statistics import fmean
from typing import Any

from evaluate_recovery import evaluate_recovery_directory
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import TraceRecorder, load_trace_frames, load_trace_metadata
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_ROBUSTNESS_OUTPUT_DIR = Path("artifacts/robustness_evaluation")


@dataclass(frozen=True)
class RobustnessScenarioSpec:
    """Deterministic scenario definition for disturbance robustness & generalization tests."""

    scenario_id: str
    sweep_group: str  # "joint_severity" | "duration" | "start_time"
    joint_name: str  # "shoulder" | "elbow"
    severity: str  # "small" | "large"
    torque_nm: float
    disturbance_start_s: float
    disturbance_duration_s: float
    episode_duration_s: float
    seed: int
    shoulder_center: float
    shoulder_amplitude: float
    shoulder_freq_hz: float
    shoulder_phase_rad: float
    elbow_center: float
    elbow_amplitude: float
    elbow_freq_hz: float
    elbow_phase_rad: float
    initial_qpos: tuple[float, float]


def _make_seeded_trajectory(seed: int) -> dict[str, Any]:
    """Generate smooth, physically bounded trajectory parameters from a random seed."""
    rng = random.Random(int(seed))
    sh_amp = round(rng.uniform(0.30, 0.65), 4)
    el_amp = round(rng.uniform(0.30, 0.65), 4)
    sh_center = round(rng.uniform(-0.45, 0.45), 4)
    el_center = round(rng.uniform(-0.75, 0.15), 4)
    sh_freq = round(rng.uniform(0.25, 0.45), 4)
    el_freq = round(rng.uniform(0.30, 0.55), 4)
    sh_phase = round(rng.uniform(-math.pi, math.pi), 4)
    el_phase = round(rng.uniform(-math.pi, math.pi), 4)
    init_sh = round(sh_center + sh_amp * math.sin(sh_phase), 6)
    init_el = round(el_center + el_amp * math.sin(el_phase), 6)
    return {
        "shoulder_center": sh_center,
        "shoulder_amplitude": sh_amp,
        "shoulder_freq_hz": sh_freq,
        "shoulder_phase_rad": sh_phase,
        "elbow_center": el_center,
        "elbow_amplitude": el_amp,
        "elbow_freq_hz": el_freq,
        "elbow_phase_rad": el_phase,
        "initial_qpos": (init_sh, init_el),
    }


def _spec_from_params(
    *,
    scenario_id: str,
    sweep_group: str,
    joint_name: str,
    severity: str,
    torque_nm: float,
    disturbance_start_s: float,
    disturbance_duration_s: float,
    episode_duration_s: float,
    seed: int,
) -> RobustnessScenarioSpec:
    traj = _make_seeded_trajectory(seed)
    return RobustnessScenarioSpec(
        scenario_id=scenario_id,
        sweep_group=sweep_group,
        joint_name=joint_name,
        severity=severity,
        torque_nm=float(torque_nm),
        disturbance_start_s=float(disturbance_start_s),
        disturbance_duration_s=float(disturbance_duration_s),
        episode_duration_s=float(episode_duration_s),
        seed=int(seed),
        shoulder_center=traj["shoulder_center"],
        shoulder_amplitude=traj["shoulder_amplitude"],
        shoulder_freq_hz=traj["shoulder_freq_hz"],
        shoulder_phase_rad=traj["shoulder_phase_rad"],
        elbow_center=traj["elbow_center"],
        elbow_amplitude=traj["elbow_amplitude"],
        elbow_freq_hz=traj["elbow_freq_hz"],
        elbow_phase_rad=traj["elbow_phase_rad"],
        initial_qpos=traj["initial_qpos"],
    )


def build_robustness_scenarios() -> list[RobustnessScenarioSpec]:
    """Build the 24-scenario controlled disturbance robustness & generalization matrix."""
    specs: list[RobustnessScenarioSpec] = []

    # 1. Controlled Small & Large disturbances on Shoulder & Elbow (3 seeds per cell = 12 runs)
    # Shoulder servo: kp=120, forcerange=+/-60 Nm -> 20 Nm (small, ~0.17 rad), 48 Nm (large, ~0.40 rad).
    # Elbow servo: kp=80, forcerange=+/-40 Nm -> 14 Nm (small, ~0.18 rad), 34 Nm (large, ~0.43 rad).
    joint_severity_configs = [
        ("shoulder", "small", 20.0, 1.5, 1.0, 5.5, (7100, 7101, 7102)),
        ("shoulder", "large", 48.0, 1.5, 1.2, 6.0, (7200, 7201, 7202)),
        ("elbow", "small", 14.0, 1.5, 1.0, 5.5, (7300, 7301, 7302)),
        ("elbow", "large", 34.0, 1.5, 1.2, 6.0, (7400, 7401, 7402)),
    ]
    for joint, severity, torque, start_s, dur_s, ep_dur, seeds in joint_severity_configs:
        for idx, seed in enumerate(seeds):
            specs.append(
                _spec_from_params(
                    scenario_id=f"{joint}_{severity}_s{idx}",
                    sweep_group="joint_severity",
                    joint_name=joint,
                    severity=severity,
                    torque_nm=torque,
                    disturbance_start_s=start_s,
                    disturbance_duration_s=dur_s,
                    episode_duration_s=ep_dur,
                    seed=seed,
                )
            )

    # 2. Disturbance Duration sweep across Shoulder & Elbow (6 runs)
    duration_configs = [
        ("dur_short_shoulder", "shoulder", "large", 48.0, 1.5, 0.15, 5.5, 7500),
        ("dur_short_elbow", "elbow", "large", 34.0, 1.5, 0.15, 5.5, 7501),
        ("dur_med_shoulder", "shoulder", "large", 48.0, 1.5, 0.60, 6.0, 7502),
        ("dur_med_elbow", "elbow", "large", 34.0, 1.5, 0.60, 6.0, 7503),
        ("dur_long_shoulder", "shoulder", "large", 48.0, 1.2, 2.00, 7.0, 7504),
        ("dur_long_elbow", "elbow", "large", 34.0, 1.2, 2.00, 7.0, 7505),
    ]
    for sc_id, joint, severity, torque, start_s, dur_s, ep_dur, seed in duration_configs:
        specs.append(
            _spec_from_params(
                scenario_id=sc_id,
                sweep_group="duration",
                joint_name=joint,
                severity=severity,
                torque_nm=torque,
                disturbance_start_s=start_s,
                disturbance_duration_s=dur_s,
                episode_duration_s=ep_dur,
                seed=seed,
            )
        )

    # 3. Disturbance Start-Time & Random-Seed generalization sweep (6 runs)
    start_time_configs = [
        ("start_early_shoulder", "shoulder", "large", 48.0, 0.40, 1.0, 5.5, 7600),
        ("start_early_elbow", "elbow", "large", 34.0, 0.40, 1.0, 5.5, 7601),
        ("start_mid_shoulder", "shoulder", "large", 48.0, 2.15, 1.0, 6.0, 7602),
        ("start_mid_elbow", "elbow", "large", 34.0, 2.15, 1.0, 6.0, 7603),
        ("start_late_shoulder", "shoulder", "large", 48.0, 3.20, 1.0, 7.0, 7604),
        ("start_late_elbow", "elbow", "large", 34.0, 3.20, 1.0, 7.0, 7605),
    ]
    for sc_id, joint, severity, torque, start_s, dur_s, ep_dur, seed in start_time_configs:
        specs.append(
            _spec_from_params(
                scenario_id=sc_id,
                sweep_group="start_time",
                joint_name=joint,
                severity=severity,
                torque_nm=torque,
                disturbance_start_s=start_s,
                disturbance_duration_s=dur_s,
                episode_duration_s=ep_dur,
                seed=seed,
            )
        )

    return specs


def _duration_bucket(dur_s: float) -> str:
    if dur_s <= 0.25:
        return "short (<=0.25s)"
    if dur_s <= 1.25:
        return "nominal (0.6-1.2s)"
    return "sustained (>=2.0s)"


def _start_time_bucket(start_s: float) -> str:
    if start_s < 1.0:
        return "early (<1.0s)"
    if start_s <= 2.5:
        return "mid (1.0-2.5s)"
    return "late (>2.5s)"


def _safe_mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(float(fmean(clean)), 6) if clean else None


def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    crit_eps = [r for r in rows if r["any_critical"]]
    succ_eps = [r for r in rows if r["recovery_successful"] is True]
    fail_eps = [r for r in rows if r["recovery_successful"] is False]
    warn_only_eps = [r for r in rows if r["recovery_status"] == "WARNING_ONLY_NO_SAFE_HOLD"]
    no_trig_eps = [r for r in rows if r["recovery_status"] == "NO_TRIGGER"]
    return {
        "episodes": len(rows),
        "critical_triggered": len(crit_eps),
        "safe_hold_triggered": sum(1 for r in rows if int(r["safe_hold_entries"]) > 0),
        "total_safe_hold_entries": sum(int(r["safe_hold_entries"]) for r in rows),
        "successful_recoveries": len(succ_eps),
        "failed_recoveries": len(fail_eps),
        "warning_only_episodes": len(warn_only_eps),
        "no_trigger_episodes": len(no_trig_eps),
        "recovery_success_rate_pct": (
            round(100.0 * len(succ_eps) / (len(succ_eps) + len(fail_eps)), 2)
            if (len(succ_eps) + len(fail_eps)) > 0
            else None
        ),
        "mean_disturbance_to_warning_latency_s": _safe_mean(
            [r["disturbance_to_warning_latency_s"] for r in rows]
        ),
        "mean_disturbance_to_critical_latency_s": _safe_mean(
            [r["disturbance_to_critical_latency_s"] for r in rows]
        ),
        "mean_critical_to_safe_hold_latency_s": _safe_mean(
            [r["critical_to_safe_hold_latency_s"] for r in rows]
        ),
        "mean_safe_hold_duration_s": _safe_mean([r["safe_hold_duration_s"] for r in rows]),
        "mean_stability_validation_duration_s": _safe_mean(
            [r["stability_validation_duration_s"] for r in rows]
        ),
        "mean_total_safe_hold_to_normal_time_s": _safe_mean(
            [r["total_safe_hold_to_normal_time_s"] for r in rows]
        ),
        "max_peak_shoulder_error_rad": max(
            (float(r["peak_shoulder_error_rad"]) for r in rows if r["peak_shoulder_error_rad"] is not None),
            default=None,
        ),
        "max_peak_elbow_error_rad": max(
            (float(r["peak_elbow_error_rad"]) for r in rows if r["peak_elbow_error_rad"] is not None),
            default=None,
        ),
        "mean_rms_tracking_error_rad": _safe_mean([r["rms_tracking_error_rad"] for r in rows]),
        "all_bounds_respected": all(bool(r["bounds_respected"]) for r in rows),
    }


def _write_csv(csv_path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fieldnames = [
        "episode_index",
        "scenario_id",
        "sweep_group",
        "joint_name",
        "severity",
        "torque_nm",
        "disturbance_start_s",
        "disturbance_duration_s",
        "episode_duration_s",
        "seed",
        "episode_category_metadata",
        "any_warning",
        "any_critical",
        "safe_hold_entries",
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
        "recovery_successful",
        "recovery_status",
        "max_abs_joint_pos_rad",
        "max_abs_applied_action_rad",
        "bounds_respected",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def _fmt_num(value: Any, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}{suffix}"


def _write_markdown(
    md_path: Path,
    *,
    summary: dict[str, Any],
    by_joint_severity: dict[str, dict[str, Any]],
    by_duration: dict[str, dict[str, Any]],
    by_start_time: dict[str, dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    validation_findings: Sequence[dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# R3AI Milestone 9: Robustness and Generalization Evaluation Report",
        "",
        f"- **Total Controlled Scenarios**: `{summary['episodes']}`",
        f"- **CRITICAL Events Triggered**: `{summary['critical_triggered']}` "
        f"| **SAFE_HOLD Activations**: `{summary['safe_hold_triggered']}` episodes (`{summary['total_safe_hold_entries']}` total entries)",
        f"- **Recovery Outcomes (when triggered)**: `{summary['successful_recoveries']}` succeeded, "
        f"`{summary['failed_recoveries']}` failed (`{summary['warning_only_episodes']}` WARNING-only, "
        f"`{summary['no_trigger_episodes']}` no-trigger) -> "
        f"Success rate: `{summary['recovery_success_rate_pct']}%`",
        f"- **Metadata Classification Check**: `{summary['mislabeled_nominal_count']}` mislabeled `nominal` disturbance episodes",
        f"- **Joint & Actuator Bounds Respected**: `{summary['all_bounds_respected']}` (`<= {JOINT_LIMIT_RAD} rad`)",
        f"- **Validation Errors / Warnings**: `{summary['validation_error_count']}` errors, `{summary['validation_warning_count']}` warnings",
        "",
        "---",
        "",
        "## 1. Breakdown by Joint & Disturbance Severity",
        "",
        "| Group | Episodes | Critical | Hold Entries | Succeeded | Failed | Warn-Only | Dist->WARN | Dist->CRIT | CRIT->HOLD | SAFE_HOLD Dur | Validation Dur | Total Hold->Normal | Peak Sh / El (rad) | Mean RMS (rad) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name, grp in by_joint_severity.items():
        lines.append(
            f"| `{name}` | `{grp['episodes']}` | `{grp['critical_triggered']}` | `{grp['total_safe_hold_entries']}` | "
            f"`{grp['successful_recoveries']}` | `{grp['failed_recoveries']}` | `{grp['warning_only_episodes']}` | "
            f"{_fmt_num(grp['mean_disturbance_to_warning_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_disturbance_to_critical_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_critical_to_safe_hold_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_safe_hold_duration_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_stability_validation_duration_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_total_safe_hold_to_normal_time_s'], 3, ' s')} | "
            f"`{_fmt_num(grp['max_peak_shoulder_error_rad'], 4)} / {_fmt_num(grp['max_peak_elbow_error_rad'], 4)}` | "
            f"{_fmt_num(grp['mean_rms_tracking_error_rad'], 6)} |"
        )

    lines.extend([
        "",
        "## 2. Breakdown by Disturbance Duration & Start Time",
        "",
        "| Slice | Episodes | Critical | Succeeded | Failed | No-Trigger / Warn-Only | Mean Dist->CRIT | Mean Hold->Normal | Mean RMS (rad) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, grp in list(by_duration.items()) + list(by_start_time.items()):
        non_hold = grp["warning_only_episodes"] + grp["no_trigger_episodes"]
        lines.append(
            f"| `{label}` | `{grp['episodes']}` | `{grp['critical_triggered']}` | `{grp['successful_recoveries']}` | "
            f"`{grp['failed_recoveries']}` | `{non_hold}` | "
            f"{_fmt_num(grp['mean_disturbance_to_critical_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_total_safe_hold_to_normal_time_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_rms_tracking_error_rad'], 6)} |"
        )

    lines.extend([
        "",
        "## 3. All Scenarios (Measured Physics & Supervisor Telemetry)",
        "",
        "| Ep | Scenario | Joint / Torque | Window | Seed | Meta Category | Dist->WARN | Dist->CRIT | Hold Dur | Val Dur | Total Rec | Peak Sh / El (rad) | RMS (rad) | Entries | Status |",
        "|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ])
    for r in rows:
        lines.append(
            f"| `{r['episode_index']}` | `{r['scenario_id']}` | `{r['joint_name']}` `{r['torque_nm']:.0f} Nm` | "
            f"`{r['disturbance_start_s']:.2f}s + {r['disturbance_duration_s']:.2f}s` | `{r['seed']}` | "
            f"`{r['episode_category_metadata']}` | "
            f"{_fmt_num(r['disturbance_to_warning_latency_s'], 2, ' s')} | "
            f"{_fmt_num(r['disturbance_to_critical_latency_s'], 2, ' s')} | "
            f"{_fmt_num(r['safe_hold_duration_s'], 2, ' s')} | "
            f"{_fmt_num(r['stability_validation_duration_s'], 2, ' s')} | "
            f"{_fmt_num(r['total_safe_hold_to_normal_time_s'], 2, ' s')} | "
            f"`{r['peak_shoulder_error_rad']:.4f} / {r['peak_elbow_error_rad']:.4f}` | "
            f"{r['rms_tracking_error_rad']:.6f} | `{r['safe_hold_entries']}` | **{r['recovery_status']}** |"
        )

    lines.extend(["", "## 4. Validation & Metadata Findings", ""])
    if not validation_findings:
        lines.append("Zero dataset validation errors or warnings.")
    else:
        for f in validation_findings:
            lines.append(f"- **[{f['severity'].upper()}]** `{f['code']}` (ep={f['episode_index']}): {f['message']}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_robustness_evaluation(
    *,
    scenarios: Sequence[RobustnessScenarioSpec] | None = None,
    output_dir: str | Path = DEFAULT_ROBUSTNESS_OUTPUT_DIR,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute the controlled robustness scenarios cleanly and write JSON/CSV/MD reports."""
    specs = list(scenarios) if scenarios is not None else build_robustness_scenarios()
    out_dir = Path(output_dir)
    traces_dir = out_dir / "traces"
    if traces_dir.exists():
        shutil.rmtree(traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)

    div_log_path = traces_dir / "divergence.log"
    rec_log_path = traces_dir / "recovery.log"

    recorder = TraceRecorder(output_dir=traces_dir, recording_hz=50.0)
    div_cfg = DivergenceConfig(log_file=div_log_path)
    rec_cfg = RecoveryConfig(log_file=rec_log_path)

    for idx, spec in enumerate(specs):
        controller = SineWaveController(
            shoulder_center=spec.shoulder_center,
            shoulder_amplitude=spec.shoulder_amplitude,
            shoulder_freq_hz=spec.shoulder_freq_hz,
            elbow_center=spec.elbow_center,
            elbow_amplitude=spec.elbow_amplitude,
            elbow_freq_hz=spec.elbow_freq_hz,
            enable_feedforward=True,
            shoulder_phase_rad=spec.shoulder_phase_rad,
            elbow_phase_rad=spec.elbow_phase_rad,
        )
        dist = DisturbanceConfig(
            joint_name=spec.joint_name,
            start_time_s=spec.disturbance_start_s,
            duration_s=spec.disturbance_duration_s,
            torque_nm=spec.torque_nm,
        )
        sim_cfg = SimulationConfig(
            show_viewer=False,
            duration_s=spec.episode_duration_s,
            monitor_hz=50.0,
            recording_hz=50.0,
            realtime=False,
            verbose=False,
            divergence_config=div_cfg,
            enable_recovery_manager=True,
            recovery_config=rec_cfg,
            disturbance=dist,
            enable_trace_recording=True,
            trace_dir=traces_dir,
            task_description=f"robustness scenario {spec.scenario_id}",
            episode_index=idx,
            initial_qpos=spec.initial_qpos,
            seed=spec.seed,
            episode_category="nominal",  # Deliberately rely on automatic disturbance classification!
        )
        div_mon = DivergenceMonitor(div_cfg)
        rec_mon = RecoveryManager(rec_cfg)
        run_simulation(
            sim_cfg,
            controller=controller,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            trace_recorder=recorder,
        )
        if verbose:
            print(f"[ROBUSTNESS] Finished ep={idx:02d} ({spec.scenario_id})")

    # Evaluate using the Milestone 8 read-only recovery evaluator into a temp/eval subdir,
    # then enrich and write final robustness reports cleanly into out_dir.
    eval_payload = evaluate_recovery_directory(
        traces_dir=traces_dir,
        output_dir=out_dir / "recovery_eval",
    )

    combined_rows: list[dict[str, Any]] = []
    for idx, (spec, ep_m) in enumerate(zip(specs, eval_payload["episodes"], strict=True)):
        trace_path = traces_dir / ep_m["trace_file"]
        frames = load_trace_frames(trace_path)
        meta = load_trace_metadata(trace_path.with_suffix(".meta.json"))
        max_abs_q = max(
            (abs(float(x)) for f in frames for x in f["joint_positions"]),
            default=0.0,
        )
        max_abs_u = max(
            (abs(float(x)) for f in frames for x in f["applied_action"]),
            default=0.0,
        )
        bounds_ok = (
            all(math.isfinite(float(x)) for f in frames for x in f["joint_positions"])
            and all(math.isfinite(float(x)) for f in frames for x in f["applied_action"])
            and max_abs_q <= JOINT_LIMIT_RAD + 0.05
            and max_abs_u <= JOINT_LIMIT_RAD + 1e-6
        )
        any_warning = any(f["divergence_state"] == "WARNING" for f in frames) or (
            ep_m["first_warning_sim_time_s"] is not None
        )
        any_critical = any(f["divergence_state"] == "CRITICAL" for f in frames) or (
            ep_m["first_critical_sim_time_s"] is not None
        )

        combined_rows.append(
            {
                **asdict(spec),
                **ep_m,
                "episode_category_metadata": str(meta.get("episode_category", "")),
                "any_warning": bool(any_warning),
                "any_critical": bool(any_critical),
                "max_abs_joint_pos_rad": round(max_abs_q, 6),
                "max_abs_applied_action_rad": round(max_abs_u, 6),
                "bounds_respected": bool(bounds_ok),
            }
        )

    by_joint_severity_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_duration_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_start_map: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in combined_rows:
        by_joint_severity_map[f"{row['joint_name']} / {row['severity']}"].append(row)
        by_duration_map[_duration_bucket(float(row["disturbance_duration_s"]))].append(row)
        by_start_map[_start_time_bucket(float(row["disturbance_start_s"]))].append(row)

    by_joint_severity = {k: _summarize_group(v) for k, v in by_joint_severity_map.items()}
    by_duration = {k: _summarize_group(v) for k, v in by_duration_map.items()}
    by_start_time = {k: _summarize_group(v) for k, v in by_start_map.items()}

    overall_summary = _summarize_group(combined_rows)
    findings = eval_payload["validation_findings"]
    overall_summary["validation_error_count"] = sum(1 for f in findings if f["severity"] == "error")
    overall_summary["validation_warning_count"] = sum(1 for f in findings if f["severity"] == "warning")
    overall_summary["mislabeled_nominal_count"] = sum(
        1 for f in findings if f["code"] == "DISTURBANCE_MISLABELED_NOMINAL"
    )

    payload: dict[str, Any] = {
        "output_dir": out_dir.as_posix(),
        "traces_dir": traces_dir.as_posix(),
        "summary": overall_summary,
        "by_joint_severity": by_joint_severity,
        "by_duration": by_duration,
        "by_start_time": by_start_time,
        "scenarios": combined_rows,
        "validation_findings": findings,
    }

    json_path = out_dir / "robustness_metrics.json"
    csv_path = out_dir / "robustness_summary.csv"
    md_path = out_dir / "robustness_report.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(csv_path, combined_rows)
    _write_markdown(
        md_path,
        summary=overall_summary,
        by_joint_severity=by_joint_severity,
        by_duration=by_duration,
        by_start_time=by_start_time,
        rows=combined_rows,
        validation_findings=findings,
    )
    return payload
