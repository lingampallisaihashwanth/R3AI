"""R3AI Milestone 10: Recovery System Generalization Evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import shutil
from typing import Any

from evaluate_recovery import evaluate_recovery_directory
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.robustness_eval import _fmt_num, _safe_mean
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import TraceRecorder, load_trace_frames, load_trace_metadata
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_GENERALIZATION_OUTPUT_DIR = Path("artifacts/generalization_evaluation")


@dataclass(frozen=True)
class GeneralizationScenarioSpec:
    """Deterministic scenario configuration across 6 generalization dimensions."""

    scenario_id: str
    dimension: str  # initial_positions | amp_freq | movement_speeds | simultaneous_disturbances | sensor_delay_stale | timing_seed
    description: str
    seed: int
    episode_duration_s: float
    initial_qpos: tuple[float, float]
    shoulder_center: float
    shoulder_amplitude: float
    shoulder_freq_hz: float
    shoulder_phase_rad: float
    elbow_center: float
    elbow_amplitude: float
    elbow_freq_hz: float
    elbow_phase_rad: float
    disturbances: tuple[DisturbanceConfig, ...] = ()
    sensor_faults: SensorFaultConfig | None = None
    expected_outcome: str = "RECOVERY_SUCCESS"  # NOMINAL_CLEAN | RECOVERY_SUCCESS | HOLD_NO_FALSE_RECOVERY | OBSERVE_LAG


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _seeded_traj(
    seed: int,
    *,
    sh_amp: float | None = None,
    el_amp: float | None = None,
    sh_freq: float | None = None,
    el_freq: float | None = None,
    initial_qpos: tuple[float, float] | None = None,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    s_amp = round(rng.uniform(0.35, 0.70), 4) if sh_amp is None else float(sh_amp)
    e_amp = round(rng.uniform(0.35, 0.70), 4) if el_amp is None else float(el_amp)
    s_freq = round(rng.uniform(0.25, 0.50), 4) if sh_freq is None else float(sh_freq)
    e_freq = round(rng.uniform(0.30, 0.55), 4) if el_freq is None else float(el_freq)
    s_phase = round(rng.uniform(-math.pi, math.pi), 4)
    e_phase = round(rng.uniform(-math.pi, math.pi), 4)

    if initial_qpos is not None:
        q0_sh, q0_el = float(initial_qpos[0]), float(initial_qpos[1])
        s_center = round(_clamp(q0_sh - s_amp * math.sin(s_phase), -1.85 + s_amp, 1.85 - s_amp), 4)
        e_center = round(_clamp(q0_el - e_amp * math.sin(e_phase), -1.85 + e_amp, 1.85 - e_amp), 4)
        init_q = (
            round(s_center + s_amp * math.sin(s_phase), 6),
            round(e_center + e_amp * math.sin(e_phase), 6),
        )
    else:
        s_center = round(rng.uniform(-0.45, 0.45), 4)
        e_center = round(rng.uniform(-0.75, 0.20), 4)
        init_q = (
            round(s_center + s_amp * math.sin(s_phase), 6),
            round(e_center + e_amp * math.sin(e_phase), 6),
        )
    return {
        "shoulder_center": s_center,
        "shoulder_amplitude": s_amp,
        "shoulder_freq_hz": s_freq,
        "shoulder_phase_rad": s_phase,
        "elbow_center": e_center,
        "elbow_amplitude": e_amp,
        "elbow_freq_hz": e_freq,
        "elbow_phase_rad": e_phase,
        "initial_qpos": init_q,
    }


def _build_spec(
    *,
    scenario_id: str,
    dimension: str,
    description: str,
    seed: int,
    episode_duration_s: float = 6.0,
    sh_amp: float | None = None,
    el_amp: float | None = None,
    sh_freq: float | None = None,
    el_freq: float | None = None,
    initial_qpos: tuple[float, float] | None = None,
    disturbances: tuple[DisturbanceConfig, ...] = (),
    sensor_faults: SensorFaultConfig | None = None,
    expected_outcome: str = "RECOVERY_SUCCESS",
) -> GeneralizationScenarioSpec:
    tr = _seeded_traj(
        seed,
        sh_amp=sh_amp,
        el_amp=el_amp,
        sh_freq=sh_freq,
        el_freq=el_freq,
        initial_qpos=initial_qpos,
    )
    return GeneralizationScenarioSpec(
        scenario_id=scenario_id,
        dimension=dimension,
        description=description,
        seed=int(seed),
        episode_duration_s=float(episode_duration_s),
        initial_qpos=tr["initial_qpos"],
        shoulder_center=tr["shoulder_center"],
        shoulder_amplitude=tr["shoulder_amplitude"],
        shoulder_freq_hz=tr["shoulder_freq_hz"],
        shoulder_phase_rad=tr["shoulder_phase_rad"],
        elbow_center=tr["elbow_center"],
        elbow_amplitude=tr["elbow_amplitude"],
        elbow_freq_hz=tr["elbow_freq_hz"],
        elbow_phase_rad=tr["elbow_phase_rad"],
        disturbances=disturbances,
        sensor_faults=sensor_faults,
        expected_outcome=expected_outcome,
    )


def build_generalization_scenarios() -> list[GeneralizationScenarioSpec]:
    """Build the 26-scenario Milestone 10 generalization test matrix."""
    specs: list[GeneralizationScenarioSpec] = []

    # 1. Different initial joint positions (clean baselines + large disturbances)
    specs.extend([
        _build_spec(
            scenario_id="init_pose_clean_a",
            dimension="initial_positions",
            description="Nominal off-home start (-0.75, 0.55) without disturbance",
            seed=8100,
            episode_duration_s=5.0,
            initial_qpos=(-0.75, 0.55),
            expected_outcome="NOMINAL_CLEAN",
        ),
        _build_spec(
            scenario_id="init_pose_clean_b",
            dimension="initial_positions",
            description="High-bend asymmetric start (0.95, -1.25) without disturbance",
            seed=8101,
            episode_duration_s=5.0,
            initial_qpos=(0.95, -1.25),
            expected_outcome="NOMINAL_CLEAN",
        ),
        _build_spec(
            scenario_id="init_pose_disturbed_a",
            dimension="initial_positions",
            description="Off-home start (-0.85, 0.70) + shoulder 48 Nm disturbance",
            seed=8102,
            episode_duration_s=6.0,
            initial_qpos=(-0.85, 0.70),
            disturbances=(DisturbanceConfig("shoulder", 1.5, 1.0, 48.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="init_pose_disturbed_b",
            dimension="initial_positions",
            description="Wide start (1.10, -1.10) + elbow 34 Nm disturbance",
            seed=8103,
            episode_duration_s=6.0,
            initial_qpos=(1.10, -1.10),
            disturbances=(DisturbanceConfig("elbow", 1.5, 1.0, 34.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
    ])

    # 2. Different trajectory amplitudes and frequencies
    specs.extend([
        _build_spec(
            scenario_id="amp_freq_low_dist",
            dimension="amp_freq",
            description="Low amplitude (0.20 rad), low freq (0.18 Hz) + shoulder 48 Nm",
            seed=8200,
            episode_duration_s=6.0,
            sh_amp=0.20,
            el_amp=0.20,
            sh_freq=0.18,
            el_freq=0.22,
            disturbances=(DisturbanceConfig("shoulder", 1.5, 1.0, 48.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="amp_freq_wide_clean",
            dimension="amp_freq",
            description="Wide amplitude (0.95 rad, 0.35 Hz) clean tracking",
            seed=8201,
            episode_duration_s=5.0,
            sh_amp=0.95,
            el_amp=0.85,
            sh_freq=0.35,
            el_freq=0.40,
            expected_outcome="NOMINAL_CLEAN",
        ),
        _build_spec(
            scenario_id="amp_freq_wide_dist",
            dimension="amp_freq",
            description="Wide amplitude (0.90 rad, 0.45 Hz) + shoulder 48 Nm",
            seed=8202,
            episode_duration_s=6.0,
            sh_amp=0.90,
            el_amp=0.80,
            sh_freq=0.45,
            el_freq=0.50,
            disturbances=(DisturbanceConfig("shoulder", 1.5, 1.0, 48.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="amp_freq_asym_dist",
            dimension="amp_freq",
            description="Asymmetric amps (0.85, 0.25) / freqs (0.25, 0.65 Hz) + elbow 34 Nm",
            seed=8203,
            episode_duration_s=6.0,
            sh_amp=0.85,
            el_amp=0.25,
            sh_freq=0.25,
            el_freq=0.65,
            disturbances=(DisturbanceConfig("elbow", 1.5, 1.0, 34.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
    ])

    # 3. Different robot movement speeds (clean checks false alarms; disturbed tests recovery)
    specs.extend([
        _build_spec(
            scenario_id="speed_slow_dist",
            dimension="movement_speeds",
            description="Slow speed (~0.6 rad/s peak) + shoulder 48 Nm",
            seed=8300,
            episode_duration_s=6.0,
            sh_amp=0.55,
            el_amp=0.55,
            sh_freq=0.18,
            el_freq=0.18,
            disturbances=(DisturbanceConfig("shoulder", 1.5, 1.0, 48.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="speed_fast_clean",
            dimension="movement_speeds",
            description="Fast speed (~2.8 rad/s peak, 0.65 Hz) clean tracking",
            seed=8301,
            episode_duration_s=5.0,
            sh_amp=0.70,
            el_amp=0.65,
            sh_freq=0.65,
            el_freq=0.70,
            expected_outcome="NOMINAL_CLEAN",
        ),
        _build_spec(
            scenario_id="speed_very_fast_clean",
            dimension="movement_speeds",
            description="Very fast speed (~4.0 rad/s peak, 0.85 Hz) clean stress test",
            seed=8302,
            episode_duration_s=5.0,
            sh_amp=0.75,
            el_amp=0.70,
            sh_freq=0.85,
            el_freq=0.90,
            expected_outcome="NOMINAL_CLEAN",
        ),
        _build_spec(
            scenario_id="speed_fast_dist",
            dimension="movement_speeds",
            description="Fast speed (~2.8 rad/s peak, 0.65 Hz) + shoulder 48 Nm",
            seed=8303,
            episode_duration_s=6.0,
            sh_amp=0.70,
            el_amp=0.65,
            sh_freq=0.65,
            el_freq=0.70,
            disturbances=(DisturbanceConfig("shoulder", 1.5, 1.0, 48.0),),
            expected_outcome="RECOVERY_SUCCESS",
        ),
    ])

    # 4. Simultaneous shoulder and elbow disturbances
    specs.extend([
        _build_spec(
            scenario_id="simul_both_small",
            dimension="simultaneous_disturbances",
            description="Simultaneous small shoulder (18 Nm) + elbow (12 Nm)",
            seed=8400,
            episode_duration_s=5.5,
            disturbances=(
                DisturbanceConfig("shoulder", 1.5, 1.0, 18.0),
                DisturbanceConfig("elbow", 1.5, 1.0, 12.0),
            ),
            expected_outcome="OBSERVE_WARNING_OR_RECOVER",
        ),
        _build_spec(
            scenario_id="simul_same_sign_large",
            dimension="simultaneous_disturbances",
            description="Simultaneous same-sign large (+44 Nm shoulder, +32 Nm elbow)",
            seed=8401,
            episode_duration_s=6.5,
            disturbances=(
                DisturbanceConfig("shoulder", 1.5, 1.0, 44.0),
                DisturbanceConfig("elbow", 1.5, 1.0, 32.0),
            ),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="simul_opposite_sign_large",
            dimension="simultaneous_disturbances",
            description="Simultaneous opposite-sign large (+44 Nm shoulder, -32 Nm elbow)",
            seed=8402,
            episode_duration_s=6.5,
            disturbances=(
                DisturbanceConfig("shoulder", 1.5, 1.0, 44.0),
                DisturbanceConfig("elbow", 1.5, 1.0, -32.0),
            ),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="simul_staggered_overlap",
            dimension="simultaneous_disturbances",
            description="Overlapping staggered shoulder (+44 Nm @1.2s) + elbow (-32 Nm @1.6s)",
            seed=8403,
            episode_duration_s=7.0,
            disturbances=(
                DisturbanceConfig("shoulder", 1.2, 1.2, 44.0),
                DisturbanceConfig("elbow", 1.6, 1.2, -32.0),
            ),
            expected_outcome="RECOVERY_SUCCESS",
        ),
    ])

    # 5. Sensor delays and stale / out-of-order observations
    specs.extend([
        _build_spec(
            scenario_id="delay_mild_within_age",
            dimension="sensor_delay_stale",
            description="Mild 80ms delay (4 ticks < 150ms age limit), no disturbance",
            seed=8500,
            episode_duration_s=5.5,
            sensor_faults=SensorFaultConfig(delay_steps=4, delay_start_time_s=1.5, delay_duration_s=1.5),
            expected_outcome="OBSERVE_LAG",
        ),
        _build_spec(
            scenario_id="delay_stale_transient",
            dimension="sensor_delay_stale",
            description="Transient stale 200ms delay (10 ticks > 150ms) during [1.5s, 2.5s)",
            seed=8501,
            episode_duration_s=6.0,
            sensor_faults=SensorFaultConfig(delay_steps=10, delay_start_time_s=1.5, delay_duration_s=1.0),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="delay_stale_persistent",
            dimension="sensor_delay_stale",
            description="Permanent stale 240ms delay from t=1.5s to end (must refuse completion)",
            seed=8502,
            episode_duration_s=5.0,
            sensor_faults=SensorFaultConfig(delay_steps=12, delay_start_time_s=1.5, delay_duration_s=None),
            expected_outcome="HOLD_NO_FALSE_RECOVERY",
        ),
        _build_spec(
            scenario_id="out_of_order_transient",
            dimension="sensor_delay_stale",
            description="Transient out-of-order observations [1.5s, 2.5s) then fresh",
            seed=8503,
            episode_duration_s=6.0,
            sensor_faults=SensorFaultConfig(
                out_of_order_start_time_s=1.5,
                out_of_order_duration_s=1.0,
                out_of_order_lag_steps=6,
            ),
            expected_outcome="RECOVERY_SUCCESS",
        ),
        _build_spec(
            scenario_id="stale_plus_disturbance",
            dimension="sensor_delay_stale",
            description="Transient 200ms stale delay [1.2s, 2.2s) + shoulder 48 Nm [1.4s, 2.4s)",
            seed=8504,
            episode_duration_s=6.5,
            disturbances=(DisturbanceConfig("shoulder", 1.4, 1.0, 48.0),),
            sensor_faults=SensorFaultConfig(delay_steps=10, delay_start_time_s=1.2, delay_duration_s=1.0),
            expected_outcome="RECOVERY_SUCCESS",
        ),
    ])

    # 6. Different disturbance timings and random seeds
    timing_configs = [
        ("timing_early_sh", 8600, 0.55, 0.80, "shoulder", 48.0, 5.5),
        ("timing_mid_el", 8601, 1.15, 0.90, "elbow", -34.0, 6.0),
        ("timing_peak_vel_sh", 8602, 1.85, 1.10, "shoulder", -48.0, 6.0),
        ("timing_late_el", 8603, 2.65, 1.25, "elbow", 34.0, 6.5),
        ("timing_very_late_sh", 8604, 3.40, 1.30, "shoulder", 48.0, 7.5),
    ]
    for sc_id, seed, start_s, dur_s, joint, torque, ep_dur in timing_configs:
        specs.append(
            _build_spec(
                scenario_id=sc_id,
                dimension="timing_seed",
                description=f"Seed {seed}: {joint} {torque:+.0f} Nm @ t={start_s:.2f}s for {dur_s:.2f}s",
                seed=seed,
                episode_duration_s=ep_dur,
                disturbances=(DisturbanceConfig(joint, start_s, dur_s, torque),),
                expected_outcome="RECOVERY_SUCCESS",
            )
        )

    return specs


def _fault_trigger_start(spec: GeneralizationScenarioSpec) -> float | None:
    starts: list[float] = [float(d.start_time_s) for d in spec.disturbances]
    if spec.sensor_faults is not None:
        sf = spec.sensor_faults
        if sf.delay_steps > 0:
            starts.append(float(sf.delay_start_time_s))
        if sf.out_of_order_duration_s > 0.0:
            starts.append(float(sf.out_of_order_start_time_s))
        if sf.noise_duration_s > 0.0:
            starts.append(float(sf.noise_start_time_s))
    return min(starts) if starts else None


def _summarize_gen_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    crit_eps = [r for r in rows if r["any_critical"]]
    succ_eps = [r for r in rows if r["recovery_successful"] is True]
    fail_eps = [r for r in rows if r["recovery_successful"] is False]
    false_alarm_eps = [
        r
        for r in rows
        if (r["false_alarm_warning_frames"] > 0 or r["false_alarm_critical_frames"] > 0 or r["false_alarm_safe_hold_entries"] > 0)
    ]
    return {
        "episodes": len(rows),
        "critical_triggered": len(crit_eps),
        "safe_hold_triggered": sum(1 for r in rows if int(r["safe_hold_entries"]) > 0),
        "total_safe_hold_entries": sum(int(r["safe_hold_entries"]) for r in rows),
        "successful_recoveries": len(succ_eps),
        "failed_recoveries": len(fail_eps),
        "recovery_success_rate_pct": (
            round(100.0 * len(succ_eps) / (len(succ_eps) + len(fail_eps)), 2)
            if (len(succ_eps) + len(fail_eps)) > 0
            else None
        ),
        "false_alarm_episodes": len(false_alarm_eps),
        "total_false_alarm_warnings": sum(int(r["false_alarm_warning_frames"]) for r in rows),
        "total_false_alarm_criticals": sum(int(r["false_alarm_critical_frames"]) for r in rows),
        "total_false_alarm_safe_hold_entries": sum(int(r["false_alarm_safe_hold_entries"]) for r in rows),
        "expectation_met_count": sum(1 for r in rows if r["expectation_met"]),
        "expectation_failed_count": sum(1 for r in rows if not r["expectation_met"]),
        "mean_trigger_to_warning_latency_s": _safe_mean(
            [r["trigger_to_warning_latency_s"] for r in rows]
        ),
        "mean_trigger_to_critical_latency_s": _safe_mean(
            [r["trigger_to_critical_latency_s"] for r in rows]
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
        "total_stale_frames": sum(int(r["stale_frame_count"]) for r in rows),
        "all_bounds_respected": all(bool(r["bounds_respected"]) for r in rows),
    }


def _evaluate_expectation(spec: GeneralizationScenarioSpec, row_info: dict[str, Any]) -> bool:
    exp = spec.expected_outcome
    if exp == "NOMINAL_CLEAN":
        return (
            row_info["false_alarm_warning_frames"] == 0
            and row_info["false_alarm_critical_frames"] == 0
            and row_info["safe_hold_entries"] == 0
        )
    if exp == "RECOVERY_SUCCESS":
        return bool(row_info["recovery_successful"] is True and row_info["safe_hold_entries"] >= 1)
    if exp == "HOLD_NO_FALSE_RECOVERY":
        return bool(
            row_info["recovery_successful"] is False
            and row_info["safe_hold_entries"] >= 1
            and row_info["final_recovery_state"] == "SAFE_HOLD"
        )
    if exp == "OBSERVE_WARNING_OR_RECOVER":
        return bool(
            row_info["any_warning"]
            and (row_info["recovery_successful"] in (True, None))
            and row_info["false_alarm_safe_hold_entries"] == 0
        )
    if exp == "OBSERVE_LAG":
        return bool(row_info["bounds_respected"])
    return True


def _write_csv(csv_path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fieldnames = [
        "episode_index",
        "scenario_id",
        "dimension",
        "seed",
        "episode_category_metadata",
        "expected_outcome",
        "expectation_met",
        "any_warning",
        "any_critical",
        "safe_hold_entries",
        "trigger_to_warning_latency_s",
        "trigger_to_critical_latency_s",
        "critical_to_safe_hold_latency_s",
        "safe_hold_duration_s",
        "stability_validation_duration_s",
        "total_safe_hold_to_normal_time_s",
        "peak_shoulder_error_rad",
        "peak_elbow_error_rad",
        "rms_tracking_error_rad",
        "recovery_successful",
        "recovery_status",
        "false_alarm_warning_frames",
        "false_alarm_critical_frames",
        "false_alarm_safe_hold_entries",
        "stale_frame_count",
        "monitor_stale_observations",
        "monitor_out_of_order_observations",
        "max_abs_joint_pos_rad",
        "max_abs_applied_action_rad",
        "bounds_respected",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def _write_markdown(
    md_path: Path,
    *,
    summary: dict[str, Any],
    by_dimension: dict[str, dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    validation_findings: Sequence[dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# R3AI Milestone 10: Generalization Evaluation Report",
        "",
        f"- **Total Generalization Scenarios**: `{summary['episodes']}` (6 dimensions)",
        f"- **CRITICAL Events**: `{summary['critical_triggered']}` | **SAFE_HOLD Activations**: `{summary['safe_hold_triggered']}` episodes (`{summary['total_safe_hold_entries']}` entries)",
        f"- **Recovery Outcomes (among recovery-required runs)**: `{summary['successful_recoveries']}` succeeded, `{summary['failed_recoveries']}` failed",
        f"- **Safety Policy Expectations Met**: `{summary['expectation_met_count']} / {summary['episodes']}` "
        f"(`{summary['expectation_failed_count']}` unexpected/failed)",
        f"- **False Alarms (Clean / Pre-Fault)**: `{summary['false_alarm_episodes']}` episodes "
        f"(`{summary['total_false_alarm_warnings']}` WARNING frames, "
        f"`{summary['total_false_alarm_criticals']}` CRITICAL frames, "
        f"`{summary['total_false_alarm_safe_hold_entries']}` SAFE_HOLD entries)",
        f"- **Bounds Respected**: `{summary['all_bounds_respected']}` (`<= {JOINT_LIMIT_RAD} rad`) | "
        f"**Mislabeled Nominal**: `{summary['mislabeled_nominal_count']}`",
        "",
        "---",
        "",
        "## 1. Breakdown by Generalization Dimension",
        "",
        "| Dimension | Episodes | Critical | Succeeded | Failed | False-Alarm Eps | Expect Met | Trig->WARN | Trig->CRIT | CRIT->HOLD | Hold Dur | Total Hold->Normal | Peak Sh / El (rad) | Mean RMS (rad) | Stale Frames |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for dim, grp in by_dimension.items():
        lines.append(
            f"| `{dim}` | `{grp['episodes']}` | `{grp['critical_triggered']}` | `{grp['successful_recoveries']}` | "
            f"`{grp['failed_recoveries']}` | `{grp['false_alarm_episodes']}` | "
            f"`{grp['expectation_met_count']}/{grp['episodes']}` | "
            f"{_fmt_num(grp['mean_trigger_to_warning_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_trigger_to_critical_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_critical_to_safe_hold_latency_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_safe_hold_duration_s'], 3, ' s')} | "
            f"{_fmt_num(grp['mean_total_safe_hold_to_normal_time_s'], 3, ' s')} | "
            f"`{_fmt_num(grp['max_peak_shoulder_error_rad'], 4)} / {_fmt_num(grp['max_peak_elbow_error_rad'], 4)}` | "
            f"{_fmt_num(grp['mean_rms_tracking_error_rad'], 6)} | `{grp['total_stale_frames']}` |"
        )

    lines.extend([
        "",
        "## 2. Per-Scenario Detailed Telemetry",
        "",
        "| Ep | Scenario | Dimension | Seed | Meta Category | Trig->WARN | Trig->CRIT | Hold Dur | Total Rec | Peak Sh / El (rad) | RMS (rad) | Hold Entries | False Alarms (W/C/H) | Stale Frames | Outcome | Expected / Met |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|---:|---|---|",
    ])
    for r in rows:
        fa = f"{r['false_alarm_warning_frames']}/{r['false_alarm_critical_frames']}/{r['false_alarm_safe_hold_entries']}"
        exp_str = f"{r['expected_outcome']} ({'PASS' if r['expectation_met'] else 'FAIL'})"
        lines.append(
            f"| `{r['episode_index']}` | `{r['scenario_id']}` | `{r['dimension']}` | `{r['seed']}` | "
            f"`{r['episode_category_metadata']}` | "
            f"{_fmt_num(r['trigger_to_warning_latency_s'], 2, ' s')} | "
            f"{_fmt_num(r['trigger_to_critical_latency_s'], 2, ' s')} | "
            f"{_fmt_num(r['safe_hold_duration_s'], 2, ' s')} | "
            f"{_fmt_num(r['total_safe_hold_to_normal_time_s'], 2, ' s')} | "
            f"`{r['peak_shoulder_error_rad']:.4f} / {r['peak_elbow_error_rad']:.4f}` | "
            f"{r['rms_tracking_error_rad']:.6f} | `{r['safe_hold_entries']}` | `{fa}` | "
            f"`{r['stale_frame_count']}` | **{r['recovery_status']}** | `{exp_str}` |"
        )

    lines.extend(["", "## 3. Validation Findings & Honest Failures", ""])
    unexpected = [r for r in rows if not r["expectation_met"]]
    if not unexpected:
        lines.append("All scenarios matched expected safety behavior.")
    else:
        for r in unexpected:
            lines.append(
                f"- **UNEXPECTED (`{r['scenario_id']}`)**: {r['description']} -> "
                f"status=`{r['recovery_status']}`, false_alarms(W/C/H)="
                f"`{r['false_alarm_warning_frames']}/{r['false_alarm_critical_frames']}/{r['false_alarm_safe_hold_entries']}`, "
                f"expected=`{r['expected_outcome']}`."
            )
    if validation_findings:
        lines.append("")
        for f in validation_findings:
            lines.append(f"- **[{f['severity'].upper()}]** `{f['code']}` (ep={f['episode_index']}): {f['message']}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_generalization_evaluation(
    *,
    scenarios: Sequence[GeneralizationScenarioSpec] | None = None,
    output_dir: str | Path = DEFAULT_GENERALIZATION_OUTPUT_DIR,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute Milestone 10 generalization scenarios cleanly and write JSON/CSV/MD reports."""
    specs = list(scenarios) if scenarios is not None else build_generalization_scenarios()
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
    mon_summaries: list[dict[str, Any]] = []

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
            disturbances=spec.disturbances,
            sensor_faults=spec.sensor_faults,
            enable_trace_recording=True,
            trace_dir=traces_dir,
            task_description=f"generalization {spec.dimension}: {spec.scenario_id}",
            episode_index=idx,
            initial_qpos=spec.initial_qpos,
            seed=spec.seed,
            episode_category="nominal",  # Uses automatic disturbance classification when applicable!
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
        dsum = div_mon.summary()
        rsum = rec_mon.summary()
        mon_summaries.append(
            {
                "monitor_stale_observations": int(dsum.stale_observation_count),
                "monitor_out_of_order_observations": int(dsum.out_of_order_observation_count),
                "monitor_warning_transitions": int(dsum.warning_transitions),
                "monitor_critical_transitions": int(dsum.critical_transitions),
                "recovery_validation_failures": int(rsum.validation_failures),
            }
        )
        if verbose:
            print(f"[GENERALIZATION] Finished ep={idx:02d} ({spec.scenario_id})")

    eval_payload = evaluate_recovery_directory(
        traces_dir=traces_dir,
        output_dir=out_dir / "recovery_eval",
    )

    combined_rows: list[dict[str, Any]] = []
    for idx, (spec, ep_m, m_sum) in enumerate(
        zip(specs, eval_payload["episodes"], mon_summaries, strict=True)
    ):
        trace_path = traces_dir / ep_m["trace_file"]
        frames = load_trace_frames(trace_path)
        meta = load_trace_metadata(trace_path.with_suffix(".meta.json"))

        trig_start = _fault_trigger_start(spec)
        first_warn_t = ep_m["first_warning_sim_time_s"]
        first_crit_t = ep_m["first_critical_sim_time_s"]
        trig_warn_lat = (
            round(first_warn_t - trig_start, 6)
            if (trig_start is not None and first_warn_t is not None and first_warn_t >= trig_start - 1e-9)
            else None
        )
        trig_crit_lat = (
            round(first_crit_t - trig_start, 6)
            if (trig_start is not None and first_crit_t is not None and first_crit_t >= trig_start - 1e-9)
            else None
        )

        # False alarms: on clean scenarios ANY WARNING/CRITICAL/SAFE_HOLD is a false alarm;
        # on disturbed/fault scenarios, any WARNING/CRITICAL/SAFE_HOLD strictly BEFORE trigger start is a false alarm.
        false_warn_frames = 0
        false_crit_frames = 0
        false_hold_entries = 0
        prev_r = "NORMAL"
        for f in frames:
            st_t = float(f["sim_time"])
            in_clean_window = trig_start is None or st_t < (trig_start - 1e-9)
            d_st = str(f["divergence_state"])
            r_st = str(f["recovery_state"])
            if in_clean_window:
                if d_st == "WARNING":
                    false_warn_frames += 1
                elif d_st == "CRITICAL":
                    false_crit_frames += 1
                if r_st == "SAFE_HOLD" and prev_r != "SAFE_HOLD":
                    false_hold_entries += 1
            prev_r = r_st

        stale_frames = sum(1 for f in frames if not bool(f["is_observation_fresh"]))
        max_abs_q = max((abs(float(x)) for f in frames for x in f["joint_positions"]), default=0.0)
        max_abs_u = max((abs(float(x)) for f in frames for x in f["applied_action"]), default=0.0)
        bounds_ok = (
            all(math.isfinite(float(x)) for f in frames for x in f["joint_positions"])
            and all(math.isfinite(float(x)) for f in frames for x in f["applied_action"])
            and max_abs_q <= JOINT_LIMIT_RAD + 0.05
            and max_abs_u <= JOINT_LIMIT_RAD + 1e-6
        )
        any_warn = any(f["divergence_state"] == "WARNING" for f in frames) or (first_warn_t is not None)
        any_crit = any(f["divergence_state"] == "CRITICAL" for f in frames) or (first_crit_t is not None)

        # For fault-only scenarios (empty disturbance_config), reflect sensor fault recovery status cleanly
        # while keeping evaluation's status untouched for disturbance scenarios.
        rec_status = ep_m["recovery_status"]
        rec_ok = ep_m["recovery_successful"]
        if not spec.disturbances and spec.sensor_faults is not None:
            if ep_m["safe_hold_entries"] > 0 and ep_m["final_recovery_state"] == "NORMAL":
                rec_status = "SUCCESS"
                rec_ok = True
            elif ep_m["safe_hold_entries"] > 0:
                rec_status = "FAILED"
                rec_ok = False
            elif any_warn:
                rec_status = "WARNING_ONLY_NO_SAFE_HOLD"
                rec_ok = None

        row_data: dict[str, Any] = {
            **{k: v for k, v in asdict(spec).items() if k not in ("disturbances", "sensor_faults")},
            "disturbances": [asdict(d) for d in spec.disturbances],
            "sensor_faults": asdict(spec.sensor_faults) if spec.sensor_faults is not None else None,
            **ep_m,
            **m_sum,
            "episode_category_metadata": str(meta.get("episode_category", "")),
            "trigger_start_s": trig_start,
            "trigger_to_warning_latency_s": trig_warn_lat,
            "trigger_to_critical_latency_s": trig_crit_lat,
            "any_warning": bool(any_warn),
            "any_critical": bool(any_crit),
            "recovery_status": rec_status,
            "recovery_successful": rec_ok,
            "false_alarm_warning_frames": false_warn_frames,
            "false_alarm_critical_frames": false_crit_frames,
            "false_alarm_safe_hold_entries": false_hold_entries,
            "stale_frame_count": stale_frames,
            "max_abs_joint_pos_rad": round(max_abs_q, 6),
            "max_abs_applied_action_rad": round(max_abs_u, 6),
            "bounds_respected": bool(bounds_ok),
        }
        row_data["expectation_met"] = _evaluate_expectation(spec, row_data)
        combined_rows.append(row_data)

    by_dim_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in combined_rows:
        by_dim_map[str(r["dimension"])].append(r)
    by_dimension = {k: _summarize_gen_group(v) for k, v in by_dim_map.items()}

    findings = eval_payload["validation_findings"]
    summary = _summarize_gen_group(combined_rows)
    summary["validation_error_count"] = sum(1 for f in findings if f["severity"] == "error")
    summary["validation_warning_count"] = sum(1 for f in findings if f["severity"] == "warning")
    summary["mislabeled_nominal_count"] = sum(
        1 for f in findings if f["code"] == "DISTURBANCE_MISLABELED_NOMINAL"
    )

    payload: dict[str, Any] = {
        "output_dir": out_dir.as_posix(),
        "traces_dir": traces_dir.as_posix(),
        "summary": summary,
        "by_dimension": by_dimension,
        "scenarios": combined_rows,
        "validation_findings": findings,
    }

    json_path = out_dir / "generalization_metrics.json"
    csv_path = out_dir / "generalization_summary.csv"
    md_path = out_dir / "generalization_report.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(csv_path, combined_rows)
    _write_markdown(
        md_path,
        summary=summary,
        by_dimension=by_dimension,
        rows=combined_rows,
        validation_findings=findings,
    )
    return payload
