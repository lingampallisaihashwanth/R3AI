"""Matched disturbance-free Baseline vs Supervised BC Closed-Loop experiment (Milestone 10A)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.controller import SineWaveController
from r3ai.monitor import StateMonitor
from r3ai.robot import END_EFFECTOR_SITE, JOINT_NAMES, compile_arm_model
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH
from r3ai.simulation import SimulationConfig, run_simulation
from run_shadow_eval import ShadowScenarioSpec, build_shadow_scenarios
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_OUTPUT_JSON = Path("artifacts/bc/closed_loop_experiment.json")


def _clone_controller(ctrl: SineWaveController) -> SineWaveController:
    return SineWaveController(
        shoulder_center=ctrl.shoulder_center,
        shoulder_amplitude=ctrl.shoulder_amplitude,
        shoulder_freq_hz=ctrl.shoulder_freq_hz,
        elbow_center=ctrl.elbow_center,
        elbow_amplitude=ctrl.elbow_amplitude,
        elbow_freq_hz=ctrl.elbow_freq_hz,
        enable_feedforward=ctrl.enable_feedforward,
        shoulder_phase_rad=ctrl.shoulder_phase_rad,
        elbow_phase_rad=ctrl.elbow_phase_rad,
    )


def _compute_reference_trajectory(
    controller: SineWaveController,
    sim_times: list[float],
    initial_qpos: tuple[float, float] | None,
    corrective_blend_duration_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (N, 2) desired joint positions and (N, 3) desired EE positions."""
    model, data = compile_arm_model(reset_to_home=True, initial_qpos=initial_qpos)
    ref_ctrl = _clone_controller(controller)
    if corrective_blend_duration_s > 0.0:
        init_map = {name: float(data.joint(name).qpos[0]) for name in JOINT_NAMES}
        ref_ctrl.begin_blend_from(
            init_map,
            sim_time=0.0,
            blend_duration_s=corrective_blend_duration_s,
        )

    q_des = np.zeros((len(sim_times), 2), dtype=np.float64)
    ee_des = np.zeros((len(sim_times), 3), dtype=np.float64)
    for idx, t_s in enumerate(sim_times):
        target = ref_ctrl.target_at(float(t_s))
        q_des[idx, 0] = target.shoulder_rad
        q_des[idx, 1] = target.elbow_rad
        data.joint("shoulder").qpos[0] = target.shoulder_rad
        data.joint("elbow").qpos[0] = target.elbow_rad
        mujoco.mj_kinematics(model, data)
        ee_des[idx, :] = np.asarray(data.site(END_EFFECTOR_SITE).xpos, dtype=np.float64)
    return q_des, ee_des


def _run_single_arm(
    spec: ShadowScenarioSpec,
    *,
    enable_bc: bool,
    bc_config: BCControlConfig | None,
) -> dict[str, Any]:
    ctrl = _clone_controller(spec.controller)
    mon = StateMonitor()
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(RecoveryConfig())
    bc_ctrl = SupervisedBCController(bc_config) if enable_bc else None

    cfg = SimulationConfig(
        show_viewer=False,
        duration_s=spec.duration_s,
        monitor_hz=50.0,
        realtime=False,
        verbose=False,
        enable_divergence_monitor=True,
        enable_recovery_manager=True,
        disturbances=spec.disturbances,
        enable_trace_recording=False,
        episode_index=spec.episode_index,
        initial_qpos=spec.initial_qpos,
        corrective_blend_duration_s=spec.corrective_blend_duration_s,
        episode_category=spec.category,
        enable_bc_control=enable_bc,
        bc_control_config=bc_config,
    )
    run_simulation(
        cfg,
        controller=ctrl,
        monitor=mon,
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
        bc_controller=bc_ctrl,
    )

    states = mon.get_history()
    sim_times = [float(s.sim_time) for s in states]
    q_actual = np.asarray(
        [[s.joint_positions["shoulder"], s.joint_positions["elbow"]] for s in states],
        dtype=np.float64,
    )
    qd_actual = np.asarray(
        [[s.joint_velocities["shoulder"], s.joint_velocities["elbow"]] for s in states],
        dtype=np.float64,
    )
    ee_actual = np.asarray([s.end_effector_pos for s in states], dtype=np.float64)
    q_des, ee_des = _compute_reference_trajectory(
        spec.controller,
        sim_times,
        spec.initial_qpos,
        spec.corrective_blend_duration_s,
    )

    q_err = np.abs(q_actual - q_des)
    ee_err_m = np.linalg.norm(ee_actual - ee_des, axis=1)

    div_readings = div_mon.get_history()
    div_summary = div_mon.summary()
    rec_summary = rec_mon.summary()

    warning_steps = sum(1 for r in div_readings if r.state == DivergenceState.WARNING)
    critical_steps = sum(1 for r in div_readings if r.state == DivergenceState.CRITICAL)

    finite_ok = bool(
        np.all(np.isfinite(q_actual))
        and np.all(np.isfinite(qd_actual))
        and np.all(np.isfinite(ee_actual))
    )
    within_limits = bool(np.max(np.abs(q_actual)) <= 2.35)

    out: dict[str, Any] = {
        "episode_index": spec.episode_index,
        "category": spec.category,
        "duration_s": spec.duration_s,
        "num_samples_50hz": len(states),
        "joint_mae_rad": float(np.mean(q_err)),
        "joint_rmse_rad": float(np.sqrt(np.mean(np.square(q_err)))),
        "joint_max_err_rad": float(np.max(q_err)),
        "shoulder_mae_rad": float(np.mean(q_err[:, 0])),
        "elbow_mae_rad": float(np.mean(q_err[:, 1])),
        "shoulder_max_err_rad": float(np.max(q_err[:, 0])),
        "elbow_max_err_rad": float(np.max(q_err[:, 1])),
        "ee_mae_m": float(np.mean(ee_err_m)),
        "ee_rmse_m": float(np.sqrt(np.mean(np.square(ee_err_m)))),
        "ee_max_m": float(np.max(ee_err_m)),
        "divergence_events": int(div_summary.event_count),
        "warning_steps": int(warning_steps),
        "critical_steps": int(critical_steps),
        "recovery_safe_hold_entries": int(rec_summary.safe_hold_entries),
        "recovery_completions": int(rec_summary.recovery_completions),
        "monitor_alerts": int(mon.summary().alert_count),
        "stable_and_bounded": bool(finite_ok and within_limits and mon.summary().alert_count == 0),
        "_q_err_flat": q_err.tolist(),
        "_ee_err": ee_err_m.tolist(),
    }

    if bc_ctrl is not None:
        bc_sum = bc_ctrl.summary()
        out["bc"] = {
            **asdict(bc_sum),
            "writer_counts": bc_ctrl.get_writer_counts(),
            "fallback_latched": bc_ctrl.fallback_latched,
            "events": [asdict(ev) for ev in bc_ctrl.get_events()],
            "latencies_ms": [
                float(r.inference_latency_ms)
                for r in bc_ctrl.get_records()
                if r.inference_latency_ms is not None
            ],
        }
    return out


def _aggregate_arm(episodes: list[dict[str, Any]], *, is_bc: bool) -> dict[str, Any]:
    all_q_err = np.concatenate([np.asarray(ep["_q_err_flat"], dtype=np.float64) for ep in episodes], axis=0)
    all_ee_err = np.concatenate([np.asarray(ep["_ee_err"], dtype=np.float64) for ep in episodes], axis=0)

    agg: dict[str, Any] = {
        "num_episodes": len(episodes),
        "num_samples_50hz": int(sum(ep["num_samples_50hz"] for ep in episodes)),
        "joint_mae_rad": float(np.mean(all_q_err)),
        "joint_rmse_rad": float(np.sqrt(np.mean(np.square(all_q_err)))),
        "joint_max_err_rad": float(np.max(all_q_err)),
        "shoulder_mae_rad": float(np.mean(all_q_err[:, 0])),
        "elbow_mae_rad": float(np.mean(all_q_err[:, 1])),
        "shoulder_rmse_rad": float(np.sqrt(np.mean(np.square(all_q_err[:, 0])))),
        "elbow_rmse_rad": float(np.sqrt(np.mean(np.square(all_q_err[:, 1])))),
        "shoulder_max_err_rad": float(np.max(all_q_err[:, 0])),
        "elbow_max_err_rad": float(np.max(all_q_err[:, 1])),
        "ee_mae_m": float(np.mean(all_ee_err)),
        "ee_rmse_m": float(np.sqrt(np.mean(np.square(all_ee_err)))),
        "ee_max_m": float(np.max(all_ee_err)),
        "total_divergence_events": int(sum(ep["divergence_events"] for ep in episodes)),
        "total_warning_steps": int(sum(ep["warning_steps"] for ep in episodes)),
        "total_critical_steps": int(sum(ep["critical_steps"] for ep in episodes)),
        "total_recovery_entries": int(sum(ep["recovery_safe_hold_entries"] for ep in episodes)),
        "total_recovery_completions": int(sum(ep["recovery_completions"] for ep in episodes)),
        "all_stable_and_bounded": bool(all(ep["stable_and_bounded"] for ep in episodes)),
    }

    by_category: dict[str, dict[str, Any]] = {}
    categories = sorted({ep["category"] for ep in episodes})
    for cat in categories:
        cat_eps = [ep for ep in episodes if ep["category"] == cat]
        cat_q = np.concatenate([np.asarray(ep["_q_err_flat"], dtype=np.float64) for ep in cat_eps], axis=0)
        cat_ee = np.concatenate([np.asarray(ep["_ee_err"], dtype=np.float64) for ep in cat_eps], axis=0)
        cat_entry: dict[str, Any] = {
            "episodes": len(cat_eps),
            "joint_mae_rad": float(np.mean(cat_q)),
            "joint_rmse_rad": float(np.sqrt(np.mean(np.square(cat_q)))),
            "joint_max_err_rad": float(np.max(cat_q)),
            "ee_mae_m": float(np.mean(cat_ee)),
            "ee_max_m": float(np.max(cat_ee)),
            "divergence_events": int(sum(ep["divergence_events"] for ep in cat_eps)),
            "recovery_entries": int(sum(ep["recovery_safe_hold_entries"] for ep in cat_eps)),
        }
        if is_bc:
            cat_entry["bc_steps"] = int(sum(ep["bc"]["bc_enabled_steps"] for ep in cat_eps))
            cat_entry["teacher_steps"] = int(sum(ep["bc"]["teacher_steps"] for ep in cat_eps))
            cat_entry["recovery_steps"] = int(sum(ep["bc"]["recovery_steps"] for ep in cat_eps))
            cat_entry["fallbacks"] = int(sum(ep["bc"]["fallback_count"] for ep in cat_eps))
            cat_entry["saturations"] = int(sum(ep["bc"]["saturation_count"] for ep in cat_eps))
        by_category[cat] = cat_entry
    agg["by_category"] = by_category

    if is_bc:
        lats = [lat for ep in episodes for lat in ep["bc"]["latencies_ms"]]
        agg["bc_control"] = {
            "bc_enabled_steps": int(sum(ep["bc"]["bc_enabled_steps"] for ep in episodes)),
            "teacher_steps": int(sum(ep["bc"]["teacher_steps"] for ep in episodes)),
            "recovery_steps": int(sum(ep["bc"]["recovery_steps"] for ep in episodes)),
            "enable_count": int(sum(ep["bc"]["enable_count"] for ep in episodes)),
            "disable_count": int(sum(ep["bc"]["disable_count"] for ep in episodes)),
            "fallback_count": int(sum(ep["bc"]["fallback_count"] for ep in episodes)),
            "saturation_count": int(sum(ep["bc"]["saturation_count"] for ep in episodes)),
            "latency_samples": len(lats),
            "latency_mean_ms": float(np.mean(lats)) if lats else 0.0,
            "latency_median_ms": float(np.median(lats)) if lats else 0.0,
            "latency_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
            "latency_max_ms": float(np.max(lats)) if lats else 0.0,
        }
    return agg


def run_matched_experiment(
    *,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    norm_stats_path: Path = DEFAULT_NORM_STATS_PATH,
    max_input_abs_z: float = 4.0,
) -> dict[str, Any]:
    all_specs = build_shadow_scenarios("traces_eval")
    nominal_specs = [s for s in all_specs if not s.is_disturbance_scenario]

    bc_config = BCControlConfig(
        checkpoint_path=checkpoint_path,
        norm_stats_path=norm_stats_path,
        max_input_abs_z=max_input_abs_z,
    )

    baseline_eps: list[dict[str, Any]] = []
    bc_eps: list[dict[str, Any]] = []
    for spec in nominal_specs:
        baseline_eps.append(_run_single_arm(spec, enable_bc=False, bc_config=None))
        bc_eps.append(_run_single_arm(spec, enable_bc=True, bc_config=bc_config))

    baseline_agg = _aggregate_arm(baseline_eps, is_bc=False)
    bc_agg = _aggregate_arm(bc_eps, is_bc=True)

    # Strip large per-sample arrays before JSON serialization.
    for ep in baseline_eps + bc_eps:
        ep.pop("_q_err_flat", None)
        ep.pop("_ee_err", None)
        if "bc" in ep:
            ep["bc"].pop("latencies_ms", None)

    report = {
        "experiment": "Milestone 10A Matched Disturbance-Free Closed-Loop Evaluation",
        "bc_config": {
            "checkpoint_path": str(checkpoint_path),
            "norm_stats_path": str(norm_stats_path),
            "window_size": bc_config.window_size,
            "warmup_duration_s": bc_config.warmup_duration_s,
            "warmup_frames": bc_config.warmup_frames,
            "max_inference_latency_ms": bc_config.max_inference_latency_ms,
            "max_input_abs_z": bc_config.max_input_abs_z,
            "default_ctrl_limit_rad": bc_config.default_ctrl_limit_rad,
            "max_slew_rad": bc_config.max_slew_rad,
        },
        "baseline": baseline_agg,
        "bc_closed_loop": bc_agg,
        "per_episode_pairs": [
            {
                "episode_index": b["episode_index"],
                "category": b["category"],
                "duration_s": b["duration_s"],
                "baseline_joint_mae_rad": b["joint_mae_rad"],
                "bc_joint_mae_rad": c["joint_mae_rad"],
                "baseline_joint_max_rad": b["joint_max_err_rad"],
                "bc_joint_max_rad": c["joint_max_err_rad"],
                "baseline_ee_mae_m": b["ee_mae_m"],
                "bc_ee_mae_m": c["ee_mae_m"],
                "baseline_div_events": b["divergence_events"],
                "bc_div_events": c["divergence_events"],
                "bc_recovery_entries": c["recovery_safe_hold_entries"],
                "bc_steps": c["bc"]["bc_enabled_steps"],
                "bc_teacher_steps": c["bc"]["teacher_steps"],
                "bc_recovery_steps": c["bc"]["recovery_steps"],
                "bc_fallbacks": c["bc"]["fallback_count"],
                "bc_events": c["bc"]["events"],
            }
            for b, c in zip(baseline_eps, bc_eps)
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched Baseline vs BC Closed-Loop experiment.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--norm-stats", type=Path, default=DEFAULT_NORM_STATS_PATH)
    parser.add_argument("--max-input-abs-z", type=float, default=4.0)
    args = parser.parse_args()

    report = run_matched_experiment(
        output_json=args.output_json,
        checkpoint_path=args.checkpoint,
        norm_stats_path=args.norm_stats,
        max_input_abs_z=args.max_input_abs_z,
    )
    b = report["baseline"]
    c = report["bc_closed_loop"]
    print(f"Baseline | eps={b['num_episodes']} | joint_mae={b['joint_mae_rad']:.5f} rad | joint_max={b['joint_max_err_rad']:.5f} rad | ee_mae={b['ee_mae_m']*1000:.2f} mm | div_events={b['total_divergence_events']} | rec_entries={b['total_recovery_entries']}")
    print(f"BC       | eps={c['num_episodes']} | joint_mae={c['joint_mae_rad']:.5f} rad | joint_max={c['joint_max_err_rad']:.5f} rad | ee_mae={c['ee_mae_m']*1000:.2f} mm | div_events={c['total_divergence_events']} | rec_entries={c['total_recovery_entries']} | fallbacks={c['bc_control']['fallback_count']} | bc_steps={c['bc_control']['bc_enabled_steps']}")


if __name__ == "__main__":
    main()
