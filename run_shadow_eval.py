"""Real-time 50 Hz read-only BC shadow-mode evaluation runner across R3AI scenarios."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    ShadowPolicyRunner,
    ShadowStepRecord,
    summarize_shadow_records,
)
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import load_trace_metadata


@dataclass(frozen=True)
class ShadowScenarioSpec:
    """Single MuJoCo simulation scenario for shadow-mode BC evaluation."""

    episode_index: int
    category: str
    controller: SineWaveController
    initial_qpos: tuple[float, float] | None
    duration_s: float
    corrective_blend_duration_s: float = 0.0
    disturbances: tuple[DisturbanceConfig, ...] = ()
    is_disturbance_scenario: bool = False
    traces_eval_ref_episode: int | None = None


def _sample_trajectory_controller(
    rng: np.random.Generator,
    *,
    amp_scale: tuple[float, float] = (0.35, 0.90),
    freq_range: tuple[float, float] = (0.25, 0.65),
    center_range: tuple[float, float] = (-0.75, 0.75),
    random_phase: bool = True,
) -> SineWaveController:
    """Create a joint-limit-safe sinusoidal trajectory controller."""
    c0 = float(rng.uniform(*center_range))
    a0 = float(min(rng.uniform(*amp_scale), JOINT_LIMIT_RAD - 0.15 - abs(c0)))
    c1 = float(rng.uniform(-1.05, 0.45))
    a1 = float(min(rng.uniform(*amp_scale), JOINT_LIMIT_RAD - 0.15 - abs(c1)))
    return SineWaveController(
        shoulder_center=c0,
        shoulder_amplitude=max(0.20, a0),
        shoulder_freq_hz=float(rng.uniform(*freq_range)),
        shoulder_phase_rad=float(rng.uniform(-math.pi, math.pi)) if random_phase else 0.0,
        elbow_center=c1,
        elbow_amplitude=max(0.20, a1),
        elbow_freq_hz=float(rng.uniform(*freq_range)),
        elbow_phase_rad=float(rng.uniform(-math.pi, math.pi)) if random_phase else 0.0,
        enable_feedforward=True,
    )


def _controller_from_metadata(meta: dict[str, Any]) -> tuple[SineWaveController, float]:
    """Reconstruct SineWaveController and corrective blend duration from metadata."""
    cc = meta["controller_config"]
    ctrl = SineWaveController(
        shoulder_center=float(cc["shoulder_center"]),
        shoulder_amplitude=float(cc["shoulder_amplitude"]),
        shoulder_freq_hz=float(cc["shoulder_freq_hz"]),
        shoulder_phase_rad=float(cc.get("shoulder_phase_rad", 0.0)),
        elbow_center=float(cc["elbow_center"]),
        elbow_amplitude=float(cc["elbow_amplitude"]),
        elbow_freq_hz=float(cc["elbow_freq_hz"]),
        elbow_phase_rad=float(cc.get("elbow_phase_rad", 0.0)),
        enable_feedforward=bool(cc.get("enable_feedforward", True)),
    )
    blend_s = float(cc.get("corrective_blend_duration_s", 0.0))
    return ctrl, blend_s


def build_shadow_scenarios(
    eval_traces_dir: str | Path = "traces_eval",
) -> list[ShadowScenarioSpec]:
    """Assemble unseen nominal, multi-start, varied, corrective, and disturbance scenarios."""
    scenarios: list[ShadowScenarioSpec] = []
    ep_counter = 0

    # 1. Normal trajectory tracking (baseline home pose & controller).
    scenarios.append(
        ShadowScenarioSpec(
            episode_index=ep_counter,
            category="normal",
            controller=SineWaveController(),
            initial_qpos=None,
            duration_s=5.0,
        )
    )
    ep_counter += 1

    # 2. Multi-start scenarios (unseen seeds 5100..5104).
    for idx in range(5):
        rng = np.random.default_rng(5100 + idx)
        ctrl = SineWaveController(
            shoulder_center=float(rng.uniform(-0.4, 0.5)),
            shoulder_amplitude=float(rng.uniform(0.35, 0.70)),
            shoulder_freq_hz=float(rng.uniform(0.30, 0.50)),
            shoulder_phase_rad=0.5 * math.pi,
            elbow_center=float(rng.uniform(-1.1, -0.3)),
            elbow_amplitude=float(rng.uniform(0.35, 0.65)),
            elbow_freq_hz=float(rng.uniform(0.35, 0.55)),
            elbow_phase_rad=0.5 * math.pi,
            enable_feedforward=True,
        )
        t0 = ctrl.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.uniform(-0.25, 0.25), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.uniform(-0.25, 0.25), -2.0, 2.0)),
        )
        scenarios.append(
            ShadowScenarioSpec(
                episode_index=ep_counter,
                category="multi_start",
                controller=ctrl,
                initial_qpos=q0,
                duration_s=4.0,
            )
        )
        ep_counter += 1

    # 3. Varied trajectory scenarios (unseen seeds 5200..5203).
    for idx in range(4):
        rng = np.random.default_rng(5200 + idx)
        ctrl = _sample_trajectory_controller(rng)
        t0 = ctrl.target_at(0.0)
        scenarios.append(
            ShadowScenarioSpec(
                episode_index=ep_counter,
                category="varied_trajectory",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.0,
            )
        )
        ep_counter += 1

    # 4. Corrective movement scenarios (unseen seeds 5300..5303).
    for idx in range(4):
        rng = np.random.default_rng(5300 + idx)
        ctrl = _sample_trajectory_controller(rng, amp_scale=(0.35, 0.70))
        t0 = ctrl.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85), -2.0, 2.0)),
        )
        scenarios.append(
            ShadowScenarioSpec(
                episode_index=ep_counter,
                category="corrective_movement",
                controller=ctrl,
                initial_qpos=q0,
                duration_s=4.8,
                corrective_blend_duration_s=1.2,
            )
        )
        ep_counter += 1

    # 5. Held-out traces_eval specifications re-simulated live in MuJoCo (for direct comparison).
    eval_dir = Path(eval_traces_dir)
    if eval_dir.exists():
        for mp in sorted(eval_dir.glob("episode_*.meta.json")):
            meta = load_trace_metadata(mp)
            ctrl, blend_s = _controller_from_metadata(meta)
            iq = meta["initial_joint_positions"]
            dist_cfgs = tuple(
                DisturbanceConfig(
                    joint_name=str(dc["joint_name"]),
                    start_time_s=float(dc["start_time_s"]),
                    duration_s=float(dc["duration_s"]),
                    torque_nm=float(dc["torque_nm"]),
                )
                for dc in meta.get("disturbance_config", [])
            )
            planned_dur = float(
                meta.get("trajectory_parameters", {}).get("planned_duration_s")
                or round(float(meta.get("duration_s", 4.5)) + 0.02, 2)
            )
            cat = str(meta.get("episode_category", "eval_generalization"))
            scenarios.append(
                ShadowScenarioSpec(
                    episode_index=ep_counter,
                    category=cat,
                    controller=ctrl,
                    initial_qpos=(float(iq[0]), float(iq[1])),
                    duration_s=planned_dur,
                    corrective_blend_duration_s=blend_s,
                    disturbances=dist_cfgs,
                    is_disturbance_scenario=len(dist_cfgs) > 0 or "disturbance" in cat,
                    traces_eval_ref_episode=int(meta["episode_index"]),
                )
            )
            ep_counter += 1

    return scenarios


def _group_records(
    records: list[ShadowStepRecord],
    key_fn: Any,
) -> dict[str, dict[str, Any]]:
    """Summarize records grouped by ``key_fn(record)``."""
    buckets: dict[str, list[ShadowStepRecord]] = {}
    for rec in records:
        key = str(key_fn(rec))
        buckets.setdefault(key, []).append(rec)
    return {k: summarize_shadow_records(buckets[k]) for k in sorted(buckets.keys())}


def run_shadow_evaluation_suite(
    *,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    norm_stats_path: str | Path | None = DEFAULT_NORM_STATS_PATH,
    eval_traces_dir: str | Path = "traces_eval",
    offline_eval_json: str | Path | None = "artifacts/bc/bc_eval_report.json",
    output_json: str | Path | None = "artifacts/bc/shadow_eval_report.json",
) -> dict[str, Any]:
    """Execute real-time 50 Hz shadow mode across nominal and disturbance MuJoCo scenarios."""
    runner = ShadowPolicyRunner(
        checkpoint_path=checkpoint_path,
        norm_stats_path=norm_stats_path,
    )
    scenarios = build_shadow_scenarios(eval_traces_dir=eval_traces_dir)

    nominal_records: list[ShadowStepRecord] = []
    disturbance_records: list[ShadowStepRecord] = []
    per_episode_results: list[dict[str, Any]] = []

    for spec in scenarios:
        runner.clear_records()
        sim_cfg = SimulationConfig(
            show_viewer=False,
            duration_s=spec.duration_s,
            realtime=False,
            verbose=False,
            disturbances=spec.disturbances,
            initial_qpos=spec.initial_qpos,
            corrective_blend_duration_s=spec.corrective_blend_duration_s,
            episode_index=spec.episode_index,
            episode_category=spec.category,
            enable_shadow_eval=True,
        )
        run_simulation(
            config=sim_cfg,
            controller=spec.controller,
            shadow_evaluator=runner,
        )
        ep_records = runner.get_records()
        if spec.is_disturbance_scenario:
            disturbance_records.extend(ep_records)
        else:
            nominal_records.extend(ep_records)

        ep_summary = summarize_shadow_records(ep_records)
        ep_summary["episode_index"] = spec.episode_index
        ep_summary["scenario_category"] = spec.category
        ep_summary["is_disturbance_scenario"] = spec.is_disturbance_scenario
        ep_summary["traces_eval_ref_episode"] = spec.traces_eval_ref_episode
        per_episode_results.append(ep_summary)

    # Keep SAFE_HOLD / recovery evaluations strictly separated from nominal evaluation.
    nominal_normal_only = [
        r for r in nominal_records if r.divergence_state == "NORMAL" and r.recovery_state == "NORMAL"
    ]
    dist_normal_only = [
        r for r in disturbance_records if r.divergence_state == "NORMAL" and r.recovery_state == "NORMAL"
    ]
    dist_non_normal = [
        r for r in disturbance_records if r.divergence_state != "NORMAL" or r.recovery_state != "NORMAL"
    ]
    dist_safe_hold_only = [r for r in disturbance_records if r.recovery_state == "SAFE_HOLD"]
    dist_validating_only = [r for r in disturbance_records if r.recovery_state == "VALIDATING"]

    all_records = nominal_records + disturbance_records

    offline_comparison: dict[str, Any] = {}
    if offline_eval_json is not None and Path(offline_eval_json).exists():
        offline = json.loads(Path(offline_eval_json).read_text(encoding="utf-8"))
        live_eval_gen = summarize_shadow_records(
            [r for r in nominal_records if r.scenario_category == "eval_generalization"]
        )
        live_eval_dist = summarize_shadow_records(
            [
                r
                for r in disturbance_records
                if r.scenario_category in ("eval_small_disturbance", "eval_large_disturbance")
            ]
        )
        offline_comparison = {
            "eval_generalization_offline": offline.get("eval_generalization", {}).get("summary"),
            "eval_generalization_live_shadow": live_eval_gen,
            "eval_disturbance_offline": offline.get("eval_disturbance", {}).get("overall_summary"),
            "eval_disturbance_live_shadow": live_eval_dist,
        }

    report: dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "norm_stats_path": str(norm_stats_path),
        "nominal_evaluation": {
            "description": "Zero-disturbance MuJoCo scenarios (normal, multi_start, varied_trajectory, corrective_movement, eval_generalization). Safe-hold and disturbance scenarios excluded.",
            "overall": summarize_shadow_records(nominal_records),
            "normal_state_only": summarize_shadow_records(nominal_normal_only),
            "by_scenario_category": _group_records(nominal_records, lambda r: r.scenario_category),
            "by_divergence_state": _group_records(nominal_records, lambda r: r.divergence_state),
            "by_recovery_state": _group_records(nominal_records, lambda r: r.recovery_state),
        },
        "disturbance_and_recovery_evaluation": {
            "description": "Disturbance scenarios evaluated separately; SAFE_HOLD and recovery states isolated from nominal tracking evaluation.",
            "overall": summarize_shadow_records(disturbance_records),
            "by_scenario_category": _group_records(disturbance_records, lambda r: r.scenario_category),
            "by_divergence_state": _group_records(disturbance_records, lambda r: r.divergence_state),
            "by_recovery_state": _group_records(disturbance_records, lambda r: r.recovery_state),
            "normal_frames_only": summarize_shadow_records(dist_normal_only),
            "non_normal_or_recovery_frames": summarize_shadow_records(dist_non_normal),
            "safe_hold_frames_only": summarize_shadow_records(dist_safe_hold_only),
            "validating_frames_only": summarize_shadow_records(dist_validating_only),
        },
        "overall_latency_stats": summarize_shadow_records(all_records),
        "offline_vs_live_shadow_comparison": offline_comparison,
        "per_episode": per_episode_results,
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to run the Milestone 9C MuJoCo shadow-mode evaluation."""
    parser = argparse.ArgumentParser(
        description="Run live 50 Hz MuJoCo shadow evaluation of trained R3AI TemporalBCMLP."
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--norm-stats", default=str(DEFAULT_NORM_STATS_PATH))
    parser.add_argument("--eval-traces-dir", default="traces_eval")
    parser.add_argument("--offline-eval-json", default="artifacts/bc/bc_eval_report.json")
    parser.add_argument("--output-json", default="artifacts/bc/shadow_eval_report.json")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args(argv)

    report = run_shadow_evaluation_suite(
        checkpoint_path=args.checkpoint,
        norm_stats_path=args.norm_stats,
        eval_traces_dir=args.eval_traces_dir,
        offline_eval_json=args.offline_eval_json,
        output_json=args.output_json,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    nom = report["nominal_evaluation"]["overall"]
    dist = report["disturbance_and_recovery_evaluation"]["overall"]
    hold = report["disturbance_and_recovery_evaluation"]["safe_hold_frames_only"]
    lat = report["overall_latency_stats"]
    print(
        f"Nominal shadow ({nom['num_episodes']} eps, {nom['num_frames']} frames): "
        f"MAE={nom['mae_rad']:.5f} rad, RMSE={nom['rmse_rad']:.5f} rad, "
        f"MaxErr={nom['max_abs_error_rad']:.5f} rad"
    )
    print(
        f"Disturbance shadow ({dist['num_episodes']} eps, {dist['num_frames']} frames): "
        f"MAE={dist['mae_rad']:.5f} rad, RMSE={dist['rmse_rad']:.5f} rad, "
        f"MaxErr={dist['max_abs_error_rad']:.5f} rad"
    )
    if hold.get("num_frames", 0) > 0:
        print(
            f"SAFE_HOLD frames only ({hold['num_frames']} frames): "
            f"MAE={hold['mae_rad']:.5f} rad, RMSE={hold['rmse_rad']:.5f} rad"
        )
    print(
        f"Inference latency ({lat['num_frames']} calls): "
        f"mean={lat['latency_mean_ms']:.4f} ms, p95={lat['latency_p95_ms']:.4f} ms, "
        f"max={lat['latency_max_ms']:.4f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
