"""Step 7 closed-loop matched comparison across Controller, Orig BC, DAgger V2, and V3 models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.bc_v3_runtime import BCV3ControlConfig, SupervisedBCV3Controller
from r3ai.dagger_robustness import (
    IndependentScenarioSpec,
    V2_CKPT_PATH,
    V2_STATS_PATH,
    _sample_controller,
    collect_existing_seeds,
)
from r3ai.disturbance import DisturbanceConfig
from r3ai.monitor import StateMonitor
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH
from r3ai.simulation import SimulationConfig, run_simulation
from run_bc_closed_loop_experiment import _clone_controller, _compute_reference_trajectory
from r3ai.controller import SineWaveController
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_V3_CLOSED_LOOP_JSON = Path("artifacts/bc_v3/closed_loop_comparison.json")


def build_v3_independent_scenarios() -> list[IndependentScenarioSpec]:
    """Build 16 fresh Milestone 10F test scenarios (seeds 40000..40501) disjoint from ALL prior data."""
    forbidden = collect_existing_seeds(Path("."))
    forbidden.update(range(30000, 30700))

    specs: list[IndependentScenarioSpec] = []
    ep_idx = 0

    def _add(spec: IndependentScenarioSpec) -> None:
        if spec.seed in forbidden:
            raise RuntimeError(f"Seed collision: {spec.seed}")
        specs.append(spec)

    # 1. Nominal (2 eps, seeds 40000..40001).
    for seed, cfg_kw in (
        (
            40000,
            dict(
                shoulder_center=0.15,
                shoulder_amplitude=0.70,
                shoulder_freq_hz=0.34,
                shoulder_phase_rad=0.15 * np.pi,
                elbow_center=-0.65,
                elbow_amplitude=0.60,
                elbow_freq_hz=0.46,
                elbow_phase_rad=-0.20 * np.pi,
            ),
        ),
        (
            40001,
            dict(
                shoulder_center=-0.15,
                shoulder_amplitude=0.62,
                shoulder_freq_hz=0.38,
                shoulder_phase_rad=-0.25 * np.pi,
                elbow_center=-0.55,
                elbow_amplitude=0.55,
                elbow_freq_hz=0.44,
                elbow_phase_rad=0.30 * np.pi,
            ),
        ),
    ):
        c = SineWaveController(**cfg_kw, enable_feedforward=True)
        t0 = c.target_at(0.0)
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="nominal",
                controller=c,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=5.0,
            )
        )
        ep_idx += 1

    # 2. Multi-start (4 eps, seeds 40100..40103).
    for idx in range(4):
        seed = 40100 + idx
        rng = np.random.default_rng(seed)
        c = SineWaveController(
            shoulder_center=float(rng.uniform(-0.40, 0.45)),
            shoulder_amplitude=float(rng.uniform(0.35, 0.65)),
            shoulder_freq_hz=float(rng.uniform(0.28, 0.48)),
            shoulder_phase_rad=0.5 * np.pi,
            elbow_center=float(rng.uniform(-1.0, -0.35)),
            elbow_amplitude=float(rng.uniform(0.35, 0.60)),
            elbow_freq_hz=float(rng.uniform(0.32, 0.52)),
            elbow_phase_rad=0.5 * np.pi,
            enable_feedforward=True,
        )
        t0 = c.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.uniform(-0.22, 0.22), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.uniform(-0.22, 0.22), -2.0, 2.0)),
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="multi_start",
                controller=c,
                initial_qpos=q0,
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 3. Varied trajectory (4 eps, seeds 40200..40203).
    for idx in range(4):
        seed = 40200 + idx
        rng = np.random.default_rng(seed)
        c = _sample_controller(rng)
        t0 = c.target_at(0.0)
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="varied_trajectory",
                controller=c,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 4. Corrective movement (2 eps, seeds 40300..40301).
    for idx in range(2):
        seed = 40300 + idx
        rng = np.random.default_rng(seed)
        c = _sample_controller(rng, amp_range=(0.35, 0.65))
        t0 = c.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.75), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.75), -2.0, 2.0)),
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="corrective_movement",
                controller=c,
                initial_qpos=q0,
                duration_s=4.8,
                corrective_blend_duration_s=1.2,
            )
        )
        ep_idx += 1

    # 5. Small disturbances (2 eps, seeds 40400..40401) & Large disturbances (2 eps, seeds 40500..40501).
    for idx in range(2):
        seed = 40400 + idx
        rng = np.random.default_rng(seed)
        c = SineWaveController(enable_feedforward=True)
        t0 = c.target_at(0.0)
        d = DisturbanceConfig(
            joint_name="shoulder" if idx == 0 else "elbow",
            start_time_s=0.30,
            duration_s=0.30,
            torque_nm=20.0 if idx == 0 else -22.0,
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="small_disturbance",
                controller=c,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.5,
                disturbances=(d,),
                is_disturbance_scenario=True,
            )
        )
        ep_idx += 1

    for idx in range(2):
        seed = 40500 + idx
        c = SineWaveController(enable_feedforward=True)
        t0 = c.target_at(0.0)
        d = DisturbanceConfig(
            joint_name="shoulder" if idx == 0 else "elbow",
            start_time_s=0.26,
            duration_s=0.40,
            torque_nm=52.0 if idx == 0 else -50.0,
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="large_disturbance",
                controller=c,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=5.0,
                disturbances=(d,),
                is_disturbance_scenario=True,
            )
        )
        ep_idx += 1

    return specs


def _eval_arm(
    specs: list[IndependentScenarioSpec],
    *,
    mode: str,
    bc_obj_factory: Any = None,
) -> dict[str, Any]:
    """Run one controller/policy arm across scenarios and compute closed-loop + action stability metrics."""
    q_errs: list[np.ndarray] = []
    ee_errs: list[np.ndarray] = []
    q_errs_nom: list[np.ndarray] = []
    ee_errs_nom: list[np.ndarray] = []

    warn_ev = 0
    warn_ev_nom = 0
    crit_steps = 0
    safe_holds = 0
    completions = 0

    bc_steps = 0
    bc_steps_nom = 0
    teacher_steps = 0
    rec_steps = 0
    fallbacks: dict[str, int] = {}
    fallbacks_nom: dict[str, int] = {}
    lats: list[float] = []
    deltas_while_bc: list[np.ndarray] = []
    bc_reversals = 0
    bc_rev_slots = 0
    unsafe_rec_writes = 0
    invalid_ctrl = False

    for spec in specs:
        ctrl = _clone_controller(spec.controller)
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = bc_obj_factory() if bc_obj_factory is not None else None

        run_simulation(
            SimulationConfig(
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
                seed=spec.seed,
                episode_category=spec.category,
                enable_bc_control=(bc_ctrl is not None),
            ),
            controller=ctrl,
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            bc_controller=bc_ctrl,
        )

        states = mon.get_history()
        sim_times = [float(s.sim_time) for s in states]
        q_act = np.asarray([[s.joint_positions["shoulder"], s.joint_positions["elbow"]] for s in states])
        ee_act = np.asarray([s.end_effector_pos for s in states])
        q_des, ee_des = _compute_reference_trajectory(
            spec.controller, sim_times, spec.initial_qpos, spec.corrective_blend_duration_s
        )
        qe = np.abs(q_act - q_des)
        ee = np.linalg.norm(ee_act - ee_des, axis=1)

        q_errs.append(qe)
        ee_errs.append(ee)
        d_ev = int(div_mon.summary().event_count)
        warn_ev += d_ev
        crit_steps += sum(1 for r in div_mon.get_history() if r.state == DivergenceState.CRITICAL)
        safe_holds += int(rec_mon.summary().safe_hold_entries)
        completions += int(rec_mon.summary().recovery_completions)

        if not spec.is_disturbance_scenario:
            q_errs_nom.append(qe)
            ee_errs_nom.append(ee)
            warn_ev_nom += d_ev

        if bc_ctrl is not None:
            bs = bc_ctrl.summary()
            bc_steps += bs.bc_enabled_steps
            teacher_steps += bs.teacher_steps
            rec_steps += bs.recovery_steps
            if not spec.is_disturbance_scenario:
                bc_steps_nom += bs.bc_enabled_steps
            for ev in bc_ctrl.get_events():
                if ev.event_type == "FALLBACK":
                    fallbacks[ev.reason] = fallbacks.get(ev.reason, 0) + 1
                    if not spec.is_disturbance_scenario:
                        fallbacks_nom[ev.reason] = fallbacks_nom.get(ev.reason, 0) + 1

            recs = bc_ctrl.get_records()
            for r in recs:
                if r.inference_latency_ms is not None:
                    lats.append(float(r.inference_latency_ms))
                if r.recovery_state != "NORMAL" and r.active_writer != "recovery_manager":
                    unsafe_rec_writes += 1
                if any(not np.isfinite(v) or abs(v) > JOINT_LIMIT_RAD + 1e-6 for v in r.applied_action):
                    invalid_ctrl = True

            # Action stability strictly on BC-controlled segment!
            bc_rows = [r for r in recs if r.active_writer == "bc_policy"]
            if len(bc_rows) >= 2:
                u_bc = np.asarray([r.applied_action for r in bc_rows], dtype=np.float64)
                du = np.diff(u_bc, axis=0)
                deltas_while_bc.append(du)
                if len(du) >= 2:
                    for j in range(2):
                        sig = (np.abs(du[:-1, j]) > 0.005) & (np.abs(du[1:, j]) > 0.005)
                        bc_reversals += int(np.sum(sig & ((du[:-1, j] * du[1:, j]) < 0.0)))
                    bc_rev_slots += 2 * (len(du) - 1)

    def _agg(q_list: list[np.ndarray], e_list: list[np.ndarray]) -> dict[str, Any]:
        qa = np.concatenate(q_list, axis=0)
        ea = np.concatenate(e_list, axis=0)
        fq = qa.reshape(-1)
        return {
            "joint_mae_rad": float(np.mean(qa)),
            "joint_rmse_rad": float(np.sqrt(np.mean(np.square(qa)))),
            "joint_p95_rad": float(np.percentile(fq, 95)),
            "joint_max_err_rad": float(np.max(qa)),
            "ee_mae_m": float(np.mean(ea)),
        }

    out: dict[str, Any] = {
        "model": mode,
        "disturbance_free_12ep": {
            **_agg(q_errs_nom, ee_errs_nom),
            "warning_events": warn_ev_nom,
            "bc_steps": bc_steps_nom,
            "bc_duration_s": float(bc_steps_nom) * 0.002,
            "fallbacks": fallbacks_nom,
        },
        "all_16ep": {
            **_agg(q_errs, ee_errs),
            "warning_events": warn_ev,
            "critical_steps": crit_steps,
            "safe_hold_entries": safe_holds,
            "recovery_completions": completions,
        },
    }
    if bc_obj_factory is not None:
        du_flat = (
            np.abs(np.concatenate(deltas_while_bc, axis=0)).reshape(-1)
            if deltas_while_bc
            else np.zeros(1)
        )
        out["bc_summary"] = {
            "bc_steps": bc_steps,
            "bc_duration_s": float(bc_steps) * 0.002,
            "teacher_steps": teacher_steps,
            "recovery_steps": rec_steps,
            "fallbacks": fallbacks,
            "total_fallbacks": int(sum(fallbacks.values())),
            "unsafe_recovery_writes": unsafe_rec_writes,
            "invalid_ctrl": invalid_ctrl,
            "latency_mean_ms": float(np.mean(lats)) if lats else 0.0,
            "latency_max_ms": float(np.max(lats)) if lats else 0.0,
            "active_bc_mean_du_rad": float(np.mean(du_flat)),
            "active_bc_p95_du_rad": float(np.percentile(du_flat, 95)),
            "active_bc_max_du_rad": float(np.max(du_flat)),
            "active_bc_reversal_rate": float(bc_reversals / max(1, bc_rev_slots)),
        }
    return out


def run_v3_closed_loop_comparison(
    *,
    v3_root: Path = Path("artifacts/bc_v3"),
    output_json: Path = DEFAULT_V3_CLOSED_LOOP_JSON,
) -> dict[str, Any]:
    specs = build_v3_independent_scenarios()
    candidates: list[tuple[str, Any]] = [
        ("controller", None),
        (
            "original_bc",
            lambda: SupervisedBCController(
                BCControlConfig(checkpoint_path=DEFAULT_CHECKPOINT_PATH, norm_stats_path=DEFAULT_NORM_STATS_PATH)
            ),
        ),
        (
            "dagger_bc_v2",
            lambda: SupervisedBCController(
                BCControlConfig(checkpoint_path=V2_CKPT_PATH, norm_stats_path=V2_STATS_PATH)
            ),
        ),
    ]
    for name in ("v3_a", "v3_b_lam005", "v3_b_lam010", "v3_b_lam020", "v3_c", "v3_conv"):
        ckpt = v3_root / name / "checkpoint.pt"
        stats = v3_root / name / "normalization_stats.json"
        if ckpt.exists():
            candidates.append(
                (
                    name,
                    lambda c=ckpt, s=stats: SupervisedBCV3Controller(
                        BCV3ControlConfig(checkpoint_path=c, norm_stats_path=s)
                    ),
                )
            )

    results = [_eval_arm(specs, mode=m_name, bc_obj_factory=fac) for m_name, fac in candidates]
    payload = {
        "experiment": "Milestone 10F Independent Closed-Loop Comparison (seeds 40000..40501)",
        "num_scenarios": len(specs),
        "num_disturbance_free": sum(1 for s in specs if not s.is_disturbance_scenario),
        "results": results,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3 matched closed-loop comparison.")
    parser.add_argument("--v3-root", type=Path, default=Path("artifacts/bc_v3"))
    parser.add_argument("--output-json", type=Path, default=DEFAULT_V3_CLOSED_LOOP_JSON)
    args = parser.parse_args()

    res = run_v3_closed_loop_comparison(v3_root=args.v3_root, output_json=args.output_json)
    print("=== Closed-Loop Disturbance-Free (12 Unseen Scenarios) ===")
    for entry in res["results"]:
        df = entry["disturbance_free_12ep"]
        bc = entry.get("bc_summary", {})
        print(
            f"{entry['model']:12s} | mae={df['joint_mae_rad']:.5f} rmse={df['joint_rmse_rad']:.5f} "
            f"max={df['joint_max_err_rad']:.5f} ee={df['ee_mae_m']*1000:.2f}mm warn={df['warning_events']:2d} "
            f"dur={df['bc_duration_s']:5.2f}s fb={df['fallbacks']} "
            f"| rev={bc.get('active_bc_reversal_rate', 0.0):.4f} lat={bc.get('latency_mean_ms', 0.0):.4f}ms"
        )


if __name__ == "__main__":
    main()
