"""Milestone 10E policy stability, command oscillation, and shadow smoothing analysis."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.controller import SineWaveController
from r3ai.dagger_robustness import (
    V2_CKPT_PATH,
    V2_STATS_PATH,
    IndependentScenarioSpec,
    build_independent_test_scenarios,
)
from r3ai.robot import ACTUATOR_NAMES, END_EFFECTOR_SITE, JOINT_NAMES, compile_arm_model
from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    ShadowPolicyRunner,
    load_shadow_weights_and_stats,
)
from r3ai.simulation import SimulationConfig, run_simulation
from run_bc_closed_loop_experiment import _clone_controller
from run_shadow_eval import ShadowScenarioSpec, build_shadow_scenarios
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_STABILITY_JSON = Path("artifacts/bc_dagger_v2/policy_stability_study.json")
ELEVEN_D_SCHEMA_NAMES = (
    "q_shoulder",
    "q_elbow",
    "qd_shoulder",
    "qd_elbow",
    "qdes_shoulder",
    "qdes_elbow",
    "qd_des_shoulder",
    "qd_des_elbow",
    "ee_x",
    "ee_y",
    "ee_z",
)


class _PureMLPModel:
    """Read-only NumPy inference wrapper for sensitivity and counterfactual analysis."""

    def __init__(self, ckpt_path: str | Path, stats_path: str | Path) -> None:
        weights, stats, _ = load_shadow_weights_and_stats(ckpt_path, stats_path)
        self.w1_t = np.ascontiguousarray(weights["net.0.weight"].T, dtype=np.float32)
        self.b1 = np.ascontiguousarray(weights["net.0.bias"], dtype=np.float32)
        self.w2_t = np.ascontiguousarray(weights["net.2.weight"].T, dtype=np.float32)
        self.b2 = np.ascontiguousarray(weights["net.2.bias"], dtype=np.float32)
        self.w3_t = np.ascontiguousarray(weights["net.4.weight"].T, dtype=np.float32)
        self.b3 = np.ascontiguousarray(weights["net.4.bias"], dtype=np.float32)
        self.stats = stats

    def predict(self, window_4x9: np.ndarray) -> np.ndarray:
        arr = np.asarray(window_4x9, dtype=np.float32)
        norm_w = (arr - self.stats.state_mean) / self.stats.state_std
        x = norm_w.reshape(36)
        h1 = np.maximum(0.0, x @ self.w1_t + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2_t + self.b2)
        out_n = h2 @ self.w3_t + self.b3
        return (out_n * self.stats.action_std + self.stats.action_mean).astype(np.float32)


def _replay_slew_event_with_teacher(
    spec_ctrl: SineWaveController,
    initial_qpos: tuple[float, float] | None,
    blend_s: float,
    duration_s: float,
    disturbances: tuple[Any, ...],
    v2_cfg: BCControlConfig,
    *,
    source_tag: str,
    episode_index: int,
    seed: int | None,
    category: str,
) -> dict[str, Any] | None:
    """Re-run single episode to capture counterfactual teacher actions & qd_des at slew fallback."""
    ctrl = _clone_controller(spec_ctrl)
    bc_ctrl = SupervisedBCController(v2_cfg)
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(RecoveryConfig())
    teacher_log: list[dict[str, Any]] = []

    class _CounterfactualHook:
        def observe_pre_step_50hz(
            self,
            *,
            model: mujoco.MjModel,
            data: mujoco.MjData,
            controller: SineWaveController,
            bc_controller: SupervisedBCController | None,
            active_writer: str,
            divergence_state: str,
            recovery_state: str,
            is_observation_fresh: bool,
        ) -> None:
            sim_t = float(data.time)
            # Pure non-mutating teacher position target, velocity target, and control action.
            t_pos, t_act = controller.compute_action(data, model=model)
            t_vel = controller.target_velocity_at(sim_t)
            teacher_log.append(
                {
                    "sim_time": sim_t,
                    "q": [float(data.joint(n).qpos[0]) for n in JOINT_NAMES],
                    "qd": [float(data.joint(n).qvel[0]) for n in JOINT_NAMES],
                    "q_des": [float(t_pos.shoulder_rad), float(t_pos.elbow_rad)],
                    "qd_des": [float(t_vel.shoulder_rad), float(t_vel.elbow_rad)],
                    "teacher_action": [float(v) for v in t_act],
                    "active_writer": active_writer,
                }
            )

    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=duration_s,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            enable_divergence_monitor=True,
            enable_recovery_manager=True,
            disturbances=disturbances,
            enable_trace_recording=False,
            episode_index=episode_index,
            initial_qpos=initial_qpos,
            corrective_blend_duration_s=blend_s,
            seed=seed,
            episode_category=category,
            enable_bc_control=True,
            bc_control_config=v2_cfg,
        ),
        controller=ctrl,
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
        bc_controller=bc_ctrl,
        dagger_collector=_CounterfactualHook(),
    )

    recs = bc_ctrl.get_records()
    slew_idx = next((i for i, r in enumerate(recs) if r.fallback_reason == "SLEW_LIMIT_EXCEEDED"), None)
    if slew_idx is None:
        return None

    r = recs[slew_idx]
    prev_r = recs[slew_idx - 1]
    t_row = teacher_log[slew_idx]
    t_prev = teacher_log[slew_idx - 1]
    pred_bc = r.predicted_bc_action or [0.0, 0.0]
    prev_pred = prev_r.predicted_bc_action or prev_r.applied_action

    # Measure multi-step prediction trajectory leading up to slew event.
    window_4x9 = [recs[k].observation_state for k in range(max(0, slew_idx - 3), slew_idx + 1)]
    teacher_delta = [
        t_row["teacher_action"][0] - t_prev["teacher_action"][0],
        t_row["teacher_action"][1] - t_prev["teacher_action"][1],
    ]
    bc_delta = [
        pred_bc[0] - prev_r.applied_action[0],
        pred_bc[1] - prev_r.applied_action[1],
    ]
    prev_bc_step_delta = (
        [
            prev_r.applied_action[0] - recs[slew_idx - 2].applied_action[0],
            prev_r.applied_action[1] - recs[slew_idx - 2].applied_action[1],
        ]
        if slew_idx >= 2
        else [0.0, 0.0]
    )
    vio_idx = 0 if abs(bc_delta[0]) >= abs(bc_delta[1]) else 1
    reversed_from_prev_step = (
        bc_delta[vio_idx] * prev_bc_step_delta[vio_idx] < 0.0
    )
    opposite_teacher_dir = bc_delta[vio_idx] * teacher_delta[vio_idx] < 0.0

    qd_hist = np.asarray([row[2:4] for row in window_4x9], dtype=np.float64)
    qd_step_jumps = np.abs(np.diff(qd_hist, axis=0))

    # Measure finite-difference local velocity sensitivity around the observed window:
    # hold q, qdes, ee fixed and replace qd[:3] -> smooth mean vs actual oscillatory qd.
    v2_mlp = _PureMLPModel(v2_cfg.checkpoint_path, v2_cfg.norm_stats_path or V2_STATS_PATH)
    smooth_win = np.asarray(window_4x9, dtype=np.float32).copy()
    smooth_win[:, 2] = t_row["qd_des"][0]
    smooth_win[:, 3] = t_row["qd_des"][1]
    pred_at_smooth_qd = v2_mlp.predict(smooth_win).tolist()

    return {
        "source": source_tag,
        "episode_index": episode_index,
        "seed": seed,
        "category": category,
        "sim_time": round(float(r.sim_time), 4),
        "violating_joint": JOINT_NAMES[vio_idx],
        "observation_history_4x9": [[round(v, 5) for v in row] for row in window_4x9],
        "desired_joint_positions": [round(v, 5) for v in t_row["q_des"]],
        "desired_joint_velocities": [round(v, 5) for v in t_row["qd_des"]],
        "actual_joint_positions": [round(v, 5) for v in t_row["q"]],
        "actual_joint_velocities": [round(v, 5) for v in t_row["qd"]],
        "teacher_action": [round(v, 5) for v in t_row["teacher_action"]],
        "prev_teacher_action": [round(v, 5) for v in t_prev["teacher_action"]],
        "bc_predicted_action": [round(float(v), 5) for v in pred_bc],
        "prev_predicted_action": [round(float(v), 5) for v in prev_pred],
        "teacher_delta": [round(v, 5) for v in teacher_delta],
        "bc_delta": [round(v, 5) for v in bc_delta],
        "prev_bc_step_delta": [round(float(v), 5) for v in prev_bc_step_delta],
        "max_abs_bc_delta": round(float(max(abs(bc_delta[0]), abs(bc_delta[1]))), 5),
        "max_abs_teacher_delta": round(float(max(abs(teacher_delta[0]), abs(teacher_delta[1]))), 5),
        "reversed_vs_prev_bc_step": bool(reversed_from_prev_step),
        "opposite_teacher_direction": bool(opposite_teacher_dir),
        "max_intra_window_qd_step_rad_s": round(float(np.max(qd_step_jumps)), 4),
        "pred_with_smooth_qd_des": [round(float(v), 5) for v in pred_at_smooth_qd],
        "pred_shift_due_to_qd_oscillation": round(
            float(
                max(
                    abs(pred_bc[0] - pred_at_smooth_qd[0]),
                    abs(pred_bc[1] - pred_at_smooth_qd[1]),
                )
            ),
            5,
        ),
    }


def analyze_all_30_slew_events(
    *,
    v2_ckpt: str | Path = V2_CKPT_PATH,
    v2_stats: str | Path = V2_STATS_PATH,
) -> dict[str, Any]:
    """Perform full Step 1 forensic analysis on all 30 M10C+M10D slew events."""
    v2_cfg = BCControlConfig(checkpoint_path=v2_ckpt, norm_stats_path=v2_stats)
    events: list[dict[str, Any]] = []

    m10c_specs = [s for s in build_shadow_scenarios("traces_eval") if not s.is_disturbance_scenario]
    for s in m10c_specs:
        ev = _replay_slew_event_with_teacher(
            s.controller,
            s.initial_qpos,
            s.corrective_blend_duration_s,
            s.duration_s,
            s.disturbances,
            v2_cfg,
            source_tag="M10C",
            episode_index=s.episode_index,
            seed=5000 + s.episode_index,
            category=s.category,
        )
        if ev is not None:
            events.append(ev)

    m10d_specs = build_independent_test_scenarios(Path("."))
    for s in m10d_specs:
        ev = _replay_slew_event_with_teacher(
            s.controller,
            s.initial_qpos,
            s.corrective_blend_duration_s,
            s.duration_s,
            s.disturbances,
            v2_cfg,
            source_tag="M10D",
            episode_index=s.episode_index,
            seed=s.seed,
            category=s.category,
        )
        if ev is not None:
            events.append(ev)

    n = len(events)
    if n == 0:
        raise RuntimeError("No slew events reproduced for analysis.")

    bc_d = np.array([e["max_abs_bc_delta"] for e in events], dtype=np.float64)
    th_d = np.array([e["max_abs_teacher_delta"] for e in events], dtype=np.float64)
    qd_j = np.array([e["max_intra_window_qd_step_rad_s"] for e in events], dtype=np.float64)
    qd_sens = np.array([e["pred_shift_due_to_qd_oscillation"] for e in events], dtype=np.float64)

    return {
        "total_slew_events": n,
        "m10c_count": sum(1 for e in events if e["source"] == "M10C"),
        "m10d_count": sum(1 for e in events if e["source"] == "M10D"),
        "reversed_vs_prev_bc_step_count": sum(1 for e in events if e["reversed_vs_prev_bc_step"]),
        "opposite_teacher_direction_count": sum(1 for e in events if e["opposite_teacher_direction"]),
        "bc_delta_mean": round(float(np.mean(bc_d)), 5),
        "bc_delta_max": round(float(np.max(bc_d)), 5),
        "teacher_delta_mean": round(float(np.mean(th_d)), 5),
        "teacher_delta_max": round(float(np.max(th_d)), 5),
        "ratio_bc_over_teacher_delta_mean": round(float(np.mean(bc_d / np.maximum(1e-6, th_d))), 2),
        "intra_window_qd_jump_mean_rad_s": round(float(np.mean(qd_j)), 4),
        "intra_window_qd_jump_max_rad_s": round(float(np.max(qd_j)), 4),
        "pred_shift_if_qd_smoothed_mean_rad": round(float(np.mean(qd_sens)), 5),
        "pred_shift_if_qd_smoothed_max_rad": round(float(np.max(qd_sens)), 5),
        "events": events,
    }


def _compute_delta_stats(actions: np.ndarray, *, rev_eps: float = 0.005) -> dict[str, Any]:
    """Calculate Mean, P95, P99, Max action delta and command reversal rate per sequence."""
    deltas = np.diff(actions, axis=0)  # (T-1, 2)
    abs_d = np.abs(deltas).reshape(-1)
    # Direction reversal: consecutive non-trivial deltas with opposite signs.
    reversals = 0
    opportunities = 0
    if len(deltas) >= 2:
        for j in range(2):
            d_j = deltas[:, j]
            prev = d_j[:-1]
            curr = d_j[1:]
            significant = (np.abs(prev) > rev_eps) & (np.abs(curr) > rev_eps)
            opportunities += int(np.sum(significant))
            reversals += int(np.sum(significant & ((prev * curr) < 0.0)))

    return {
        "delta_samples": int(len(deltas)),
        "mean_abs_delta_rad": float(np.mean(abs_d)),
        "p95_abs_delta_rad": float(np.percentile(abs_d, 95)),
        "p99_abs_delta_rad": float(np.percentile(abs_d, 99)),
        "max_abs_delta_rad": float(np.max(abs_d)),
        "deltas_gt_0_15_count": int(np.sum(np.max(np.abs(deltas), axis=1) > 0.15)),
        "deltas_gt_0_25_count": int(np.sum(np.max(np.abs(deltas), axis=1) > 0.25)),
        "reversals_count": reversals,
        "reversal_rate_among_active": float(reversals / max(1, opportunities)),
        "reversal_rate_per_step": float(reversals / max(1, 2 * max(0, len(deltas) - 1))),
    }


def verify_desired_velocity_exactness() -> dict[str, Any]:
    """Step 2: verify target_velocity_at(t) equals exact feedforward qd_des in apply()."""
    cases = [
        ("nominal", SineWaveController(), None, 0.0),
        (
            "corrective_blend",
            SineWaveController(
                shoulder_center=0.1,
                shoulder_amplitude=0.60,
                shoulder_freq_hz=0.42,
                elbow_center=-0.5,
                elbow_amplitude=0.55,
                elbow_freq_hz=0.50,
            ),
            (0.95, -1.25),
            1.2,
        ),
    ]
    max_reconstruction_err = 0.0
    max_fd_lag_err = 0.0
    qd_des_abs_max = 0.0
    steps = 0

    for _lbl, ctrl, init_qpos, blend_s in cases:
        model, data = compile_arm_model(reset_to_home=True, initial_qpos=init_qpos)
        if blend_s > 0.0:
            ctrl.begin_blend_from(
                {n: float(data.joint(n).qpos[0]) for n in JOINT_NAMES},
                sim_time=0.0,
                blend_duration_s=blend_s,
            )
        prev_qdes: list[float] | None = None
        for step in range(400):
            sim_t = float(data.time)
            q_des_t = ctrl.target_at(sim_t)
            qd_des_t = ctrl.target_velocity_at(sim_t)
            qd_des_abs_max = max(
                qd_des_abs_max, abs(qd_des_t.shoulder_rad), abs(qd_des_t.elbow_rad)
            )
            ctrl.apply(data, model=model)
            # Reconstruct exact formula from target_at + target_velocity_at + qfrc_bias.
            for jn, an, qd, qdd in (
                ("shoulder", "shoulder_servo", q_des_t.shoulder_rad, qd_des_t.shoulder_rad),
                ("elbow", "elbow_servo", q_des_t.elbow_rad, qd_des_t.elbow_rad),
            ):
                am, jm = model.actuator(an), model.joint(jn)
                kp = float(am.gainprm[0])
                kv = max(0.0, -float(am.biasprm[2]))
                damp = float(jm.damping[0])
                recon = qd + ((kv + damp) * qdd + float(data.joint(jn).qfrc_bias[0])) / kp
                lo, hi = float(am.ctrlrange[0]), float(am.ctrlrange[1])
                recon = max(lo, min(hi, recon))
                actual = float(data.actuator(an).ctrl[0])
                max_reconstruction_err = max(max_reconstruction_err, abs(recon - actual))

            if step % 10 == 0:
                qdes_now = [q_des_t.shoulder_rad, q_des_t.elbow_rad]
                if prev_qdes is not None:
                    fd_vel = [
                        (qdes_now[0] - prev_qdes[0]) / 0.02,
                        (qdes_now[1] - prev_qdes[1]) / 0.02,
                    ]
                    max_fd_lag_err = max(
                        max_fd_lag_err,
                        abs(fd_vel[0] - qd_des_t.shoulder_rad),
                        abs(fd_vel[1] - qd_des_t.elbow_rad),
                    )
                prev_qdes = qdes_now
            mujoco.mj_step(model, data)
            steps += 1

    return {
        "exact_match_max_err_rad": float(max_reconstruction_err),
        "backward_fd_50hz_lag_err_max_rad_s": float(max_fd_lag_err),
        "max_qd_des_observed_rad_s": float(qd_des_abs_max),
        "proposed_11d_schema": list(ELEVEN_D_SCHEMA_NAMES),
        "steps_verified": steps,
    }


def run_temporal_consistency_and_shadow_smoothing_study(
    *,
    orig_ckpt: str | Path = DEFAULT_CHECKPOINT_PATH,
    orig_stats: str | Path = DEFAULT_NORM_STATS_PATH,
    v2_ckpt: str | Path = V2_CKPT_PATH,
    v2_stats: str | Path = V2_STATS_PATH,
) -> dict[str, Any]:
    """Steps 3 & 5: Compare action deltas + test shadow-only smoothing on unseen & eval runs."""
    all_specs: list[Any] = [
        s for s in build_independent_test_scenarios(Path(".")) if not s.is_disturbance_scenario
    ]
    eval_gen = [
        s for s in build_shadow_scenarios("traces_eval") if s.category == "eval_generalization"
    ]
    scenarios = all_specs + eval_gen

    per_ep_teacher: list[np.ndarray] = []
    per_ep_orig: list[np.ndarray] = []
    per_ep_v2: list[np.ndarray] = []

    # Candidate shadow smoothers (applied strictly in shadow mode; MuJoCo data.ctrl untouched):
    # - Raw V2 (alpha=1.0)
    # - EMA alpha=0.70, 0.50, 0.35
    # - Dual-mode: Rate-clamped shadow filter (+/- 0.12 rad per 20 ms) + EMA alpha=0.60
    smoothers_cfg = ("v2_raw", "ema_0.70", "ema_0.50", "ema_0.35", "slew_clip_0.12", "ema_0.60_clip_0.15")
    smooth_preds: dict[str, list[np.ndarray]] = {k: [] for k in smoothers_cfg}
    smooth_latencies_ms: list[float] = []

    v2_mlp = _PureMLPModel(v2_ckpt, v2_stats)

    for idx, spec in enumerate(scenarios):
        ctrl = _clone_controller(spec.controller)
        sh_orig = ShadowPolicyRunner(checkpoint_path=orig_ckpt, norm_stats_path=orig_stats)
        sh_orig.reset_episode(episode_index=idx, scenario_category=spec.category)
        sh_v2 = ShadowPolicyRunner(checkpoint_path=v2_ckpt, norm_stats_path=v2_stats)
        sh_v2.reset_episode(episode_index=idx, scenario_category=spec.category)

        # Dual shadow runner trick: run teacher simulation with sh_v2, then evaluate sh_orig on exact frames
        run_simulation(
            SimulationConfig(
                show_viewer=False,
                duration_s=spec.duration_s,
                monitor_hz=50.0,
                realtime=False,
                verbose=False,
                enable_divergence_monitor=True,
                enable_recovery_manager=True,
                enable_trace_recording=False,
                episode_index=idx,
                initial_qpos=spec.initial_qpos,
                corrective_blend_duration_s=spec.corrective_blend_duration_s,
                episode_category=spec.category,
                enable_shadow_eval=False,
                enable_bc_control=False,
            ),
            controller=ctrl,
            shadow_evaluator=sh_v2,
        )

        recs_v2 = sh_v2.get_records()
        # Run exact same observation stream through Original BC shadow runner for apples-to-apples delta comparison.
        for r in recs_v2:
            sh_orig.observe_and_predict(
                sim_time=r.sim_time,
                observation_state=r.observation_state,
                teacher_action=r.teacher_action,
                divergence_state=r.divergence_state,
                recovery_state=r.recovery_state,
            )
        recs_orig = sh_orig.get_records()

        t_arr = np.asarray([r.teacher_action for r in recs_v2], dtype=np.float64)
        o_arr = np.asarray([r.predicted_bc_action for r in recs_orig], dtype=np.float64)
        v_arr = np.asarray([r.predicted_bc_action for r in recs_v2], dtype=np.float64)
        per_ep_teacher.append(t_arr)
        per_ep_orig.append(o_arr)
        per_ep_v2.append(v_arr)

        # Step 5: Shadow-only candidate smoothing filters over V2 raw stream.
        prev: dict[str, np.ndarray] = {k: v_arr[0].copy() for k in smoothers_cfg}
        ep_out: dict[str, list[np.ndarray]] = {k: [] for k in smoothers_cfg}
        for step_k, raw in enumerate(v_arr):
            t0 = time.perf_counter()
            for name in smoothers_cfg:
                if step_k == 0:
                    val = raw.copy()
                elif name == "v2_raw":
                    val = raw.copy()
                elif name.startswith("ema_") and "clip" not in name:
                    alpha = float(name.split("_")[1])
                    val = alpha * raw + (1.0 - alpha) * prev[name]
                elif name == "slew_clip_0.12":
                    delta = np.clip(raw - prev[name], -0.12, 0.12)
                    val = prev[name] + delta
                else:  # ema_0.60_clip_0.15
                    ema_v = 0.60 * raw + 0.40 * prev[name]
                    val = prev[name] + np.clip(ema_v - prev[name], -0.15, 0.15)
                prev[name] = val
                ep_out[name].append(val.copy())
            smooth_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for name in smoothers_cfg:
            smooth_preds[name].append(np.stack(ep_out[name], axis=0))

    # Aggregate temporal consistency metrics by pooling delta vectors cleanly within each episode.
    def _aggregate_action_stream(ep_arrays: list[np.ndarray]) -> dict[str, Any]:
        ep_stats = [_compute_delta_stats(a) for a in ep_arrays]
        all_deltas = np.concatenate([np.diff(a, axis=0) for a in ep_arrays], axis=0)
        flat = np.abs(all_deltas).reshape(-1)
        tot_rev = sum(s["reversals_count"] for s in ep_stats)
        tot_steps = sum(max(0, 2 * (s["delta_samples"] - 1)) for s in ep_stats)
        return {
            "episodes": len(ep_arrays),
            "delta_samples": int(len(all_deltas)),
            "mean_abs_delta_rad": round(float(np.mean(flat)), 6),
            "p95_abs_delta_rad": round(float(np.percentile(flat, 95)), 6),
            "p99_abs_delta_rad": round(float(np.percentile(flat, 99)), 6),
            "max_abs_delta_rad": round(float(np.max(flat)), 6),
            "deltas_gt_0_15_count": int(sum(s["deltas_gt_0_15_count"] for s in ep_stats)),
            "deltas_gt_0_25_count": int(sum(s["deltas_gt_0_25_count"] for s in ep_stats)),
            "total_reversals": int(tot_rev),
            "reversal_rate_per_step": round(float(tot_rev / max(1, tot_steps)), 5),
        }

    # Also measure local Jacobian/sensitivity amplification of V2 vs Orig MLP to 0.5 rad/s qd perturbation.
    orig_mlp = _PureMLPModel(orig_ckpt, orig_stats)
    sens_orig: list[float] = []
    sens_v2: list[float] = []
    rng = np.random.default_rng(77)
    base_state = np.array([0.35, -0.70, 0.5, -0.8, 0.35, -0.70, 0.05, 0.0, 1.38], dtype=np.float32)
    base_win = np.tile(base_state, (4, 1))
    pert = np.zeros((4, 9), dtype=np.float32)
    pert[3, 2:4] = np.array([0.5, -0.5], dtype=np.float32)  # sudden 0.5 rad/s spike on latest frame
    for _ in range(50):
        st = base_state.copy()
        st[0:2] = rng.uniform(-1.0, 1.0, size=2)
        st[2:4] = rng.uniform(-2.0, 2.0, size=2)
        st[4:6] = st[0:2]
        w = np.tile(st, (4, 1))
        d_o = np.linalg.norm(orig_mlp.predict(w + pert) - orig_mlp.predict(w)) / np.linalg.norm(pert[3, 2:4])
        d_v = np.linalg.norm(v2_mlp.predict(w + pert) - v2_mlp.predict(w)) / np.linalg.norm(pert[3, 2:4])
        sens_orig.append(float(d_o))
        sens_v2.append(float(d_v))

    # Compare shadow smoothing filters against teacher ground truth across all scenarios.
    teacher_concat = np.concatenate(per_ep_teacher, axis=0)
    shadow_results: dict[str, Any] = {}
    for name in smoothers_cfg:
        pred_concat = np.concatenate(smooth_preds[name], axis=0)
        err = np.abs(pred_concat - teacher_concat)
        d_stats = _aggregate_action_stream(smooth_preds[name])
        shadow_results[name] = {
            "mae_rad": round(float(np.mean(err)), 6),
            "rmse_rad": round(float(np.sqrt(np.mean(np.square(err)))), 6),
            "p95_err_rad": round(float(np.percentile(err.reshape(-1), 95)), 6),
            "max_err_rad": round(float(np.max(err)), 6),
            **d_stats,
        }

    return {
        "step3_temporal_consistency": {
            "teacher": _aggregate_action_stream(per_ep_teacher),
            "original_bc": _aggregate_action_stream(per_ep_orig),
            "dagger_bc_v2": _aggregate_action_stream(per_ep_v2),
            "qd_spike_amplification_gain": {
                "original_bc_mean": round(float(np.mean(sens_orig)), 4),
                "original_bc_max": round(float(np.max(sens_orig)), 4),
                "dagger_bc_v2_mean": round(float(np.mean(sens_v2)), 4),
                "dagger_bc_v2_max": round(float(np.max(sens_v2)), 4),
            },
        },
        "step5_shadow_smoothing": {
            "filter_overhead_mean_ms": round(float(np.mean(smooth_latencies_ms)), 5),
            "candidates": shadow_results,
        },
    }


def run_policy_stability_study(
    *,
    output_json: Path = DEFAULT_STABILITY_JSON,
    orig_ckpt: Path = DEFAULT_CHECKPOINT_PATH,
    orig_stats: Path = DEFAULT_NORM_STATS_PATH,
    v2_ckpt: Path = V2_CKPT_PATH,
    v2_stats: Path = V2_STATS_PATH,
) -> dict[str, Any]:
    """Execute complete Milestone 10E Steps 1-5 empirical analysis and serialize JSON."""
    slew_res = analyze_all_30_slew_events(v2_ckpt=v2_ckpt, v2_stats=v2_stats)
    qd_res = verify_desired_velocity_exactness()
    consistency_res = run_temporal_consistency_and_shadow_smoothing_study(
        orig_ckpt=orig_ckpt,
        orig_stats=orig_stats,
        v2_ckpt=v2_ckpt,
        v2_stats=v2_stats,
    )

    report = {
        "study": "Milestone 10E DAgger BC v2 Policy Stability Investigation",
        "step1_slew_oscillation_analysis": slew_res,
        "step2_desired_velocity_verification": qd_res,
        **consistency_res,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
