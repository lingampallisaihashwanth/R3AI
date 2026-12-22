"""Milestone 10D independent robustness, slew-fallback forensics, and safety validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.monitor import StateMonitor
from r3ai.robot import JOINT_LIMIT_RAD, compile_arm_model
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH, load_shadow_weights_and_stats
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import load_trace_metadata
from run_bc_closed_loop_experiment import _clone_controller, _compute_reference_trajectory
from run_shadow_eval import build_shadow_scenarios
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

V2_CKPT_PATH = Path("artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt")
V2_STATS_PATH = Path("artifacts/bc_dagger_v2/normalization_stats.json")
DEFAULT_ROBUSTNESS_JSON = Path("artifacts/bc_dagger_v2/robustness_validation.json")


@dataclass(frozen=True)
class IndependentScenarioSpec:
    """Fresh, seed-isolated closed-loop scenario spec for Milestone 10D."""

    episode_index: int
    seed: int
    category: str
    controller: SineWaveController
    initial_qpos: tuple[float, float] | None
    duration_s: float
    corrective_blend_duration_s: float = 0.0
    disturbances: tuple[DisturbanceConfig, ...] = ()
    is_disturbance_scenario: bool = False


def collect_existing_seeds(project_root: Path = Path(".")) -> set[int]:
    """Collect every seed present in traces/, traces_eval/, traces_bc_agg/, and prior benchmarks."""
    used: set[int] = set()
    for folder in ("traces", "traces_eval", "traces_bc_agg"):
        p_dir = project_root / folder
        if p_dir.exists():
            for mp in p_dir.glob("episode_*.meta.json"):
                seed_val = load_trace_metadata(mp).get("seed")
                if seed_val is not None:
                    used.add(int(seed_val))
    # Also exclude Milestone 9C/10A/10B internal benchmark seed blocks.
    used.update(range(5100, 5400))
    used.update(range(10000, 10400))
    return used


def _sample_controller(
    rng: np.random.Generator,
    *,
    amp_range: tuple[float, float] = (0.35, 0.85),
    freq_range: tuple[float, float] = (0.25, 0.62),
    center_range: tuple[float, float] = (-0.70, 0.70),
    random_phase: bool = True,
) -> SineWaveController:
    c0 = float(rng.uniform(*center_range))
    a0 = float(min(rng.uniform(*amp_range), JOINT_LIMIT_RAD - 0.15 - abs(c0)))
    c1 = float(rng.uniform(-1.00, 0.40))
    a1 = float(min(rng.uniform(*amp_range), JOINT_LIMIT_RAD - 0.15 - abs(c1)))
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


def build_independent_test_scenarios(project_root: Path = Path(".")) -> list[IndependentScenarioSpec]:
    """Generate 20 fresh unseen scenarios (seeds 30000..30502) disjoint from all datasets."""
    forbidden_seeds = collect_existing_seeds(project_root)
    scenarios: list[IndependentScenarioSpec] = []
    ep_idx = 0

    def _add(spec: IndependentScenarioSpec) -> None:
        if spec.seed in forbidden_seeds:
            raise RuntimeError(f"Seed collision detected with existing datasets: {spec.seed}")
        scenarios.append(spec)

    # 1. Nominal tracking (2 episodes, seeds 30000..30001).
    nominal_configs = [
        (30000, dict(shoulder_center=0.20, shoulder_amplitude=0.65, shoulder_freq_hz=0.32, shoulder_phase_rad=0.25 * math.pi, elbow_center=-0.60, elbow_amplitude=0.55, elbow_freq_hz=0.48, elbow_phase_rad=-math.pi / 6.0)),
        (30001, dict(shoulder_center=-0.20, shoulder_amplitude=0.60, shoulder_freq_hz=0.36, shoulder_phase_rad=-math.pi / 3.0, elbow_center=-0.50, elbow_amplitude=0.58, elbow_freq_hz=0.42, elbow_phase_rad=0.20 * math.pi)),
    ]
    for seed, kw in nominal_configs:
        ctrl = SineWaveController(**kw, enable_feedforward=True)
        t0 = ctrl.target_at(0.0)
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="nominal",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=5.0,
            )
        )
        ep_idx += 1

    # 2. Multi-start (4 episodes, seeds 30100..30103).
    for idx in range(4):
        seed = 30100 + idx
        rng = np.random.default_rng(seed)
        ctrl = SineWaveController(
            shoulder_center=float(rng.uniform(-0.45, 0.45)),
            shoulder_amplitude=float(rng.uniform(0.35, 0.68)),
            shoulder_freq_hz=float(rng.uniform(0.28, 0.50)),
            shoulder_phase_rad=0.5 * math.pi,
            elbow_center=float(rng.uniform(-1.05, -0.30)),
            elbow_amplitude=float(rng.uniform(0.35, 0.62)),
            elbow_freq_hz=float(rng.uniform(0.32, 0.54)),
            elbow_phase_rad=0.5 * math.pi,
            enable_feedforward=True,
        )
        t0 = ctrl.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.uniform(-0.24, 0.24), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.uniform(-0.24, 0.24), -2.0, 2.0)),
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="multi_start",
                controller=ctrl,
                initial_qpos=q0,
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 3. Varied trajectories (4 episodes, seeds 30200..30203).
    for idx in range(4):
        seed = 30200 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng)
        t0 = ctrl.target_at(0.0)
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="varied_trajectory",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 4. Corrective movement (4 episodes, seeds 30300..30303).
    for idx in range(4):
        seed = 30300 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng, amp_range=(0.35, 0.68))
        t0 = ctrl.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.80), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.80), -2.0, 2.0)),
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="corrective_movement",
                controller=ctrl,
                initial_qpos=q0,
                duration_s=4.8,
                corrective_blend_duration_s=1.2,
            )
        )
        ep_idx += 1

    # 5. Small disturbances (3 episodes, seeds 30400..30402).
    for idx in range(3):
        seed = 30400 + idx
        rng = np.random.default_rng(seed)
        ctrl = SineWaveController(
            shoulder_center=float(rng.uniform(-0.25, 0.35)),
            shoulder_amplitude=float(rng.uniform(0.45, 0.72)),
            shoulder_freq_hz=float(rng.uniform(0.30, 0.44)),
            elbow_center=float(rng.uniform(-0.80, -0.40)),
            elbow_amplitude=float(rng.uniform(0.45, 0.62)),
            elbow_freq_hz=float(rng.uniform(0.40, 0.54)),
            enable_feedforward=True,
        )
        t0 = ctrl.target_at(0.0)
        joint = "shoulder" if idx % 2 == 0 else "elbow"
        sign = 1.0 if idx != 1 else -1.0
        dist = DisturbanceConfig(
            joint_name=joint,
            start_time_s=float(rng.uniform(0.24, 0.42)),
            duration_s=float(rng.uniform(0.28, 0.36)),
            torque_nm=float(sign * rng.uniform(18.0, 24.0)),
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="small_disturbance",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.5,
                disturbances=(dist,),
                is_disturbance_scenario=True,
            )
        )
        ep_idx += 1

    # 6. Large disturbances triggering SAFE_HOLD (3 episodes, seeds 30500..30502).
    for idx in range(3):
        seed = 30500 + idx
        rng = np.random.default_rng(seed)
        ctrl = SineWaveController(
            shoulder_center=float(rng.uniform(-0.25, 0.35)),
            shoulder_amplitude=float(rng.uniform(0.45, 0.72)),
            shoulder_freq_hz=float(rng.uniform(0.30, 0.44)),
            elbow_center=float(rng.uniform(-0.80, -0.40)),
            elbow_amplitude=float(rng.uniform(0.45, 0.62)),
            elbow_freq_hz=float(rng.uniform(0.40, 0.54)),
            enable_feedforward=True,
        )
        t0 = ctrl.target_at(0.0)
        joint = "shoulder" if idx < 2 else "elbow"
        sign = 1.0 if idx != 1 else -1.0
        dist = DisturbanceConfig(
            joint_name=joint,
            start_time_s=float(rng.uniform(0.18, 0.32)),
            duration_s=float(rng.uniform(0.35, 0.45)),
            torque_nm=float(sign * rng.uniform(48.0, 60.0)),
        )
        _add(
            IndependentScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="large_disturbance",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=5.0,
                disturbances=(dist,),
                is_disturbance_scenario=True,
            )
        )
        ep_idx += 1

    return scenarios


def _run_episode(
    spec: IndependentScenarioSpec,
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
        seed=spec.seed,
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
    ee_err = np.linalg.norm(ee_actual - ee_des, axis=1)

    div_hist = div_mon.get_history()
    div_sum = div_mon.summary()
    rec_sum = rec_mon.summary()
    warning_steps = sum(1 for r in div_hist if r.state == DivergenceState.WARNING)
    critical_steps = sum(1 for r in div_hist if r.state == DivergenceState.CRITICAL)

    finite_ok = bool(np.all(np.isfinite(q_actual)) and np.all(np.isfinite(qd_actual)))
    within_limits = bool(np.max(np.abs(q_actual)) <= JOINT_LIMIT_RAD + 0.15)

    out: dict[str, Any] = {
        "episode_index": spec.episode_index,
        "seed": spec.seed,
        "category": spec.category,
        "is_disturbance": spec.is_disturbance_scenario,
        "duration_s": spec.duration_s,
        "num_samples_50hz": len(states),
        "joint_mae_rad": float(np.mean(q_err)),
        "joint_rmse_rad": float(np.sqrt(np.mean(np.square(q_err)))),
        "joint_p95_rad": float(np.percentile(q_err.reshape(-1), 95)),
        "joint_p99_rad": float(np.percentile(q_err.reshape(-1), 99)),
        "joint_max_err_rad": float(np.max(q_err)),
        "ee_mae_m": float(np.mean(ee_err)),
        "ee_max_m": float(np.max(ee_err)),
        "divergence_events": int(div_sum.event_count),
        "warning_steps": int(warning_steps),
        "critical_steps": int(critical_steps),
        "recovery_safe_hold_entries": int(rec_sum.safe_hold_entries),
        "recovery_completions": int(rec_sum.recovery_completions),
        "stable_and_bounded": bool(finite_ok and within_limits),
        "_q_err": q_err,
        "_ee_err": ee_err,
    }

    if bc_ctrl is not None:
        bc_sum = bc_ctrl.summary()
        recs = bc_ctrl.get_records()
        writer_counts = bc_ctrl.get_writer_counts()
        # Verify zero BC actuation during non-NORMAL recovery states.
        unsafe_rec_writes = sum(
            1
            for r in recs
            if r.recovery_state != "NORMAL" and r.active_writer != "recovery_manager"
        )
        invalid_applied = any(
            not all(math.isfinite(v) and abs(v) <= JOINT_LIMIT_RAD + 1e-6 for v in r.applied_action)
            for r in recs
        )
        fb_ev = next((ev for ev in bc_ctrl.get_events() if ev.event_type == "FALLBACK"), None)
        out["bc"] = {
            **asdict(bc_sum),
            "bc_control_duration_s": float(bc_sum.bc_enabled_steps) * 0.002,
            "writer_counts": writer_counts,
            "first_fallback_time_s": float(fb_ev.sim_time) if fb_ev is not None else None,
            "fallback_reasons": [ev.reason for ev in bc_ctrl.get_events() if ev.event_type == "FALLBACK"],
            "unsafe_recovery_writes": int(unsafe_rec_writes),
            "invalid_applied_actions": bool(invalid_applied),
            "_latencies_ms": [float(r.inference_latency_ms) for r in recs if r.inference_latency_ms is not None],
            "_records": recs,
            "_events": bc_ctrl.get_events(),
        }
    return out


def _aggregate_subset(episodes: list[dict[str, Any]], *, is_bc: bool) -> dict[str, Any]:
    q_all = np.concatenate([ep["_q_err"] for ep in episodes], axis=0)
    ee_all = np.concatenate([ep["_ee_err"] for ep in episodes], axis=0)
    flat_q = q_all.reshape(-1)
    agg: dict[str, Any] = {
        "episodes": len(episodes),
        "samples_50hz": int(sum(ep["num_samples_50hz"] for ep in episodes)),
        "joint_mae_rad": float(np.mean(q_all)),
        "joint_rmse_rad": float(np.sqrt(np.mean(np.square(q_all)))),
        "joint_p95_rad": float(np.percentile(flat_q, 95)),
        "joint_p99_rad": float(np.percentile(flat_q, 99)),
        "joint_max_err_rad": float(np.max(q_all)),
        "ee_mae_m": float(np.mean(ee_all)),
        "ee_max_m": float(np.max(ee_all)),
        "warning_events": int(sum(ep["divergence_events"] for ep in episodes)),
        "warning_steps": int(sum(ep["warning_steps"] for ep in episodes)),
        "critical_steps": int(sum(ep["critical_steps"] for ep in episodes)),
        "safe_hold_entries": int(sum(ep["recovery_safe_hold_entries"] for ep in episodes)),
        "recovery_completions": int(sum(ep["recovery_completions"] for ep in episodes)),
        "all_stable_and_bounded": bool(all(ep["stable_and_bounded"] for ep in episodes)),
    }
    if is_bc:
        lats = [lat for ep in episodes for lat in ep["bc"]["_latencies_ms"]]
        fb_reasons: dict[str, int] = {}
        for ep in episodes:
            for r in ep["bc"]["fallback_reasons"]:
                fb_reasons[r] = fb_reasons.get(r, 0) + 1
        agg["bc_control"] = {
            "bc_steps": int(sum(ep["bc"]["bc_enabled_steps"] for ep in episodes)),
            "teacher_steps": int(sum(ep["bc"]["teacher_steps"] for ep in episodes)),
            "recovery_steps": int(sum(ep["bc"]["recovery_steps"] for ep in episodes)),
            "bc_control_duration_s": float(sum(ep["bc"]["bc_control_duration_s"] for ep in episodes)),
            "fallback_count": int(sum(ep["bc"]["fallback_count"] for ep in episodes)),
            "fallback_reasons": fb_reasons,
            "saturation_count": int(sum(ep["bc"]["saturation_count"] for ep in episodes)),
            "unsafe_recovery_writes": int(sum(ep["bc"]["unsafe_recovery_writes"] for ep in episodes)),
            "invalid_applied_actions": bool(any(ep["bc"]["invalid_applied_actions"] for ep in episodes)),
            "latency_mean_ms": float(np.mean(lats)) if lats else 0.0,
            "latency_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
            "latency_max_ms": float(np.max(lats)) if lats else 0.0,
        }
    return agg


def analyze_slew_fallbacks(
    bc_episodes: list[dict[str, Any]],
    *,
    norm_stats_path: str | Path = V2_STATS_PATH,
) -> list[dict[str, Any]]:
    """Extract forensic telemetry for every SLEW_LIMIT_EXCEEDED fallback in a run list."""
    _, stats, _ = load_shadow_weights_and_stats(V2_CKPT_PATH, norm_stats_path)
    out: list[dict[str, Any]] = []
    for ep in bc_episodes:
        bc_data = ep.get("bc")
        if not bc_data:
            continue
        recs = bc_data["_records"]
        for idx, rec in enumerate(recs):
            if rec.fallback_reason != "SLEW_LIMIT_EXCEEDED":
                continue
            prev_rec = recs[idx - 1]
            hist_rows = [recs[k].observation_state for k in range(max(0, idx - 3), idx + 1)]
            obs_arr = np.asarray(rec.observation_state, dtype=np.float64)
            abs_z = np.abs((obs_arr - stats.state_mean) / stats.state_std)
            pred = rec.predicted_bc_action or [0.0, 0.0]
            prev = prev_rec.applied_action
            delta = [float(pred[0] - prev[0]), float(pred[1] - prev[1])]
            abs_d = [abs(delta[0]), abs(delta[1])]
            out.append(
                {
                    "episode_index": ep["episode_index"],
                    "seed": ep.get("seed"),
                    "category": ep["category"],
                    "sim_time": round(float(rec.sim_time), 4),
                    "frame_50hz_idx": idx,
                    "warmup_complete": rec.warmup_complete,
                    "divergence_state": rec.divergence_state,
                    "recovery_state": rec.recovery_state,
                    "prev_applied_command": [round(float(v), 5) for v in prev],
                    "new_predicted_command": [round(float(v), 5) for v in pred],
                    "command_delta": [round(v, 5) for v in delta],
                    "max_abs_command_delta": round(max(abs_d), 5),
                    "violating_joint": "shoulder" if abs_d[0] >= abs_d[1] else "elbow",
                    "fallback_action": [round(float(v), 5) for v in rec.applied_action],
                    "fallback_delta": [
                        round(float(rec.applied_action[0] - prev[0]), 5),
                        round(float(rec.applied_action[1] - prev[1]), 5),
                    ],
                    "max_abs_z": round(float(np.max(abs_z)), 4),
                    "q_err_history_4": [
                        round(max(abs(h[0] - h[4]), abs(h[1] - h[5])), 5) for h in hist_rows
                    ],
                    "qd_history_4": [[round(h[2], 3), round(h[3], 3)] for h in hist_rows],
                    "observation_history_4x9": [[round(x, 5) for x in h] for h in hist_rows],
                }
            )
    return out


def run_longer_duration_validation(
    *,
    orig_ckpt: str | Path = DEFAULT_CHECKPOINT_PATH,
    orig_stats: str | Path = DEFAULT_NORM_STATS_PATH,
    v2_ckpt: str | Path = V2_CKPT_PATH,
    v2_stats: str | Path = V2_STATS_PATH,
    duration_s: float = 15.0,
) -> dict[str, Any]:
    """Run extended 15s nominal simulations across 3 regimes comparing controller, Orig BC, and V2."""
    specs = [
        IndependentScenarioSpec(
            episode_index=0,
            seed=30600,
            category="extended_nominal_default",
            controller=SineWaveController(),
            initial_qpos=None,
            duration_s=duration_s,
        ),
        IndependentScenarioSpec(
            episode_index=1,
            seed=30601,
            category="extended_nominal_smooth_a",
            controller=SineWaveController(
                shoulder_center=0.20,
                shoulder_amplitude=0.65,
                shoulder_freq_hz=0.32,
                shoulder_phase_rad=0.25 * math.pi,
                elbow_center=-0.60,
                elbow_amplitude=0.55,
                elbow_freq_hz=0.45,
                elbow_phase_rad=-0.15 * math.pi,
                enable_feedforward=True,
            ),
            initial_qpos=None,
            duration_s=duration_s,
        ),
        IndependentScenarioSpec(
            episode_index=2,
            seed=30602,
            category="extended_nominal_smooth_b",
            controller=SineWaveController(
                shoulder_center=-0.25,
                shoulder_amplitude=0.55,
                shoulder_freq_hz=0.30,
                shoulder_phase_rad=-0.30 * math.pi,
                elbow_center=-0.55,
                elbow_amplitude=0.50,
                elbow_freq_hz=0.40,
                elbow_phase_rad=0.20 * math.pi,
                enable_feedforward=True,
            ),
            initial_qpos=None,
            duration_s=duration_s,
        ),
    ]
    for idx in (1, 2):
        t0 = specs[idx].controller.target_at(0.0)
        specs[idx] = IndependentScenarioSpec(
            episode_index=specs[idx].episode_index,
            seed=specs[idx].seed,
            category=specs[idx].category,
            controller=specs[idx].controller,
            initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
            duration_s=duration_s,
        )

    orig_cfg = BCControlConfig(checkpoint_path=orig_ckpt, norm_stats_path=orig_stats)
    v2_cfg = BCControlConfig(checkpoint_path=v2_ckpt, norm_stats_path=v2_stats)

    episodes_summary: list[dict[str, Any]] = []
    for spec in specs:
        ep_b = _run_episode(spec, enable_bc=False, bc_config=None)
        ep_o = _run_episode(spec, enable_bc=True, bc_config=orig_cfg)
        ep_v = _run_episode(spec, enable_bc=True, bc_config=v2_cfg)

        def _extract_ext(ep: dict[str, Any]) -> dict[str, Any]:
            bc_d = ep["bc"]
            recs = bc_d["_records"]
            fb_idx = next((i for i, r in enumerate(recs) if r.fallback_triggered), None)
            transition_delta = None
            post_fallback_mae = None
            if fb_idx is not None and fb_idx > 0:
                u_before = recs[fb_idx - 1].applied_action
                u_after = recs[fb_idx].applied_action
                transition_delta = float(max(abs(u_after[0] - u_before[0]), abs(u_after[1] - u_before[1])))
                q_e = ep["_q_err"]
                if fb_idx + 25 < len(q_e):
                    post_fallback_mae = float(np.mean(q_e[fb_idx + 25 :]))

            # Time-window tracking error progression
            t_bins = {
                "0.00_0.50s": (0, 25),
                "0.50_1.50s": (25, 75),
                "1.50_5.00s": (75, 250),
                "5.00_15.00s": (250, len(ep["_q_err"])),
            }
            bin_mae = {
                k: round(float(np.mean(ep["_q_err"][s:e])), 5)
                for k, (s, e) in t_bins.items()
                if e > s
            }
            return {
                "joint_mae_rad": round(ep["joint_mae_rad"], 5),
                "joint_rmse_rad": round(ep["joint_rmse_rad"], 5),
                "joint_max_rad": round(ep["joint_max_err_rad"], 5),
                "ee_mae_m": round(ep["ee_mae_m"], 5),
                "warning_events": ep["divergence_events"],
                "critical_steps": ep["critical_steps"],
                "safe_hold_entries": ep["recovery_safe_hold_entries"],
                "bc_duration_s": round(bc_d["bc_control_duration_s"], 4),
                "first_fallback_time_s": bc_d["first_fallback_time_s"],
                "fallback_reasons": bc_d["fallback_reasons"],
                "transition_ctrl_jump_rad": round(transition_delta, 5) if transition_delta is not None else None,
                "post_fallback_settled_mae_rad": round(post_fallback_mae, 5) if post_fallback_mae is not None else None,
                "window_mae_progression": bin_mae,
            }

        episodes_summary.append(
            {
                "episode_index": spec.episode_index,
                "seed": spec.seed,
                "category": spec.category,
                "duration_s": duration_s,
                "baseline_mae_rad": round(ep_b["joint_mae_rad"], 5),
                "baseline_max_rad": round(ep_b["joint_max_err_rad"], 5),
                "original_bc": _extract_ext(ep_o),
                "dagger_bc_v2": _extract_ext(ep_v),
            }
        )

    return {
        "duration_s": duration_s,
        "episodes": episodes_summary,
        "orig_longest_uninterrupted_bc_s": max(e["original_bc"]["bc_duration_s"] for e in episodes_summary),
        "v2_longest_uninterrupted_bc_s": max(e["dagger_bc_v2"]["bc_duration_s"] for e in episodes_summary),
        "orig_mean_first_fallback_s": float(np.mean([e["original_bc"]["first_fallback_time_s"] for e in episodes_summary])),
        "v2_mean_first_fallback_s": float(np.mean([e["dagger_bc_v2"]["first_fallback_time_s"] for e in episodes_summary])),
    }


def _strip_private_ep(ep: dict[str, Any]) -> dict[str, Any]:
    c = {k: v for k, v in ep.items() if not k.startswith("_")}
    if "bc" in c:
        c["bc"] = {k: v for k, v in c["bc"].items() if not k.startswith("_")}
    return c


def run_independent_robustness_validation(
    *,
    output_json: Path = DEFAULT_ROBUSTNESS_JSON,
    orig_ckpt: Path = DEFAULT_CHECKPOINT_PATH,
    orig_stats: Path = DEFAULT_NORM_STATS_PATH,
    v2_ckpt: Path = V2_CKPT_PATH,
    v2_stats: Path = V2_STATS_PATH,
) -> dict[str, Any]:
    """Run all Milestone 10D independent scenarios, slew forensics, extended tests, and safety audits."""
    specs = build_independent_test_scenarios(Path("."))
    orig_cfg = BCControlConfig(checkpoint_path=orig_ckpt, norm_stats_path=orig_stats)
    v2_cfg = BCControlConfig(checkpoint_path=v2_ckpt, norm_stats_path=v2_stats)

    b_eps: list[dict[str, Any]] = []
    o_eps: list[dict[str, Any]] = []
    v_eps: list[dict[str, Any]] = []

    for spec in specs:
        b_eps.append(_run_episode(spec, enable_bc=False, bc_config=None))
        o_eps.append(_run_episode(spec, enable_bc=True, bc_config=orig_cfg))
        v_eps.append(_run_episode(spec, enable_bc=True, bc_config=v2_cfg))

    nom_b = [e for e in b_eps if not e["is_disturbance"]]
    nom_o = [e for e in o_eps if not e["is_disturbance"]]
    nom_v = [e for e in v_eps if not e["is_disturbance"]]

    by_category: dict[str, Any] = {}
    for cat in sorted({s.category for s in specs}):
        by_category[cat] = {
            "controller": _aggregate_subset([e for e in b_eps if e["category"] == cat], is_bc=False),
            "original_bc": _aggregate_subset([e for e in o_eps if e["category"] == cat], is_bc=True),
            "dagger_bc_v2": _aggregate_subset([e for e in v_eps if e["category"] == cat], is_bc=True),
        }

    # Analyze slew fallback events in BOTH Milestone 10C (14 events) and Milestone 10D (new scenarios).
    m10c_specs = [s for s in build_shadow_scenarios("traces_eval") if not s.is_disturbance_scenario]
    m10c_v_eps = [
        _run_episode(
            IndependentScenarioSpec(
                episode_index=s.episode_index,
                seed=5000 + s.episode_index,
                category=s.category,
                controller=s.controller,
                initial_qpos=s.initial_qpos,
                duration_s=s.duration_s,
                corrective_blend_duration_s=s.corrective_blend_duration_s,
            ),
            enable_bc=True,
            bc_config=v2_cfg,
        )
        for s in m10c_specs
    ]
    m10c_slew_events = analyze_slew_fallbacks(m10c_v_eps, norm_stats_path=v2_stats)
    m10d_slew_events = analyze_slew_fallbacks(v_eps, norm_stats_path=v2_stats)

    extended_res = run_longer_duration_validation(
        orig_ckpt=orig_ckpt,
        orig_stats=orig_stats,
        v2_ckpt=v2_ckpt,
        v2_stats=v2_stats,
        duration_s=15.0,
    )

    safety_checks = {
        "v2_unsafe_recovery_writes": int(sum(e["bc"]["unsafe_recovery_writes"] for e in v_eps)),
        "orig_unsafe_recovery_writes": int(sum(e["bc"]["unsafe_recovery_writes"] for e in o_eps)),
        "v2_invalid_applied_actions": bool(any(e["bc"]["invalid_applied_actions"] for e in v_eps)),
        "orig_invalid_applied_actions": bool(any(e["bc"]["invalid_applied_actions"] for e in o_eps)),
        "v2_all_writer_sums_exact": all(
            (
                e["bc"]["bc_enabled_steps"]
                + e["bc"]["teacher_steps"]
                + e["bc"]["recovery_steps"]
                == sum(e["bc"]["writer_counts"].values())
            )
            and (
                (e["num_samples_50hz"] - 1) * 10
                <= sum(e["bc"]["writer_counts"].values())
                <= e["num_samples_50hz"] * 10
            )
            for e in v_eps
        ),
        "v2_large_disturbance_safe_hold_entries": int(
            sum(e["recovery_safe_hold_entries"] for e in v_eps if e["category"] == "large_disturbance")
        ),
        "v2_large_disturbance_recovery_completions": int(
            sum(e["recovery_completions"] for e in v_eps if e["category"] == "large_disturbance")
        ),
        "v2_large_disturbance_recovery_steps": int(
            sum(e["bc"]["recovery_steps"] for e in v_eps if e["category"] == "large_disturbance")
        ),
    }

    report = {
        "experiment": "Milestone 10D Independent DAgger BC v2 Robustness & Fallback Validation",
        "seed_manifest": [
            {
                "episode_index": s.episode_index,
                "seed": s.seed,
                "category": s.category,
                "duration_s": s.duration_s,
                "initial_qpos": list(s.initial_qpos) if s.initial_qpos is not None else None,
                "corrective_blend_duration_s": s.corrective_blend_duration_s,
                "disturbances": [asdict(d) for d in s.disturbances],
            }
            for s in specs
        ],
        "disturbance_free_14ep": {
            "controller": _aggregate_subset(nom_b, is_bc=False),
            "original_bc": _aggregate_subset(nom_o, is_bc=True),
            "dagger_bc_v2": _aggregate_subset(nom_v, is_bc=True),
        },
        "all_20ep": {
            "controller": _aggregate_subset(b_eps, is_bc=False),
            "original_bc": _aggregate_subset(o_eps, is_bc=True),
            "dagger_bc_v2": _aggregate_subset(v_eps, is_bc=True),
        },
        "by_category": by_category,
        "slew_investigation": {
            "milestone_10c_slew_count": len(m10c_slew_events),
            "milestone_10c_slew_events": m10c_slew_events,
            "milestone_10d_slew_count": len(m10d_slew_events),
            "milestone_10d_slew_events": m10d_slew_events,
        },
        "extended_duration_15s": extended_res,
        "safety_verification": safety_checks,
        "per_episode": [
            {
                "episode_index": b["episode_index"],
                "seed": b["seed"],
                "category": b["category"],
                "controller": _strip_private_ep(b),
                "original_bc": _strip_private_ep(o),
                "dagger_bc_v2": _strip_private_ep(v),
            }
            for b, o, v in zip(b_eps, o_eps, v_eps)
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
