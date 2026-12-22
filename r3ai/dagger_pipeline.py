"""DAgger-style demonstration collection, expert verification, and quality audit (Milestone 10B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.controller import SineWaveController
from r3ai.monitor import StateMonitor
from r3ai.robot import (
    ACTUATOR_NAMES,
    END_EFFECTOR_SITE,
    JOINT_LIMIT_RAD,
    JOINT_NAMES,
    compile_arm_model,
)
from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    load_shadow_weights_and_stats,
)
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import load_trace_frames, load_trace_metadata
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_DAGGER_DIR = Path("traces_bc_agg")
FEAT_NAMES = (
    "q_shoulder",
    "q_elbow",
    "qd_shoulder",
    "qd_elbow",
    "qdes_shoulder",
    "qdes_elbow",
    "ee_x",
    "ee_y",
    "ee_z",
)


@dataclass(frozen=True)
class DaggerScenarioSpec:
    """Single closed-loop training scenario spec disjoint from `traces/` and `traces_eval/`."""

    episode_index: int
    seed: int
    category: str
    controller_params: dict[str, Any]
    initial_qpos: tuple[float, float] | None
    duration_s: float
    corrective_blend_duration_s: float = 0.0
    task_description: str = "track sinusoidal joint trajectory"


def _ensure_isolated_dagger_dir(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    cwd = Path.cwd().resolve()
    protected = {
        (cwd / "traces").resolve(),
        (cwd / "traces_eval").resolve(),
        (cwd / "lerobot_dataset").resolve(),
    }
    if resolved in protected or resolved.name in {"traces", "traces_eval", "lerobot_dataset"}:
        raise ValueError(
            f"Refusing to write DAgger traces into protected directory: {output_dir}"
        )


def _make_controller_from_params(params: dict[str, Any]) -> SineWaveController:
    return SineWaveController(
        shoulder_center=float(params["shoulder_center"]),
        shoulder_amplitude=float(params["shoulder_amplitude"]),
        shoulder_freq_hz=float(params["shoulder_freq_hz"]),
        shoulder_phase_rad=float(params.get("shoulder_phase_rad", 0.0)),
        elbow_center=float(params["elbow_center"]),
        elbow_amplitude=float(params["elbow_amplitude"]),
        elbow_freq_hz=float(params["elbow_freq_hz"]),
        elbow_phase_rad=float(params.get("elbow_phase_rad", 0.0)),
        enable_feedforward=bool(params.get("enable_feedforward", True)),
    )


def verify_expert_oracle_non_mutating() -> dict[str, Any]:
    """Independently prove SineWaveController.compute_action never mutates state and matches apply()."""
    test_cases = [
        ("nominal", SineWaveController(), None, 0.0),
        (
            "corrective_blend",
            SineWaveController(
                shoulder_center=0.1,
                shoulder_amplitude=0.55,
                shoulder_freq_hz=0.45,
                elbow_center=-0.5,
                elbow_amplitude=0.50,
                elbow_freq_hz=0.50,
            ),
            (0.9, -1.2),
            1.2,
        ),
    ]

    max_live_diff = 0.0
    max_scratch_diff = 0.0
    total_steps = 0

    for _label, ctrl_oracle, init_qpos, blend_s in test_cases:
        ctrl_apply = _make_controller_from_params(
            {
                "shoulder_center": ctrl_oracle.shoulder_center,
                "shoulder_amplitude": ctrl_oracle.shoulder_amplitude,
                "shoulder_freq_hz": ctrl_oracle.shoulder_freq_hz,
                "shoulder_phase_rad": ctrl_oracle.shoulder_phase_rad,
                "elbow_center": ctrl_oracle.elbow_center,
                "elbow_amplitude": ctrl_oracle.elbow_amplitude,
                "elbow_freq_hz": ctrl_oracle.elbow_freq_hz,
                "elbow_phase_rad": ctrl_oracle.elbow_phase_rad,
                "enable_feedforward": ctrl_oracle.enable_feedforward,
            }
        )
        m1, d1 = compile_arm_model(reset_to_home=True, initial_qpos=init_qpos)
        m2, d2 = compile_arm_model(reset_to_home=True, initial_qpos=init_qpos)
        if blend_s > 0.0:
            qmap = {name: float(d1.joint(name).qpos[0]) for name in JOINT_NAMES}
            ctrl_oracle.begin_blend_from(qmap, sim_time=0.0, blend_duration_s=blend_s)
            ctrl_apply.begin_blend_from(qmap, sim_time=0.0, blend_duration_s=blend_s)

        for _step in range(1000):
            q_before = d1.qpos.copy()
            qd_before = d1.qvel.copy()
            ctrl_before = d1.ctrl.copy()
            bias_before = d1.qfrc_bias.copy()
            time_before = float(d1.time)
            last_target_before = ctrl_oracle._last_target

            _, expert_act = ctrl_oracle.compute_action(d1, model=m1)

            # Assert compute_action caused ZERO mutations on controller or MjData.
            if not (
                np.array_equal(q_before, d1.qpos)
                and np.array_equal(qd_before, d1.qvel)
                and np.array_equal(ctrl_before, d1.ctrl)
                and np.array_equal(bias_before, d1.qfrc_bias)
                and float(d1.time) == time_before
                and ctrl_oracle._last_target == last_target_before
            ):
                raise AssertionError("compute_action mutated MuJoCo or controller state!")

            # Compare live apply() output directly against non-mutating compute_action().
            ctrl_apply.apply(d2, model=m2)
            applied_act = [float(d2.actuator(n).ctrl[0]) for n in ACTUATOR_NAMES]
            live_diff = max(abs(a - b) for a, b in zip(expert_act, applied_act))
            max_live_diff = max(max_live_diff, live_diff)
            if live_diff != 0.0:
                raise AssertionError(f"Expert action diverged from apply(): {live_diff}")

            # Advance both simulators under the identical applied action.
            d1.actuator("shoulder_servo").ctrl[0] = applied_act[0]
            d1.actuator("elbow_servo").ctrl[0] = applied_act[1]
            mujoco.mj_step(m1, d1)
            mujoco.mj_step(m2, d2)
            total_steps += 1

        # Also verify compute_action_for_state on arbitrary states after fresh mj_forward().
        _, ds_a = compile_arm_model(reset_to_home=True)
        _, ds_b = compile_arm_model(reset_to_home=True)
        rng = np.random.default_rng(77)
        for _ in range(50):
            q_rand = rng.uniform(-1.8, 1.8, size=2).tolist()
            qd_rand = rng.uniform(-3.0, 3.0, size=2).tolist()
            t_rand = float(rng.uniform(0.0, 4.0))
            ds_a.time = t_rand
            ds_b.time = t_rand
            for jn, qv, qdv in zip(JOINT_NAMES, q_rand, qd_rand):
                ds_a.joint(jn).qpos[0] = qv
                ds_b.joint(jn).qpos[0] = qv
                ds_a.joint(jn).qvel[0] = qdv
                ds_b.joint(jn).qvel[0] = qdv
            mujoco.mj_forward(m1, ds_a)
            mujoco.mj_forward(m2, ds_b)
            exp_arbitrary = ctrl_oracle.compute_action_for_state(m1, q_rand, qd_rand, t_rand)
            ctrl_apply.apply(ds_b, model=m2)
            app_arbitrary = [float(ds_b.actuator(n).ctrl[0]) for n in ACTUATOR_NAMES]
            scratch_diff = max(abs(a - b) for a, b in zip(exp_arbitrary, app_arbitrary))
            max_scratch_diff = max(max_scratch_diff, scratch_diff)

    return {
        "verified": True,
        "physics_steps_checked": total_steps,
        "arbitrary_states_checked": 100,
        "max_live_compute_vs_apply_diff": float(max_live_diff),
        "max_scratch_state_vs_apply_diff": float(max_scratch_diff),
    }


def _sample_controller_params(
    rng: np.random.Generator,
    *,
    amp_scale: tuple[float, float] = (0.35, 0.90),
    freq_range: tuple[float, float] = (0.25, 0.65),
    center_range: tuple[float, float] = (-0.75, 0.75),
    random_phase: bool = True,
) -> dict[str, Any]:
    c0 = float(rng.uniform(*center_range))
    a0 = float(min(rng.uniform(*amp_scale), JOINT_LIMIT_RAD - 0.15 - abs(c0)))
    c1 = float(rng.uniform(-1.05, 0.45))
    a1 = float(min(rng.uniform(*amp_scale), JOINT_LIMIT_RAD - 0.15 - abs(c1)))
    return {
        "type": "SineWaveController",
        "shoulder_center": c0,
        "shoulder_amplitude": max(0.20, a0),
        "shoulder_freq_hz": float(rng.uniform(*freq_range)),
        "shoulder_phase_rad": float(rng.uniform(-math.pi, math.pi)) if random_phase else 0.0,
        "elbow_center": c1,
        "elbow_amplitude": max(0.20, a1),
        "elbow_freq_hz": float(rng.uniform(*freq_range)),
        "elbow_phase_rad": float(rng.uniform(-math.pi, math.pi)) if random_phase else 0.0,
        "enable_feedforward": True,
    }


def build_dagger_scenarios() -> list[DaggerScenarioSpec]:
    """Build reproducible training-rollout scenarios strictly disjoint from `traces/` and `traces_eval/`."""
    specs: list[DaggerScenarioSpec] = []
    ep_idx = 0

    # 1. Nominal home + mirrored initial phase (seeds 10000..10001).
    base = SineWaveController()
    specs.append(
        DaggerScenarioSpec(
            episode_index=ep_idx,
            seed=10000,
            category="nominal",
            controller_params={
                "type": "SineWaveController",
                "shoulder_center": base.shoulder_center,
                "shoulder_amplitude": base.shoulder_amplitude,
                "shoulder_freq_hz": base.shoulder_freq_hz,
                "shoulder_phase_rad": base.shoulder_phase_rad,
                "elbow_center": base.elbow_center,
                "elbow_amplitude": base.elbow_amplitude,
                "elbow_freq_hz": base.elbow_freq_hz,
                "elbow_phase_rad": base.elbow_phase_rad,
                "enable_feedforward": base.enable_feedforward,
            },
            initial_qpos=None,
            duration_s=4.5,
        )
    )
    ep_idx += 1

    specs.append(
        DaggerScenarioSpec(
            episode_index=ep_idx,
            seed=10001,
            category="nominal",
            controller_params={
                "type": "SineWaveController",
                "shoulder_center": -0.25,
                "shoulder_amplitude": 0.70,
                "shoulder_freq_hz": 0.38,
                "shoulder_phase_rad": 0.5 * math.pi,
                "elbow_center": -0.55,
                "elbow_amplitude": 0.60,
                "elbow_freq_hz": 0.50,
                "elbow_phase_rad": -0.5 * math.pi,
                "enable_feedforward": True,
            },
            initial_qpos=None,
            duration_s=4.5,
        )
    )
    ep_idx += 1

    # 2. Multi-start scenarios (14 episodes, seeds 10100..10113).
    for idx in range(14):
        seed = 10100 + idx
        rng = np.random.default_rng(seed)
        params = {
            "type": "SineWaveController",
            "shoulder_center": float(rng.uniform(-0.45, 0.50)),
            "shoulder_amplitude": float(rng.uniform(0.35, 0.70)),
            "shoulder_freq_hz": float(rng.uniform(0.28, 0.52)),
            "shoulder_phase_rad": 0.5 * math.pi,
            "elbow_center": float(rng.uniform(-1.10, -0.25)),
            "elbow_amplitude": float(rng.uniform(0.35, 0.65)),
            "elbow_freq_hz": float(rng.uniform(0.32, 0.58)),
            "elbow_phase_rad": 0.5 * math.pi,
            "enable_feedforward": True,
        }
        t0 = _make_controller_from_params(params).target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.uniform(-0.22, 0.22), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.uniform(-0.22, 0.22), -2.0, 2.0)),
        )
        specs.append(
            DaggerScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="multi_start",
                controller_params=params,
                initial_qpos=q0,
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 3. Varied trajectory scenarios (14 episodes, seeds 10200..10213).
    for idx in range(14):
        seed = 10200 + idx
        rng = np.random.default_rng(seed)
        params = _sample_controller_params(rng)
        t0 = _make_controller_from_params(params).target_at(0.0)
        specs.append(
            DaggerScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="varied_trajectory",
                controller_params=params,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 4. Corrective movement scenarios (10 episodes, seeds 10300..10309).
    for idx in range(10):
        seed = 10300 + idx
        rng = np.random.default_rng(seed)
        params = _sample_controller_params(rng, amp_scale=(0.35, 0.70))
        t0 = _make_controller_from_params(params).target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85), -2.0, 2.0)),
        )
        specs.append(
            DaggerScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="corrective_movement",
                controller_params=params,
                initial_qpos=q0,
                duration_s=4.8,
                corrective_blend_duration_s=1.2,
            )
        )
        ep_idx += 1

    return specs


class DaggerEpisodeCollector:
    """Collects non-mutating expert-labeled on-policy BC observations for one episode."""

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.total_50hz_ticks: int = 0
        self.excluded_counts: dict[str, int] = {
            "non_bc_writer": 0,
            "supervisor_not_normal": 0,
            "stale_observation": 0,
            "invalid_expert": 0,
            "invalid_window_or_state": 0,
        }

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
        self.total_50hz_ticks += 1
        if active_writer != "bc_policy" or bc_controller is None:
            self.excluded_counts["non_bc_writer"] += 1
            return
        if divergence_state != DivergenceState.NORMAL.value or recovery_state != "NORMAL":
            self.excluded_counts["supervisor_not_normal"] += 1
            return
        if not is_observation_fresh:
            self.excluded_counts["stale_observation"] += 1
            return

        sim_t = float(data.time)
        q_vals = [float(data.joint(name).qpos[0]) for name in JOINT_NAMES]
        qd_vals = [float(data.joint(name).qvel[0]) for name in JOINT_NAMES]
        ee_vals = [float(v) for v in data.site(END_EFFECTOR_SITE).xpos]
        applied_bc = [float(data.actuator(name).ctrl[0]) for name in ACTUATOR_NAMES]

        # Non-mutating exact SineWaveController expert action for the encountered state.
        target, expert_vals = controller.compute_action(data, model=model)
        qdes_vals = [float(target.shoulder_rad), float(target.elbow_rad)]
        obs_9d = q_vals + qd_vals + qdes_vals + ee_vals

        if len(expert_vals) != 2 or not all(math.isfinite(v) for v in expert_vals):
            self.excluded_counts["invalid_expert"] += 1
            return
        for act_name, exp_val in zip(ACTUATOR_NAMES, expert_vals):
            act_m = model.actuator(act_name)
            lo = float(act_m.ctrlrange[0]) if bool(act_m.ctrllimited[0]) else -JOINT_LIMIT_RAD
            hi = float(act_m.ctrlrange[1]) if bool(act_m.ctrllimited[0]) else JOINT_LIMIT_RAD
            if not (lo - 1e-6 <= exp_val <= hi + 1e-6):
                self.excluded_counts["invalid_expert"] += 1
                return

        try:
            window_arr = bc_controller.current_window()
        except RuntimeError:
            self.excluded_counts["invalid_window_or_state"] += 1
            return

        obs_arr = np.asarray(obs_9d, dtype=np.float64)
        if window_arr.shape != (4, 9) or not np.all(np.isfinite(window_arr)) or not np.all(
            np.isfinite(obs_arr)
        ):
            self.excluded_counts["invalid_window_or_state"] += 1
            return

        pred_err = [float(applied_bc[0] - expert_vals[0]), float(applied_bc[1] - expert_vals[1])]
        abs_err = [abs(pred_err[0]), abs(pred_err[1])]
        self.frames.append(
            {
                "frame_index": len(self.frames),
                "sim_time": sim_t,
                "joint_positions": q_vals,
                "joint_velocities": qd_vals,
                "desired_joint_positions": qdes_vals,
                "end_effector_pos": ee_vals,
                "observation_state": obs_9d,
                "observation_window": [[float(x) for x in row] for row in window_arr.tolist()],
                "expert_action": [float(v) for v in expert_vals],
                "applied_action": applied_bc,
                "bc_predicted_action": applied_bc,
                "bc_prediction_error": pred_err,
                "bc_abs_error": abs_err,
                "active_writer": active_writer,
                "divergence_state": divergence_state,
                "recovery_state": recovery_state,
                "is_observation_fresh": bool(is_observation_fresh),
            }
        )


def collect_dagger_dataset(
    *,
    output_dir: str | Path = DEFAULT_DAGGER_DIR,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    norm_stats_path: str | Path = DEFAULT_NORM_STATS_PATH,
    scenarios: list[DaggerScenarioSpec] | None = None,
    clean: bool = True,
) -> dict[str, Any]:
    """Run closed-loop BC rollouts and save expert-labeled DAgger episodes into `output_dir`."""
    out_dir = Path(output_dir)
    _ensure_isolated_dagger_dir(out_dir)

    expert_check = verify_expert_oracle_non_mutating()

    out_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for old_file in list(out_dir.glob("episode_*.jsonl")) + list(
            out_dir.glob("episode_*.meta.json")
        ):
            old_file.unlink()

    bc_cfg = BCControlConfig(checkpoint_path=checkpoint_path, norm_stats_path=norm_stats_path)
    specs = scenarios if scenarios is not None else build_dagger_scenarios()

    saved_episodes: list[dict[str, Any]] = []
    skipped_episodes: list[dict[str, Any]] = []

    for spec in specs:
        ctrl = _make_controller_from_params(spec.controller_params)
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = SupervisedBCController(bc_cfg)
        collector = DaggerEpisodeCollector()

        cfg = SimulationConfig(
            show_viewer=False,
            duration_s=spec.duration_s,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            enable_divergence_monitor=True,
            enable_recovery_manager=True,
            enable_trace_recording=False,
            episode_index=spec.episode_index,
            initial_qpos=spec.initial_qpos,
            corrective_blend_duration_s=spec.corrective_blend_duration_s,
            seed=spec.seed,
            episode_category=spec.category,
            task_description=spec.task_description,
            enable_bc_control=True,
            bc_control_config=bc_cfg,
        )
        run_simulation(
            cfg,
            controller=ctrl,
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            bc_controller=bc_ctrl,
            dagger_collector=collector,
        )

        if not collector.frames:
            skipped_episodes.append(
                {
                    "episode_index": spec.episode_index,
                    "category": spec.category,
                    "reason": "no_valid_bc_frames",
                }
            )
            continue

        ep_idx = len(saved_episodes)
        trace_file = f"episode_{ep_idx:04d}.jsonl"
        meta_file = f"episode_{ep_idx:04d}.meta.json"
        trace_path = out_dir / trace_file
        meta_path = out_dir / meta_file

        with trace_path.open("w", encoding="utf-8") as handle:
            for fr in collector.frames:
                row = {"episode_index": ep_idx, **fr}
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

        first_warn = next(
            (r for r in div_mon.get_history() if r.state == DivergenceState.WARNING), None
        )
        init_q = (
            list(spec.initial_qpos)
            if spec.initial_qpos is not None
            else [
                float(mon.get_history()[0].joint_positions["shoulder"]),
                float(mon.get_history()[0].joint_positions["elbow"]),
            ]
        )
        controller_cfg = {
            **spec.controller_params,
            "corrective_blend_duration_s": spec.corrective_blend_duration_s,
        }
        duration_bc_s = (
            float(collector.frames[-1]["sim_time"] - collector.frames[0]["sim_time"])
            if len(collector.frames) > 1
            else 0.0
        )
        meta = {
            "episode_index": ep_idx,
            "source_scenario_index": spec.episode_index,
            "seed": spec.seed,
            "episode_category": spec.category,
            "task_description": spec.task_description,
            "physics_frequency_hz": 500.0,
            "recording_frequency_hz": 50.0,
            "initial_joint_positions": [float(v) for v in init_q],
            "controller_config": controller_cfg,
            "trajectory_parameters": {
                **spec.controller_params,
                "blend_duration_s": spec.corrective_blend_duration_s,
                "planned_duration_s": spec.duration_s,
            },
            "total_simulation_frames_50hz": collector.total_50hz_ticks,
            "bc_controlled_frames": len(collector.frames),
            "excluded_frames": collector.total_50hz_ticks - len(collector.frames),
            "exclusion_counts": dict(collector.excluded_counts),
            "bc_start_sim_time_s": float(collector.frames[0]["sim_time"]),
            "bc_end_sim_time_s": float(collector.frames[-1]["sim_time"]),
            "bc_segment_duration_s": duration_bc_s,
            "first_warning_time_s": float(first_warn.sim_time) if first_warn is not None else None,
            "fallback_events": [asdict(ev) for ev in bc_ctrl.get_events()],
            "divergence_event_count": int(div_mon.summary().event_count),
            "recovery_safe_hold_entries": int(rec_mon.summary().safe_hold_entries),
            "episode_termination_reason": "completed",
            "complete": True,
            "trace_file": trace_file,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        saved_episodes.append(meta)

    return {
        "output_dir": str(out_dir),
        "expert_verification": expert_check,
        "episodes_collected": len(saved_episodes),
        "episodes_skipped": skipped_episodes,
        "total_bc_frames": sum(ep["bc_controlled_frames"] for ep in saved_episodes),
    }


def validate_dagger_dataset(
    *,
    agg_dir: str | Path = DEFAULT_DAGGER_DIR,
    orig_traces_dir: str | Path = "traces",
    norm_stats_path: str | Path = DEFAULT_NORM_STATS_PATH,
) -> dict[str, Any]:
    """Validate DAgger dataset quality, independent expert labels, duplicates, and distribution shift."""
    agg_path = Path(agg_dir)
    if not agg_path.exists():
        raise FileNotFoundError(f"Aggregated trace directory not found: {agg_path}")

    jsonl_files = sorted(agg_path.glob("episode_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No episode JSONL files in {agg_path}")

    model, scratch = compile_arm_model(reset_to_home=True)
    _, norm_stats, _ = load_shadow_weights_and_stats(DEFAULT_CHECKPOINT_PATH, norm_stats_path)

    all_agg_states: list[np.ndarray] = []
    all_agg_experts: list[np.ndarray] = []
    all_bc_abs_err: list[np.ndarray] = []
    unique_obs_tuples: set[tuple[float, ...]] = set()
    unique_win_tuples: set[tuple[float, ...]] = set()

    duplicate_obs_count = 0
    duplicate_win_count = 0
    total_frames = 0
    max_desired_pos_diff = 0.0
    max_fresh_fwd_expert_diff = 0.0
    max_win_continuity_diff = 0.0
    categories: dict[str, dict[str, int]] = {}
    fallback_reasons: dict[str, int] = {}

    for jsonl_path in jsonl_files:
        meta_path = jsonl_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata for {jsonl_path}")
        meta = load_trace_metadata(meta_path)
        frames = load_trace_frames(jsonl_path)
        if not frames:
            raise ValueError(f"Empty JSONL file: {jsonl_path}")
        if int(meta["bc_controlled_frames"]) != len(frames):
            raise ValueError(
                f"{jsonl_path}: metadata frame count {meta['bc_controlled_frames']} != {len(frames)}"
            )

        cat = str(meta["episode_category"])
        cat_bucket = categories.setdefault(cat, {"episodes": 0, "frames": 0})
        cat_bucket["episodes"] += 1
        cat_bucket["frames"] += len(frames)

        for ev in meta.get("fallback_events", []):
            if ev.get("event_type") == "FALLBACK":
                r = str(ev.get("reason", "UNKNOWN"))
                fallback_reasons[r] = fallback_reasons.get(r, 0) + 1

        # Reconstruct independent SineWaveController from metadata.
        indep_ctrl = _make_controller_from_params(meta["controller_config"])
        blend_s = float(meta["controller_config"].get("corrective_blend_duration_s", 0.0))
        if blend_s > 0.0:
            iq = meta["initial_joint_positions"]
            indep_ctrl.begin_blend_from(
                {"shoulder": float(iq[0]), "elbow": float(iq[1])},
                sim_time=0.0,
                blend_duration_s=blend_s,
            )

        prev_t: float | None = None
        prev_obs: np.ndarray | None = None

        for idx, fr in enumerate(frames):
            total_frames += 1
            if int(fr["episode_index"]) != int(meta["episode_index"]):
                raise ValueError(f"{jsonl_path} frame {idx}: episode_index mismatch")
            if int(fr["frame_index"]) != idx:
                raise ValueError(f"{jsonl_path} frame {idx}: non-sequential frame_index")
            if fr["active_writer"] != "bc_policy":
                raise ValueError(f"{jsonl_path} frame {idx}: non-BC active_writer")
            if not bool(fr["is_observation_fresh"]):
                raise ValueError(f"{jsonl_path} frame {idx}: stale observation found")

            sim_t = float(fr["sim_time"])
            if prev_t is not None:
                dt = sim_t - prev_t
                if dt <= 0.0 or abs(dt - 0.02) > 1e-5:
                    raise ValueError(f"{jsonl_path} frame {idx}: bad 50 Hz dt={dt}")
            prev_t = sim_t

            obs = np.asarray(fr["observation_state"], dtype=np.float64)
            win = np.asarray(fr["observation_window"], dtype=np.float64)
            exp_act = np.asarray(fr["expert_action"], dtype=np.float64)
            bc_act = np.asarray(fr["applied_action"], dtype=np.float64)
            bc_err = np.asarray(fr["bc_abs_error"], dtype=np.float64)

            if obs.shape != (9,) or win.shape != (4, 9) or exp_act.shape != (2,) or bc_act.shape != (2,):
                raise ValueError(f"{jsonl_path} frame {idx}: unexpected tensor shape")
            if not (
                np.all(np.isfinite(obs))
                and np.all(np.isfinite(win))
                and np.all(np.isfinite(exp_act))
                and np.all(np.isfinite(bc_act))
            ):
                raise ValueError(f"{jsonl_path} frame {idx}: non-finite values detected")
            if np.max(np.abs(exp_act)) > JOINT_LIMIT_RAD + 1e-6:
                raise ValueError(f"{jsonl_path} frame {idx}: expert_action outside limits")
            if np.max(np.abs(bc_act)) > JOINT_LIMIT_RAD + 1e-6:
                raise ValueError(f"{jsonl_path} frame {idx}: applied_action outside limits")

            # Check causal window integrity & chronological linkage.
            win_last_diff = float(np.max(np.abs(win[-1] - obs)))
            max_win_continuity_diff = max(max_win_continuity_diff, win_last_diff)
            if win_last_diff > 1e-5:
                raise ValueError(f"{jsonl_path} frame {idx}: window[-1] != obs")
            if prev_obs is not None:
                win_prev_diff = float(np.max(np.abs(win[-2] - prev_obs)))
                max_win_continuity_diff = max(max_win_continuity_diff, win_prev_diff)
                if win_prev_diff > 1e-5:
                    raise ValueError(f"{jsonl_path} frame {idx}: window[-2] != prev_obs")
            prev_obs = obs

            # Independent desired position + fresh mj_forward teacher verification.
            target = indep_ctrl.target_at(sim_t)
            des_diff = max(
                abs(obs[4] - target.shoulder_rad),
                abs(obs[5] - target.elbow_rad),
            )
            max_desired_pos_diff = max(max_desired_pos_diff, des_diff)
            if des_diff > 1e-6:
                raise ValueError(f"{jsonl_path} frame {idx}: desired_pos mismatch {des_diff}")

            indep_exp = indep_ctrl.compute_action_for_state(
                model,
                fr["joint_positions"],
                fr["joint_velocities"],
                sim_t,
                scratch_data=scratch,
            )
            fwd_diff = max(abs(float(exp_act[0]) - indep_exp[0]), abs(float(exp_act[1]) - indep_exp[1]))
            max_fresh_fwd_expert_diff = max(max_fresh_fwd_expert_diff, fwd_diff)
            if fwd_diff > 0.01:
                raise ValueError(f"{jsonl_path} frame {idx}: expert label discrepancy {fwd_diff}")

            obs_key = tuple(round(float(v), 7) for v in obs.tolist())
            win_key = tuple(round(float(v), 7) for v in win.reshape(-1).tolist())
            if obs_key in unique_obs_tuples:
                duplicate_obs_count += 1
            unique_obs_tuples.add(obs_key)
            if win_key in unique_win_tuples:
                duplicate_win_count += 1
            unique_win_tuples.add(win_key)

            all_agg_states.append(obs)
            all_agg_experts.append(exp_act)
            all_bc_abs_err.append(bc_err)

    agg_states = np.stack(all_agg_states, axis=0)
    agg_experts = np.stack(all_agg_experts, axis=0)
    agg_bc_err = np.stack(all_bc_abs_err, axis=0)

    # Compare against original training `traces/`.
    orig_path = Path(orig_traces_dir)
    orig_state_rows: list[np.ndarray] = []
    orig_action_rows: list[np.ndarray] = []
    orig_ep_count = 0
    for p in sorted(orig_path.glob("episode_*.jsonl")):
        orig_ep_count += 1
        frs = load_trace_frames(p)
        orig_state_rows.append(
            np.asarray(
                [
                    fr["joint_positions"]
                    + fr["joint_velocities"]
                    + fr["desired_joint_positions"]
                    + fr["end_effector_pos"]
                    for fr in frs
                ],
                dtype=np.float64,
            )
        )
        orig_action_rows.append(np.asarray([fr["applied_action"] for fr in frs], dtype=np.float64))

    orig_states = np.concatenate(orig_state_rows, axis=0)
    orig_actions = np.concatenate(orig_action_rows, axis=0)

    # Coupled tracking error & normalized distance comparison.
    orig_track_err = np.abs(orig_states[:, :2] - orig_states[:, 4:6])
    agg_track_err = np.abs(agg_states[:, :2] - agg_states[:, 4:6])

    orig_norm = (orig_states - norm_stats.state_mean) / norm_stats.state_std
    agg_norm = (agg_states - norm_stats.state_mean) / norm_stats.state_std
    agg_nn_dists = np.min(np.linalg.norm(agg_norm[:, None, :] - orig_norm[None, :, :], axis=-1), axis=1)

    feature_comparison: list[dict[str, Any]] = []
    for idx, fname in enumerate(FEAT_NAMES):
        feature_comparison.append(
            {
                "feature": fname,
                "orig_mean": round(float(np.mean(orig_states[:, idx])), 5),
                "orig_std": round(float(np.std(orig_states[:, idx])), 5),
                "agg_mean": round(float(np.mean(agg_states[:, idx])), 5),
                "agg_std": round(float(np.std(agg_states[:, idx])), 5),
                "agg_min": round(float(np.min(agg_states[:, idx])), 5),
                "agg_max": round(float(np.max(agg_states[:, idx])), 5),
            }
        )

    return {
        "valid": True,
        "agg_dir": str(agg_path),
        "episodes": len(jsonl_files),
        "total_frames": total_frames,
        "categories": categories,
        "fallback_reasons": fallback_reasons,
        "duplicate_observation_states": duplicate_obs_count,
        "duplicate_observation_windows": duplicate_win_count,
        "max_desired_pos_diff_rad": float(max_desired_pos_diff),
        "max_expert_vs_fresh_fwd_diff_rad": float(max_fresh_fwd_expert_diff),
        "max_window_continuity_diff": float(max_win_continuity_diff),
        "bc_prediction_error": {
            "mae_rad": float(np.mean(agg_bc_err)),
            "shoulder_mae_rad": float(np.mean(agg_bc_err[:, 0])),
            "elbow_mae_rad": float(np.mean(agg_bc_err[:, 1])),
            "rmse_rad": float(np.sqrt(np.mean(np.square(agg_bc_err)))),
            "max_abs_err_rad": float(np.max(agg_bc_err)),
        },
        "comparison_vs_original_traces": {
            "orig_episodes": orig_ep_count,
            "orig_frames": int(len(orig_states)),
            "agg_episodes": len(jsonl_files),
            "agg_frames": total_frames,
            "orig_tracking_err_mean_rad": [
                round(float(np.mean(orig_track_err[:, 0])), 5),
                round(float(np.mean(orig_track_err[:, 1])), 5),
            ],
            "agg_tracking_err_mean_rad": [
                round(float(np.mean(agg_track_err[:, 0])), 5),
                round(float(np.mean(agg_track_err[:, 1])), 5),
            ],
            "orig_tracking_err_max_rad": [
                round(float(np.max(orig_track_err[:, 0])), 5),
                round(float(np.max(orig_track_err[:, 1])), 5),
            ],
            "agg_tracking_err_max_rad": [
                round(float(np.max(agg_track_err[:, 0])), 5),
                round(float(np.max(agg_track_err[:, 1])), 5),
            ],
            "agg_to_orig_nn_z_dist_mean": round(float(np.mean(agg_nn_dists)), 4),
            "agg_to_orig_nn_z_dist_p95": round(float(np.percentile(agg_nn_dists, 95)), 4),
            "agg_to_orig_nn_z_dist_max": round(float(np.max(agg_nn_dists)), 4),
            "orig_action_std": [
                round(float(np.std(orig_actions[:, 0])), 5),
                round(float(np.std(orig_actions[:, 1])), 5),
            ],
            "agg_action_std": [
                round(float(np.std(agg_experts[:, 0])), 5),
                round(float(np.std(agg_experts[:, 1])), 5),
            ],
            "feature_comparison": feature_comparison,
        },
    }
