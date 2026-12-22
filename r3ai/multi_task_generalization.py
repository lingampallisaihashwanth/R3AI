"""Milestone 11A: Multi-Task Reference Trajectory Generalization Research for Frozen BC v3-C."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from r3ai.bc_v3_qualification import (
    V3_C_DIR,
    _compute_action_delta_stats,
    _compute_tracking_stats,
    collect_all_prior_seeds,
    sha256_file,
)
from r3ai.bc_v3_runtime import (
    V3_STATE_DIM,
    V3_WINDOW_SIZE,
    BCV3ControlConfig,
    PureNumpyV3Predictor,
    SupervisedBCV3Controller,
)
from r3ai.controller import BaseReferenceTrajectoryController, SineWaveController
from r3ai.dagger_robustness import _sample_controller
from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.monitor import StateMonitor
from r3ai.reference_trajectories import (
    TRAJECTORY_FAMILY_NAMES,
    CoordinatedJointController,
    HoldPositionController,
    PiecewiseSmoothController,
    PointToPointSmoothController,
    compute_reference_trajectory_points,
)
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

DEFAULT_MULTI_TASK_JSON = Path("artifacts/bc_v3/multi_task_generalization_results.json")


@dataclass(frozen=True)
class MultiTaskScenarioSpec:
    """Independent scenario spec across the 5 trajectory families."""

    episode_index: int
    seed: int
    family: str
    controller: BaseReferenceTrajectoryController
    initial_qpos: tuple[float, float]
    duration_s: float
    disturbances: tuple[DisturbanceConfig, ...] = ()
    sensor_faults: SensorFaultConfig | None = None


@dataclass(frozen=True)
class ShadowV3Record:
    """Single 50 Hz read-only V3 shadow inference record."""

    sim_time: float
    observation_state: list[float]
    teacher_action: list[float]
    predicted_action: list[float]
    abs_error: list[float]
    divergence_state: str
    recovery_state: str
    latency_ms: float


class ShadowV3Runner:
    """Read-only 50 Hz shadow evaluator for frozen 11-D V3 models (`v3_c`)."""

    state_dim: int = V3_STATE_DIM

    def __init__(self, checkpoint_path: str | Path, norm_stats_path: str | Path | None = None) -> None:
        self._predictor = PureNumpyV3Predictor(checkpoint_path, norm_stats_path)
        self._history: deque[np.ndarray] = deque(maxlen=V3_WINDOW_SIZE)
        self._records: list[ShadowV3Record] = []
        self._episode_index: int = 0
        self._scenario_category: str = ""

    def reset_episode(self, episode_index: int = 0, scenario_category: str = "nominal") -> None:
        self._history.clear()
        self._records.clear()
        self._episode_index = int(episode_index)
        self._scenario_category = str(scenario_category)

    def observe_and_predict(
        self,
        *,
        sim_time: float,
        observation_state: list[float],
        teacher_action: list[float],
        divergence_state: str,
        recovery_state: str,
    ) -> ShadowV3Record:
        vec = np.asarray(observation_state, dtype=np.float32)
        if vec.shape != (V3_STATE_DIM,):
            raise ValueError(f"Expected 11-D observation_state, got {vec.shape}")
        if not self._history:
            for _ in range(V3_WINDOW_SIZE):
                self._history.append(vec.copy())
        else:
            self._history.append(vec.copy())
        win = np.stack(list(self._history), axis=0).astype(np.float32)

        t0 = time.perf_counter()
        pred = self._predictor.predict(win)
        lat_ms = float((time.perf_counter() - t0) * 1000.0)

        teacher_arr = np.asarray(teacher_action, dtype=np.float64)
        pred_arr = np.asarray(pred, dtype=np.float64)
        rec = ShadowV3Record(
            sim_time=float(sim_time),
            observation_state=[float(x) for x in vec],
            teacher_action=[float(x) for x in teacher_arr],
            predicted_action=[float(x) for x in pred_arr],
            abs_error=[float(x) for x in np.abs(pred_arr - teacher_arr)],
            divergence_state=str(divergence_state),
            recovery_state=str(recovery_state),
            latency_ms=lat_ms,
        )
        self._records.append(rec)
        return rec

    def get_records(self) -> list[ShadowV3Record]:
        return list(self._records)


def collect_11a_forbidden_seeds(project_root: Path = Path(".")) -> set[int]:
    """Exclude all prior dataset/benchmark seeds including Milestone 10G (`50000..50799`)."""
    used = collect_all_prior_seeds(project_root)
    used.update(range(50000, 50800))
    return used


def build_multi_task_scenarios(project_root: Path = Path(".")) -> list[MultiTaskScenarioSpec]:
    """Generate 25 independent scenarios (5 per trajectory family, seeds 60000..60404)."""
    forbidden = collect_11a_forbidden_seeds(project_root)
    specs: list[MultiTaskScenarioSpec] = []
    ep_idx = 0

    def _add(spec: MultiTaskScenarioSpec) -> None:
        if spec.seed in forbidden or any(s.seed == spec.seed for s in specs):
            raise RuntimeError(f"Seed collision in Milestone 11A: {spec.seed}")
        specs.append(spec)

    # 1. sinusoidal_tracking (60000..60004).
    for idx in range(5):
        seed = 60000 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng, amp_range=(0.35, 0.78), freq_range=(0.25, 0.54))
        q0 = ctrl.episode_start_state.joint_positions
        _add(
            MultiTaskScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                family="sinusoidal_tracking",
                controller=ctrl,
                initial_qpos=q0,
                duration_s=5.0,
            )
        )
        ep_idx += 1

    # 2. point_to_point_smooth (60100..60104).
    ptp_configs = [
        ((-0.60, -0.30), (0.75, -1.10), 0.25, 2.0),
        ((0.90, -1.30), (-0.75, -0.25), 0.20, 1.8),
        ((-1.10, 0.40), (0.40, -1.25), 0.30, 2.4),
        ((0.00, -0.50), (0.85, -0.50), 0.25, 1.4),
        ((0.35, -1.45), (-0.45, 0.30), 0.25, 2.2),
    ]
    for idx, (start_q, goal_q, delay_s, dur_s) in enumerate(ptp_configs):
        ctrl = PointToPointSmoothController(
            start_qpos=start_q,
            goal_qpos=goal_q,
            start_delay_s=delay_s,
            move_duration_s=dur_s,
            enable_feedforward=True,
        )
        _add(
            MultiTaskScenarioSpec(
                episode_index=ep_idx,
                seed=60100 + idx,
                family="point_to_point_smooth",
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=4.5,
            )
        )
        ep_idx += 1

    # 3. hold_position_tracking (60200..60204).
    hold_targets = [
        (0.00, 0.00),
        (0.40, -0.75),
        (-0.85, 0.65),
        (1.15, -1.15),
        (-1.25, -0.55),
    ]
    for idx, hq in enumerate(hold_targets):
        ctrl = HoldPositionController(hold_qpos=hq, enable_feedforward=True)
        _add(
            MultiTaskScenarioSpec(
                episode_index=ep_idx,
                seed=60200 + idx,
                family="hold_position_tracking",
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=4.0,
            )
        )
        ep_idx += 1

    # 4. piecewise_smooth_movement (60300..60304).
    pw_configs = [
        (
            ((0.0, -0.5), (0.75, -1.1), (-0.65, -0.35), (0.20, -0.80)),
            (1.2, 1.3, 1.1),
            (0.25, 0.35, 0.35, 0.50),
        ),
        (
            ((-0.8, 0.2), (0.5, -1.0), (0.9, -0.2), (-0.3, -0.9)),
            (1.3, 1.1, 1.2),
            (0.25, 0.30, 0.30, 0.50),
        ),
        (
            ((0.4, -1.2), (-0.4, -1.2), (-0.4, -0.4), (0.4, -0.4)),
            (1.0, 1.0, 1.0),
            (0.30, 0.40, 0.40, 0.50),
        ),
        (
            ((-1.0, -0.2), (0.0, -0.9), (1.0, -0.3), (0.0, -0.6)),
            (1.2, 1.2, 1.1),
            (0.25, 0.30, 0.30, 0.50),
        ),
        (
            ((0.6, 0.3), (-0.7, -1.1), (0.2, -0.3), (0.6, -1.0)),
            (1.4, 1.2, 1.1),
            (0.20, 0.30, 0.30, 0.50),
        ),
    ]
    for idx, (wps, moves, dwells) in enumerate(pw_configs):
        ctrl = PiecewiseSmoothController(
            waypoints=wps,
            move_durations_s=moves,
            dwell_durations_s=dwells,
            enable_feedforward=True,
        )
        _add(
            MultiTaskScenarioSpec(
                episode_index=ep_idx,
                seed=60300 + idx,
                family="piecewise_smooth_movement",
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=5.5,
            )
        )
        ep_idx += 1

    # 5. coordinated_two_joint (60400..60404): 1:1 phase-locked + 1:2 Lissajous figure-8.
    coord_configs = [
        dict(shoulder_center=0.0, elbow_center=-0.65, shoulder_amplitude=0.60, elbow_amplitude=0.60, base_freq_hz=0.35, elbow_freq_multiplier=1, common_phase_rad=0.0, coupling_phase_offset_rad=0.0),
        dict(shoulder_center=0.15, elbow_center=-0.55, shoulder_amplitude=0.62, elbow_amplitude=0.55, base_freq_hz=0.38, elbow_freq_multiplier=1, common_phase_rad=0.25 * math.pi, coupling_phase_offset_rad=math.pi),
        dict(shoulder_center=-0.15, elbow_center=-0.70, shoulder_amplitude=0.58, elbow_amplitude=0.58, base_freq_hz=0.42, elbow_freq_multiplier=1, common_phase_rad=-0.2 * math.pi, coupling_phase_offset_rad=0.5 * math.pi),
        dict(shoulder_center=0.0, elbow_center=-0.60, shoulder_amplitude=0.60, elbow_amplitude=0.45, base_freq_hz=0.30, elbow_freq_multiplier=2, common_phase_rad=0.0, coupling_phase_offset_rad=0.5 * math.pi),
        dict(shoulder_center=0.20, elbow_center=-0.50, shoulder_amplitude=0.55, elbow_amplitude=0.42, base_freq_hz=0.28, elbow_freq_multiplier=2, common_phase_rad=0.3 * math.pi, coupling_phase_offset_rad=-0.5 * math.pi),
    ]
    for idx, kw in enumerate(coord_configs):
        ctrl = CoordinatedJointController(**kw, enable_feedforward=True)
        _add(
            MultiTaskScenarioSpec(
                episode_index=ep_idx,
                seed=60400 + idx,
                family="coordinated_two_joint",
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=5.0,
            )
        )
        ep_idx += 1

    return specs


def build_multi_task_safety_probes(project_root: Path = Path(".")) -> list[MultiTaskScenarioSpec]:
    """Build 2 non-sinusoidal safety probes (disturbance + stale delay, seeds 60500..60501)."""
    forbidden = collect_11a_forbidden_seeds(project_root)
    for sd in (60500, 60501):
        if sd in forbidden:
            raise RuntimeError(f"Safety probe seed collision: {sd}")
    c_ptp = PointToPointSmoothController(
        start_qpos=(-0.50, -0.40),
        goal_qpos=(0.70, -1.00),
        start_delay_s=0.30,
        move_duration_s=2.0,
        enable_feedforward=True,
    )
    c_pw = PiecewiseSmoothController(
        waypoints=((0.0, -0.5), (0.65, -1.0), (-0.45, -0.5)),
        move_durations_s=(1.3, 1.3),
        dwell_durations_s=(0.3, 0.3, 0.6),
        enable_feedforward=True,
    )
    return [
        MultiTaskScenarioSpec(
            episode_index=0,
            seed=60500,
            family="point_to_point_smooth_disturbance",
            controller=c_ptp,
            initial_qpos=c_ptp.episode_start_state.joint_positions,
            duration_s=5.0,
            disturbances=(DisturbanceConfig(joint_name="shoulder", start_time_s=0.50, duration_s=0.40, torque_nm=52.0),),
        ),
        MultiTaskScenarioSpec(
            episode_index=1,
            seed=60501,
            family="piecewise_smooth_stale_delay",
            controller=c_pw,
            initial_qpos=c_pw.episode_start_state.joint_positions,
            duration_s=5.0,
            sensor_faults=SensorFaultConfig(delay_steps=10, delay_start_time_s=1.0, delay_duration_s=1.5, seed=60501),
        ),
    ]


def verify_reference_consistency(specs: list[MultiTaskScenarioSpec]) -> dict[str, Any]:
    """Check analytical pos/vel consistency (central finite diff) across all trajectory families."""
    dt = 1e-5
    max_vel_err_by_family: dict[str, float] = {f: 0.0 for f in TRAJECTORY_FAMILY_NAMES}
    max_jump_by_family: dict[str, float] = {f: 0.0 for f in TRAJECTORY_FAMILY_NAMES}

    for spec in specs:
        c = spec.controller
        grid = np.linspace(0.02, spec.duration_s - 0.02, 200)
        prev_q = np.asarray(c.desired_joint_positions(0.0), dtype=np.float64)
        for t in np.linspace(0.002, spec.duration_s, int(round(spec.duration_s * 500))):
            q = np.asarray(c.desired_joint_positions(float(t)), dtype=np.float64)
            step_jump = float(np.max(np.abs(q - prev_q)))
            max_jump_by_family[spec.family] = max(max_jump_by_family[spec.family], step_jump)
            prev_q = q
        for t in grid:
            qp = np.asarray(c.desired_joint_positions(float(t) + dt), dtype=np.float64)
            qm = np.asarray(c.desired_joint_positions(float(t) - dt), dtype=np.float64)
            fd_v = (qp - qm) / (2.0 * dt)
            an_v = np.asarray(c.desired_joint_velocities(float(t)), dtype=np.float64)
            err = float(np.max(np.abs(fd_v - an_v)))
            max_vel_err_by_family[spec.family] = max(max_vel_err_by_family[spec.family], err)

    return {
        "max_pos_vel_consistency_err_rad_s": max_vel_err_by_family,
        "max_500hz_step_jump_rad": max_jump_by_family,
        "all_verified": all(v < 1e-4 for v in max_vel_err_by_family.values()),
    }


def _summarize_shadow_records(records_by_family: dict[str, list[list[ShadowV3Record]]]) -> dict[str, Any]:
    def _block(ep_record_lists: list[list[ShadowV3Record]]) -> dict[str, Any]:
        err_list: list[np.ndarray] = []
        du_pred_list: list[np.ndarray] = []
        du_teach_list: list[np.ndarray] = []
        du_err_list: list[np.ndarray] = []
        lats: list[float] = []
        oob_count = 0
        slew_exceed_count = 0
        non_finite = 0
        for recs in ep_record_lists:
            if not recs:
                continue
            errs = np.asarray([r.abs_error for r in recs], dtype=np.float64)
            u_p = np.asarray([r.predicted_action for r in recs], dtype=np.float64)
            u_t = np.asarray([r.teacher_action for r in recs], dtype=np.float64)
            err_list.append(errs)
            lats.extend(r.latency_ms for r in recs)
            if not np.all(np.isfinite(u_p)):
                non_finite += 1
            oob_count += int(np.sum(np.max(np.abs(u_p), axis=1) > JOINT_LIMIT_RAD + 1e-6))
            if len(u_p) >= 2:
                dup = np.diff(u_p, axis=0)
                dut = np.diff(u_t, axis=0)
                du_pred_list.append(dup)
                du_teach_list.append(dut)
                du_err_list.append(np.abs(dup - dut))
                slew_exceed_count += int(np.sum(np.max(np.abs(dup), axis=1) > 0.25 + 1e-6))
        ea = np.concatenate(err_list, axis=0)
        flat = ea.reshape(-1)
        du_stats = _compute_action_delta_stats(du_pred_list)
        dut_flat = np.abs(np.concatenate(du_teach_list, axis=0)).reshape(-1) if du_teach_list else np.zeros(1)
        du_err_flat = np.concatenate(du_err_list, axis=0).reshape(-1) if du_err_list else np.zeros(1)
        return {
            "frames": int(ea.shape[0]),
            "action_mae_rad": float(np.mean(ea)),
            "action_rmse_rad": float(np.sqrt(np.mean(np.square(ea)))),
            "action_p95_rad": float(np.percentile(flat, 95)),
            "action_p99_rad": float(np.percentile(flat, 99)),
            "action_max_err_rad": float(np.max(ea)),
            "action_delta_mae_rad": float(np.mean(du_err_flat)),
            "pred_action_delta": du_stats,
            "teacher_p95_abs_du_rad": float(np.percentile(dut_flat, 95)),
            "teacher_max_abs_du_rad": float(np.max(dut_flat)),
            "latency_mean_ms": float(np.mean(lats)) if lats else 0.0,
            "latency_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
            "latency_max_ms": float(np.max(lats)) if lats else 0.0,
            "oob_frames": oob_count,
            "slew_exceed_frames": slew_exceed_count,
            "non_finite_episodes": non_finite,
        }

    all_lists = [recs for lst in records_by_family.values() for recs in lst]
    return {
        "overall": _block(all_lists),
        "by_family": {fam: _block(lst) for fam, lst in records_by_family.items()},
    }


def run_shadow_generalization(
    specs: list[MultiTaskScenarioSpec],
    *,
    v3_c_dir: Path = V3_C_DIR,
) -> dict[str, Any]:
    """Step 4: Evaluate frozen v3_c in read-only 50 Hz shadow mode before closed-loop."""
    ckpt = v3_c_dir / "checkpoint.pt"
    stats = v3_c_dir / "normalization_stats.json"
    by_family: dict[str, list[list[ShadowV3Record]]] = {f: [] for f in TRAJECTORY_FAMILY_NAMES}

    for spec in specs:
        ctrl = spec.controller.clone()
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        shadow = ShadowV3Runner(ckpt, stats)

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
                episode_index=spec.episode_index,
                initial_qpos=spec.initial_qpos,
                seed=spec.seed,
                episode_category=spec.family,
                enable_bc_control=False,
            ),
            controller=ctrl,
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            shadow_evaluator=shadow,
        )
        recs = shadow.get_records()
        # Verify exact 11-D qd_des equivalence in shadow observations.
        for r in recs:
            qd_ref = spec.controller.desired_joint_velocities(r.sim_time)
            if abs(r.observation_state[9] - qd_ref[0]) > 1e-6 or abs(r.observation_state[10] - qd_ref[1]) > 1e-6:
                raise RuntimeError(f"Shadow 11-D velocity mismatch at t={r.sim_time} in {spec.family}")
        by_family[spec.family].append(recs)

    summary = _summarize_shadow_records(by_family)
    overall = summary["overall"]
    passed_gate = bool(
        overall["non_finite_episodes"] == 0
        and overall["oob_frames"] == 0
        and overall["slew_exceed_frames"] == 0
    )
    summary["shadow_gate_passed"] = passed_gate
    return summary


def evaluate_closed_loop_multi_task_arm(
    specs: list[MultiTaskScenarioSpec],
    *,
    arm_name: str,
    bc_obj_factory: Any = None,
) -> dict[str, Any]:
    """Run closed-loop experiments across multi-task specs, keeping writer metrics strictly segregated."""
    overall_q: list[np.ndarray] = []
    overall_ee: list[np.ndarray] = []
    fam_q: dict[str, list[np.ndarray]] = {}
    fam_ee: dict[str, list[np.ndarray]] = {}
    fam_bc_q: dict[str, list[np.ndarray]] = {}
    fam_bc_ee: dict[str, list[np.ndarray]] = {}
    fam_bc_steps: dict[str, int] = {}
    fam_post_warmup: dict[str, int] = {}
    fam_fallbacks: dict[str, dict[str, int]] = {}
    fam_warnings: dict[str, int] = {}

    writer_q: dict[str, list[np.ndarray]] = {"bc_policy": [], "sine_wave_controller": [], "recovery_manager": []}
    writer_ee: dict[str, list[np.ndarray]] = {"bc_policy": [], "sine_wave_controller": [], "recovery_manager": []}
    writer_du: dict[str, list[np.ndarray]] = {"bc_policy": [], "sine_wave_controller": [], "recovery_manager": []}

    bc_steps_total = 0
    teacher_steps_total = 0
    recovery_steps_total = 0
    eligible_post_warmup_total = 0
    warn_events_total = 0
    crit_steps_total = 0
    safe_hold_total = 0
    rec_comp_total = 0
    fallbacks_total: dict[str, int] = {}
    latencies: list[float] = []
    unsafe_rec_writes = 0
    invalid_ctrl = False
    slew_violations = 0
    step_mismatches = 0
    per_episode: list[dict[str, Any]] = []

    for spec in specs:
        ctrl = spec.controller.clone()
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
                sensor_faults=spec.sensor_faults,
                enable_trace_recording=False,
                episode_index=spec.episode_index,
                initial_qpos=spec.initial_qpos,
                seed=spec.seed,
                episode_category=spec.family,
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
        q_des, ee_des = compute_reference_trajectory_points(spec.controller, sim_times, spec.initial_qpos, 0.0)
        qe = np.abs(q_act - q_des)
        ee = np.linalg.norm(ee_act - ee_des, axis=1)

        overall_q.append(qe)
        overall_ee.append(ee)
        fam_q.setdefault(spec.family, []).append(qe)
        fam_ee.setdefault(spec.family, []).append(ee)

        ep_warn = int(div_mon.summary().event_count)
        ep_crit = sum(1 for r in div_mon.get_history() if r.state == DivergenceState.CRITICAL)
        ep_holds = int(rec_mon.summary().safe_hold_entries)
        ep_comps = int(rec_mon.summary().recovery_completions)
        warn_events_total += ep_warn
        fam_warnings[spec.family] = fam_warnings.get(spec.family, 0) + ep_warn
        crit_steps_total += ep_crit
        safe_hold_total += ep_holds
        rec_comp_total += ep_comps

        ep_expected = int(round(spec.duration_s * 500.0))
        if bc_ctrl is not None:
            bs = bc_ctrl.summary()
            ep_actual = int(bs.bc_enabled_steps + bs.teacher_steps + bs.recovery_steps)
            if ep_actual not in (ep_expected, ep_expected + 1):
                step_mismatches += 1
        else:
            ep_actual = ep_expected
        ep_post = max(0, ep_actual - 30)
        eligible_post_warmup_total += ep_post
        fam_post_warmup[spec.family] = fam_post_warmup.get(spec.family, 0) + ep_post

        ep_fbs: list[str] = []
        ep_bc = 0
        if bc_ctrl is not None:
            bs = bc_ctrl.summary()
            ep_bc = int(bs.bc_enabled_steps)
            bc_steps_total += ep_bc
            teacher_steps_total += bs.teacher_steps
            recovery_steps_total += bs.recovery_steps
            fam_bc_steps[spec.family] = fam_bc_steps.get(spec.family, 0) + ep_bc

            for ev in bc_ctrl.get_events():
                if ev.event_type == "FALLBACK":
                    ep_fbs.append(ev.reason)
                    fallbacks_total[ev.reason] = fallbacks_total.get(ev.reason, 0) + 1
                    fbd = fam_fallbacks.setdefault(spec.family, {})
                    fbd[ev.reason] = fbd.get(ev.reason, 0) + 1

            state_idx_by_time = {round(t, 3): i for i, t in enumerate(sim_times)}
            idx_by_w: dict[str, list[int]] = {"bc_policy": [], "sine_wave_controller": [], "recovery_manager": []}
            cont_u: list[tuple[str, list[list[float]]]] = []
            prev_w = None
            for r in bc_ctrl.get_records():
                if r.inference_latency_ms is not None:
                    latencies.append(float(r.inference_latency_ms))
                if r.recovery_state != "NORMAL" and r.active_writer != "recovery_manager":
                    unsafe_rec_writes += 1
                if any(not np.isfinite(v) or abs(v) > JOINT_LIMIT_RAD + 1e-6 for v in r.applied_action):
                    invalid_ctrl = True
                mi = state_idx_by_time.get(round(float(r.sim_time), 3))
                if mi is not None:
                    idx_by_w[r.active_writer].append(mi)
                if r.active_writer == prev_w and cont_u:
                    cont_u[-1][1].append(list(r.applied_action))
                else:
                    cont_u.append((r.active_writer, [list(r.applied_action)]))
                    prev_w = r.active_writer

            for wn, ilist in idx_by_w.items():
                if ilist:
                    ia = np.asarray(ilist, dtype=np.int64)
                    writer_q[wn].append(qe[ia])
                    writer_ee[wn].append(ee[ia])
                    if wn == "bc_policy":
                        fam_bc_q.setdefault(spec.family, []).append(qe[ia])
                        fam_bc_ee.setdefault(spec.family, []).append(ee[ia])
            for wn, seq in cont_u:
                if len(seq) >= 2:
                    du = np.diff(np.asarray(seq, dtype=np.float64), axis=0)
                    writer_du[wn].append(du)
                    if wn == "bc_policy" and float(np.max(np.abs(du))) > 0.25 + 1e-6:
                        slew_violations += 1
        else:
            teacher_steps_total += ep_actual

        per_episode.append(
            {
                "episode_index": spec.episode_index,
                "seed": spec.seed,
                "family": spec.family,
                "duration_s": spec.duration_s,
                "joint_mae_rad": float(np.mean(qe)),
                "joint_max_err_rad": float(np.max(qe)),
                "ee_mae_m": float(np.mean(ee)),
                "warning_events": ep_warn,
                "critical_steps": ep_crit,
                "safe_hold_entries": ep_holds,
                "recovery_completions": ep_comps,
                "bc_steps": ep_bc,
                "bc_uptime_pct": float(100.0 * ep_bc / max(1, ep_post)),
                "fallbacks": ep_fbs,
            }
        )

    by_family = {}
    for fam in fam_q:
        by_family[fam] = {
            "full_episode": _compute_tracking_stats(fam_q[fam], fam_ee[fam]),
            "bc_only": _compute_tracking_stats(fam_bc_q.get(fam, []), fam_bc_ee.get(fam, [])),
            "bc_uptime_pct": float(100.0 * fam_bc_steps.get(fam, 0) / max(1, fam_post_warmup.get(fam, 1))),
            "bc_duration_s": float(fam_bc_steps.get(fam, 0)) * 0.002,
            "warning_events": fam_warnings.get(fam, 0),
            "fallbacks": fam_fallbacks.get(fam, {}),
        }

    lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else None
    return {
        "arm": arm_name,
        "overall_full_episode": {
            **_compute_tracking_stats(overall_q, overall_ee),
            "warning_events": warn_events_total,
            "critical_steps": crit_steps_total,
            "safe_hold_entries": safe_hold_total,
            "recovery_completions": rec_comp_total,
        },
        "segregated_by_writer": {
            wn: {
                **_compute_tracking_stats(writer_q[wn], writer_ee[wn]),
                "action_deltas": _compute_action_delta_stats(writer_du[wn]),
            }
            for wn in ("bc_policy", "sine_wave_controller", "recovery_manager")
        },
        "uptime_and_fallbacks": {
            "eligible_post_warmup_steps": eligible_post_warmup_total,
            "bc_500hz_steps": bc_steps_total,
            "bc_duration_s": float(bc_steps_total) * 0.002,
            "bc_post_warmup_uptime_pct": float(100.0 * bc_steps_total / max(1, eligible_post_warmup_total)),
            "teacher_500hz_steps": teacher_steps_total,
            "recovery_500hz_steps": recovery_steps_total,
            "fallbacks": fallbacks_total,
            "total_fallbacks": int(sum(fallbacks_total.values())),
        },
        "by_family": by_family,
        "inference_latency_ms": (
            {
                "mean_ms": float(np.mean(lat_arr)),
                "p95_ms": float(np.percentile(lat_arr, 95)),
                "max_ms": float(np.max(lat_arr)),
            }
            if lat_arr is not None
            else None
        ),
        "safety_checks": {
            "unsafe_recovery_writes": unsafe_rec_writes,
            "invalid_ctrl_detected": invalid_ctrl,
            "slew_violations_applied": slew_violations,
            "single_writer_step_mismatch_episodes": step_mismatches,
        },
        "per_episode": per_episode,
    }


def evaluate_stress_edge_probes(
    *,
    v3_c_dir: Path = V3_C_DIR,
    project_root: Path = Path("."),
) -> list[dict[str, Any]]:
    """Evaluate 4 boundary/stress probes (seeds 60600..60603) for Step 6 error diagnosis."""
    forbidden = collect_11a_forbidden_seeds(project_root)
    ckpt = v3_c_dir / "checkpoint.pt"
    stats = v3_c_dir / "normalization_stats.json"
    specs = [
        (
            "fast_ptp_0.45s",
            60600,
            PointToPointSmoothController((-0.90, -0.20), (0.95, -1.20), start_delay_s=0.10, move_duration_s=0.45),
            (-0.90, -0.20),
            2.5,
            0.0,
        ),
        (
            "fast_lissajous_1to2_1.1Hz",
            60601,
            CoordinatedJointController(
                shoulder_center=0.0,
                elbow_center=-0.60,
                shoulder_amplitude=0.70,
                elbow_amplitude=0.55,
                base_freq_hz=0.55,
                elbow_freq_multiplier=2,
            ),
            None,
            4.0,
            0.0,
        ),
        (
            "unblended_step_hold",
            60602,
            HoldPositionController((0.65, -0.95)),
            (0.0, 0.0),
            3.0,
            0.0,
        ),
        (
            "blended_offset_hold_0.5s",
            60603,
            HoldPositionController((0.65, -0.95)),
            (0.0, 0.0),
            3.0,
            0.5,
        ),
    ]
    out: list[dict[str, Any]] = []
    for name, seed, ctrl, q0, dur, blend in specs:
        if seed in forbidden:
            raise RuntimeError(f"Stress probe seed collision: {seed}")
        init_q = ctrl.episode_start_state.joint_positions if q0 is None else q0
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats))
        run_simulation(
            SimulationConfig(
                show_viewer=False,
                duration_s=dur,
                monitor_hz=50.0,
                realtime=False,
                verbose=False,
                enable_divergence_monitor=True,
                enable_recovery_manager=True,
                initial_qpos=init_q,
                corrective_blend_duration_s=blend,
                seed=seed,
                episode_category=name,
                enable_bc_control=True,
            ),
            controller=ctrl.clone(),
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            bc_controller=bc_ctrl,
        )
        states = mon.get_history()
        ts = [float(s.sim_time) for s in states]
        qa = np.asarray([[s.joint_positions["shoulder"], s.joint_positions["elbow"]] for s in states])
        qd, _ = compute_reference_trajectory_points(ctrl, ts, init_q, blend)
        qe = np.abs(qa - qd)
        bs = bc_ctrl.summary()
        fbs = [{"t": round(float(ev.sim_time), 3), "reason": ev.reason} for ev in bc_ctrl.get_events() if ev.event_type == "FALLBACK"]
        out.append(
            {
                "probe": name,
                "seed": seed,
                "duration_s": dur,
                "joint_mae_rad": float(np.mean(qe)),
                "joint_max_err_rad": float(np.max(qe)),
                "bc_steps": int(bs.bc_enabled_steps),
                "teacher_steps": int(bs.teacher_steps),
                "recovery_steps": int(bs.recovery_steps),
                "warning_events": int(div_mon.summary().event_count),
                "fallbacks": fbs,
            }
        )
    return out


def run_multi_task_generalization_study(
    *,
    v3_c_dir: Path = V3_C_DIR,
    output_json: Path = DEFAULT_MULTI_TASK_JSON,
    project_root: Path = Path("."),
) -> dict[str, Any]:
    """Run Steps 1-6 of Milestone 11A end-to-end without modifying v3_c checkpoint."""
    ckpt = v3_c_dir / "checkpoint.pt"
    stats = v3_c_dir / "normalization_stats.json"
    pre_hashes = {
        "checkpoint_pt": sha256_file(ckpt),
        "normalization_stats_json": sha256_file(stats),
        "model_config_json": sha256_file(v3_c_dir / "model_config.json"),
    }

    specs = build_multi_task_scenarios(project_root=project_root)
    consistency = verify_reference_consistency(specs)
    if not consistency["all_verified"]:
        raise RuntimeError(f"Position/velocity consistency failed: {consistency}")

    # Step 4: Shadow evaluation MUST pass prior to supervised closed-loop tests.
    shadow_results = run_shadow_generalization(specs, v3_c_dir=v3_c_dir)
    if not shadow_results["shadow_gate_passed"]:
        raise RuntimeError(f"Shadow generalization gate failed: {shadow_results['overall']}")

    # Step 5: Closed-loop matched comparison + multi-task safety fault probes.
    ref_arm = evaluate_closed_loop_multi_task_arm(specs, arm_name="ReferenceController", bc_obj_factory=None)
    bc_arm = evaluate_closed_loop_multi_task_arm(
        specs,
        arm_name="BC_v3_C",
        bc_obj_factory=lambda: SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats)),
    )
    safety_probes = build_multi_task_safety_probes(project_root=project_root)
    safety_probe_res = evaluate_closed_loop_multi_task_arm(
        safety_probes,
        arm_name="BC_v3_C_safety_probes",
        bc_obj_factory=lambda: SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats)),
    )
    stress_probes = evaluate_stress_edge_probes(v3_c_dir=v3_c_dir, project_root=project_root)

    post_hashes = {
        "checkpoint_pt": sha256_file(ckpt),
        "normalization_stats_json": sha256_file(stats),
        "model_config_json": sha256_file(v3_c_dir / "model_config.json"),
    }
    if post_hashes != pre_hashes:
        raise RuntimeError("v3_c checkpoint or stats mutated during study!")

    scenario_manifest = [
        {
            "episode_index": s.episode_index,
            "seed": s.seed,
            "family": s.family,
            "duration_s": s.duration_s,
            "initial_qpos": list(s.initial_qpos),
        }
        for s in specs
    ]

    payload = {
        "milestone": "11A",
        "frozen_v3_c_hashes": pre_hashes,
        "post_run_hash_verified": True,
        "num_scenarios": len(specs),
        "families": list(TRAJECTORY_FAMILY_NAMES),
        "scenario_manifest": scenario_manifest,
        "reference_consistency": consistency,
        "shadow_generalization": shadow_results,
        "closed_loop_reference": ref_arm,
        "closed_loop_bc_v3_c": bc_arm,
        "closed_loop_safety_probes": safety_probe_res,
        "stress_edge_probes": stress_probes,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
