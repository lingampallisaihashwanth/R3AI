"""Milestone 11B: Operating Envelope Qualification for frozen Residual-Anchor BC v3-C."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from r3ai.bc_v3_qualification import (
    V3_C_DIR,
    _compute_action_delta_stats,
    _compute_tracking_stats,
    sha256_file,
)
from r3ai.bc_v3_runtime import BCV3ControlConfig, SupervisedBCV3Controller
from r3ai.controller import BaseReferenceTrajectoryController, SineWaveController
from r3ai.monitor import StateMonitor
from r3ai.multi_task_generalization import collect_11a_forbidden_seeds
from r3ai.reference_trajectories import (
    CoordinatedJointController,
    HoldPositionController,
    PiecewiseSmoothController,
    PointToPointSmoothController,
    compute_reference_trajectory_points,
)
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

DEFAULT_ENVELOPE_JSON = Path("artifacts/bc_v3/v3_c_operating_envelope.json")


@dataclass(frozen=True)
class EnvelopeScenarioSpec:
    """Single controlled operating-envelope sweep scenario."""

    episode_index: int
    seed: int
    sweep_axis: str
    family: str
    label: str
    sweep_value: float | str
    controller: BaseReferenceTrajectoryController
    initial_qpos: tuple[float, float]
    duration_s: float
    corrective_blend_duration_s: float = 0.0
    is_boundary_case: bool = False


def collect_11b_forbidden_seeds(project_root: Path = Path(".")) -> set[int]:
    """Exclude all prior datasets and Milestones 9C..11A seeds (`5100..60999`)."""
    used = collect_11a_forbidden_seeds(project_root)
    used.update(range(60000, 61000))
    return used


def verify_envelope_continuity(specs: list[EnvelopeScenarioSpec]) -> dict[str, Any]:
    """Verify exact mathematical pos/vel consistency across all sweep scenarios."""
    dt = 1e-5
    max_vel_err = 0.0
    max_step_jump = 0.0
    for spec in specs:
        c = spec.controller.clone()
        if spec.corrective_blend_duration_s > 0.0:
            c.begin_blend_from(
                {"shoulder": spec.initial_qpos[0], "elbow": spec.initial_qpos[1]},
                sim_time=0.0,
                blend_duration_s=spec.corrective_blend_duration_s,
            )
        prev_q = np.asarray(c.desired_joint_positions(0.0), dtype=np.float64)
        for t in np.linspace(0.002, spec.duration_s, int(round(spec.duration_s * 500))):
            q = np.asarray(c.desired_joint_positions(float(t)), dtype=np.float64)
            max_step_jump = max(max_step_jump, float(np.max(np.abs(q - prev_q))))
            prev_q = q
        for t in np.linspace(0.03, spec.duration_s - 0.03, 60):
            # Avoid evaluating centered FD across exact blend end where acceleration has finite step.
            if spec.corrective_blend_duration_s > 0.0 and abs(float(t) - spec.corrective_blend_duration_s) < 1e-3:
                continue
            qp = np.asarray(c.desired_joint_positions(float(t) + dt), dtype=np.float64)
            qm = np.asarray(c.desired_joint_positions(float(t) - dt), dtype=np.float64)
            fd_v = (qp - qm) / (2.0 * dt)
            an_v = np.asarray(c.desired_joint_velocities(float(t)), dtype=np.float64)
            max_vel_err = max(max_vel_err, float(np.max(np.abs(fd_v - an_v))))
    return {
        "max_pos_vel_consistency_err_rad_s": float(max_vel_err),
        "max_500hz_step_jump_rad": float(max_step_jump),
        "all_verified": bool(max_vel_err < 1e-4),
    }


def classify_envelope_result(
    *,
    bc_uptime_pct: float,
    fallbacks: list[str],
    warning_events: int,
    bc_only_mae_rad: float | None,
    bc_only_max_err_rad: float | None,
) -> str:
    """Deterministically classify a scenario outcome inside the operating envelope."""
    if any(r == "INPUT_OOD_RANGE" for r in fallbacks):
        return "GATED_OOD"
    if any(r == "SLEW_LIMIT_EXCEEDED" for r in fallbacks):
        return "GATED_SLEW"
    if any(r.startswith(("DIVERGENCE_", "RECOVERY_")) for r in fallbacks):
        return "GATED_DIVERGENCE"
    if fallbacks:
        return "GATED_OTHER"
    if bc_uptime_pct >= 99.9 and warning_events == 0:
        if (bc_only_mae_rad is not None and bc_only_mae_rad > 0.025) or (
            bc_only_max_err_rad is not None and bc_only_max_err_rad > 0.06
        ):
            return "DEGRADED_HIGH_LAG"
        return "SUPPORTED_CLEAN"
    return "PARTIAL_OTHER"


def build_operating_envelope_scenarios(
    project_root: Path = Path("."),
) -> list[EnvelopeScenarioSpec]:
    """Build controlled parameter sweeps and 5-family boundary scenarios (`seeds 70000..70899`)."""
    forbidden = collect_11b_forbidden_seeds(project_root)
    specs: list[EnvelopeScenarioSpec] = []
    ep_idx = 0

    def _add(spec: EnvelopeScenarioSpec) -> None:
        if spec.seed in forbidden or any(s.seed == spec.seed for s in specs):
            raise RuntimeError(f"Seed collision in Milestone 11B: {spec.seed}")
        specs.append(spec)

    # 1. Trajectory amplitude sweep (seeds 70000..70006, f=0.35Hz, center=(0.0, -0.50)).
    for i, amp in enumerate((0.15, 0.35, 0.55, 0.75, 0.95, 1.15, 1.35)):
        ctrl = SineWaveController(
            shoulder_center=0.0,
            shoulder_amplitude=amp,
            shoulder_freq_hz=0.35,
            elbow_center=-0.50,
            elbow_amplitude=min(amp, 1.25),
            elbow_freq_hz=0.35,
            enable_feedforward=True,
        )
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70000 + i,
                sweep_axis="amplitude",
                family="sinusoidal_tracking",
                label=f"amp_{amp:.2f}rad",
                sweep_value=amp,
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=4.5,
                is_boundary_case=(amp >= 0.95),
            )
        )
        ep_idx += 1

    # 2. Trajectory frequency sweep (seeds 70100..70106, amp=0.60rad, center=(0.10, -0.55)).
    for i, freq in enumerate((0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00)):
        ctrl = SineWaveController(
            shoulder_center=0.10,
            shoulder_amplitude=0.60,
            shoulder_freq_hz=freq,
            elbow_center=-0.55,
            elbow_amplitude=0.60,
            elbow_freq_hz=freq,
            enable_feedforward=True,
        )
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70100 + i,
                sweep_axis="frequency",
                family="sinusoidal_tracking",
                label=f"freq_{freq:.2f}Hz",
                sweep_value=freq,
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=4.5,
                is_boundary_case=(freq >= 0.70),
            )
        )
        ep_idx += 1

    # 3. Point-to-point duration sweep (large 1.4rad move 70200..70206 + short 0.6rad move 70207..70209).
    for i, dur_move in enumerate((3.00, 2.00, 1.40, 1.00, 0.75, 0.55, 0.40)):
        ctrl = PointToPointSmoothController(
            start_qpos=(-0.65, -0.35),
            goal_qpos=(0.75, -1.05),
            start_delay_s=0.15,
            move_duration_s=dur_move,
            enable_feedforward=True,
        )
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70200 + i,
                sweep_axis="ptp_duration_large_1.4rad",
                family="point_to_point_smooth",
                label=f"ptp_1.4rad_{dur_move:.2f}s",
                sweep_value=dur_move,
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=max(3.5, dur_move + 1.0),
                is_boundary_case=(dur_move <= 0.75),
            )
        )
        ep_idx += 1

    for i, dur_move in enumerate((0.80, 0.50, 0.35)):
        ctrl = PointToPointSmoothController(
            start_qpos=(-0.25, -0.50),
            goal_qpos=(0.35, -0.80),
            start_delay_s=0.15,
            move_duration_s=dur_move,
            enable_feedforward=True,
        )
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70207 + i,
                sweep_axis="ptp_duration_short_0.6rad",
                family="point_to_point_smooth",
                label=f"ptp_0.6rad_{dur_move:.2f}s",
                sweep_value=dur_move,
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=3.5,
                is_boundary_case=(dur_move <= 0.50),
            )
        )
        ep_idx += 1

    # 4. Initial shoulder sweep: blended across [-1.60..+1.75] (70300..70306) & unblended offsets (70307..70310).
    c_sh_base = SineWaveController(
        shoulder_center=0.20, shoulder_amplitude=0.50, shoulder_freq_hz=0.35,
        elbow_center=-0.60, elbow_amplitude=0.50, elbow_freq_hz=0.45, enable_feedforward=True,
    )
    t0_sh = c_sh_base.target_at(0.0)
    for i, q0_sh in enumerate((-1.60, -1.00, -0.40, 0.20, 0.80, 1.40, 1.75)):
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70300 + i,
                sweep_axis="initial_shoulder_blended",
                family="sinusoidal_tracking",
                label=f"init_sh_{q0_sh:+.2f}_blend0.8s",
                sweep_value=q0_sh,
                controller=c_sh_base.clone(),
                initial_qpos=(q0_sh, t0_sh.elbow_rad),
                duration_s=4.5,
                corrective_blend_duration_s=0.8,
                is_boundary_case=(abs(q0_sh - t0_sh.shoulder_rad) >= 1.2),
            )
        )
        ep_idx += 1

    for i, d_sh in enumerate((0.00, 0.10, 0.20, 0.40)):
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70307 + i,
                sweep_axis="initial_shoulder_unblended",
                family="sinusoidal_tracking",
                label=f"init_sh_offset_{d_sh:+.2f}_unblended",
                sweep_value=d_sh,
                controller=c_sh_base.clone(),
                initial_qpos=(t0_sh.shoulder_rad + d_sh, t0_sh.elbow_rad),
                duration_s=4.0,
                corrective_blend_duration_s=0.0,
                is_boundary_case=(d_sh >= 0.20),
            )
        )
        ep_idx += 1

    # 5. Initial elbow sweep: blended across [-1.75..+1.40] (70400..70406) & unblended offsets (70407..70410).
    for i, q0_el in enumerate((-1.75, -1.30, -0.80, -0.30, 0.20, 0.80, 1.40)):
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70400 + i,
                sweep_axis="initial_elbow_blended",
                family="sinusoidal_tracking",
                label=f"init_el_{q0_el:+.2f}_blend0.8s",
                sweep_value=q0_el,
                controller=c_sh_base.clone(),
                initial_qpos=(t0_sh.shoulder_rad, q0_el),
                duration_s=4.5,
                corrective_blend_duration_s=0.8,
                is_boundary_case=(q0_el <= -1.30 or q0_el >= 0.80),
            )
        )
        ep_idx += 1

    for i, d_el in enumerate((0.00, 0.10, 0.20, 0.40)):
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70407 + i,
                sweep_axis="initial_elbow_unblended",
                family="sinusoidal_tracking",
                label=f"init_el_offset_{d_el:+.2f}_unblended",
                sweep_value=d_el,
                controller=c_sh_base.clone(),
                initial_qpos=(t0_sh.shoulder_rad, t0_sh.elbow_rad + d_el),
                duration_s=4.0,
                corrective_blend_duration_s=0.0,
                is_boundary_case=(d_el >= 0.20),
            )
        )
        ep_idx += 1

    # 6. Cosine blend duration sweep for large (+0.65, -0.65) initial offset (70500..70507).
    blend_start = (t0_sh.shoulder_rad + 0.65, t0_sh.elbow_rad - 0.65)
    for i, bdur in enumerate((0.00, 0.12, 0.20, 0.30, 0.45, 0.65, 0.90, 1.40)):
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70500 + i,
                sweep_axis="blend_duration",
                family="sinusoidal_tracking",
                label=f"blend_{bdur:.2f}s",
                sweep_value=bdur,
                controller=c_sh_base.clone(),
                initial_qpos=blend_start,
                duration_s=4.5,
                corrective_blend_duration_s=bdur,
                is_boundary_case=(bdur <= 0.30),
            )
        )
        ep_idx += 1

    # 7. Joint trajectory phase sweep (70600..70605).
    phases = (
        ("0_0", 0.0, 0.0),
        ("pi4_-pi4", 0.25 * math.pi, -0.25 * math.pi),
        ("pi2_pi2", 0.5 * math.pi, 0.5 * math.pi),
        ("pi_-pi2", math.pi, -0.5 * math.pi),
        ("-pi2_pi4", -0.5 * math.pi, 0.25 * math.pi),
        ("3pi4_-3pi4", 0.75 * math.pi, -0.75 * math.pi),
    )
    for i, (pname, psh, pel) in enumerate(phases):
        ctrl = SineWaveController(
            shoulder_center=0.10, shoulder_amplitude=0.60, shoulder_freq_hz=0.40, shoulder_phase_rad=psh,
            elbow_center=-0.55, elbow_amplitude=0.60, elbow_freq_hz=0.45, elbow_phase_rad=pel,
            enable_feedforward=True,
        )
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70600 + i,
                sweep_axis="phase",
                family="sinusoidal_tracking",
                label=f"phase_{pname}",
                sweep_value=pname,
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=4.5,
                is_boundary_case=False,
            )
        )
        ep_idx += 1

    # 8. Remaining category nominal + boundary suites (Hold 70700..70704, Piecewise 70710..70713, Coordinated 70720..70724).
    hold_cases = [
        ("hold_upright_0_0", (0.00, 0.00), False),
        ("hold_mid_0.4_-0.7", (0.40, -0.70), False),
        ("hold_far_1.5_-1.0", (1.50, -1.00), True),
        ("hold_folded_0.8_-1.9", (0.80, -1.90), True),
        ("hold_extreme_-1.75_1.65", (-1.75, 1.65), True),
    ]
    for i, (lbl, hq, bflag) in enumerate(hold_cases):
        ctrl = HoldPositionController(hold_qpos=hq, enable_feedforward=True)
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70700 + i,
                sweep_axis="hold_workspace",
                family="hold_position_tracking",
                label=lbl,
                sweep_value=f"({hq[0]:+.2f},{hq[1]:+.2f})",
                controller=ctrl,
                initial_qpos=hq,
                duration_s=3.5,
                is_boundary_case=bflag,
            )
        )
        ep_idx += 1

    pw_cases = [
        ("pw_smooth_1.3s_moves", ((0.0, -0.5), (0.7, -1.0), (-0.6, -0.4), (0.2, -0.7)), (1.3, 1.3, 1.2), (0.25, 0.30, 0.30, 0.40), 5.0, False),
        ("pw_moderate_0.9s_moves", ((0.0, -0.4), (0.8, -1.1), (-0.7, -0.3), (0.1, -0.8)), (0.9, 0.9, 0.9), (0.20, 0.25, 0.25, 0.40), 4.2, False),
        ("pw_fast_0.6s_moves", ((0.0, -0.4), (0.8, -1.1), (-0.7, -0.3), (0.1, -0.8)), (0.6, 0.6, 0.6), (0.20, 0.25, 0.25, 0.40), 3.6, True),
        ("pw_rapid_0.45s_moves", ((-0.6, -0.3), (0.8, -1.2), (-0.7, -0.2)), (0.45, 0.45), (0.20, 0.30, 0.50), 2.5, True),
    ]
    for i, (lbl, wps, moves, dwells, dur, bflag) in enumerate(pw_cases):
        ctrl = PiecewiseSmoothController(waypoints=wps, move_durations_s=moves, dwell_durations_s=dwells, enable_feedforward=True)
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70710 + i,
                sweep_axis="piecewise_speed",
                family="piecewise_smooth_movement",
                label=lbl,
                sweep_value=moves[0],
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=dur,
                is_boundary_case=bflag,
            )
        )
        ep_idx += 1

    coord_cases = [
        ("coord_1to1_0.35Hz", 1, 0.35, 0.60, 0.55, False),
        ("coord_1to2_0.30Hz", 2, 0.30, 0.60, 0.48, False),
        ("coord_1to2_0.45Hz", 2, 0.45, 0.60, 0.48, False),
        ("coord_1to2_0.60Hz", 2, 0.60, 0.60, 0.48, True),
        ("coord_1to2_0.75Hz", 2, 0.75, 0.60, 0.48, True),
    ]
    for i, (lbl, mult, freq, a0, a1, bflag) in enumerate(coord_cases):
        ctrl = CoordinatedJointController(
            shoulder_center=0.0, elbow_center=-0.60,
            shoulder_amplitude=a0, elbow_amplitude=a1,
            base_freq_hz=freq, elbow_freq_multiplier=mult,
            enable_feedforward=True,
        )
        _add(
            EnvelopeScenarioSpec(
                episode_index=ep_idx,
                seed=70720 + i,
                sweep_axis="coordinated_harmonic",
                family="coordinated_two_joint",
                label=lbl,
                sweep_value=f"{mult}x@{freq:.2f}Hz",
                controller=ctrl,
                initial_qpos=ctrl.episode_start_state.joint_positions,
                duration_s=4.5,
                is_boundary_case=bflag,
            )
        )
        ep_idx += 1

    return specs


def evaluate_envelope_scenarios(
    specs: list[EnvelopeScenarioSpec],
    *,
    v3_c_dir: Path = V3_C_DIR,
) -> list[dict[str, Any]]:
    """Run all operating-envelope scenarios with frozen BC v3-C and segregated metrics."""
    ckpt = v3_c_dir / "checkpoint.pt"
    stats = v3_c_dir / "normalization_stats.json"
    results: list[dict[str, Any]] = []

    for spec in specs:
        ctrl = spec.controller.clone()
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats))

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
                corrective_blend_duration_s=spec.corrective_blend_duration_s,
                seed=spec.seed,
                episode_category=spec.sweep_axis,
                enable_bc_control=True,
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
        q_des, ee_des = compute_reference_trajectory_points(
            spec.controller,
            sim_times,
            spec.initial_qpos,
            spec.corrective_blend_duration_s,
        )
        qe = np.abs(q_act - q_des)
        ee = np.linalg.norm(ee_act - ee_des, axis=1)

        bs = bc_ctrl.summary()
        actual_steps = int(bs.bc_enabled_steps + bs.teacher_steps + bs.recovery_steps)
        expected_steps = int(round(spec.duration_s * 500.0))
        if actual_steps not in (expected_steps, expected_steps + 1):
            raise RuntimeError(f"Single-writer step mismatch in {spec.label}: {actual_steps} vs {expected_steps}")
        eligible_post = max(1, actual_steps - 30)
        uptime_pct = float(100.0 * bs.bc_enabled_steps / eligible_post)

        # Strictly segregate BC-controlled vs fallback/teacher vs RecoveryManager frames.
        state_idx_by_time = {round(t, 3): i for i, t in enumerate(sim_times)}
        idx_by_writer: dict[str, list[int]] = {"bc_policy": [], "sine_wave_controller": [], "recovery_manager": []}
        unsafe_rec = 0
        invalid_ctrl = False
        slew_violations = 0
        prev_bc_u: np.ndarray | None = None

        for r in bc_ctrl.get_records():
            if r.recovery_state != "NORMAL" and r.active_writer != "recovery_manager":
                unsafe_rec += 1
            if any(not np.isfinite(v) or abs(v) > JOINT_LIMIT_RAD + 1e-6 for v in r.applied_action):
                invalid_ctrl = True
            mi = state_idx_by_time.get(round(float(r.sim_time), 3))
            if mi is not None:
                idx_by_writer[r.active_writer].append(mi)
            if r.active_writer == "bc_policy":
                cur_u = np.asarray(r.applied_action, dtype=np.float64)
                if prev_bc_u is not None and float(np.max(np.abs(cur_u - prev_bc_u))) > 0.25 + 1e-6:
                    slew_violations += 1
                prev_bc_u = cur_u
            else:
                prev_bc_u = None

        bc_stats = _compute_tracking_stats(
            [qe[np.asarray(idx_by_writer["bc_policy"])]] if idx_by_writer["bc_policy"] else [],
            [ee[np.asarray(idx_by_writer["bc_policy"])]] if idx_by_writer["bc_policy"] else [],
        )
        non_bc_idxs = idx_by_writer["sine_wave_controller"] + idx_by_writer["recovery_manager"]
        non_bc_stats = _compute_tracking_stats(
            [qe[np.asarray(non_bc_idxs)]] if non_bc_idxs else [],
            [ee[np.asarray(non_bc_idxs)]] if non_bc_idxs else [],
        )
        full_stats = _compute_tracking_stats([qe], [ee])

        fb_events = [ev for ev in bc_ctrl.get_events() if ev.event_type == "FALLBACK"]
        fb_reasons = [ev.reason for ev in fb_events]
        ood_fbs = sum(1 for r in fb_reasons if r == "INPUT_OOD_RANGE")
        slew_fbs = sum(1 for r in fb_reasons if r == "SLEW_LIMIT_EXCEEDED")
        div_fbs = sum(1 for r in fb_reasons if r.startswith("DIVERGENCE_"))

        warn_events = int(div_mon.summary().event_count)
        rec_sum = rec_mon.summary()

        envelope_class = classify_envelope_result(
            bc_uptime_pct=uptime_pct,
            fallbacks=fb_reasons,
            warning_events=warn_events,
            bc_only_mae_rad=bc_stats["joint_mae_rad"],
            bc_only_max_err_rad=bc_stats["joint_max_err_rad"],
        )

        results.append(
            {
                "episode_index": spec.episode_index,
                "seed": spec.seed,
                "sweep_axis": spec.sweep_axis,
                "family": spec.family,
                "label": spec.label,
                "sweep_value": spec.sweep_value,
                "is_boundary_case": spec.is_boundary_case,
                "envelope_class": envelope_class,
                "duration_s": spec.duration_s,
                "bc_active_duration_s": float(bs.bc_enabled_steps) * 0.002,
                "bc_post_warmup_uptime_pct": uptime_pct,
                "bc_only": bc_stats,
                "fallback_and_recovery_frames": non_bc_stats,
                "full_episode": full_stats,
                "fallbacks": fb_reasons,
                "ood_fallbacks": ood_fbs,
                "slew_fallbacks": slew_fbs,
                "divergence_fallbacks": div_fbs,
                "first_fallback_time_s": float(fb_events[0].sim_time) if fb_events else None,
                "first_fallback_reason": fb_reasons[0] if fb_reasons else None,
                "divergence_warnings": warn_events,
                "safe_hold_entries": int(rec_sum.safe_hold_entries),
                "recovery_completions": int(rec_sum.recovery_completions),
                "latency_mean_ms": float(bs.latency_mean_ms),
                "latency_p95_ms": float(bs.latency_p95_ms),
                "latency_max_ms": float(bs.latency_max_ms),
                "safety": {
                    "unsafe_recovery_writes": unsafe_rec,
                    "invalid_ctrl_detected": invalid_ctrl,
                    "slew_violations_applied": slew_violations,
                },
            }
        )
    return results


def summarize_operating_envelope(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize exact sweep boundaries, fallback counts, and safety status."""
    by_axis: dict[str, list[dict[str, Any]]] = {}
    by_family: dict[str, list[dict[str, Any]]] = {}
    class_counts: dict[str, int] = {}
    for r in records:
        by_axis.setdefault(r["sweep_axis"], []).append(r)
        by_family.setdefault(r["family"], []).append(r)
        c = r["envelope_class"]
        class_counts[c] = class_counts.get(c, 0) + 1

    axis_summary: dict[str, Any] = {}
    for ax, rows in by_axis.items():
        clean_vals = [r["sweep_value"] for r in rows if r["envelope_class"] == "SUPPORTED_CLEAN"]
        degraded_vals = [r["sweep_value"] for r in rows if r["envelope_class"] == "DEGRADED_HIGH_LAG"]
        gated = [{"label": r["label"], "value": r["sweep_value"], "class": r["envelope_class"], "reason": r["first_fallback_reason"], "t_fb": r["first_fallback_time_s"]} for r in rows if r["first_fallback_reason"] is not None]
        axis_summary[ax] = {
            "count": len(rows),
            "supported_clean_values": clean_vals,
            "degraded_high_lag_values": degraded_vals,
            "gated_cases": gated,
        }

    safety_totals = {
        "total_scenarios": len(records),
        "unsafe_recovery_writes": sum(r["safety"]["unsafe_recovery_writes"] for r in records),
        "invalid_ctrl_episodes": sum(1 for r in records if r["safety"]["invalid_ctrl_detected"]),
        "slew_violations_applied": sum(r["safety"]["slew_violations_applied"] for r in records),
        "total_ood_fallbacks": sum(r["ood_fallbacks"] for r in records),
        "total_slew_fallbacks": sum(r["slew_fallbacks"] for r in records),
        "total_divergence_fallbacks": sum(r["divergence_fallbacks"] for r in records),
        "total_safe_hold_entries": sum(r["safe_hold_entries"] for r in records),
        "total_recovery_completions": sum(r["recovery_completions"] for r in records),
    }

    return {
        "class_counts": class_counts,
        "by_sweep_axis": axis_summary,
        "by_family_counts": {fam: len(rows) for fam, rows in by_family.items()},
        "safety_totals": safety_totals,
    }


def run_operating_envelope_qualification(
    *,
    v3_c_dir: Path = V3_C_DIR,
    output_json: Path = DEFAULT_ENVELOPE_JSON,
    project_root: Path = Path("."),
) -> dict[str, Any]:
    """Execute Milestone 11B end-to-end against frozen BC v3-C checkpoint."""
    ckpt = v3_c_dir / "checkpoint.pt"
    stats = v3_c_dir / "normalization_stats.json"
    pre_hashes = {
        "checkpoint_pt": sha256_file(ckpt),
        "normalization_stats_json": sha256_file(stats),
        "model_config_json": sha256_file(v3_c_dir / "model_config.json"),
    }

    specs = build_operating_envelope_scenarios(project_root=project_root)
    continuity = verify_envelope_continuity(specs)
    if not continuity["all_verified"]:
        raise RuntimeError(f"Envelope reference continuity check failed: {continuity}")

    records = evaluate_envelope_scenarios(specs, v3_c_dir=v3_c_dir)
    summary = summarize_operating_envelope(records)

    post_hashes = {
        "checkpoint_pt": sha256_file(ckpt),
        "normalization_stats_json": sha256_file(stats),
        "model_config_json": sha256_file(v3_c_dir / "model_config.json"),
    }
    if post_hashes != pre_hashes:
        raise RuntimeError("Frozen BC v3-C artifact hashes changed during envelope sweep!")

    payload = {
        "milestone": "11B",
        "frozen_v3_c_hashes": pre_hashes,
        "post_run_hash_verified": True,
        "num_scenarios": len(specs),
        "continuity": continuity,
        "summary": summary,
        "scenarios": records,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
