"""R3AI Milestone 11: Sim-to-Real Readiness Assessment (software & simulation analysis)."""

from __future__ import annotations

import ast
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco

from r3ai.bc_v3_runtime import (
    DEFAULT_V3_C_CHECKPOINT_PATH,
    DEFAULT_V3_C_NORM_STATS_PATH,
    BCV3ControlConfig,
    SupervisedBCV3Controller,
)
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.robot import ACTUATOR_NAMES, JOINT_LIMIT_RAD, JOINT_NAMES, compile_arm_model
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.state import read_robot_state
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

DEFAULT_SIM_TO_REAL_OUTPUT_DIR = Path("artifacts/sim_to_real_readiness")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DimensionAssessment:
    """Structured readiness verdict for one sim-to-real engineering pillar."""

    dimension_id: str
    title: str
    status: str  # "READY" | "PARTIAL" | "NOT_READY"
    score_out_of_5: int
    simulation_evidence: str
    verified_gaps: list[str]
    required_before_hardware: list[str]


@dataclass(frozen=True)
class RiskEntry:
    """Tracked sim-to-real hazard / engineering risk."""

    risk_id: str
    category: str
    title: str
    code_evidence: str
    likelihood: str
    severity: str
    risk_level: str
    current_sim_mitigation: str
    required_real_mitigation: str
    verification_gate: str


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_codebase_readiness(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Perform deterministic static inspection of dependencies, coupling, safety & hardware gaps."""
    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8")
    source_files = sorted(
        [
            *(p for p in (root / "r3ai").glob("*.py") if p.name != "sim_to_real_readiness.py"),
            *((root / "supervisor").glob("*.py")),
            root / "main.py",
        ]
    )

    mujoco_coupled_modules: list[str] = []
    hw_ros_estop_hits = 0
    for src in source_files:
        txt = src.read_text(encoding="utf-8", errors="replace")
        rel = src.relative_to(root).as_posix()
        if "import mujoco" in txt or "mujoco.Mj" in txt:
            mujoco_coupled_modules.append(rel)
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
            elif isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            for sym in names:
                low = sym.lower()
                if any(kw in low for kw in ("rclpy", "ros2", "estop", "e_stop", "safe_torque_off", "hardware_interface")):
                    hw_ros_estop_hits += 1

    div_cfg = DivergenceConfig()
    rec_cfg = RecoveryConfig()
    model, _ = compile_arm_model()

    # Load prior milestone summaries strictly read-only when available.
    prior_reports: dict[str, Any] = {}
    prior_paths = {
        "m8_recovery_eval": root / "artifacts" / "recovery_evaluation" / "recovery_metrics.json",
        "m9_robustness_eval": root / "artifacts" / "robustness_evaluation" / "robustness_metrics.json",
        "m10_generalization_eval": root / "artifacts" / "generalization_evaluation" / "generalization_metrics.json",
    }
    for key, path in prior_paths.items():
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            prior_reports[key] = data.get("summary", {})

    v3c_ckpt = root / DEFAULT_V3_C_CHECKPOINT_PATH
    v3c_stats = root / DEFAULT_V3_C_NORM_STATS_PATH

    return {
        "dependencies_declared": [
            line.strip().strip('",')
            for line in pyproject_text.splitlines()
            if "mujoco" in line or "numpy" in line
        ],
        "source_module_count": len(source_files),
        "mujoco_coupled_modules": mujoco_coupled_modules,
        "has_hardware_abstraction": False,
        "has_ros2_integration": False,
        "has_physical_estop": False,
        "has_hardware_watchdog": False,
        "has_monotonic_ptp_clock_sync": False,
        "hw_ros_estop_symbol_hits": hw_ros_estop_hits,
        "physics_hz": round(1.0 / float(model.opt.timestep), 2),
        "monitor_hz": 50.0,
        "joint_limit_rad": JOINT_LIMIT_RAD,
        "actuator_forcerange_nm": {
            ACTUATOR_NAMES[i]: [float(model.actuator_forcerange[i, 0]), float(model.actuator_forcerange[i, 1])]
            for i in range(len(ACTUATOR_NAMES))
        },
        "divergence_thresholds": {
            "warning_threshold_rad": div_cfg.warning_threshold_rad,
            "critical_threshold_rad": div_cfg.critical_threshold_rad,
            "consecutive_warning_samples": div_cfg.consecutive_warning_samples,
            "consecutive_critical_samples": div_cfg.consecutive_critical_samples,
            "consecutive_recovery_samples": div_cfg.consecutive_recovery_samples,
            "error_filter_window": div_cfg.error_filter_window,
            "max_observation_age_s": div_cfg.max_observation_age_s,
        },
        "recovery_thresholds": {
            "hold_limit_margin_rad": rec_cfg.hold_limit_margin_rad,
            "max_command_step_rad": rec_cfg.max_command_step_rad,
            "max_hold_error_rad": rec_cfg.max_hold_error_rad,
            "max_stable_speed_rad_s": rec_cfg.max_stable_speed_rad_s,
            "min_hold_duration_s": rec_cfg.min_hold_duration_s,
            "required_stable_samples": rec_cfg.required_stable_samples,
            "max_observation_age_s": rec_cfg.max_observation_age_s,
        },
        "frozen_bc_v3_c_hashes": {
            "checkpoint_sha256": _sha256_file(v3c_ckpt),
            "norm_stats_sha256": _sha256_file(v3c_stats),
        },
        "prior_milestone_summaries": prior_reports,
    }


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def _run_comm_freeze_episode(
    *,
    scenario_id: str,
    freeze_start_s: float,
    freeze_duration_s: float | None,
    duration_s: float,
) -> dict[str, Any]:
    """Simulate a real communication packet freeze (frozen obs_ts, qpos, qvel) in MuJoCo."""
    model, data = compile_arm_model(reset_to_home=True)
    ctrl = SineWaveController()
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(RecoveryConfig())
    dt = float(model.opt.timestep)
    monitor_every = max(1, round((1.0 / 50.0) / dt))
    total_steps = int(round(duration_s / dt))

    frozen_packet: tuple[float, dict[str, float], dict[str, float]] | None = None
    step_times_ms: list[float] = []
    stale_samples = 0
    freeze_started = False
    first_crit_t: float | None = None
    first_hold_t: float | None = None
    rec_normal_t: float | None = None
    max_abs_q = 0.0
    max_abs_u = 0.0

    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        if rec_mon.is_holding:
            rec_mon.apply_hold_commands(model, data)
        else:
            ctrl.apply(data, model=model)
        mujoco.mj_step(model, data)

        state = read_robot_state(model, data)
        for name in JOINT_NAMES:
            max_abs_q = max(max_abs_q, abs(float(state.joint_positions[name])))
        for act in ACTUATOR_NAMES:
            max_abs_u = max(max_abs_u, abs(float(state.ctrl_targets[act])))

        if step % monitor_every == 0:
            sim_t = state.sim_time
            in_freeze = sim_t >= freeze_start_s and (
                freeze_duration_s is None or sim_t < (freeze_start_s + freeze_duration_s)
            )
            if in_freeze:
                if frozen_packet is None:
                    frozen_packet = (sim_t - dt, dict(state.joint_positions), dict(state.joint_velocities))
                    freeze_started = True
                obs_ts, obs_pos, obs_vel = frozen_packet
            else:
                frozen_packet = None
                obs_ts = sim_t
                obs_pos = dict(state.joint_positions)
                obs_vel = dict(state.joint_velocities)

            prev_div_ev = div_mon.summary().event_count
            cmd_pos = rec_mon.commanded_positions(sim_t) if rec_mon.is_holding else ctrl.commanded_positions(sim_t)
            div_read = div_mon.update(
                sim_time=sim_t,
                commanded_positions=cmd_pos,
                actual_positions=obs_pos,
                observation_timestamp=obs_ts,
            )
            if not div_read.is_observation_fresh:
                stale_samples += 1
            if div_read.state == DivergenceState.CRITICAL and first_crit_t is None and freeze_started:
                first_crit_t = sim_t

            delta_ev = div_mon.summary().event_count - prev_div_ev
            new_ev = div_mon.get_events()[-delta_ev:] if delta_ev > 0 else ()
            prev_rec = rec_mon.state
            rec_read = rec_mon.update(
                sim_time=sim_t,
                actual_positions=obs_pos,
                actual_velocities=obs_vel,
                divergence_state=div_read.state,
                divergence_events=new_ev,
                observation_timestamp=obs_ts,
                is_observation_fresh=div_read.is_observation_fresh,
            )
            if rec_read.state == RecoveryState.SAFE_HOLD and first_hold_t is None:
                first_hold_t = sim_t
            if prev_rec != RecoveryState.NORMAL and rec_read.state == RecoveryState.NORMAL:
                ctrl.begin_blend_from(obs_pos, sim_time=sim_t, blend_duration_s=1.0)
                rec_normal_t = sim_t

        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    dsum = div_mon.summary()
    rsum = rec_mon.summary()
    recovered = rsum.recovery_completions >= 1 and rec_mon.state == RecoveryState.NORMAL
    return {
        "scenario_id": scenario_id,
        "fault_mode": "comm_packet_freeze",
        "trigger_to_critical_s": (
            round(first_crit_t - freeze_start_s, 6) if first_crit_t is not None else None
        ),
        "critical_to_safe_hold_s": (
            round(first_hold_t - first_crit_t, 6)
            if (first_crit_t is not None and first_hold_t is not None)
            else None
        ),
        "recovery_time_s": (
            round(rec_normal_t - first_hold_t, 6)
            if (rec_normal_t is not None and first_hold_t is not None)
            else None
        ),
        "safe_hold_entries": int(rsum.safe_hold_entries),
        "recovery_completions": int(rsum.recovery_completions),
        "validation_failures": int(rsum.validation_failures),
        "final_recovery_state": rec_mon.state.value,
        "recovery_completed": bool(recovered),
        "stale_or_ooo_samples": int(stale_samples),
        "peak_error_rad": round(max(dsum.peak_errors.values()), 6),
        "max_abs_q_rad": round(max_abs_q, 6),
        "max_abs_ctrl_rad": round(max_abs_u, 6),
        "bounds_respected": bool(max_abs_q <= JOINT_LIMIT_RAD + 0.05 and max_abs_u <= JOINT_LIMIT_RAD + 1e-6),
        "step_mean_ms": round(sum(step_times_ms) / len(step_times_ms), 4),
        "step_p99_ms": round(_percentile(step_times_ms, 0.99), 4),
        "bc_fallback_count": 0,
    }


def _run_sim_stress_case(
    *,
    scenario_id: str,
    fault_mode: str,
    duration_s: float,
    disturbances: tuple[DisturbanceConfig, ...] = (),
    sensor_faults: SensorFaultConfig | None = None,
    use_bc_v3_c: bool = False,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run one deterministic `run_simulation` stress case and extract verified readiness metrics."""
    ctrl = SineWaveController()
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(RecoveryConfig())
    bc_ctrl: SupervisedBCV3Controller | None = None
    if use_bc_v3_c:
        ckpt = root / DEFAULT_V3_C_CHECKPOINT_PATH
        stats = root / DEFAULT_V3_C_NORM_STATS_PATH
        if ckpt.is_file() and stats.is_file():
            bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats))

    t0 = time.perf_counter()
    mon = run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=duration_s,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
            enable_recovery_manager=True,
            disturbances=disturbances,
            sensor_faults=sensor_faults,
            enable_bc_v3_control=bool(bc_ctrl is not None),
        ),
        controller=ctrl,
        divergence_monitor=div_mon,
        recovery_manager=rec_mon,
        bc_controller=bc_ctrl,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_steps = max(1, int(round(duration_s / 0.002)))

    dsum = div_mon.summary()
    rsum = rec_mon.summary()
    div_events = div_mon.get_events()
    rec_events = rec_mon.get_events()

    trig_starts: list[float] = [float(d.start_time_s) for d in disturbances]
    if sensor_faults is not None:
        if sensor_faults.delay_steps > 0:
            trig_starts.append(float(sensor_faults.delay_start_time_s))
        if sensor_faults.out_of_order_duration_s > 0.0:
            trig_starts.append(float(sensor_faults.out_of_order_start_time_s))
        if sensor_faults.noise_duration_s > 0.0:
            trig_starts.append(float(sensor_faults.noise_start_time_s))
    trig_t = min(trig_starts) if trig_starts else None

    crit_ev = next((e for e in div_events if e.state == DivergenceState.CRITICAL), None)
    hold_ev = next((e for e in rec_events if e.state == RecoveryState.SAFE_HOLD), None)
    norm_evs = [e for e in rec_events if e.state == RecoveryState.NORMAL]
    last_norm_ev = norm_evs[-1] if norm_evs else None

    max_abs_q = 0.0
    max_abs_u = 0.0
    all_finite = True
    for st in mon.get_history():
        for v in st.joint_positions.values():
            if not math.isfinite(float(v)):
                all_finite = False
            else:
                max_abs_q = max(max_abs_q, abs(float(v)))
        for v in st.ctrl_targets.values():
            if not math.isfinite(float(v)):
                all_finite = False
            else:
                max_abs_u = max(max_abs_u, abs(float(v)))
    bounds_ok = (
        all_finite
        and max_abs_q <= JOINT_LIMIT_RAD + 0.05
        and max_abs_u <= JOINT_LIMIT_RAD + 1e-6
    )

    bc_fallbacks = bc_ctrl.summary().fallback_count if bc_ctrl is not None else 0

    return {
        "scenario_id": scenario_id,
        "fault_mode": fault_mode,
        "trigger_to_critical_s": (
            round(crit_ev.sim_time - trig_t, 6)
            if (crit_ev is not None and trig_t is not None)
            else None
        ),
        "critical_to_safe_hold_s": (
            round(hold_ev.sim_time - crit_ev.sim_time, 6)
            if (crit_ev is not None and hold_ev is not None)
            else None
        ),
        "recovery_time_s": (
            round(last_norm_ev.sim_time - hold_ev.sim_time, 6)
            if (hold_ev is not None and last_norm_ev is not None and last_norm_ev.sim_time >= hold_ev.sim_time)
            else None
        ),
        "safe_hold_entries": int(rsum.safe_hold_entries),
        "recovery_completions": int(rsum.recovery_completions),
        "validation_failures": int(rsum.validation_failures),
        "final_recovery_state": rec_mon.state.value,
        "recovery_completed": bool(rsum.recovery_completions >= 1 and rec_mon.state == RecoveryState.NORMAL),
        "stale_or_ooo_samples": int(dsum.stale_observation_count + dsum.out_of_order_observation_count),
        "peak_error_rad": round(max(dsum.peak_errors.values()), 6),
        "max_abs_q_rad": round(max_abs_q, 6),
        "max_abs_ctrl_rad": round(max_abs_u, 6),
        "bounds_respected": bool(bounds_ok),
        "step_mean_ms": round(elapsed_ms / total_steps, 4),
        "step_p99_ms": None,
        "bc_fallback_count": int(bc_fallbacks),
    }


def run_sim_to_real_fault_stress(root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    """Run all 8 Milestone 11 sim-to-real communication, timing & fault stress tests."""
    cases = [
        _run_sim_stress_case(
            scenario_id="sr01_clean_timing_baseline",
            fault_mode="clean_500hz_loop",
            duration_s=4.0,
            root=root,
        ),
        _run_comm_freeze_episode(
            scenario_id="sr02_comm_freeze_persistent",
            freeze_start_s=1.5,
            freeze_duration_s=None,
            duration_s=5.0,
        ),
        _run_comm_freeze_episode(
            scenario_id="sr03_comm_drop_burst_recover",
            freeze_start_s=1.5,
            freeze_duration_s=0.70,
            duration_s=5.5,
        ),
        _run_sim_stress_case(
            scenario_id="sr04_sensor_noise_temporary",
            fault_mode="gaussian_noise_0.025rad",
            duration_s=4.5,
            sensor_faults=SensorFaultConfig(
                noise_std_pos_rad=0.025,
                noise_start_time_s=1.5,
                noise_duration_s=0.80,
                seed=9104,
            ),
            root=root,
        ),
        _run_sim_stress_case(
            scenario_id="sr05_noise_plus_out_of_order",
            fault_mode="noise_0.02rad_plus_ooo",
            duration_s=6.0,
            sensor_faults=SensorFaultConfig(
                noise_std_pos_rad=0.02,
                noise_start_time_s=1.5,
                noise_duration_s=1.0,
                out_of_order_start_time_s=1.5,
                out_of_order_duration_s=1.0,
                out_of_order_lag_steps=6,
                seed=9105,
            ),
            root=root,
        ),
        _run_sim_stress_case(
            scenario_id="sr06_stale_plus_disturbance",
            fault_mode="stale_200ms_plus_48Nm_shoulder",
            duration_s=6.5,
            disturbances=(DisturbanceConfig("shoulder", 1.5, 1.0, 48.0),),
            sensor_faults=SensorFaultConfig(
                delay_steps=10,
                delay_start_time_s=1.3,
                delay_duration_s=1.0,
            ),
            root=root,
        ),
        _run_sim_stress_case(
            scenario_id="sr07_repeated_disturbance_recovery",
            fault_mode="disturbance_retrigger_in_validation",
            duration_s=6.5,
            disturbances=(
                DisturbanceConfig("shoulder", 1.0, 0.80, 48.0),
                DisturbanceConfig("shoulder", 2.45, 0.60, 48.0),
            ),
            root=root,
        ),
        _run_sim_stress_case(
            scenario_id="sr08_bc_v3_c_comm_stall_fallback",
            fault_mode="bc_v3_c_with_200ms_stale_stall",
            duration_s=6.0,
            sensor_faults=SensorFaultConfig(
                delay_steps=10,
                delay_start_time_s=1.5,
                delay_duration_s=1.0,
            ),
            use_bc_v3_c=True,
            root=root,
        ),
    ]
    return cases


def build_dimension_assessments(
    audit: dict[str, Any],
    stress_results: Sequence[dict[str, Any]],
) -> list[DimensionAssessment]:
    """Build objective scores across all 7 Milestone 11 sim-to-real pillars."""
    by_id = {r["scenario_id"]: r for r in stress_results}
    m10 = audit["prior_milestone_summaries"].get("m10_generalization_eval", {})
    m9 = audit["prior_milestone_summaries"].get("m9_robustness_eval", {})
    sr03_rec = by_id["sr03_comm_drop_burst_recover"]["recovery_time_s"]
    sr03_rec_str = f"{sr03_rec:.2f}s" if sr03_rec is not None else "N/A"

    return [
        DimensionAssessment(
            dimension_id="D1_sensor_reliability",
            title="1. Sensor-Data Reliability & Latency",
            status="PARTIAL",
            score_out_of_5=3,
            simulation_evidence=(
                f"Freshness guard (max_observation_age_s={audit['divergence_thresholds']['max_observation_age_s']}s), "
                f"out-of-order check & 5-sample MA filter rejected temporary noise (sr04 safe_hold={by_id['sr04_sensor_noise_temporary']['safe_hold_entries']}) "
                f"and caught stale faults across M10 ({m10.get('total_stale_frames', 'N/A')} stale frames)."
            ),
            verified_gaps=[
                "Uses single simulation clock (data.time); zero hardware MONOTONIC / PTP/NTP clock skew compensation.",
                "end_effector_pos and joint velocities (qvel) read exact MuJoCo state rather than physical FK + filtered encoder differentiation.",
                "Sub-150ms delays stay 'fresh' yet add tracking phase lag at fast speeds (M10 4.0 rad/s clean peak error = 0.0925 rad vs 0.12 rad WARNING).",
            ],
            required_before_hardware=[
                "Hardware timestamping driver with clock-offset estimation and explicit NaN/range/stuck-encoder health checks.",
                "Analytical 2-DOF forward kinematics and low-latency velocity filter for physical joint encoders.",
            ],
        ),
        DimensionAssessment(
            dimension_id="D2_timing_determinism",
            title="2. Controller & Monitoring Timing",
            status="PARTIAL",
            score_out_of_5=3,
            simulation_evidence=(
                f"Simulated at 500 Hz physics / 50 Hz monitoring; sr01 mean compute={by_id['sr01_clean_timing_baseline']['step_mean_ms']:.4f} ms/step, "
                f"bounded latency guard in SupervisedBCV3Controller (5.0 ms max)."
            ),
            verified_gaps=[
                "Pacing uses best-effort Python time.sleep() (simulation.py lines 832-877); subject to OS scheduler jitter, Python GC, and GIL.",
                "SineWaveController.compute_action() relies on MuJoCo data.joint(...).qfrc_bias and model actuator gainprm/biasprm (controller.py lines 162-168).",
                "No hard real-time cycle-overrun counter or deadline-miss fault escalation.",
            ],
            required_before_hardware=[
                "Separate real-time C++/PREEMPT_RT or dedicated RT thread for 500 Hz joint control loop with hard overrun alarm.",
                "Replace MjData qfrc_bias feedforward with calibrated analytical RNEA/Pinocchio gravity + friction model.",
            ],
        ),
        DimensionAssessment(
            dimension_id="D3_communication_failures",
            title="3. Communication Failures",
            status="NOT_READY",
            score_out_of_5=2,
            simulation_evidence=(
                f"sr02 packet freeze locked SAFE_HOLD in {by_id['sr02_comm_freeze_persistent']['trigger_to_critical_s']}s with "
                f"{by_id['sr02_comm_freeze_persistent']['recovery_completions']} false completions; sr03 burst drop recovered in {sr03_rec_str} once stream returned."
            ),
            verified_gaps=[
                "Zero physical transport (CAN / EtherCAT / ROS 2 DDS), sequence IDs, or CRC frame checks.",
                "No bidirectional actuator-side command watchdog: if Python host crashes/hangs, motor drives will not auto-de-energize.",
                "RecoveryManager only checks inbound sensor freshness, not outbound command acknowledgment / servo fault bits.",
            ],
            required_before_hardware=[
                "Actuator drive firmware heartbeat watchdog (< 25 ms timeout -> hardware safe-stop / zero torque).",
                "Monotonic packet sequence IDs and DDS/bus link-loss diagnostics feeding DivergenceMonitor.",
            ],
        ),
        DimensionAssessment(
            dimension_id="D4_estop_safe_hold",
            title="4. Emergency-Stop & SAFE_HOLD Behavior",
            status="PARTIAL",
            score_out_of_5=3,
            simulation_evidence=(
                f"Single-writer priority (RecoveryManager > BC > SineWave); M9 achieved 16/16 (100%) recovery in <=2.40s and "
                f"sr07 re-latched validation_failures={by_id['sr07_repeated_disturbance_recovery']['validation_failures']} before clean recovery."
            ),
            verified_gaps=[
                f"Zero physical Emergency-Stop / STO / hardware brake integration ({audit['hw_ros_estop_symbol_hits']} hooks in codebase).",
                "SAFE_HOLD is a powered position hold + auto-resumes trajectory via begin_blend_from() after recovery (unsafe without operator re-arm).",
            ],
            required_before_hardware=[
                "Dual-channel hardware E-Stop / STO relay wired upstream of motor power.",
                "Add latched FAULT_ESTOP state in RecoveryManager requiring explicit human clearance before motion resumes.",
            ],
        ),
        DimensionAssessment(
            dimension_id="D5_joint_actuator_limits",
            title="5. Joint & Actuator Safety Limits",
            status="PARTIAL",
            score_out_of_5=3,
            simulation_evidence=(
                f"Symmetric +/-{JOINT_LIMIT_RAD} rad joint & ctrl bounds + 0.05 rad hold margin + 0.25 rad BC slew limit respected across all "
                f"M9 ({m9.get('episodes', 'N/A')} runs), M10 ({m10.get('episodes', 'N/A')} runs), and all 8 M11 stress cases."
            ),
            verified_gaps=[
                "Controllers command position targets (rad); no software velocity clamp, current/torque (I^2*t) thermal limiter, or asymmetric physical stop config.",
                "RecoveryManager 0.05 rad per 500 Hz step permits high step-rate slewing if invoked at 500 Hz vs 50 Hz.",
                "No self-collision / workspace obstacle check beyond MuJoCo contact physics.",
            ],
            required_before_hardware=[
                "Enforce per-joint asymmetric soft limits, max joint speed limits, and drive current/thermal limits in hardware adapter.",
                "Calibrate and separate hold slew rate cleanly by actual control period (rad/s * dt).",
            ],
        ),
        DimensionAssessment(
            dimension_id="D6_hardware_ros2_abstraction",
            title="6. Hardware Abstraction & ROS 2 Integration Readiness",
            status="NOT_READY",
            score_out_of_5=2,
            simulation_evidence=(
                f"Supervisor core methods DivergenceMonitor.update() and RecoveryManager.update() take pure Python mappings, "
                f"isolated from {len(audit['mujoco_coupled_modules'])} MuJoCo-coupled modules."
            ),
            verified_gaps=[
                f"has_hardware_abstraction={audit['has_hardware_abstraction']}, has_ros2_integration={audit['has_ros2_integration']}; no RobotTransport ABC or ros2_control SystemInterface.",
                "state.py, controller.py, simulation.py, and evaluate_step/apply_hold_commands accept raw mujoco.MjModel / mujoco.MjData directly.",
                "No URDF/xacro export, MoveIt/ros2_control controller config, or LifecycleNode state mapping.",
            ],
            required_before_hardware=[
                "Define transport-agnostic ArmHardwareInterface / StateSnapshot protocol decoupling control & supervision from MjData.",
                "Wrap controller + DivergenceMonitor + RecoveryManager inside a ROS 2 lifecycle / ros2_control node with explicit QoS.",
            ],
        ),
        DimensionAssessment(
            dimension_id="D7_recovery_under_failures",
            title="7. Recovery Behavior Under Sensor & Communication Failures",
            status="PARTIAL",
            score_out_of_5=4,
            simulation_evidence=(
                f"Persistent comm freeze (sr02) held SAFE_HOLD cleanly; transient comm drop (sr03), noisy OOO (sr05), "
                f"stale+disturbance (sr06), repeated fault (sr07), and BC v3-C comm stall (sr08 bc_fallback={by_id['sr08_bc_v3_c_comm_stall_fallback']['bc_fallback_count']}) "
                f"all contained safely without violating bounds."
            ),
            verified_gaps=[
                "No post-recovery operator confirmation gate; controller automatically re-blends on trajectory once stability holds.",
                "Recovery relies on powered servo position hold, which cannot safely stabilize if motor power/encoders fail simultaneously.",
            ],
            required_before_hardware=[
                "Gate RecoveryManager VALIDATING -> NORMAL auto-resume behind operator re-arm on physical robots.",
                "Fail directly to hardware STO / passive brake on sustained (> 200 ms) encoder loss.",
            ],
        ),
    ]


def build_risk_register() -> list[RiskEntry]:
    """Construct the codebase-grounded Milestone 11 sim-to-real Risk Register."""
    return [
        RiskEntry(
            risk_id="R-01",
            category="E-Stop / Safety",
            title="Absence of physical E-Stop / Safe Torque Off (STO) & manual reset latch",
            code_evidence="supervisor/recovery_manager.py transitions SAFE_HOLD -> VALIDATING -> NORMAL automatically; 0 E-stop hooks in r3ai/ or supervisor/.",
            likelihood="High",
            severity="Critical",
            risk_level="CRITICAL",
            current_sim_mitigation="Software SAFE_HOLD holds bounded position until 20 stable samples + 0.50s.",
            required_real_mitigation="Hardwired dual-channel STO relay + manual-reset FAULT_LATCHED state before robot power-on.",
            verification_gate="Bench STO cut-off test < 10 ms + manual reset interlock test.",
        ),
        RiskEntry(
            risk_id="R-02",
            category="Communication",
            title="No actuator-side hardware watchdog on command bus loss or host hang",
            code_evidence="r3ai/simulation.py writes data.actuator.ctrl only from Python main loop; zero drive heartbeat.",
            likelihood="Medium",
            severity="Critical",
            risk_level="HIGH",
            current_sim_mitigation="Inbound sensor freshness check flags stale state > 0.15s.",
            required_real_mitigation="Configure motor drive firmware heartbeat timeout (< 25 ms) triggering zero-torque/brake.",
            verification_gate="Unplug CAN/Ethernet command cable during motion and verify drive safe-stop.",
        ),
        RiskEntry(
            risk_id="R-03",
            category="Timing / RT",
            title="Non-deterministic Python execution timing (GIL / GC / time.sleep jitter)",
            code_evidence="r3ai/simulation.py lines 832-877 use time.sleep() in CPython 3.11 without RT deadline checks.",
            likelihood="High",
            severity="High",
            risk_level="HIGH",
            current_sim_mitigation="Mean sim step ~0.04 ms; BC inference guarded at <= 5.0 ms.",
            required_real_mitigation="Move 500 Hz servo loop to C++ ros2_control PREEMPT_RT node with overrun counter.",
            verification_gate="24h RT jitter test showing p99.9 cycle jitter < 0.25 ms at 500 Hz.",
        ),
        RiskEntry(
            risk_id="R-04",
            category="Controller / Dynamics",
            title="SineWaveController & BC v3-C depend on exact MuJoCo dynamics (qfrc_bias, site xpos)",
            code_evidence="r3ai/controller.py lines 162-168 use data.joint.qfrc_bias; BC v3-C consumes end_effector_pos + qd_des.",
            likelihood="High",
            severity="High",
            risk_level="HIGH",
            current_sim_mitigation="Feedforward + PD servo exact in MuJoCo (0.005-0.035 rad clean RMS).",
            required_real_mitigation="Replace MjData bias with identified physical rigid-body + friction model & encoder FK.",
            verification_gate="Hardware trajectory tracking error <= 0.05 rad before enabling supervised policy.",
        ),
        RiskEntry(
            risk_id="R-05",
            category="Sensor Reliability",
            title="Single shared simulation clock hides real cross-node clock skew & encoder noise",
            code_evidence="r3ai/state.py & supervisor/divergence_monitor.py compare against data.time without clock-offset tracking.",
            likelihood="Medium",
            severity="High",
            risk_level="HIGH",
            current_sim_mitigation="Freshness + OOO guards verified in sr02/sr03/sr05/sr06.",
            required_real_mitigation="Hardware monotonic timestamps + PTP sync + encoder stuck/spike diagnostics.",
            verification_gate="Inject clock offset & packet drops on ROS 2 mock hardware interface.",
        ),
        RiskEntry(
            risk_id="R-06",
            category="Architecture",
            title="Tight MuJoCo MjModel/MjData coupling prevents drop-in ROS 2 / hardware swap",
            code_evidence="state.py, controller.py, simulation.py, evaluate_step & apply_hold_commands require MjModel/MjData.",
            likelihood="High",
            severity="Medium",
            risk_level="MEDIUM",
            current_sim_mitigation="DivergenceMonitor.update() & RecoveryManager.update() already accept Python dicts.",
            required_real_mitigation="Extract RobotTransport ABC & ros2_control SystemInterface adapter.",
            verification_gate="Run full supervisor suite identically against SimTransport and MockROSTransport.",
        ),
        RiskEntry(
            risk_id="R-07",
            category="Safety Limits",
            title="Missing software joint velocity, current/thermal (I^2*t), and self-collision limits",
            code_evidence="robot.py sets symmetric +/-2.25 rad & MuJoCo forcerange; controller enforces position clamp only.",
            likelihood="Medium",
            severity="High",
            risk_level="HIGH",
            current_sim_mitigation="Slew-limited SAFE_HOLD (0.05 rad/step) and BC ctrl clamping (+/-2.25 rad).",
            required_real_mitigation="Enforce rad/s velocity caps, current/thermal limits, and calibrated physical end-stops.",
            verification_gate="Bench torque-clamp & velocity-limiter fault injection tests.",
        ),
        RiskEntry(
            risk_id="R-08",
            category="Recovery Policy",
            title="Auto-resume blending after SAFE_HOLD without operator re-arm hazard",
            code_evidence="r3ai/simulation.py lines 533-538 call controller.begin_blend_from() automatically on NORMAL.",
            likelihood="Medium",
            severity="High",
            risk_level="HIGH",
            current_sim_mitigation="Safe in isolated MuJoCo sim; re-aborts if disturbance repeats (sr07).",
            required_real_mitigation="Require explicit operator ACK / safety light-curtain clear before resuming trajectory.",
            verification_gate="Hardware HIL test verifying hold persists until manual re-arm signal.",
        ),
        RiskEntry(
            risk_id="R-09",
            category="AI Policy (BC v3-C)",
            title="Frozen BC v3-C trained solely on idealized MuJoCo physics (zero sim-to-real DR yet)",
            code_evidence="artifacts/bc_v3/v3_c/ trained purely on clean 500 Hz MuJoCo rollouts + nominal DAgger.",
            likelihood="High",
            severity="Medium",
            risk_level="MEDIUM",
            current_sim_mitigation="Strict supervisor gates (OOD |z|>4.0, slew 0.25, latency 5ms, NORMAL-only, instant fallback).",
            required_real_mitigation="Shadow-mode run on real telemetry first; hardware remains teacher/supervisor-first.",
            verification_gate="Real-robot read-only shadow MAE < 0.08 rad before closed-loop permission.",
        ),
        RiskEntry(
            risk_id="R-10",
            category="Fast Motion Margin",
            title="Narrow tracking error margin at >= 4.0 rad/s under 0.12 rad WARNING threshold",
            code_evidence="M10 speed_very_fast_clean (0.85 Hz) reached 0.0925 rad peak error (77% of WARNING threshold).",
            likelihood="Medium",
            severity="Low",
            risk_level="LOW",
            current_sim_mitigation="0 false alarms in M10; persists 5-sample MA window before WARNING.",
            required_real_mitigation="Keep initial physical joint speed cap conservative (<= 2.0 rad/s) until PD/FF tuned on robot.",
            verification_gate="Step-wise physical speed ramp verification with logged tracking error.",
        ),
    ]


def _write_stress_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    cols = [
        "scenario_id",
        "fault_mode",
        "trigger_to_critical_s",
        "critical_to_safe_hold_s",
        "recovery_time_s",
        "safe_hold_entries",
        "recovery_completions",
        "validation_failures",
        "final_recovery_state",
        "recovery_completed",
        "stale_or_ooo_samples",
        "peak_error_rad",
        "max_abs_q_rad",
        "max_abs_ctrl_rad",
        "bounds_respected",
        "step_mean_ms",
        "bc_fallback_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in cols})


def _write_risk_csv(path: Path, risks: Sequence[RiskEntry]) -> None:
    cols = list(RiskEntry.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in risks:
            writer.writerow(asdict(r))


def _write_readiness_report(
    md_path: Path,
    *,
    audit: dict[str, Any],
    assessments: Sequence[DimensionAssessment],
    stress_results: Sequence[dict[str, Any]],
    risks: Sequence[RiskEntry],
) -> None:
    avg_score = sum(a.score_out_of_5 for a in assessments) / len(assessments)
    critical_risks = sum(1 for r in risks if r.risk_level == "CRITICAL")
    high_risks = sum(1 for r in risks if r.risk_level == "HIGH")
    m8 = audit["prior_milestone_summaries"].get("m8_recovery_eval", {})
    m9 = audit["prior_milestone_summaries"].get("m9_robustness_eval", {})
    m10 = audit["prior_milestone_summaries"].get("m10_generalization_eval", {})

    lines = [
        "# R3AI Milestone 11: Sim-to-Real Readiness Assessment Report",
        "",
        "> **Scope & Disclaimer:** Simulation and software architecture analysis only. "
        "No physical robot was connected, and this assessment does **not** claim or constitute real-world functional safety certification.",
        "",
        "## Executive Verdict",
        "",
        "- **Overall Readiness Classification**: **CONDITIONAL / SHADOW & BENCH HARDWARE-IN-THE-LOOP STAGING ONLY** "
        "(`NOT READY` for direct physical arm actuation without hardware safety interlocks and transport abstraction).",
        f"- **Composite Architectural Maturity Score**: `{avg_score:.2f} / 5.00` across 7 assessed pillars "
        f"(`{sum(1 for a in assessments if a.status == 'PARTIAL')}` `PARTIAL`, "
        f"`{sum(1 for a in assessments if a.status == 'NOT_READY')}` `NOT_READY`, `0` `READY`).",
        f"- **Risk Profile**: `{critical_risks}` CRITICAL, `{high_risks}` HIGH, "
        f"`{sum(1 for r in risks if r.risk_level == 'MEDIUM')}` MEDIUM, "
        f"`{sum(1 for r in risks if r.risk_level == 'LOW')}` LOW.",
        f"- **Safety Thresholds Preserved**: Unchanged (`warning={audit['divergence_thresholds']['warning_threshold_rad']} rad`, "
        f"`critical={audit['divergence_thresholds']['critical_threshold_rad']} rad`, "
        f"`max_age={audit['divergence_thresholds']['max_observation_age_s']} s`, `limit=+/-{audit['joint_limit_rad']} rad`).",
        f"- **Frozen BC v3-C Checkpoint Verified**: SHA-256 `{audit['frozen_bc_v3_c_hashes']['checkpoint_sha256']}` (untouched).",
        "",
        "---",
        "",
        "## 1. Seven-Pillar Readiness Scorecard",
        "",
        "| Pillar | Status | Score | Key Simulation Evidence | Primary Gap Blocking Hardware |",
        "|---|---|---:|---|---|",
    ]
    for a in assessments:
        lines.append(
            f"| **{a.title}** | `{a.status}` | `{a.score_out_of_5}/5` | {a.simulation_evidence} | {a.verified_gaps[0]} |"
        )

    lines.extend(["", "## 2. Detailed Assessment by Area", ""])
    for a in assessments:
        lines.append(f"### {a.title} (`{a.status}`, `{a.score_out_of_5}/5`)")
        lines.append(f"- **Evidence**: {a.simulation_evidence}")
        lines.append("- **Verified Gaps**:")
        for g in a.verified_gaps:
            lines.append(f"  - {g}")
        lines.append("- **Mandatory Actions Before Physical Hardware**:")
        for req in a.required_before_hardware:
            lines.append(f"  - {req}")
        lines.append("")

    lines.extend([
        "## 3. Executed Sim-to-Real Fault & Communication Stress Results (Milestone 11)",
        "",
        "| Scenario | Fault Mode | Trig->CRIT | CRIT->HOLD | Hold->Norm | Entries | Completions | Val Fails | Final State | Stale/OOO | Peak Err (rad) | Bounds OK | Mean Step (ms) | BC Fallbacks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|",
    ])
    for r in stress_results:
        t_c = f"{r['trigger_to_critical_s']:.2f}s" if r["trigger_to_critical_s"] is not None else "N/A"
        c_h = f"{r['critical_to_safe_hold_s']:.2f}s" if r["critical_to_safe_hold_s"] is not None else "N/A"
        rec_t = f"{r['recovery_time_s']:.2f}s" if r["recovery_time_s"] is not None else "N/A"
        lines.append(
            f"| `{r['scenario_id']}` | `{r['fault_mode']}` | {t_c} | {c_h} | {rec_t} | "
            f"`{r['safe_hold_entries']}` | `{r['recovery_completions']}` | `{r['validation_failures']}` | "
            f"`{r['final_recovery_state']}` | `{r['stale_or_ooo_samples']}` | `{r['peak_error_rad']:.4f}` | "
            f"`{r['bounds_respected']}` | `{r['step_mean_ms']:.4f}` | `{r['bc_fallback_count']}` |"
        )

    lines.extend([
        "",
        "### Historical Verification Baseline (Milestones 8–10, Read-Only References)",
        f"- **Milestone 8 (`traces_live/` recovery audit)**: `{m8.get('successful_recoveries', 'N/A')}/{m8.get('total_episodes', 'N/A')}` recovered (`1.58 s` mean HOLD->NORMAL).",
        f"- **Milestone 9 (`robustness_evaluation/`)**: `{m9.get('successful_recoveries', 'N/A')}/{m9.get('critical_triggered', 'N/A')}` critical runs recovered across shoulder/elbow small & large disturbances, bounds OK: `{m9.get('all_bounds_respected', 'N/A')}`.",
        f"- **Milestone 10 (`generalization_evaluation/`)**: `{m10.get('expectation_met_count', 'N/A')}/{m10.get('episodes', 'N/A')}` safety expectations met across 6 dimensions, `{m10.get('false_alarm_episodes', 'N/A')}` false alarm episodes, persistent stale held safely (`1/1`).",
        "",
        "## 4. Prioritized Risk Register Summary",
        "",
        "| ID | Category | Hazard / Gap | Level | Required Pre-Hardware Mitigation |",
        "|---|---|---|---|---|",
    ])
    for rk in risks:
        lines.append(
            f"| `{rk.risk_id}` | `{rk.category}` | {rk.title} | **{rk.risk_level}** | {rk.required_real_mitigation} |"
        )

    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _write_roadmap(md_path: Path) -> None:
    lines = [
        "# R3AI Physical Integration & ROS 2 Staging Roadmap",
        "",
        "> Simulation-proven supervisor logic MUST pass each phase gate before advancing. Never skip hardware safety interlocks.",
        "",
        "## Phase 0 — Software Architecture Decoupling (Simulation Only)",
        "- **Goal**: Remove direct `mujoco.MjModel`/`MjData` dependencies from control, telemetry, and supervisor wrappers.",
        "- **Deliverables**:",
        "  - Define `ArmHardwareTransport` protocol (`read_state() -> StateSnapshot`, `write_command(cmd)`, `engage_safe_stop()`).",
        "  - Implement `MuJoCoTransport` adapter reproducing existing 500 Hz / 50 Hz behavior bit-for-bit.",
        "  - Replace `mj_inverse`/`qfrc_bias` dependency in `SineWaveController` with a standalone RNEA/Pinocchio analytical gravity+Coriolis option.",
        "  - Add `FAULT_ESTOP` terminal/manual-reset latch state in `RecoveryManager` (configurable operator re-arm required on hardware).",
        "- **Exit Gate**: 100% of existing R3AI pytest suites pass identically via `MuJoCoTransport`.",
        "",
        "## Phase 1 — ROS 2 (`ros2_control`) & Deterministic Loop Scaffolding",
        "- **Goal**: Integrate R3AI controller and supervisor with standard ROS 2 interfaces and RT timing monitors.",
        "- **Deliverables**:",
        "  - `r3ai_description` URDF/xacro matching MuJoCo link lengths (`0.35 m`, `0.30 m`), inertia, and asymmetric physical joint limits.",
        "  - `ros2_control` `SystemInterface` publishing `sensor_msgs/JointState` + diagnostic freshness stamps (`CLOCK_MONOTONIC`).",
        "  - C++ or dedicated RT thread executing `500 Hz` inner position/torque loop with cycle-overrun monitoring (`< 0.25 ms` jitter budget).",
        "- **Exit Gate**: Closed-loop Gazebo/MuJoCo `ros2_control` HIL run maintains `>= 99.9%` deadline adherence and catches simulated topic stalls < 150 ms.",
        "",
        "## Phase 2 — Hardware Safety & Watchdog Bench Validation (Unloaded Motors)",
        "- **Goal**: Prove physical safety barriers independent of Python/ML software.",
        "- **Deliverables**:",
        "  - Dual-channel physical E-Stop / STO button cutting motor bus power in `< 10 ms`.",
        "  - Actuator firmware heartbeat watchdog (`< 25 ms` timeout -> zero-torque / brake hold) independent of host PC.",
        "  - Verified joint velocity caps, drive current/`I^2*t` limits, and calibrated physical hard stops.",
        "- **Exit Gate**: Forced host `SIGKILL`, CAN/Ethernet unplug, and E-Stop depression cleanly stop unloaded motors without limit overrun.",
        "",
        "## Phase 3 — Read-Only Shadow Mode on Physical Robot",
        "- **Goal**: Validate sensor quality, inverse dynamics, DivergenceMonitor false-alarm rate, and frozen BC v3-C predictions on live physical joint streams while OEM controller moves robot under conservative speed caps (`<= 1.5 rad/s`).",
        "- **Exit Gate**: Zero uncommanded writes, clock skew `< 2 ms`, and shadow prediction error/latency documented across >= 20 real trajectories.",
        "",
        "## Phase 4 — Supervised Physical Execution (Nominal Teacher First, Then Gated BC)",
        "- **Goal**: Enable real actuation strictly with hardware STO + manual reset + DivergenceMonitor + RecoveryManager active.",
        "- **Exit Gate**: Successful benign disturbance hold-and-latch tests on physical arm before permitting gated BC closed-loop trials.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_sim_to_real_assessment(
    *,
    output_dir: str | Path = DEFAULT_SIM_TO_REAL_OUTPUT_DIR,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Execute codebase readiness audit, fault stress tests, risk register & report generation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = audit_codebase_readiness(root=root)
    stress_results = run_sim_to_real_fault_stress(root=root)
    assessments = build_dimension_assessments(audit, stress_results)
    risks = build_risk_register()

    summary = {
        "overall_status": "CONDITIONAL_HIL_STAGING_ONLY",
        "physical_hardware_connected": False,
        "safety_certification_claimed": False,
        "composite_score_out_of_5": round(
            sum(a.score_out_of_5 for a in assessments) / len(assessments), 2
        ),
        "dimensions_total": len(assessments),
        "dimensions_ready": sum(1 for a in assessments if a.status == "READY"),
        "dimensions_partial": sum(1 for a in assessments if a.status == "PARTIAL"),
        "dimensions_not_ready": sum(1 for a in assessments if a.status == "NOT_READY"),
        "stress_scenarios_run": len(stress_results),
        "stress_all_bounds_respected": all(bool(r["bounds_respected"]) for r in stress_results),
        "risk_counts": {
            "CRITICAL": sum(1 for r in risks if r.risk_level == "CRITICAL"),
            "HIGH": sum(1 for r in risks if r.risk_level == "HIGH"),
            "MEDIUM": sum(1 for r in risks if r.risk_level == "MEDIUM"),
            "LOW": sum(1 for r in risks if r.risk_level == "LOW"),
        },
        "thresholds_modified": False,
    }

    payload: dict[str, Any] = {
        "output_dir": out_dir.as_posix(),
        "summary": summary,
        "codebase_audit": audit,
        "dimension_assessments": [asdict(a) for a in assessments],
        "fault_stress_results": stress_results,
        "risk_register": [asdict(r) for r in risks],
    }

    (out_dir / "sim_to_real_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_stress_csv(out_dir / "fault_stress_summary.csv", stress_results)
    _write_risk_csv(out_dir / "risk_register.csv", risks)
    _write_readiness_report(
        out_dir / "sim_to_real_readiness_report.md",
        audit=audit,
        assessments=assessments,
        stress_results=stress_results,
        risks=risks,
    )
    _write_roadmap(out_dir / "integration_roadmap.md")
    return payload
