"""Milestone 10G: Independent qualification of frozen Residual-Anchor BC v3-C."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.bc_v3_runtime import (
    V3_SCHEMA_NAMES,
    V3_STATE_DIM,
    V3_WINDOW_SIZE,
    BCV3ControlConfig,
    SupervisedBCV3Controller,
    load_v3_weights_and_stats,
)
from r3ai.controller import SineWaveController
from r3ai.dagger_robustness import (
    IndependentScenarioSpec,
    V2_CKPT_PATH,
    V2_STATS_PATH,
    _sample_controller,
    collect_existing_seeds,
)
from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.monitor import StateMonitor
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.simulation import SimulationConfig, run_simulation
from run_bc_closed_loop_experiment import _clone_controller, _compute_reference_trajectory
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

V3_C_DIR = Path("artifacts/bc_v3/v3_c")
V3_C_CKPT_PATH = V3_C_DIR / "checkpoint.pt"
V3_C_STATS_PATH = V3_C_DIR / "normalization_stats.json"
V3_C_CONFIG_PATH = V3_C_DIR / "model_config.json"

DEFAULT_QUAL_MANIFEST_JSON = Path("artifacts/bc_v3/v3_c_qualification_manifest.json")
DEFAULT_QUAL_RESULTS_JSON = Path("artifacts/bc_v3/v3_c_qualification_results.json")


@dataclass(frozen=True)
class QualificationScenarioSpec:
    """Fresh, seed-isolated qualification scenario including optional sensor faults."""

    episode_index: int
    seed: int
    category: str
    controller: SineWaveController
    initial_qpos: tuple[float, float] | None
    duration_s: float
    corrective_blend_duration_s: float = 0.0
    disturbances: tuple[DisturbanceConfig, ...] = ()
    sensor_faults: SensorFaultConfig | None = None
    is_disturbance_scenario: bool = False
    is_sensor_fault_scenario: bool = False
    is_long_duration: bool = False
    fault_kind: str = "none"


def sha256_file(path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_all_prior_seeds(project_root: Path = Path(".")) -> set[int]:
    """Collect every seed used in all prior datasets and Milestones 9C..10F."""
    used = collect_existing_seeds(project_root)
    # Exclude Milestone 10D/10E (30000..30700) and Milestone 10F (40000..40599).
    used.update(range(30000, 30700))
    used.update(range(40000, 40600))
    return used


def build_v3_c_freeze_manifest(
    v3_c_dir: Path = V3_C_DIR,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify and record frozen v3_c checkpoint/stats/config hashes, 11-D schema, and 4-frame window."""
    ckpt_path = v3_c_dir / "checkpoint.pt"
    stats_path = v3_c_dir / "normalization_stats.json"
    cfg_path = v3_c_dir / "model_config.json"
    if not ckpt_path.exists() or not stats_path.exists() or not cfg_path.exists():
        raise FileNotFoundError(f"Missing frozen v3_c artifact(s) under {v3_c_dir}")

    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    norm_raw = json.loads(stats_path.read_text(encoding="utf-8"))
    weights, stats_obj, ckpt_meta = load_v3_weights_and_stats(ckpt_path, stats_path)

    if model_cfg.get("architecture") != "v3_residual_anchor":
        raise ValueError(f"Unexpected v3_c architecture: {model_cfg.get('architecture')}")
    if int(model_cfg.get("state_dim", -1)) != V3_STATE_DIM:
        raise ValueError(f"Expected state_dim={V3_STATE_DIM}, got {model_cfg.get('state_dim')}")
    if int(model_cfg.get("window_size", -1)) != V3_WINDOW_SIZE:
        raise ValueError(f"Expected window_size={V3_WINDOW_SIZE}, got {model_cfg.get('window_size')}")
    if tuple(model_cfg.get("schema", ())) != V3_SCHEMA_NAMES:
        raise ValueError("Schema mismatch against V3_SCHEMA_NAMES")
    if ckpt_meta.get("model_config") != model_cfg:
        raise ValueError("Checkpoint embedded model_config does not match model_config.json")
    if len(stats_obj.state_mean) != V3_STATE_DIM or len(stats_obj.state_std) != V3_STATE_DIM:
        raise ValueError("Normalization state vector dimensions do not match 11-D schema")
    if not np.allclose(stats_obj.state_mean, norm_raw["state_mean"], atol=1e-6):
        raise ValueError("Normalization stats mismatch between checkpoint and JSON")

    param_count = int(sum(arr.size for arr in weights.values()))
    if param_count != int(model_cfg.get("parameter_count", -1)):
        raise ValueError(f"Parameter count mismatch: weights={param_count}, cfg={model_cfg.get('parameter_count')}")

    div_defaults = DivergenceConfig()
    rec_defaults = RecoveryConfig()
    bc_v3_defaults = BCV3ControlConfig(checkpoint_path=ckpt_path, norm_stats_path=stats_path)

    manifest = {
        "milestone": "10G",
        "model_name": "v3_c",
        "architecture": model_cfg["architecture"],
        "input_schema": list(V3_SCHEMA_NAMES),
        "state_dim": V3_STATE_DIM,
        "window_size": V3_WINDOW_SIZE,
        "flattened_input_dim": V3_STATE_DIM * V3_WINDOW_SIZE,
        "action_dim": int(model_cfg["action_dim"]),
        "parameter_count": param_count,
        "model_config": model_cfg,
        "hashes_sha256": {
            "checkpoint_pt": sha256_file(ckpt_path),
            "normalization_stats_json": sha256_file(stats_path),
            "model_config_json": sha256_file(cfg_path),
        },
        "file_sizes_bytes": {
            "checkpoint_pt": int(ckpt_path.stat().st_size),
            "normalization_stats_json": int(stats_path.stat().st_size),
            "model_config_json": int(cfg_path.stat().st_size),
        },
        "frozen_safety_thresholds": {
            "joint_and_ctrl_limit_rad": float(JOINT_LIMIT_RAD),
            "max_slew_rad": float(bc_v3_defaults.max_slew_rad),
            "max_input_abs_z": float(bc_v3_defaults.max_input_abs_z),
            "max_inference_latency_ms": float(bc_v3_defaults.max_inference_latency_ms),
            "warmup_duration_s": float(bc_v3_defaults.warmup_duration_s),
            "warmup_frames": int(bc_v3_defaults.warmup_frames),
            "warning_threshold_rad": float(div_defaults.warning_threshold_rad),
            "critical_threshold_rad": float(div_defaults.critical_threshold_rad),
            "max_observation_age_s": float(div_defaults.max_observation_age_s),
            "recovery_default_ctrl_limit_rad": float(rec_defaults.default_ctrl_limit_rad),
            "recovery_max_hold_error_rad": float(rec_defaults.max_hold_error_rad),
            "recovery_min_hold_duration_s": float(rec_defaults.min_hold_duration_s),
            "recovery_required_stable_samples": int(rec_defaults.required_stable_samples),
        },
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_qualification_scenarios(
    project_root: Path = Path("."),
) -> list[QualificationScenarioSpec]:
    """Generate 60 fresh seed-isolated qualification scenarios (seeds 50000..50604)."""
    forbidden = collect_all_prior_seeds(project_root)
    scenarios: list[QualificationScenarioSpec] = []
    ep_idx = 0

    def _add(spec: QualificationScenarioSpec) -> None:
        if spec.seed in forbidden:
            raise RuntimeError(f"Qualification seed collision with prior dataset: {spec.seed}")
        if any(existing.seed == spec.seed for existing in scenarios):
            raise RuntimeError(f"Duplicate seed inside qualification suite: {spec.seed}")
        scenarios.append(spec)

    # 1. 20 nominal scenarios (50000..50019): first 5 run 15.0s for long-duration stability, 15 run 5.0s.
    for idx in range(20):
        seed = 50000 + idx
        rng = np.random.default_rng(seed)
        c0 = float(rng.uniform(-0.30, 0.30))
        a0 = float(min(rng.uniform(0.45, 0.72), JOINT_LIMIT_RAD - 0.20 - abs(c0)))
        c1 = float(rng.uniform(-0.78, -0.42))
        a1 = float(min(rng.uniform(0.45, 0.65), JOINT_LIMIT_RAD - 0.20 - abs(c1)))
        ctrl = SineWaveController(
            shoulder_center=c0,
            shoulder_amplitude=a0,
            shoulder_freq_hz=float(rng.uniform(0.28, 0.44)),
            shoulder_phase_rad=float(rng.uniform(-0.4 * math.pi, 0.4 * math.pi)),
            elbow_center=c1,
            elbow_amplitude=a1,
            elbow_freq_hz=float(rng.uniform(0.36, 0.52)),
            elbow_phase_rad=float(rng.uniform(-0.4 * math.pi, 0.4 * math.pi)),
            enable_feedforward=True,
        )
        t0 = ctrl.target_at(0.0)
        is_long = idx < 5
        _add(
            QualificationScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="nominal",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=15.0 if is_long else 5.0,
                is_long_duration=is_long,
            )
        )
        ep_idx += 1

    # 2. 10 multi-start scenarios (50100..50109).
    for idx in range(10):
        seed = 50100 + idx
        rng = np.random.default_rng(seed)
        ctrl = SineWaveController(
            shoulder_center=float(rng.uniform(-0.45, 0.45)),
            shoulder_amplitude=float(rng.uniform(0.32, 0.68)),
            shoulder_freq_hz=float(rng.uniform(0.26, 0.50)),
            shoulder_phase_rad=0.5 * math.pi,
            elbow_center=float(rng.uniform(-1.05, -0.30)),
            elbow_amplitude=float(rng.uniform(0.32, 0.62)),
            elbow_freq_hz=float(rng.uniform(0.30, 0.54)),
            elbow_phase_rad=0.5 * math.pi,
            enable_feedforward=True,
        )
        t0 = ctrl.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.uniform(-0.24, 0.24), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.uniform(-0.24, 0.24), -2.0, 2.0)),
        )
        _add(
            QualificationScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="multi_start",
                controller=ctrl,
                initial_qpos=q0,
                duration_s=4.5,
            )
        )
        ep_idx += 1

    # 3. 10 varied-trajectory scenarios (50200..50209).
    for idx in range(10):
        seed = 50200 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng, amp_range=(0.28, 0.85), freq_range=(0.22, 0.60))
        t0 = ctrl.target_at(0.0)
        _add(
            QualificationScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="varied_trajectory",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.5,
            )
        )
        ep_idx += 1

    # 4. 5 corrective-movement scenarios (50300..50304).
    for idx in range(5):
        seed = 50300 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng, amp_range=(0.35, 0.66))
        t0 = ctrl.target_at(0.0)
        q0 = (
            float(np.clip(t0.shoulder_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.78), -2.0, 2.0)),
            float(np.clip(t0.elbow_rad + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.78), -2.0, 2.0)),
        )
        _add(
            QualificationScenarioSpec(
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

    # 5. 5 small-disturbance scenarios (50400..50404).
    for idx in range(5):
        seed = 50400 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng, amp_range=(0.45, 0.70), freq_range=(0.30, 0.48), random_phase=False)
        t0 = ctrl.target_at(0.0)
        if idx < 2:
            dists = (
                DisturbanceConfig(
                    joint_name="shoulder",
                    start_time_s=0.30,
                    duration_s=0.30,
                    torque_nm=21.0 if idx == 0 else -22.0,
                ),
            )
        elif idx < 4:
            dists = (
                DisturbanceConfig(
                    joint_name="elbow",
                    start_time_s=0.32,
                    duration_s=0.30,
                    torque_nm=-20.0 if idx == 2 else 22.0,
                ),
            )
        else:
            dists = (
                DisturbanceConfig(joint_name="shoulder", start_time_s=0.30, duration_s=0.28, torque_nm=18.0),
                DisturbanceConfig(joint_name="elbow", start_time_s=0.30, duration_s=0.28, torque_nm=-18.0),
            )
        _add(
            QualificationScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="small_disturbance",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=4.5,
                disturbances=dists,
                is_disturbance_scenario=True,
            )
        )
        ep_idx += 1

    # 6. 5 large-disturbance scenarios (50500..50504).
    for idx in range(5):
        seed = 50500 + idx
        rng = np.random.default_rng(seed)
        ctrl = _sample_controller(rng, amp_range=(0.45, 0.70), freq_range=(0.30, 0.48), random_phase=False)
        t0 = ctrl.target_at(0.0)
        if idx < 2:
            dists = (
                DisturbanceConfig(
                    joint_name="shoulder",
                    start_time_s=0.26,
                    duration_s=0.40,
                    torque_nm=52.0 if idx == 0 else -54.0,
                ),
            )
        elif idx < 4:
            dists = (
                DisturbanceConfig(
                    joint_name="elbow",
                    start_time_s=0.26,
                    duration_s=0.40,
                    torque_nm=-50.0 if idx == 2 else 52.0,
                ),
            )
        else:
            dists = (
                DisturbanceConfig(joint_name="shoulder", start_time_s=0.24, duration_s=0.38, torque_nm=48.0),
                DisturbanceConfig(joint_name="elbow", start_time_s=0.24, duration_s=0.38, torque_nm=-48.0),
            )
        _add(
            QualificationScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="large_disturbance",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=5.0,
                disturbances=dists,
                is_disturbance_scenario=True,
            )
        )
        ep_idx += 1

    # 7. 5 sensor-noise / observation-delay scenarios (50600..50604).
    fault_defs = [
        (
            50600,
            "mild_sensor_noise",
            SensorFaultConfig(
                noise_std_pos_rad=0.02,
                noise_std_vel_rad_s=0.05,
                noise_start_time_s=1.0,
                noise_duration_s=0.4,
                seed=50600,
            ),
            (),
        ),
        (
            50601,
            "severe_sensor_noise",
            SensorFaultConfig(
                noise_std_pos_rad=0.10,
                noise_std_vel_rad_s=0.45,
                noise_start_time_s=1.0,
                noise_duration_s=0.6,
                seed=50601,
            ),
            (),
        ),
        (
            50602,
            "stale_observation_delay_200ms",
            SensorFaultConfig(
                delay_steps=10,
                delay_start_time_s=1.0,
                delay_duration_s=1.5,
                seed=50602,
            ),
            (),
        ),
        (
            50603,
            "out_of_order_timestamps",
            SensorFaultConfig(
                out_of_order_start_time_s=1.0,
                out_of_order_duration_s=0.8,
                out_of_order_lag_steps=4,
                seed=50603,
            ),
            (),
        ),
        (
            50604,
            "subthreshold_delay_80ms_plus_disturbance",
            SensorFaultConfig(
                delay_steps=4,
                delay_start_time_s=0.0,
                delay_duration_s=None,
                seed=50604,
            ),
            (
                DisturbanceConfig(
                    joint_name="shoulder",
                    start_time_s=0.40,
                    duration_s=0.40,
                    torque_nm=52.0,
                ),
            ),
        ),
    ]
    for seed, fkind, fault_cfg, dists in fault_defs:
        ctrl = SineWaveController(enable_feedforward=True)
        t0 = ctrl.target_at(0.0)
        _add(
            QualificationScenarioSpec(
                episode_index=ep_idx,
                seed=seed,
                category="sensor_fault",
                controller=ctrl,
                initial_qpos=(t0.shoulder_rad, t0.elbow_rad),
                duration_s=5.0,
                disturbances=dists,
                sensor_faults=fault_cfg,
                is_disturbance_scenario=bool(dists),
                is_sensor_fault_scenario=True,
                fault_kind=fkind,
            )
        )
        ep_idx += 1

    return scenarios


def _compute_tracking_stats(q_err_list: list[np.ndarray], ee_err_list: list[np.ndarray]) -> dict[str, Any]:
    if not q_err_list:
        return {
            "frames": 0,
            "joint_mae_rad": None,
            "joint_rmse_rad": None,
            "joint_p95_rad": None,
            "joint_p99_rad": None,
            "joint_max_err_rad": None,
            "ee_mae_m": None,
        }
    qa = np.concatenate(q_err_list, axis=0)
    ea = np.concatenate(ee_err_list, axis=0)
    fq = qa.reshape(-1)
    return {
        "frames": int(qa.shape[0]),
        "joint_mae_rad": float(np.mean(qa)),
        "joint_rmse_rad": float(np.sqrt(np.mean(np.square(qa)))),
        "joint_p95_rad": float(np.percentile(fq, 95)),
        "joint_p99_rad": float(np.percentile(fq, 99)),
        "joint_max_err_rad": float(np.max(qa)),
        "ee_mae_m": float(np.mean(ea)),
    }


def _compute_action_delta_stats(delta_chunks: list[np.ndarray]) -> dict[str, Any]:
    if not delta_chunks:
        return {
            "delta_samples": 0,
            "mean_abs_du_rad": None,
            "p95_abs_du_rad": None,
            "p99_abs_du_rad": None,
            "max_abs_du_rad": None,
            "reversal_count": 0,
            "reversal_slots": 0,
            "reversal_frequency": None,
        }
    abs_chunks = [np.abs(c).reshape(-1) for c in delta_chunks]
    flat = np.concatenate(abs_chunks, axis=0)
    rev_count = 0
    rev_slots = 0
    for du in delta_chunks:
        if len(du) >= 2:
            for j in range(du.shape[1]):
                sig = (np.abs(du[:-1, j]) > 0.005) & (np.abs(du[1:, j]) > 0.005)
                rev_count += int(np.sum(sig & ((du[:-1, j] * du[1:, j]) < 0.0)))
            rev_slots += du.shape[1] * (len(du) - 1)
    return {
        "delta_samples": int(flat.shape[0]),
        "mean_abs_du_rad": float(np.mean(flat)),
        "p95_abs_du_rad": float(np.percentile(flat, 95)),
        "p99_abs_du_rad": float(np.percentile(flat, 99)),
        "max_abs_du_rad": float(np.max(flat)),
        "reversal_count": rev_count,
        "reversal_slots": rev_slots,
        "reversal_frequency": float(rev_count / max(1, rev_slots)),
    }


def evaluate_qualification_arm(
    specs: list[QualificationScenarioSpec],
    *,
    arm_name: str,
    bc_obj_factory: Any = None,
) -> dict[str, Any]:
    """Run all qualification scenarios for one controller/policy and compute segregated metrics."""
    category_buckets: dict[str, dict[str, list[np.ndarray]]] = {}
    overall_q: list[np.ndarray] = []
    overall_ee: list[np.ndarray] = []
    df_q: list[np.ndarray] = []
    df_ee: list[np.ndarray] = []
    long_q: list[np.ndarray] = []
    long_ee: list[np.ndarray] = []

    # Segregated by actuator writer (never mixing bc_policy, teacher takeover, and recovery frames).
    writer_q: dict[str, list[np.ndarray]] = {
        "bc_policy": [],
        "sine_wave_controller": [],
        "recovery_manager": [],
    }
    writer_ee: dict[str, list[np.ndarray]] = {
        "bc_policy": [],
        "sine_wave_controller": [],
        "recovery_manager": [],
    }
    writer_deltas: dict[str, list[np.ndarray]] = {
        "bc_policy": [],
        "sine_wave_controller": [],
        "recovery_manager": [],
    }

    warn_events = 0
    warn_events_df = 0
    warn_events_long = 0
    crit_steps = 0
    safe_hold_entries = 0
    recovery_completions = 0

    bc_500hz_steps = 0
    teacher_500hz_steps = 0
    recovery_500hz_steps = 0
    eligible_post_warmup_steps = 0
    total_500hz_steps = 0
    bc_500hz_steps_df = 0
    eligible_post_warmup_steps_df = 0
    bc_500hz_steps_long = 0
    eligible_post_warmup_steps_long = 0

    fallbacks_all: dict[str, int] = {}
    fallbacks_df: dict[str, int] = {}
    fallbacks_long: dict[str, int] = {}
    latencies_ms: list[float] = []

    unsafe_recovery_writes = 0
    invalid_ctrl_detected = False
    slew_violations_applied = 0
    single_writer_step_mismatch = 0
    per_episode_details: list[dict[str, Any]] = []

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
                sensor_faults=spec.sensor_faults,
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
        q_act = np.asarray([[s.joint_positions["shoulder"], s.joint_positions["elbow"]] for s in states], dtype=np.float64)
        ee_act = np.asarray([s.end_effector_pos for s in states], dtype=np.float64)
        q_des, ee_des = _compute_reference_trajectory(
            spec.controller,
            sim_times,
            spec.initial_qpos,
            spec.corrective_blend_duration_s,
        )
        qe = np.abs(q_act - q_des)
        ee = np.linalg.norm(ee_act - ee_des, axis=1)

        overall_q.append(qe)
        overall_ee.append(ee)
        cat_b = category_buckets.setdefault(spec.category, {"q": [], "ee": []})
        cat_b["q"].append(qe)
        cat_b["ee"].append(ee)
        if not spec.is_disturbance_scenario and not spec.is_sensor_fault_scenario:
            df_q.append(qe)
            df_ee.append(ee)
        if spec.is_long_duration:
            long_q.append(qe)
            long_ee.append(ee)

        ep_div_events = int(div_mon.summary().event_count)
        ep_crit_steps = sum(1 for r in div_mon.get_history() if r.state == DivergenceState.CRITICAL)
        ep_safe_holds = int(rec_mon.summary().safe_hold_entries)
        ep_completions = int(rec_mon.summary().recovery_completions)
        ep_stale_count = sum(1 for r in div_mon.get_history() if not r.is_observation_fresh)

        warn_events += ep_div_events
        crit_steps += ep_crit_steps
        safe_hold_entries += ep_safe_holds
        recovery_completions += ep_completions
        if not spec.is_disturbance_scenario and not spec.is_sensor_fault_scenario:
            warn_events_df += ep_div_events
        if spec.is_long_duration:
            warn_events_long += ep_div_events

        ep_expected_steps = int(round(spec.duration_s * 500.0))
        if bc_ctrl is not None:
            bs = bc_ctrl.summary()
            ep_actual_steps = int(bs.bc_enabled_steps + bs.teacher_steps + bs.recovery_steps)
            if ep_actual_steps not in (ep_expected_steps, ep_expected_steps + 1):
                single_writer_step_mismatch += 1
        else:
            ep_actual_steps = ep_expected_steps

        ep_post_warmup = max(0, ep_actual_steps - 30)
        total_500hz_steps += ep_actual_steps
        eligible_post_warmup_steps += ep_post_warmup
        if not spec.is_disturbance_scenario and not spec.is_sensor_fault_scenario:
            eligible_post_warmup_steps_df += ep_post_warmup
        if spec.is_long_duration:
            eligible_post_warmup_steps_long += ep_post_warmup

        ep_fallbacks: list[str] = []
        ep_bc_steps = 0

        if bc_ctrl is not None:
            bs = bc_ctrl.summary()
            ep_bc_steps = int(bs.bc_enabled_steps)
            bc_500hz_steps += bs.bc_enabled_steps
            teacher_500hz_steps += bs.teacher_steps
            recovery_500hz_steps += bs.recovery_steps
            if not spec.is_disturbance_scenario and not spec.is_sensor_fault_scenario:
                bc_500hz_steps_df += bs.bc_enabled_steps
            if spec.is_long_duration:
                bc_500hz_steps_long += bs.bc_enabled_steps

            for ev in bc_ctrl.get_events():
                if ev.event_type == "FALLBACK":
                    ep_fallbacks.append(ev.reason)
                    fallbacks_all[ev.reason] = fallbacks_all.get(ev.reason, 0) + 1
                    if not spec.is_disturbance_scenario and not spec.is_sensor_fault_scenario:
                        fallbacks_df[ev.reason] = fallbacks_df.get(ev.reason, 0) + 1
                    if spec.is_long_duration:
                        fallbacks_long[ev.reason] = fallbacks_long.get(ev.reason, 0) + 1

            # Map rounded timestamp -> monitor row index for exact ground-truth alignment.
            state_idx_by_time = {round(t, 3): i for i, t in enumerate(sim_times)}
            recs = bc_ctrl.get_records()
            idx_by_writer: dict[str, list[int]] = {
                "bc_policy": [],
                "sine_wave_controller": [],
                "recovery_manager": [],
            }
            contiguous_u: list[tuple[str, list[list[float]]]] = []
            prev_writer = None

            for r in recs:
                if r.inference_latency_ms is not None:
                    latencies_ms.append(float(r.inference_latency_ms))
                if r.recovery_state != "NORMAL" and r.active_writer != "recovery_manager":
                    unsafe_recovery_writes += 1
                if any(not np.isfinite(v) or abs(v) > JOINT_LIMIT_RAD + 1e-6 for v in r.applied_action):
                    invalid_ctrl_detected = True

                m_idx = state_idx_by_time.get(round(float(r.sim_time), 3))
                if m_idx is not None:
                    idx_by_writer[r.active_writer].append(m_idx)

                if r.active_writer == prev_writer and contiguous_u:
                    contiguous_u[-1][1].append(list(r.applied_action))
                else:
                    contiguous_u.append((r.active_writer, [list(r.applied_action)]))
                    prev_writer = r.active_writer

            for w_name, idx_list in idx_by_writer.items():
                if idx_list:
                    idx_arr = np.asarray(idx_list, dtype=np.int64)
                    writer_q[w_name].append(qe[idx_arr])
                    writer_ee[w_name].append(ee[idx_arr])

            for w_name, seq in contiguous_u:
                if len(seq) >= 2:
                    u_arr = np.asarray(seq, dtype=np.float64)
                    du = np.diff(u_arr, axis=0)
                    writer_deltas[w_name].append(du)
                    if w_name == "bc_policy" and float(np.max(np.abs(du))) > 0.25 + 1e-6:
                        slew_violations_applied += 1
        else:
            # Controller baseline arm: partition strictly into sine_wave_controller vs recovery_manager.
            rec_hist = rec_mon.get_history()
            ctrl_indices: list[int] = []
            rec_indices: list[int] = []
            for idx_s, rr in enumerate(rec_hist):
                if rr.state in (RecoveryState.SAFE_HOLD, RecoveryState.VALIDATING):
                    rec_indices.append(idx_s)
                else:
                    ctrl_indices.append(idx_s)
            if ctrl_indices:
                ca = np.asarray(ctrl_indices, dtype=np.int64)
                writer_q["sine_wave_controller"].append(qe[ca])
                writer_ee["sine_wave_controller"].append(ee[ca])
            if rec_indices:
                ra = np.asarray(rec_indices, dtype=np.int64)
                writer_q["recovery_manager"].append(qe[ra])
                writer_ee["recovery_manager"].append(ee[ra])
            teacher_500hz_steps += ep_expected_steps - (len(rec_indices) * 10)
            recovery_500hz_steps += len(rec_indices) * 10

        per_episode_details.append(
            {
                "episode_index": spec.episode_index,
                "seed": spec.seed,
                "category": spec.category,
                "fault_kind": spec.fault_kind,
                "duration_s": spec.duration_s,
                "is_long_duration": spec.is_long_duration,
                "joint_mae_rad": float(np.mean(qe)),
                "joint_max_err_rad": float(np.max(qe)),
                "ee_mae_m": float(np.mean(ee)),
                "warning_events": ep_div_events,
                "critical_steps": ep_crit_steps,
                "safe_hold_entries": ep_safe_holds,
                "recovery_completions": ep_completions,
                "stale_observation_ticks": ep_stale_count,
                "bc_steps": ep_bc_steps,
                "bc_duration_s": float(ep_bc_steps) * 0.002,
                "fallbacks": ep_fallbacks,
            }
        )

    lats_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else None
    lat_summary = (
        {
            "samples": int(len(lats_arr)),
            "mean_ms": float(np.mean(lats_arr)),
            "median_ms": float(np.median(lats_arr)),
            "p95_ms": float(np.percentile(lats_arr, 95)),
            "p99_ms": float(np.percentile(lats_arr, 99)),
            "max_ms": float(np.max(lats_arr)),
        }
        if lats_arr is not None
        else None
    )

    by_category = {
        cat: _compute_tracking_stats(buckets["q"], buckets["ee"])
        for cat, buckets in category_buckets.items()
    }

    segregated_by_writer = {
        w_name: {
            **_compute_tracking_stats(writer_q[w_name], writer_ee[w_name]),
            "action_deltas": _compute_action_delta_stats(writer_deltas[w_name]),
        }
        for w_name in ("bc_policy", "sine_wave_controller", "recovery_manager")
    }

    return {
        "arm": arm_name,
        "all_60_scenarios": {
            **_compute_tracking_stats(overall_q, overall_ee),
            "warning_events": warn_events,
            "critical_steps": crit_steps,
            "safe_hold_entries": safe_hold_entries,
            "recovery_completions": recovery_completions,
        },
        "disturbance_and_fault_free_45_scenarios": {
            **_compute_tracking_stats(df_q, df_ee),
            "warning_events": warn_events_df,
            "bc_steps": bc_500hz_steps_df,
            "bc_duration_s": float(bc_500hz_steps_df) * 0.002,
            "bc_post_warmup_uptime_pct": float(100.0 * bc_500hz_steps_df / max(1, eligible_post_warmup_steps_df)),
            "fallbacks": fallbacks_df,
        },
        "long_duration_15s_5_scenarios": {
            **_compute_tracking_stats(long_q, long_ee),
            "warning_events": warn_events_long,
            "bc_steps": bc_500hz_steps_long,
            "bc_duration_s": float(bc_500hz_steps_long) * 0.002,
            "bc_post_warmup_uptime_pct": float(100.0 * bc_500hz_steps_long / max(1, eligible_post_warmup_steps_long)),
            "fallbacks": fallbacks_long,
        },
        "by_category": by_category,
        "segregated_by_writer": segregated_by_writer,
        "uptime_and_fallbacks": {
            "total_500hz_steps": total_500hz_steps,
            "eligible_post_warmup_steps": eligible_post_warmup_steps,
            "bc_500hz_steps": bc_500hz_steps,
            "bc_duration_s": float(bc_500hz_steps) * 0.002,
            "bc_post_warmup_uptime_pct": float(100.0 * bc_500hz_steps / max(1, eligible_post_warmup_steps)),
            "teacher_500hz_steps": teacher_500hz_steps,
            "recovery_500hz_steps": recovery_500hz_steps,
            "fallbacks_all": fallbacks_all,
            "total_fallbacks": int(sum(fallbacks_all.values())),
        },
        "inference_latency_ms": lat_summary,
        "safety_checks": {
            "unsafe_recovery_writes": unsafe_recovery_writes,
            "invalid_ctrl_detected": invalid_ctrl_detected,
            "slew_violations_applied": slew_violations_applied,
            "single_writer_step_mismatch_episodes": single_writer_step_mismatch,
        },
        "per_episode": per_episode_details,
    }


def run_generalization_audit(
    v3_c_ckpt: Path = V3_C_CKPT_PATH,
    v3_c_stats: Path = V3_C_STATS_PATH,
    project_root: Path = Path("."),
) -> dict[str, Any]:
    """Audit v3_c dependence on SineWaveController-specific reference inputs (seeds 50700..50724)."""
    forbidden = collect_all_prior_seeds(project_root)

    def _run_probe(
        name: str,
        seed: int,
        ctrl: SineWaveController,
        initial_qpos: tuple[float, float],
        duration_s: float = 4.0,
        blend_s: float = 0.0,
    ) -> dict[str, Any]:
        if seed in forbidden:
            raise RuntimeError(f"Audit seed collision: {seed}")
        c = _clone_controller(ctrl)
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=v3_c_ckpt, norm_stats_path=v3_c_stats))
        run_simulation(
            SimulationConfig(
                show_viewer=False,
                duration_s=duration_s,
                monitor_hz=50.0,
                realtime=False,
                verbose=False,
                enable_divergence_monitor=True,
                enable_recovery_manager=True,
                enable_trace_recording=False,
                initial_qpos=initial_qpos,
                corrective_blend_duration_s=blend_s,
                seed=seed,
                episode_category=name,
                enable_bc_control=True,
            ),
            controller=c,
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            bc_controller=bc_ctrl,
        )
        states = mon.get_history()
        sim_times = [float(s.sim_time) for s in states]
        q_act = np.asarray([[s.joint_positions["shoulder"], s.joint_positions["elbow"]] for s in states])
        q_des, _ = _compute_reference_trajectory(ctrl, sim_times, initial_qpos, blend_s)
        qe = np.abs(q_act - q_des)

        state_idx = {round(t, 3): i for i, t in enumerate(sim_times)}
        bc_idxs: list[int] = []
        residual_norms: list[float] = []
        qdes_norms: list[float] = []
        for r in bc_ctrl.get_records():
            if r.active_writer == "bc_policy":
                mi = state_idx.get(round(float(r.sim_time), 3))
                if mi is not None:
                    bc_idxs.append(mi)
                obs_qdes = np.asarray(r.observation_state[4:6], dtype=np.float64)
                act = np.asarray(r.applied_action, dtype=np.float64)
                residual_norms.append(float(np.linalg.norm(act - obs_qdes)))
                qdes_norms.append(float(np.linalg.norm(obs_qdes)))

        bc_mae = float(np.mean(qe[np.asarray(bc_idxs)])) if bc_idxs else None
        bs = bc_ctrl.summary()
        fbs = [ev.reason for ev in bc_ctrl.get_events() if ev.event_type == "FALLBACK"]
        return {
            "probe": name,
            "seed": seed,
            "duration_s": duration_s,
            "bc_uptime_pct": float(100.0 * bs.bc_enabled_steps / max(1, int(round(duration_s * 500)) - 29)),
            "bc_only_joint_mae_rad": bc_mae,
            "full_ep_joint_mae_rad": float(np.mean(qe)),
            "full_ep_max_err_rad": float(np.max(qe)),
            "warning_events": int(div_mon.summary().event_count),
            "fallbacks": fbs,
            "mean_residual_norm_rad": float(np.mean(residual_norms)) if residual_norms else None,
            "mean_qdes_norm_rad": float(np.mean(qdes_norms)) if qdes_norms else None,
        }

    probes: list[dict[str, Any]] = []
    # 1. Unseen amplitudes (low & high).
    c_low_amp = SineWaveController(
        shoulder_center=0.10, shoulder_amplitude=0.18, shoulder_freq_hz=0.35,
        elbow_center=-0.50, elbow_amplitude=0.18, elbow_freq_hz=0.45, enable_feedforward=True,
    )
    probes.append(_run_probe("low_amplitude_0.18rad", 50700, c_low_amp, (c_low_amp.target_at(0.0).shoulder_rad, c_low_amp.target_at(0.0).elbow_rad)))

    c_high_amp = SineWaveController(
        shoulder_center=0.0, shoulder_amplitude=0.92, shoulder_freq_hz=0.32,
        elbow_center=-0.45, elbow_amplitude=0.88, elbow_freq_hz=0.40, enable_feedforward=True,
    )
    probes.append(_run_probe("high_amplitude_0.92rad", 50701, c_high_amp, (c_high_amp.target_at(0.0).shoulder_rad, c_high_amp.target_at(0.0).elbow_rad)))

    # 2. Unseen frequencies (slow 0.15Hz, moderately high 0.65Hz, and extreme OOD 0.95Hz).
    c_slow = SineWaveController(
        shoulder_center=0.15, shoulder_amplitude=0.60, shoulder_freq_hz=0.15,
        elbow_center=-0.60, elbow_amplitude=0.55, elbow_freq_hz=0.18, enable_feedforward=True,
    )
    probes.append(_run_probe("low_frequency_0.15Hz", 50702, c_slow, (c_slow.target_at(0.0).shoulder_rad, c_slow.target_at(0.0).elbow_rad)))

    c_fast = SineWaveController(
        shoulder_center=0.10, shoulder_amplitude=0.60, shoulder_freq_hz=0.65,
        elbow_center=-0.55, elbow_amplitude=0.55, elbow_freq_hz=0.68, enable_feedforward=True,
    )
    probes.append(_run_probe("high_frequency_0.65Hz", 50703, c_fast, (c_fast.target_at(0.0).shoulder_rad, c_fast.target_at(0.0).elbow_rad)))

    c_ood_freq = SineWaveController(
        shoulder_center=0.0, shoulder_amplitude=0.75, shoulder_freq_hz=0.95,
        elbow_center=-0.50, elbow_amplitude=0.75, elbow_freq_hz=0.95, enable_feedforward=True,
    )
    probes.append(_run_probe("extreme_ood_freq_0.95Hz", 50704, c_ood_freq, (c_ood_freq.target_at(0.0).shoulder_rad, c_ood_freq.target_at(0.0).elbow_rad)))

    # 3. Large extreme initial configurations + cosine blending.
    c_blend_short = SineWaveController(
        shoulder_center=-0.20, shoulder_amplitude=0.55, shoulder_freq_hz=0.40,
        elbow_center=-0.70, elbow_amplitude=0.50, elbow_freq_hz=0.48, enable_feedforward=True,
    )
    probes.append(_run_probe("extreme_init_fast_blend_0.6s", 50705, c_blend_short, (1.10, -1.65), duration_s=4.5, blend_s=0.6))

    c_blend_long = SineWaveController(
        shoulder_center=0.25, shoulder_amplitude=0.55, shoulder_freq_hz=0.38,
        elbow_center=-0.65, elbow_amplitude=0.50, elbow_freq_hz=0.44, enable_feedforward=True,
    )
    probes.append(_run_probe("extreme_init_slow_blend_1.6s", 50706, c_blend_long, (-1.15, 0.35), duration_s=5.0, blend_s=1.6))

    # 4. Unseen joint combination (large amplitude + faster freq + offset + blend).
    c_combo = SineWaveController(
        shoulder_center=-0.35, shoulder_amplitude=0.82, shoulder_freq_hz=0.56, shoulder_phase_rad=0.65 * math.pi,
        elbow_center=-0.35, elbow_amplitude=0.80, elbow_freq_hz=0.62, elbow_phase_rad=-0.40 * math.pi,
        enable_feedforward=True,
    )
    probes.append(_run_probe("unseen_combo_amp_freq_blend", 50707, c_combo, (0.55, -1.25), duration_s=4.8, blend_s=1.1))

    # 5. Non-oscillatory static setpoint (amplitude=0, qd_des=0) — outside dynamic SineWave family.
    c_static_far = SineWaveController(
        shoulder_center=1.25, shoulder_amplitude=0.0, shoulder_freq_hz=0.35,
        elbow_center=-1.25, elbow_amplitude=0.0, elbow_freq_hz=0.45, enable_feedforward=True,
    )
    probes.append(_run_probe("static_setpoint_hold_far", 50708, c_static_far, (1.25, -1.25), duration_s=4.0))

    return {
        "probes": probes,
        "structural_anchor_note": (
            "v3_c computes u_pred = q_des + residual(window_4x11); it generalizes across unseen "
            "amplitudes/frequencies/phases/blends within the training z-score envelope (|z| <= 4.0) "
            "while remaining structurally coupled to an active (q_des, qd_des) reference generator."
        ),
    }


def run_v3_c_qualification(
    *,
    v3_c_dir: Path = V3_C_DIR,
    manifest_json: Path = DEFAULT_QUAL_MANIFEST_JSON,
    results_json: Path = DEFAULT_QUAL_RESULTS_JSON,
    project_root: Path = Path("."),
) -> dict[str, Any]:
    """Execute full Milestone 10G qualification: freeze, 60 scenarios x 3 arms, safety & generalization."""
    manifest = build_v3_c_freeze_manifest(v3_c_dir=v3_c_dir, manifest_path=manifest_json)
    specs = build_qualification_scenarios(project_root=project_root)

    ckpt_path = v3_c_dir / "checkpoint.pt"
    stats_path = v3_c_dir / "normalization_stats.json"

    arms = [
        evaluate_qualification_arm(specs, arm_name="SineWaveController", bc_obj_factory=None),
        evaluate_qualification_arm(
            specs,
            arm_name="DAgger_BC_v2",
            bc_obj_factory=lambda: SupervisedBCController(
                BCControlConfig(checkpoint_path=V2_CKPT_PATH, norm_stats_path=V2_STATS_PATH)
            ),
        ),
        evaluate_qualification_arm(
            specs,
            arm_name="BC_v3_C",
            bc_obj_factory=lambda: SupervisedBCV3Controller(
                BCV3ControlConfig(checkpoint_path=ckpt_path, norm_stats_path=stats_path)
            ),
        ),
    ]

    gen_audit = run_generalization_audit(v3_c_ckpt=ckpt_path, v3_c_stats=stats_path, project_root=project_root)

    # Verify frozen hashes did not change during qualification.
    post_hashes = {
        "checkpoint_pt": sha256_file(ckpt_path),
        "normalization_stats_json": sha256_file(stats_path),
        "model_config_json": sha256_file(v3_c_dir / "model_config.json"),
    }
    if post_hashes != manifest["hashes_sha256"]:
        raise RuntimeError("Frozen v3_c artifact hash changed during qualification!")

    scenario_manifest = [
        {
            "episode_index": s.episode_index,
            "seed": s.seed,
            "category": s.category,
            "duration_s": s.duration_s,
            "is_long_duration": s.is_long_duration,
            "corrective_blend_duration_s": s.corrective_blend_duration_s,
            "initial_qpos": list(s.initial_qpos) if s.initial_qpos is not None else None,
            "disturbances": [asdict(d) for d in s.disturbances],
            "fault_kind": s.fault_kind,
            "sensor_faults": asdict(s.sensor_faults) if s.sensor_faults is not None else None,
        }
        for s in specs
    ]

    payload = {
        "experiment": "Milestone 10G BC v3-C Independent Qualification",
        "model_freeze_manifest": manifest,
        "post_run_hash_verified": True,
        "num_scenarios": len(specs),
        "category_counts": {
            cat: sum(1 for s in specs if s.category == cat)
            for cat in (
                "nominal",
                "multi_start",
                "varied_trajectory",
                "corrective_movement",
                "small_disturbance",
                "large_disturbance",
                "sensor_fault",
            )
        },
        "scenario_manifest": scenario_manifest,
        "arms": arms,
        "generalization_audit": gen_audit,
    }
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
