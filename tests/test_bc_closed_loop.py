"""Safety, gating, priority, and regression tests for Milestone 10A BC closed-loop control."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from main import parse_args
from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.faults import SensorFaultConfig
from r3ai.monitor import StateMonitor
from r3ai.robot import compile_arm_model
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = PROJECT_ROOT / DEFAULT_CHECKPOINT_PATH
STATS_PATH = PROJECT_ROOT / DEFAULT_NORM_STATS_PATH


def _make_controller(**kwargs: object) -> SupervisedBCController:
    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")
    cfg = BCControlConfig(checkpoint_path=CKPT_PATH, norm_stats_path=STATS_PATH)
    return SupervisedBCController(cfg, **kwargs)  # type: ignore[arg-type]


def _nominal_obs(shoulder: float = 0.35, elbow: float = -0.70) -> list[float]:
    return [shoulder, elbow, 0.0, 0.0, shoulder, elbow, 0.0, 0.0, 1.4]


def test_bc_control_disabled_by_default_and_preserves_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """--bc-control defaults to False and baseline simulation output is bit-for-bit preserved."""
    cfg_default = SimulationConfig()
    assert cfg_default.enable_bc_control is False
    assert cfg_default.bc_control_config is None

    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()
    assert args.bc_control is False

    mon_a = StateMonitor()
    div_a = DivergenceMonitor(DivergenceConfig())
    rec_a = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(show_viewer=False, duration_s=1.0, realtime=False, verbose=False),
        controller=SineWaveController(),
        monitor=mon_a,
        divergence_monitor=div_a,
        recovery_manager=rec_a,
    )

    mon_b = StateMonitor()
    div_b = DivergenceMonitor(DivergenceConfig())
    rec_b = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=1.0,
            realtime=False,
            verbose=False,
            enable_bc_control=False,
        ),
        controller=SineWaveController(),
        monitor=mon_b,
        divergence_monitor=div_b,
        recovery_manager=rec_b,
    )

    hist_a = mon_a.get_history()
    hist_b = mon_b.get_history()
    assert len(hist_a) == len(hist_b)
    for sa, sb in zip(hist_a, hist_b):
        assert sa.sim_time == sb.sim_time
        assert sa.joint_positions == sb.joint_positions
        assert sa.joint_velocities == sb.joint_velocities
        assert sa.end_effector_pos == sb.end_effector_pos
    assert div_a.summary() == div_b.summary()
    assert rec_a.summary() == rec_b.summary()


def test_initial_warmup_uses_sine_wave_controller_then_enables_at_0_06s() -> None:
    """First 0.06 s (frames t=0.00, 0.02, 0.04) must run SineWaveController before BC enables."""
    bc_ctrl = _make_controller()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=0.30,
            realtime=False,
            verbose=False,
            enable_bc_control=True,
        ),
        bc_controller=bc_ctrl,
    )

    records = bc_ctrl.get_records()
    assert len(records) >= 5
    # Frames t=0.00, 0.02, 0.04 -> teacher (SineWaveController).
    for warmup_rec in records[:3]:
        assert warmup_rec.sim_time < 0.059
        assert warmup_rec.warmup_complete is False
        assert warmup_rec.active_writer == "sine_wave_controller"
        assert warmup_rec.bc_enabled is False

    # Frame t=0.06 completes 4-frame warmup and enables BC under NORMAL conditions.
    assert records[3].sim_time == pytest.approx(0.06, abs=1e-6)
    assert records[3].warmup_complete is True
    assert records[3].active_writer == "bc_policy"
    assert records[3].bc_enabled is True
    assert any(ev.event_type == "ENABLE" and ev.sim_time == pytest.approx(0.06, abs=1e-6) for ev in bc_ctrl.get_events())


def test_bc_runs_only_in_normal_conditions_and_never_during_warning_or_critical() -> None:
    """WARNING or CRITICAL from DivergenceMonitor immediately disables BC and triggers fallback."""
    bc_ctrl = _make_controller()
    obs = _nominal_obs()

    for step, t_s in enumerate((0.00, 0.02, 0.04, 0.06)):
        ok, _, _, reason = bc_ctrl.evaluate_step_50hz(
            sim_time=t_s,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
        )
        assert reason is None
        assert ok is (step == 3)
    assert bc_ctrl.is_active is True

    # Inject WARNING -> immediate disable & fallback.
    ok_warn, _, _, reason_warn = bc_ctrl.evaluate_step_50hz(
        sim_time=0.08,
        observation_state=obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.WARNING,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
    )
    assert ok_warn is False
    assert bc_ctrl.is_active is False
    assert reason_warn == "DIVERGENCE_WARNING"
    assert any(ev.event_type == "FALLBACK" and ev.reason == "DIVERGENCE_WARNING" for ev in bc_ctrl.get_events())

    # Separate test for CRITICAL state.
    bc_crit = _make_controller()
    for t_s in (0.00, 0.02, 0.04, 0.06):
        bc_crit.evaluate_step_50hz(
            sim_time=t_s,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
        )
    ok_crit, _, _, reason_crit = bc_crit.evaluate_step_50hz(
        sim_time=0.08,
        observation_state=obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.CRITICAL,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
    )
    assert ok_crit is False
    assert bc_crit.is_active is False
    assert reason_crit == "DIVERGENCE_CRITICAL"
    assert any(ev.event_type == "FALLBACK" and ev.reason == "DIVERGENCE_CRITICAL" for ev in bc_crit.get_events())


def test_recovery_manager_always_has_priority_in_sim_and_unit() -> None:
    """RecoveryManager SAFE_HOLD/VALIDATING always preempts BC both in unit gates and live sim."""
    # 1. Unit gate check for SAFE_HOLD and VALIDATING.
    for rec_state in (RecoveryState.SAFE_HOLD, RecoveryState.VALIDATING):
        bc_ctrl = _make_controller()
        obs = _nominal_obs()
        for t_s in (0.00, 0.02, 0.04, 0.06):
            bc_ctrl.evaluate_step_50hz(
                sim_time=t_s,
                observation_state=obs,
                prev_applied_ctrl=[0.35, -0.70],
                divergence_state=DivergenceState.NORMAL,
                recovery_state=RecoveryState.NORMAL,
                is_observation_fresh=True,
            )
        assert bc_ctrl.is_active is True

        ok, _, _, reason = bc_ctrl.evaluate_step_50hz(
            sim_time=0.08,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=rec_state,
            is_observation_fresh=True,
        )
        assert ok is False
        assert bc_ctrl.is_active is False
        assert reason == f"RECOVERY_{rec_state.value}"

    # 2. Live simulation with a large early disturbance triggering CRITICAL -> SAFE_HOLD.
    bc_live = _make_controller()
    rec_mon = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=2.0,
            realtime=False,
            verbose=False,
            enable_bc_control=True,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=0.14,
                duration_s=0.35,
                torque_nm=60.0,
            ),
        ),
        recovery_manager=rec_mon,
        bc_controller=bc_live,
    )
    assert rec_mon.summary().safe_hold_entries >= 1
    assert bc_live.summary().recovery_steps > 0
    assert bc_live.summary().fallback_count >= 1
    for rec_row in bc_live.get_records():
        if rec_row.recovery_state != RecoveryState.NORMAL.value:
            assert rec_row.active_writer == "recovery_manager"
            assert rec_row.bc_enabled is False


def test_stale_observations_trigger_fallback_in_live_simulation() -> None:
    """Stale observations (via SimulatedSensorFaults) immediately trigger BC fallback."""
    bc_ctrl = _make_controller()
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=0.60,
            realtime=False,
            verbose=False,
            enable_bc_control=True,
            sensor_faults=SensorFaultConfig(
                delay_steps=4,
                delay_start_time_s=0.12,
                delay_duration_s=0.30,
            ),
        ),
        bc_controller=bc_ctrl,
    )

    reasons = [ev.reason for ev in bc_ctrl.get_events() if ev.event_type == "FALLBACK"]
    assert "STALE_OBSERVATION" in reasons
    assert bc_ctrl.is_active is False


def test_nan_and_inf_predictions_and_inputs_trigger_fallback() -> None:
    """NaN and Inf model predictions or sensor inputs must never propagate and trigger fallback."""
    obs = _nominal_obs()
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bc_bad_pred = _make_controller(
            predict_override=lambda _w, v=bad_val: np.array([v, 0.0], dtype=np.float32)
        )
        for t_s in (0.00, 0.02, 0.04):
            bc_bad_pred.evaluate_step_50hz(
                sim_time=t_s,
                observation_state=obs,
                prev_applied_ctrl=[0.35, -0.70],
                divergence_state=DivergenceState.NORMAL,
                recovery_state=RecoveryState.NORMAL,
                is_observation_fresh=True,
            )
        ok, _, _, reason = bc_bad_pred.evaluate_step_50hz(
            sim_time=0.06,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
        )
        assert ok is False
        assert bc_bad_pred.is_active is False
        assert reason == "INVALID_PREDICTION"

    # Non-finite input also triggers INVALID_INPUT immediately.
    bc_bad_in = _make_controller()
    bad_obs = list(obs)
    bad_obs[2] = float("nan")
    ok_in, _, _, reason_in = bc_bad_in.evaluate_step_50hz(
        sim_time=0.08,
        observation_state=bad_obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.NORMAL,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
    )
    assert ok_in is False
    assert reason_in == "INVALID_INPUT"


def test_out_of_bounds_and_excessive_slew_commands_rejected() -> None:
    """Out-of-bounds actions and oversized slew steps are rejected and fall back safely."""
    model, _ = compile_arm_model(reset_to_home=True)
    obs = _nominal_obs()

    # 1. Out-of-bounds command (> 2.25 rad / actuator ctrlrange).
    bc_oob = _make_controller(predict_override=lambda _w: np.array([3.5, -0.7], dtype=np.float32))
    for t_s in (0.00, 0.02, 0.04):
        bc_oob.evaluate_step_50hz(
            sim_time=t_s,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
            model=model,
        )
    ok_oob, _, _, reason_oob = bc_oob.evaluate_step_50hz(
        sim_time=0.06,
        observation_state=obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.NORMAL,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
        model=model,
    )
    assert ok_oob is False
    assert bc_oob.is_active is False
    assert reason_oob == "OUT_OF_BOUNDS_ACTION"

    # 2. Excessive single-step slew delta (> max_slew_rad=0.25 rad).
    bc_slew = _make_controller(predict_override=lambda _w: np.array([0.80, -0.70], dtype=np.float32))
    for t_s in (0.00, 0.02, 0.04):
        bc_slew.evaluate_step_50hz(
            sim_time=t_s,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
            model=model,
        )
    ok_slew, _, _, reason_slew = bc_slew.evaluate_step_50hz(
        sim_time=0.06,
        observation_state=obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.NORMAL,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
        model=model,
    )
    assert ok_slew is False
    assert bc_slew.is_active is False
    assert reason_slew == "SLEW_LIMIT_EXCEEDED"


def test_latency_violation_triggers_fallback() -> None:
    """Inference latency exceeding max_inference_latency_ms triggers LATENCY_VIOLATION fallback."""
    def _slow_predict(_w: np.ndarray) -> np.ndarray:
        time.sleep(0.015)
        return np.array([0.35, -0.70], dtype=np.float32)

    cfg = BCControlConfig(
        checkpoint_path=CKPT_PATH,
        norm_stats_path=STATS_PATH,
        max_inference_latency_ms=2.0,
    )
    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")
    bc_slow = SupervisedBCController(cfg, predict_override=_slow_predict)
    obs = _nominal_obs()
    for t_s in (0.00, 0.02, 0.04):
        bc_slow.evaluate_step_50hz(
            sim_time=t_s,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
        )
    ok, _, lat_ms, reason = bc_slow.evaluate_step_50hz(
        sim_time=0.06,
        observation_state=obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.NORMAL,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
    )
    assert ok is False
    assert bc_slow.is_active is False
    assert reason == "LATENCY_VIOLATION"
    assert lat_ms is not None and lat_ms > 2.0


def test_single_actuator_writer_per_simulation_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove zero competing actuator writers execute on any single MuJoCo physics step."""
    bc_ctrl = _make_controller()
    ctrl = SineWaveController()
    rec_mon = RecoveryManager(RecoveryConfig())

    step_writers: dict[float, list[str]] = {}
    orig_apply_ctrl = SineWaveController.apply
    orig_apply_rec = RecoveryManager.apply_hold_commands
    orig_apply_bc = SupervisedBCController.apply_active_command

    def _wrapped_ctrl(self: SineWaveController, data: mujoco.MjData, model: mujoco.MjModel | None = None):
        step_writers.setdefault(round(float(data.time), 6), []).append("sine")
        return orig_apply_ctrl(self, data, model=model)

    def _wrapped_rec(self: RecoveryManager, model: mujoco.MjModel, data: mujoco.MjData):
        step_writers.setdefault(round(float(data.time), 6), []).append("recovery")
        return orig_apply_rec(self, model, data)

    def _wrapped_bc(self: SupervisedBCController, model: mujoco.MjModel, data: mujoco.MjData):
        step_writers.setdefault(round(float(data.time), 6), []).append("bc")
        return orig_apply_bc(self, model, data)

    monkeypatch.setattr(SineWaveController, "apply", _wrapped_ctrl)
    monkeypatch.setattr(RecoveryManager, "apply_hold_commands", _wrapped_rec)
    monkeypatch.setattr(SupervisedBCController, "apply_active_command", _wrapped_bc)

    # Exercise warmup -> BC active -> disturbance -> CRITICAL -> SAFE_HOLD -> recovery -> SineWave.
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=2.0,
            realtime=False,
            verbose=False,
            enable_bc_control=True,
            disturbance=DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=0.14,
                duration_s=0.35,
                torque_nm=60.0,
            ),
        ),
        controller=ctrl,
        recovery_manager=rec_mon,
        bc_controller=bc_ctrl,
    )

    counts = bc_ctrl.get_writer_counts()
    total_steps = sum(counts.values())
    assert total_steps == len(step_writers)
    assert counts["sine_wave_controller"] > 0
    assert counts["bc_policy"] > 0
    assert counts["recovery_manager"] > 0
    for sim_t, writers in step_writers.items():
        assert len(writers) == 1, f"Multiple actuator writers at t={sim_t}: {writers}"


def test_ood_input_range_triggers_fallback() -> None:
    """Observations exceeding normalized |z| threshold trigger INPUT_OOD_RANGE fallback."""
    bc_ctrl = _make_controller()
    obs = _nominal_obs()
    for t_s in (0.00, 0.02, 0.04):
        bc_ctrl.evaluate_step_50hz(
            sim_time=t_s,
            observation_state=obs,
            prev_applied_ctrl=[0.35, -0.70],
            divergence_state=DivergenceState.NORMAL,
            recovery_state=RecoveryState.NORMAL,
            is_observation_fresh=True,
        )

    ood_obs = list(obs)
    ood_obs[2] = 50.0  # far outside training velocity distribution (|z| > 4.0)
    ok, _, _, reason = bc_ctrl.evaluate_step_50hz(
        sim_time=0.06,
        observation_state=ood_obs,
        prev_applied_ctrl=[0.35, -0.70],
        divergence_state=DivergenceState.NORMAL,
        recovery_state=RecoveryState.NORMAL,
        is_observation_fresh=True,
    )
    assert ok is False
    assert bc_ctrl.is_active is False
    assert reason == "INPUT_OOD_RANGE"
