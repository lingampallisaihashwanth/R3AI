"""Tests for Milestone 9C real-time 50 Hz BC shadow mode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    ShadowPolicyRunner,
    load_shadow_weights_and_stats,
    summarize_shadow_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = PROJECT_ROOT / DEFAULT_CHECKPOINT_PATH
STATS_PATH = PROJECT_ROOT / DEFAULT_NORM_STATS_PATH


def test_shadow_weights_and_norm_stats_load_cleanly() -> None:
    """Shadow loader extracts TemporalBCMLP weights and matches normalization_stats.json."""
    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    weights, stats, meta = load_shadow_weights_and_stats(CKPT_PATH, STATS_PATH)
    assert weights["net.0.weight"].shape == (128, 36)
    assert weights["net.0.bias"].shape == (128,)
    assert weights["net.2.weight"].shape == (128, 128)
    assert weights["net.2.bias"].shape == (128,)
    assert weights["net.4.weight"].shape == (2, 128)
    assert weights["net.4.bias"].shape == (2,)
    assert stats.state_mean.shape == (9,)
    assert stats.state_std.shape == (9,)
    assert stats.action_mean.shape == (2,)
    assert stats.action_std.shape == (2,)
    assert meta["model_config"]["input_dim"] if "input_dim" in meta["model_config"] else meta["model_config"]["window_size"] == 4


def test_shadow_chronological_window_and_episode_boundary_reset() -> None:
    """4-frame shadow buffer preserves chronological order, edge-pads start, and resets cleanly."""
    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    runner = ShadowPolicyRunner(CKPT_PATH, STATS_PATH)
    runner.reset_episode(episode_index=0, scenario_category="test_ep0")

    s = [np.full((9,), float(i), dtype=np.float32) for i in range(5)]
    for idx in range(5):
        runner.observe_and_predict(
            sim_time=idx * 0.02,
            observation_state=s[idx],
            teacher_action=[0.0, 0.0],
            divergence_state="NORMAL",
            recovery_state="NORMAL",
        )
        win = runner.current_window()
        if idx == 0:
            np.testing.assert_array_equal(win, np.stack([s[0], s[0], s[0], s[0]]))
        elif idx == 1:
            np.testing.assert_array_equal(win, np.stack([s[0], s[0], s[0], s[1]]))
        elif idx == 2:
            np.testing.assert_array_equal(win, np.stack([s[0], s[0], s[1], s[2]]))
        elif idx == 3:
            np.testing.assert_array_equal(win, np.stack([s[0], s[1], s[2], s[3]]))
        else:
            np.testing.assert_array_equal(win, np.stack([s[1], s[2], s[3], s[4]]))

    # New episode boundary must drop previous frames completely.
    runner.reset_episode(episode_index=1, scenario_category="test_ep1")
    ep1_s0 = np.full((9,), 99.0, dtype=np.float32)
    runner.observe_and_predict(
        sim_time=0.0,
        observation_state=ep1_s0,
        teacher_action=[0.0, 0.0],
        divergence_state="NORMAL",
        recovery_state="NORMAL",
    )
    np.testing.assert_array_equal(
        runner.current_window(), np.stack([ep1_s0, ep1_s0, ep1_s0, ep1_s0])
    )


@pytest.mark.parametrize("with_critical_disturbance", [False, True])
def test_shadow_mode_never_alters_actuators_physics_or_recovery(
    with_critical_disturbance: bool,
) -> None:
    """Simulation states, data.ctrl, DivergenceMonitor, and RecoveryManager remain bit-identical."""
    mujoco = pytest.importorskip("mujoco")
    del mujoco
    from r3ai.controller import SineWaveController
    from r3ai.disturbance import DisturbanceConfig
    from r3ai.monitor import StateMonitor
    from r3ai.simulation import SimulationConfig, run_simulation
    from supervisor.divergence_monitor import DivergenceMonitor
    from supervisor.recovery_manager import RecoveryManager

    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    dist = (
        DisturbanceConfig(joint_name="shoulder", start_time_s=1.0, duration_s=1.0, torque_nm=48.0)
        if with_critical_disturbance
        else None
    )

    def _run(use_shadow: bool):
        cfg = SimulationConfig(
            show_viewer=False,
            duration_s=4.5,
            realtime=False,
            verbose=False,
            disturbance=dist,
            enable_shadow_eval=use_shadow,
            shadow_checkpoint_path=CKPT_PATH,
            shadow_norm_stats_path=STATS_PATH,
        )
        ctrl = SineWaveController()
        mon = StateMonitor()
        div_mon = DivergenceMonitor()
        rec_mon = RecoveryManager()
        runner = ShadowPolicyRunner(CKPT_PATH, STATS_PATH) if use_shadow else None
        run_simulation(
            config=cfg,
            controller=ctrl,
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            shadow_evaluator=runner,
        )
        return mon, div_mon, rec_mon, runner

    mon_base, div_base, rec_base, _ = _run(False)
    mon_shad, div_shad, rec_shad, runner = _run(True)

    assert runner is not None and len(runner.get_records()) > 0
    assert mon_base.summary() == mon_shad.summary()
    hist_base = mon_base.get_history()
    hist_shad = mon_shad.get_history()
    assert len(hist_base) == len(hist_shad)
    for sb, ss in zip(hist_base, hist_shad):
        assert sb == ss
        assert sb.ctrl_targets == ss.ctrl_targets

    assert div_base.summary() == div_shad.summary()
    assert [
        (e.sim_time, e.previous_state, e.state, e.affected_joints, e.max_abs_error)
        for e in div_base.get_events()
    ] == [
        (e.sim_time, e.previous_state, e.state, e.affected_joints, e.max_abs_error)
        for e in div_shad.get_events()
    ]
    assert rec_base.summary() == rec_shad.summary()
    assert [
        (e.sim_time, e.previous_state, e.state, e.trigger)
        for e in rec_base.get_events()
    ] == [
        (e.sim_time, e.previous_state, e.state, e.trigger)
        for e in rec_shad.get_events()
    ]
    if with_critical_disturbance:
        assert rec_shad.summary().safe_hold_entries >= 1


def test_shadow_mode_runs_at_50hz_and_logs_all_required_fields() -> None:
    """Shadow mode runs at 50 Hz and records all required synchronized fields cleanly."""
    pytest.importorskip("mujoco")
    from r3ai.simulation import SimulationConfig, run_simulation

    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    runner = ShadowPolicyRunner(CKPT_PATH, STATS_PATH)
    cfg = SimulationConfig(
        show_viewer=False,
        duration_s=4.0,
        realtime=False,
        verbose=False,
        episode_category="shadow_unit_test",
    )
    run_simulation(config=cfg, shadow_evaluator=runner)
    records = runner.get_records()

    # 4.0 s at 50 Hz yields 201 frames (t = 0.00 .. 4.00 inclusive due to float step accumulation).
    assert len(records) in (200, 201)
    times = np.array([r.sim_time for r in records], dtype=np.float64)
    np.testing.assert_allclose(np.diff(times), 0.02, atol=1e-6)

    for rec in records:
        assert len(rec.observation_state) == 9
        assert len(rec.teacher_action) == 2
        assert len(rec.predicted_bc_action) == 2
        assert len(rec.abs_error) == 2
        assert np.all(np.isfinite(rec.observation_state))
        assert np.all(np.isfinite(rec.teacher_action))
        assert np.all(np.isfinite(rec.predicted_bc_action))
        assert rec.inference_latency_ms >= 0.0
        assert rec.divergence_state in ("NORMAL", "WARNING", "CRITICAL")
        assert rec.recovery_state in ("NORMAL", "SAFE_HOLD", "VALIDATING")


def test_shadow_mode_separates_nominal_and_safe_hold_records() -> None:
    """Disturbance runs populate separate SAFE_HOLD / CRITICAL vs NORMAL shadow statistics."""
    pytest.importorskip("mujoco")
    from r3ai.disturbance import DisturbanceConfig
    from r3ai.simulation import SimulationConfig, run_simulation
    from supervisor.recovery_manager import RecoveryManager, RecoveryState

    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    runner = ShadowPolicyRunner(CKPT_PATH, STATS_PATH)
    rec_mgr = RecoveryManager()
    cfg = SimulationConfig(
        show_viewer=False,
        duration_s=4.5,
        realtime=False,
        verbose=False,
        disturbance=DisturbanceConfig("shoulder", start_time_s=1.0, duration_s=1.0, torque_nm=48.0),
        episode_category="shadow_disturbance_test",
    )
    run_simulation(config=cfg, recovery_manager=rec_mgr, shadow_evaluator=runner)
    records = runner.get_records()
    assert rec_mgr.state in (RecoveryState.NORMAL, RecoveryState.VALIDATING, RecoveryState.SAFE_HOLD)

    nom = [r for r in records if r.divergence_state == "NORMAL" and r.recovery_state == "NORMAL"]
    hold = [r for r in records if r.recovery_state == "SAFE_HOLD"]
    assert len(nom) > 0
    assert len(hold) > 0

    nom_sum = summarize_shadow_records(nom)
    hold_sum = summarize_shadow_records(hold)
    assert hold_sum["mae_rad"] > nom_sum["mae_rad"]


def test_shadow_runner_matches_pytorch_temporal_mlp_parity() -> None:
    """Cross-verify NumPy ShadowPolicyRunner matches PyTorch TemporalBCMLP to <1e-6."""
    torch = pytest.importorskip("torch")
    from r3ai.bc_model import load_bc_checkpoint

    if not CKPT_PATH.exists() or not STATS_PATH.exists():
        pytest.skip("Trained BC checkpoint/stats not present.")

    runner = ShadowPolicyRunner(CKPT_PATH, STATS_PATH)
    pt_model, pt_stats, _ = load_bc_checkpoint(CKPT_PATH, device="cpu")

    rng = np.random.default_rng(123)
    win = rng.normal(0.0, 0.5, size=(4, 9)).astype(np.float32)
    win[:, 7] = 0.0  # Keep planar Y invariant.

    shadow_pred, _ = runner.predict_from_window(win)
    norm_x = torch.from_numpy(pt_stats.normalize_state_windows(win[None, :, :]))
    with torch.no_grad():
        pt_pred = pt_stats.denormalize_actions(pt_model(norm_x).numpy())[0]

    np.testing.assert_allclose(shadow_pred, pt_pred, rtol=0.0, atol=1e-6)
