"""Tests for Milestone 10F 11-D dataset verification, V3 models, temporal loss, and safety."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from r3ai.bc_v3_runtime import (
    PureNumpyV3Predictor,
    V3_SCHEMA_NAMES,
    V3EpisodeData,
    V3NormalizationStats,
    build_11d_left_replicated_windows,
    reference_target_and_velocity,
    split_11d_episodes,
    verify_and_build_11d_datasets,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _synth_v3_ep(source: str, idx: int, cat: str, seed: int, T: int = 8, base: float = 0.0) -> V3EpisodeData:
    t_arr = np.arange(T, dtype=np.float64) * 0.02
    s = np.zeros((T, 11), dtype=np.float32)
    s[:, 0] = base + 0.2 * t_arr.astype(np.float32)
    s[:, 1] = -0.5 + 0.1 * t_arr.astype(np.float32)
    s[:, 2] = 0.2
    s[:, 3] = 0.1
    s[:, 4] = s[:, 0]
    s[:, 5] = s[:, 1]
    s[:, 8] = 1.4
    s[:, 9] = 0.2
    s[:, 10] = 0.1
    return V3EpisodeData(
        source=source,
        episode_index=idx,
        episode_key=f"{source[:4]}_{idx:04d}",
        category=cat,
        task="track sinusoidal joint trajectory",
        states=s,
        windows=build_11d_left_replicated_windows(s),
        actions=s[:, :2].copy(),
        timestamps=t_arr,
        frame_indices=np.arange(T, dtype=np.int64),
        divergence_states=tuple("NORMAL" for _ in range(T)),
        recovery_states=tuple("NORMAL" for _ in range(T)),
        has_disturbance=False,
        seed=seed,
    )


def test_11d_dataset_verification_exact_qd_des_and_window_isolation() -> None:
    """Verify exact 11-D dimensions, qd_des reconstruction, and no cross-episode window mixing."""
    built = verify_and_build_11d_datasets(
        orig_dir=PROJECT_ROOT / "traces",
        agg_dir=PROJECT_ROOT / "traces_bc_agg",
        eval_dir=PROJECT_ROOT / "traces_eval",
    )
    v = built["verification"]
    assert len(V3_SCHEMA_NAMES) == 11
    orig_canonical = [e for e in built["episodes"]["orig"] if e.episode_index < 45]
    eval_canonical = [e for e in built["episodes"]["eval"] if e.episode_index < 8]
    assert len(orig_canonical) == 45
    assert sum(len(e.states) for e in orig_canonical) == 10159
    assert v["orig"]["episodes"] >= 45 and v["orig"]["frames"] >= 10159
    assert v["agg"]["episodes"] == 40 and v["agg"]["frames"] == 1424
    assert len(eval_canonical) == 8
    assert v["eval"]["episodes"] >= 8
    assert v["orig"]["max_qdes_reconstruction_err_rad"] == 0.0
    assert v["agg"]["max_qdes_reconstruction_err_rad"] < 1e-6

    ep0 = built["episodes"]["orig"][0]
    assert ep0.states.shape[1] == 11
    assert ep0.windows.shape == (ep0.states.shape[0], 4, 11)
    # Frame 0 must replicate row 0 cleanly across all 4 slots (no leakage from other episodes).
    assert np.allclose(ep0.windows[0, 0], ep0.states[0])
    assert np.allclose(ep0.windows[0, 3], ep0.states[0])

    # Evaluation isolation check.
    with pytest.raises(RuntimeError, match="leakage"):
        split_11d_episodes(
            built["episodes"]["orig"],
            [_synth_v3_ep("dagger", 0, "nominal", built["episodes"]["eval"][0].seed or 9000)],
            eval_eps=built["episodes"]["eval"],
        )


def test_reference_velocity_matches_sine_wave_controller_with_mujoco() -> None:
    """In .venv with mujoco, reference_target_and_velocity matches SineWaveController exactly."""
    pytest.importorskip("mujoco")
    from r3ai.controller import SineWaveController

    ctrl_cfg = {
        "shoulder_center": 0.25,
        "shoulder_amplitude": 0.65,
        "shoulder_freq_hz": 0.35,
        "shoulder_phase_rad": 0.4,
        "elbow_center": -0.60,
        "elbow_amplitude": 0.55,
        "elbow_freq_hz": 0.50,
        "elbow_phase_rad": -0.3,
        "corrective_blend_duration_s": 1.2,
    }
    init_q = [0.90, -1.20]
    sw = SineWaveController(
        shoulder_center=ctrl_cfg["shoulder_center"],
        shoulder_amplitude=ctrl_cfg["shoulder_amplitude"],
        shoulder_freq_hz=ctrl_cfg["shoulder_freq_hz"],
        shoulder_phase_rad=ctrl_cfg["shoulder_phase_rad"],
        elbow_center=ctrl_cfg["elbow_center"],
        elbow_amplitude=ctrl_cfg["elbow_amplitude"],
        elbow_freq_hz=ctrl_cfg["elbow_freq_hz"],
        elbow_phase_rad=ctrl_cfg["elbow_phase_rad"],
    )
    sw.begin_blend_from({"shoulder": init_q[0], "elbow": init_q[1]}, sim_time=0.0, blend_duration_s=1.2)
    for t_s in (0.0, 0.02, 0.45, 1.19, 1.20, 2.5):
        qp, qv = reference_target_and_velocity(ctrl_cfg, init_q, t_s)
        tp = sw.target_at(t_s)
        tv = sw.target_velocity_at(t_s)
        assert qp[0] == pytest.approx(tp.shoulder_rad, abs=1e-12)
        assert qp[1] == pytest.approx(tp.elbow_rad, abs=1e-12)
        assert qv[0] == pytest.approx(tv.shoulder_rad, abs=1e-12)
        assert qv[1] == pytest.approx(tv.elbow_rad, abs=1e-12)


def test_v3_pytorch_models_temporal_loss_residual_and_numpy_parity(tmp_path: Path) -> None:
    """Test temporal pair isolation, loss math, residual anchor, reproducibility, and NumPy parity."""
    torch = pytest.importorskip("torch")
    from r3ai.bc_v3_models import (
        CausalConv1D11D,
        ResidualAnchor11DMLP,
        V3MLP,
        build_episode_adjacent_pairs,
        compute_temporal_consistency_loss,
    )
    from train_bc_v3 import V3ExperimentSpec, train_single_v3_experiment

    ep_a = _synth_v3_ep("original", 0, "nominal", 1, T=5, base=0.0)
    ep_b = _synth_v3_ep("original", 1, "nominal", 2, T=5, base=10.0)
    stats = V3NormalizationStats.from_training_arrays(
        np.concatenate([ep_a.states, ep_b.states], axis=0),
        np.concatenate([ep_a.actions, ep_b.actions], axis=0),
    )
    xt, yt, _, xtp1, ytp1, _ = build_episode_adjacent_pairs([ep_a, ep_b], stats)
    # 5 frames -> 4 pairs per episode = 8 total pairs; never pair ep_a[-1] with ep_b[0]!
    assert xt.shape == (8, 4, 11)
    assert float(torch.max(torch.abs(xtp1[:4, -1, 0] - xt[:4, -1, 0]))) < 0.05

    # Exact temporal consistency loss formula check.
    p_t = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    t_t = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    p_1 = torch.tensor([[3.0, 0.0]], dtype=torch.float32)
    t_1 = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
    tot, la, lt = compute_temporal_consistency_loss(p_t, t_t, p_1, t_1, lam=0.2)
    # mse(p_t, t_t) = (0 + 1)/2 = 0.5; mse(p_1, t_1) = (1 + 1)/2 = 1.0 -> l_act = 0.75
    # dp = [2, -2], dt = [1, 0] -> diff = [1, -2] -> l_tmp = (1 + 4)/2 = 2.5
    assert float(la.item()) == pytest.approx(0.75, abs=1e-6)
    assert float(lt.item()) == pytest.approx(2.5, abs=1e-6)
    assert float(tot.item()) == pytest.approx(0.75 + 0.2 * 2.5, abs=1e-6)

    # Residual anchor & causal conv architectures + reproducibility + NumPy parity.
    orig_tr = [_synth_v3_ep("original", i, "nominal", 10 + i, T=10) for i in range(3)]
    orig_va = [_synth_v3_ep("original", 50 + i, "nominal", 60 + i, T=10) for i in range(2)]
    agg_tr = [_synth_v3_ep("dagger", i, "multi_start", 110 + i, T=6, base=0.3) for i in range(3)]
    agg_va = [_synth_v3_ep("dagger", 50 + i, "multi_start", 160 + i, T=6, base=0.3) for i in range(2)]

    for arch, lam in (("v3_mlp", 0.10), ("v3_residual_anchor", 0.0), ("v3_causal_conv", 0.0)):
        spec = V3ExperimentSpec(name=f"test_{arch}", architecture=arch, temporal_lambda=lam, epochs=4, patience=3, seed=77)
        r1 = train_single_v3_experiment(spec, orig_tr, orig_va, agg_tr, agg_va, {}, output_root=tmp_path / "r1")
        r2 = train_single_v3_experiment(spec, orig_tr, orig_va, agg_tr, agg_va, {}, output_root=tmp_path / "r2")
        assert r1["best_metrics"] == r2["best_metrics"]

        np_pred = PureNumpyV3Predictor(tmp_path / "r1" / spec.name / "checkpoint.pt")
        payload = torch.load(tmp_path / "r1" / spec.name / "checkpoint.pt", weights_only=True)
        w_raw = orig_va[0].windows[2]
        w_norm = torch.from_numpy(np_pred.stats.normalize_windows(w_raw[None, ...]))
        if arch == "v3_mlp":
            tm = V3MLP()
            tm.load_state_dict(payload["model_state_dict"])
            tm.eval()
            with torch.no_grad():
                pt_out = np_pred.stats.denormalize_actions(tm(w_norm).numpy())[0]
        elif arch == "v3_residual_anchor":
            tm_r = ResidualAnchor11DMLP()
            tm_r.load_state_dict(payload["model_state_dict"])
            tm_r.eval()
            with torch.no_grad():
                q_d = torch.from_numpy(w_raw[-1, 4:6][None, ...].astype(np.float32))
                pt_out = tm_r.forward_rad(w_norm, q_d).numpy()[0]
                res_only = tm_r.forward_residual(w_norm).numpy()[0]
                assert np.allclose(pt_out, w_raw[-1, 4:6] + res_only, atol=1e-6)
        else:
            tm_c = CausalConv1D11D()
            tm_c.load_state_dict(payload["model_state_dict"])
            tm_c.eval()
            assert tm_c.count_parameters() == 13682
            with torch.no_grad():
                pt_out = np_pred.stats.denormalize_actions(tm_c(w_norm).numpy())[0]
        assert np.allclose(np_pred.predict(w_raw), pt_out, atol=1e-5)


def test_v3_supervised_closed_loop_safety_and_recovery_priority() -> None:
    """In .venv with mujoco, SupervisedBCV3Controller runs safely and yields to RecoveryManager."""
    mujoco = pytest.importorskip("mujoco")
    from r3ai.bc_v3_runtime import BCV3ControlConfig, SupervisedBCV3Controller
    from r3ai.disturbance import DisturbanceConfig
    from r3ai.simulation import SimulationConfig, run_simulation
    from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

    ckpt = PROJECT_ROOT / "artifacts" / "bc_v3" / "v3_a" / "checkpoint.pt"
    stats = PROJECT_ROOT / "artifacts" / "bc_v3" / "v3_a" / "normalization_stats.json"
    if not ckpt.exists():
        pytest.skip("Trained v3_a checkpoint not present.")

    bc_cfg = BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats)
    bc_ctrl = SupervisedBCV3Controller(bc_cfg)
    rec_mon = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=2.0,
            realtime=False,
            verbose=False,
            disturbance=DisturbanceConfig(joint_name="shoulder", start_time_s=0.14, duration_s=0.35, torque_nm=55.0),
            enable_bc_control=True,
        ),
        recovery_manager=rec_mon,
        bc_controller=bc_ctrl,
    )
    assert rec_mon.summary().safe_hold_entries >= 1
    assert bc_ctrl.summary().recovery_steps > 0
    for rec in bc_ctrl.get_records():
        if rec.recovery_state != "NORMAL":
            assert rec.active_writer == "recovery_manager"
            assert rec.bc_enabled is False
