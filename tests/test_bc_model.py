"""Tests for Milestone 9B Custom Behavioural Cloning model, windowing, training, and eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from evaluate_bc import compute_action_metrics, evaluate_bc
from r3ai.bc_dataset import (
    BCWindowDataset,
    EpisodeData,
    build_episode_temporal_windows,
    prepare_windowed_arrays,
    split_episodes_stratified,
)
from r3ai.bc_model import (
    BCModelConfig,
    NormalizationStats,
    TemporalBCMLP,
    load_bc_checkpoint,
)
from train_bc import train_bc_from_episodes


def _make_synthetic_episode(
    ep_idx: int,
    *,
    num_frames: int = 20,
    task: str = "synthetic task",
    offset: float = 0.0,
) -> EpisodeData:
    """Build a chronological synthetic EpisodeData where action tracks target + velocity FF."""
    t = np.arange(num_frames, dtype=np.float64) * 0.02
    q0 = offset + 0.3 * np.sin(2.0 * t + 0.2 * ep_idx)
    q1 = -0.5 + 0.25 * np.cos(2.5 * t + 0.1 * ep_idx)
    qd0 = 0.6 * np.cos(2.0 * t + 0.2 * ep_idx)
    qd1 = -0.625 * np.sin(2.5 * t + 0.1 * ep_idx)
    qdes0 = q0 + 0.02
    qdes1 = q1 - 0.01
    ee = np.stack([0.3 + 0.1 * q0, np.zeros_like(q0), 0.5 + 0.1 * q1], axis=1)
    states = np.stack([q0, q1, qd0, qd1, qdes0, qdes1, ee[:, 0], ee[:, 1], ee[:, 2]], axis=1).astype(
        np.float32
    )
    act0 = np.clip(qdes0 + 0.09 * qd0, -2.25, 2.25)
    act1 = np.clip(qdes1 + 0.04 * qd1, -2.25, 2.25)
    actions = np.stack([act0, act1], axis=1).astype(np.float32)
    return EpisodeData(
        episode_index=ep_idx,
        task=task,
        category=task,
        states=states,
        actions=actions,
        timestamps=t,
        frame_indices=np.arange(num_frames, dtype=np.int64),
    )


def _write_synthetic_eval_jsonl(
    eval_dir: Path,
    *,
    ep_idx: int,
    category: str,
    task: str,
    num_frames: int,
    safe_hold_from: int | None = None,
) -> None:
    """Write a minimal valid traces_eval JSONL + .meta.json pair."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    stem = f"episode_{ep_idx:04d}"
    rows = []
    for k in range(num_frames):
        sim_t = k * 0.02
        q0 = float(0.2 * np.sin(sim_t))
        q1 = float(-0.4 + 0.15 * np.cos(sim_t))
        in_hold = safe_hold_from is not None and k >= safe_hold_from
        act = [0.5, -0.5] if in_hold else [q0 + 0.01, q1 - 0.01]
        rows.append(
            {
                "episode_index": ep_idx,
                "frame_index": k,
                "sim_time": sim_t,
                "joint_positions": [q0, q1],
                "joint_velocities": [0.1, -0.1],
                "desired_joint_positions": [q0 + 0.01, q1 - 0.01],
                "end_effector_pos": [0.3, 0.0, 0.5],
                "applied_action": act,
                "divergence_state": "CRITICAL" if in_hold else "NORMAL",
                "recovery_state": "SAFE_HOLD" if in_hold else "NORMAL",
                "is_observation_fresh": True,
            }
        )
    (eval_dir / f"{stem}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    meta = {
        "episode_index": ep_idx,
        "task_description": task,
        "episode_category": category,
        "disturbance_config": [{"joint": "shoulder"}] if "disturbance" in category else [],
        "num_frames": num_frames,
        "complete": True,
    }
    (eval_dir / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def test_temporal_bc_mlp_architecture_and_forward_shapes() -> None:
    """Model matches Linear(36,128)->ReLU->Linear(128,128)->ReLU->Linear(128,2)."""
    model = TemporalBCMLP(BCModelConfig())
    layers = list(model.net)
    assert len(layers) == 5
    assert isinstance(layers[0], nn.Linear) and (layers[0].in_features, layers[0].out_features) == (36, 128)
    assert isinstance(layers[1], nn.ReLU)
    assert isinstance(layers[2], nn.Linear) and (layers[2].in_features, layers[2].out_features) == (128, 128)
    assert isinstance(layers[3], nn.ReLU)
    assert isinstance(layers[4], nn.Linear) and (layers[4].in_features, layers[4].out_features) == (128, 2)
    assert model.count_parameters() == (36 * 128 + 128) + (128 * 128 + 128) + (128 * 2 + 2)

    out_flat = model(torch.zeros((5, 36), dtype=torch.float32))
    out_win = model(torch.zeros((5, 4, 9), dtype=torch.float32))
    assert out_flat.shape == (5, 2)
    assert out_win.shape == (5, 2)


def test_episode_windowing_padding_and_boundary_isolation() -> None:
    """4-frame windows preserve chronological order, left-pad t=0..2, and never cross episodes."""
    ep0_states = np.arange(5 * 9, dtype=np.float32).reshape(5, 9)
    ep1_states = (np.arange(5 * 9, dtype=np.float32).reshape(5, 9)) + 1000.0

    w0 = build_episode_temporal_windows(ep0_states, window_size=4)
    assert w0.shape == (5, 4, 9)
    np.testing.assert_array_equal(w0[0], ep0_states[[0, 0, 0, 0]])
    np.testing.assert_array_equal(w0[1], ep0_states[[0, 0, 0, 1]])
    np.testing.assert_array_equal(w0[2], ep0_states[[0, 0, 1, 2]])
    np.testing.assert_array_equal(w0[3], ep0_states[[0, 1, 2, 3]])
    np.testing.assert_array_equal(w0[4], ep0_states[[1, 2, 3, 4]])

    ep0 = EpisodeData(
        episode_index=0,
        task="t",
        category="t",
        states=ep0_states,
        actions=np.zeros((5, 2), dtype=np.float32),
        timestamps=np.arange(5, dtype=np.float64) * 0.02,
        frame_indices=np.arange(5, dtype=np.int64),
    )
    ep1 = EpisodeData(
        episode_index=1,
        task="t",
        category="t",
        states=ep1_states,
        actions=np.zeros((5, 2), dtype=np.float32),
        timestamps=np.arange(5, dtype=np.float64) * 0.02,
        frame_indices=np.arange(5, dtype=np.int64),
    )
    windows, _, _, ep_ids = prepare_windowed_arrays([ep0, ep1], window_size=4)
    assert windows.shape == (10, 4, 9)
    assert np.all(ep_ids[:5] == 0)
    assert np.all(ep_ids[5:] == 1)
    # Episode 1 frame t=0 must contain ONLY >= 1000 values (never ep0 frames!).
    assert float(windows[5].min()) >= 1000.0
    np.testing.assert_array_equal(windows[5], ep1_states[[0, 0, 0, 0]])


def test_episode_split_disjoint_and_train_only_normalization() -> None:
    """Train/val splits complete episodes cleanly; normalization uses training data only."""
    episodes = [_make_synthetic_episode(i, task="task_a") for i in range(5)] + [
        _make_synthetic_episode(5, task="task_rare_single")
    ]
    train_eps, val_eps = split_episodes_stratified(episodes, val_fraction=0.2, seed=42)

    train_ids = {e.episode_index for e in train_eps}
    val_ids = {e.episode_index for e in val_eps}
    assert len(train_ids & val_ids) == 0
    assert train_ids | val_ids == {0, 1, 2, 3, 4, 5}
    assert 5 in train_ids  # Single-episode task stays in training.

    # Inject extreme outlier in validation; verify training-only NormalizationStats ignores it.
    outlier_val = EpisodeData(
        episode_index=val_eps[0].episode_index,
        task=val_eps[0].task,
        category=val_eps[0].category,
        states=val_eps[0].states + 5000.0,
        actions=val_eps[0].actions + 50.0,
        timestamps=val_eps[0].timestamps,
        frame_indices=val_eps[0].frame_indices,
    )
    _, raw_tr_s, raw_tr_a, _ = prepare_windowed_arrays(train_eps, window_size=4)
    stats = NormalizationStats.from_training_arrays(raw_tr_s, raw_tr_a)
    assert abs(stats.state_mean[0]) < 10.0
    # Constant feature end_effector_y (index 7) has std=0 -> clamped to 1.0 -> normalized 0.0.
    assert stats.state_std[7] == 1.0
    tr_ds = BCWindowDataset(train_eps, stats, window_size=4)
    x0, _ = tr_ds[0]
    assert torch.all(torch.isfinite(x0))
    assert float(x0[7].item()) == 0.0
    assert outlier_val.states.mean() > 1000.0


def test_train_bc_early_stopping_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Training optimizes MSE with Adam, triggers/saves best checkpoint, and reloads cleanly."""
    train_eps = [_make_synthetic_episode(i, num_frames=40, offset=0.08 * (i - 7)) for i in range(16)]
    val_eps = [_make_synthetic_episode(20 + i, num_frames=40, offset=0.05 * i) for i in range(2)]

    out_dir = tmp_path / "bc_out"
    res = train_bc_from_episodes(
        train_eps,
        val_eps,
        output_dir=out_dir,
        epochs=60,
        batch_size=32,
        learning_rate=2e-3,
        patience=10,
        seed=7,
        device="cpu",
    )

    assert Path(res.checkpoint_path).exists()
    assert (out_dir / "normalization_stats.json").exists()
    assert (out_dir / "training_history.json").exists()
    assert res.final_train_mse < res.history[0]["train_mse"]
    assert res.best_val_mse <= res.history[0]["val_mse"]
    assert res.best_val_mae_rad < 0.05

    model, norm_stats, meta = load_bc_checkpoint(res.checkpoint_path, device="cpu")
    assert meta["train_episode_indices"] == list(range(16))
    assert meta["val_episode_indices"] == [20, 21]

    sample_win = build_episode_temporal_windows(val_eps[0].states, window_size=4)
    norm_x = torch.from_numpy(norm_stats.normalize_state_windows(sample_win))
    with torch.no_grad():
        pred_rad = norm_stats.denormalize_actions(model(norm_x).numpy())
    metrics = compute_action_metrics(pred_rad, val_eps[0].actions, num_episodes=1)
    assert metrics.mae_rad < 0.05


def test_evaluate_bc_separates_generalization_and_disturbance(tmp_path: Path) -> None:
    """evaluate_bc reports eval_generalization and disturbance categories separately."""
    train_eps = [_make_synthetic_episode(i, num_frames=30, offset=0.05 * i) for i in range(3)]
    val_eps = [_make_synthetic_episode(10, num_frames=30, offset=0.02)]
    res = train_bc_from_episodes(
        train_eps,
        val_eps,
        output_dir=tmp_path / "ckpt",
        epochs=15,
        batch_size=32,
        patience=5,
        seed=1,
        device="cpu",
    )

    eval_dir = tmp_path / "traces_eval"
    _write_synthetic_eval_jsonl(
        eval_dir,
        ep_idx=0,
        category="eval_generalization",
        task="held-out trajectory generalization evaluation",
        num_frames=20,
    )
    _write_synthetic_eval_jsonl(
        eval_dir,
        ep_idx=1,
        category="eval_large_disturbance",
        task="held-out critical disturbance recovery evaluation",
        num_frames=20,
        safe_hold_from=10,
    )

    report = evaluate_bc(
        checkpoint_path=res.checkpoint_path,
        eval_traces_dir=eval_dir,
        dataset_dir=None,
        output_json=tmp_path / "eval_report.json",
        device="cpu",
    )
    assert report["eval_generalization"]["summary"]["num_episodes"] == 1
    assert report["eval_disturbance"]["overall_summary"]["num_episodes"] == 1
    assert report["eval_disturbance"]["large_disturbance_summary"]["num_episodes"] == 1
    assert "safe_hold_frames_only" in report["eval_disturbance"]["supervisor_state_breakdown"]
    assert "nominal_normal_frames" in report["eval_disturbance"]["supervisor_state_breakdown"]


def test_workspace_bc_artifacts_if_present() -> None:
    """Verify the trained workspace BC checkpoint and held-out eval metrics if artifacts exist."""
    project_root = Path(__file__).resolve().parents[1]
    ckpt_path = project_root / "artifacts" / "bc" / "bc_checkpoint.pt"
    eval_dir = project_root / "traces_eval"
    dataset_dir = project_root / "lerobot_dataset"
    if not ckpt_path.exists() or not eval_dir.exists() or not dataset_dir.exists():
        pytest.skip("Workspace BC artifacts or lerobot_dataset not present.")

    _, _, meta = load_bc_checkpoint(ckpt_path, device="cpu")
    train_ids = set(meta["train_episode_indices"])
    val_ids = set(meta["val_episode_indices"])
    assert len(train_ids & val_ids) == 0
    assert len(train_ids) + len(val_ids) == 45

    report = evaluate_bc(
        checkpoint_path=ckpt_path,
        eval_traces_dir=eval_dir,
        dataset_dir=dataset_dir,
        output_json=None,
        device="cpu",
    )
    assert report["eval_generalization"]["summary"]["num_episodes"] == 4
    assert report["eval_generalization"]["summary"]["num_frames"] == 904
    assert report["eval_disturbance"]["overall_summary"]["num_episodes"] == 4
    assert report["eval_disturbance"]["overall_summary"]["num_frames"] == 1004
    assert np.isfinite(report["eval_generalization"]["summary"]["mae_rad"])
    assert np.isfinite(report["eval_disturbance"]["overall_summary"]["rmse_rad"])
