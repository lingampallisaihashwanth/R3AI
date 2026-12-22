"""Tests for Milestone 10C DAgger BC v2 dataset mixing, splitting, normalization, and training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from evaluate_bc_dagger import evaluate_both_models_offline
from r3ai.bc_dagger_data import (
    AggregatedEpisodeData,
    MixedEpochDataset,
    PreWindowedBCDataset,
    load_and_verify_dagger_episodes,
    load_and_verify_original_episodes,
    split_original_and_dagger_episodes,
)
from r3ai.bc_model import NormalizationStats, load_bc_checkpoint
from train_bc_dagger import train_dagger_bc_from_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synth_ep(
    source: str,
    ep_idx: int,
    cat: str,
    seed: int,
    T: int = 12,
    *,
    offset: float = 0.0,
) -> AggregatedEpisodeData:
    t_arr = np.arange(T, dtype=np.float64) * 0.02
    states = np.zeros((T, 9), dtype=np.float32)
    states[:, 0] = offset + 0.1 * t_arr.astype(np.float32)
    states[:, 1] = -0.5 + 0.05 * t_arr.astype(np.float32)
    states[:, 2] = 0.1
    states[:, 3] = 0.05
    states[:, 4] = states[:, 0]
    states[:, 5] = states[:, 1]
    states[:, 8] = 1.35

    windows = np.zeros((T, 4, 9), dtype=np.float32)
    for k in range(T):
        idxs = [max(0, k - 3 + m) for m in range(4)]
        windows[k] = states[idxs]
    actions = states[:, :2].copy()
    return AggregatedEpisodeData(
        source=source,
        episode_index=ep_idx,
        episode_key=f"{source[:3]}_{ep_idx:04d}",
        task="track sinusoidal joint trajectory",
        category=cat,
        states=states,
        windows=windows,
        actions=actions,
        timestamps=t_arr,
        frame_indices=np.arange(T, dtype=np.int64),
        divergence_states=tuple("NORMAL" for _ in range(T)),
        recovery_states=tuple("NORMAL" for _ in range(T)),
        has_disturbance=False,
        seed=seed,
    )


def test_dataset_mixing_70_30_ratio_and_reproducibility() -> None:
    """MixedEpochDataset samples exact 70% original / 30% DAgger ratio per epoch."""
    orig_eps = [_make_synth_ep("original", i, "nominal", 100 + i, T=14) for i in range(5)]
    agg_eps = [_make_synth_ep("dagger", i, "multi_start", 10000 + i, T=6, offset=0.5) for i in range(4)]
    all_states = np.concatenate([e.states for e in orig_eps + agg_eps], axis=0)
    all_actions = np.concatenate([e.actions for e in orig_eps + agg_eps], axis=0)
    stats = NormalizationStats.from_training_arrays(all_states, all_actions)

    orig_ds = PreWindowedBCDataset(orig_eps, stats)
    agg_ds = PreWindowedBCDataset(agg_eps, stats)
    mixed_a = MixedEpochDataset(orig_ds, agg_ds, orig_fraction=0.70, seed=42)
    mixed_b = MixedEpochDataset(orig_ds, agg_ds, orig_fraction=0.70, seed=42)

    assert len(orig_ds) == 70
    assert len(agg_ds) == 24
    assert len(mixed_a) == 100
    assert mixed_a.n_orig_draws == 70
    assert mixed_a.n_agg_draws == 30
    assert mixed_a.realized_orig_fraction == pytest.approx(0.70, abs=1e-6)
    assert mixed_a.realized_agg_fraction == pytest.approx(0.30, abs=1e-6)
    assert torch.equal(mixed_a.x if hasattr(mixed_a, "x") else mixed_a._mixed_x, mixed_b._mixed_x)


def test_episode_isolation_and_eval_leakage_blocked(tmp_path: Path) -> None:
    """Train/val splits are disjoint by episode and fail loudly on eval seed leakage."""
    orig_eps = [_make_synth_ep("original", i, "multi_start", 1000 + i) for i in range(10)]
    agg_eps = [_make_synth_ep("dagger", i, "multi_start", 10000 + i) for i in range(10)]

    eval_dir = tmp_path / "traces_eval"
    eval_dir.mkdir()
    (eval_dir / "episode_0000.meta.json").write_text(json.dumps({"seed": 99999}), encoding="utf-8")

    splits = split_original_and_dagger_episodes(
        orig_eps, agg_eps, val_fraction=0.2, seed=42, eval_traces_dir=eval_dir
    )
    assert not ({e.episode_index for e in splits["orig_train"]} & {e.episode_index for e in splits["orig_val"]})
    assert not ({e.episode_index for e in splits["agg_train"]} & {e.episode_index for e in splits["agg_val"]})

    # Inject overlapping eval seed -> must raise RuntimeError.
    leaked_seed = splits["agg_train"][0].seed
    (eval_dir / "episode_0001.meta.json").write_text(json.dumps({"seed": leaked_seed}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="leakage"):
        split_original_and_dagger_episodes(
            orig_eps, agg_eps, val_fraction=0.2, seed=42, eval_traces_dir=eval_dir
        )


def test_training_normalization_checkpoint_roundtrip_and_reproducibility(tmp_path: Path) -> None:
    """Training fits new normalization strictly on train split and saves reproducible checkpoints."""
    orig_train = [_make_synth_ep("original", i, "nominal", 100 + i, T=15) for i in range(4)]
    orig_val = [_make_synth_ep("original", 10 + i, "nominal", 200 + i, T=15, offset=0.2) for i in range(2)]
    agg_train = [_make_synth_ep("dagger", i, "multi_start", 1000 + i, T=8, offset=0.4) for i in range(4)]
    agg_val = [_make_synth_ep("dagger", 10 + i, "multi_start", 2000 + i, T=8, offset=9.0) for i in range(2)]

    run_a = train_dagger_bc_from_splits(
        orig_train,
        orig_val,
        agg_train,
        agg_val,
        output_dir=tmp_path / "run_a",
        epochs=6,
        patience=5,
        seed=123,
        device="cpu",
    )
    run_b = train_dagger_bc_from_splits(
        orig_train,
        orig_val,
        agg_train,
        agg_val,
        output_dir=tmp_path / "run_b",
        epochs=6,
        patience=5,
        seed=123,
        device="cpu",
    )

    m_a, s_a, meta_a = load_bc_checkpoint(run_a["checkpoint_path"], device="cpu")
    m_b, s_b, _ = load_bc_checkpoint(run_b["checkpoint_path"], device="cpu")

    # Verify normalization ignored val offset=9.0.
    assert s_a.state_mean[0] < 1.0
    assert s_a.state_std[7] == 1.0  # constant ee_y guard
    assert s_a.state_mean == pytest.approx(s_b.state_mean, abs=1e-6)
    assert meta_a["orig_sampling_fraction"] == 0.70

    x_test = torch.randn((5, 36), dtype=torch.float32)
    with torch.no_grad():
        assert torch.allclose(m_a(x_test), m_b(x_test), atol=1e-6)

    for fname in (
        "bc_dagger_checkpoint.pt",
        "normalization_stats.json",
        "training_history.json",
        "model_config.json",
        "dataset_manifest.json",
    ):
        assert (tmp_path / "run_a" / fname).exists()


def test_workspace_dagger_v2_artifacts_and_eval_separation() -> None:
    """Verify workspace DAgger v2 checkpoint, original preservation, and supervisor-state eval."""
    v2_dir = PROJECT_ROOT / "artifacts" / "bc_dagger_v2"
    v2_ckpt = v2_dir / "bc_dagger_checkpoint.pt"
    orig_ckpt = PROJECT_ROOT / "artifacts" / "bc" / "bc_checkpoint.pt"
    if not v2_ckpt.exists() or not orig_ckpt.exists():
        pytest.skip("Trained DAgger v2 or original checkpoint not present.")

    orig_eps, orig_sum = load_and_verify_original_episodes(PROJECT_ROOT / "traces")
    agg_eps, agg_sum = load_and_verify_dagger_episodes(PROJECT_ROOT / "traces_bc_agg")
    assert orig_sum["episodes"] == 45 and orig_sum["frames"] == 10159
    assert agg_sum["episodes"] == 40 and agg_sum["frames"] == 1424

    splits = split_original_and_dagger_episodes(
        orig_eps,
        agg_eps,
        val_fraction=0.2,
        seed=42,
        eval_traces_dir=PROJECT_ROOT / "traces_eval",
    )
    assert [e.episode_index for e in splits["orig_val"]] == [3, 5, 16, 17, 25, 26, 27, 31, 40, 41]

    _, orig_stats, _ = load_bc_checkpoint(orig_ckpt)
    _, v2_stats, v2_meta = load_bc_checkpoint(v2_ckpt)
    assert v2_meta["model_version"] == "bc_dagger_v2"
    assert v2_stats.state_mean != orig_stats.state_mean

    eval_res = evaluate_both_models_offline(
        orig_checkpoint=orig_ckpt,
        v2_checkpoint=v2_ckpt,
        orig_traces_dir=PROJECT_ROOT / "traces",
        agg_traces_dir=PROJECT_ROOT / "traces_bc_agg",
        eval_traces_dir=PROJECT_ROOT / "traces_eval",
        output_json=None,
    )
    dist_states = eval_res["dagger_bc_v2"]["eval_all_disturbances_by_state"]
    assert "NORMAL" in dist_states
    assert "WARNING" in dist_states
    assert "SAFE_HOLD" in dist_states
    assert "VALIDATING" in dist_states
