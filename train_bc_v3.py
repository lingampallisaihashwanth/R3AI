"""Milestone 10F V3 training runner (V3-A, V3-B lambda=0.05/0.10/0.20, V3-C, Causal 1D Conv)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from r3ai.bc_v3_models import (
    CausalConv1D11D,
    ResidualAnchor11DMLP,
    V3AdjacentPairDataset,
    V3FrameDataset,
    V3MLP,
    compute_temporal_consistency_loss,
    concat_v3_arrays,
    save_v3_checkpoint,
)
from r3ai.bc_v3_runtime import (
    V3_ACTION_DIM,
    V3_SCHEMA_NAMES,
    V3_STATE_DIM,
    V3_WINDOW_SIZE,
    V3EpisodeData,
    V3NormalizationStats,
    split_11d_episodes,
    verify_and_build_11d_datasets,
)

DEFAULT_V3_ROOT = Path("artifacts/bc_v3")


@dataclass(frozen=True)
class V3ExperimentSpec:
    """Single V3 training experiment specification."""

    name: str
    architecture: str  # "v3_mlp" | "v3_residual_anchor" | "v3_causal_conv"
    temporal_lambda: float = 0.0
    learning_rate: float = 0.0005
    batch_size: int = 64
    epochs: int = 160
    patience: int = 18
    orig_fraction: float = 0.70
    seed: int = 42


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sample_70_30_tensors(
    orig_tensors: tuple[torch.Tensor, ...],
    agg_tensors: tuple[torch.Tensor, ...],
    *,
    orig_fraction: float,
    seed: int,
    epoch: int,
) -> tuple[torch.Tensor, ...]:
    """Assemble exact shuffled 70% orig / 30% agg tensors cleanly on CPU."""
    rng = np.random.default_rng(seed + int(epoch) * 1009)
    n_orig = int(orig_tensors[0].shape[0])
    n_agg = int(agg_tensors[0].shape[0])
    total = int(round(n_orig / orig_fraction))
    n_agg_draws = total - n_orig

    orig_idx = torch.from_numpy(rng.permutation(n_orig))
    reps, rem = divmod(n_agg_draws, n_agg)
    agg_parts = [rng.permutation(n_agg) for _ in range(reps)]
    if rem > 0:
        agg_parts.append(rng.choice(n_agg, size=rem, replace=False))
    agg_idx = torch.from_numpy(np.concatenate(agg_parts, axis=0))
    shuffle = torch.from_numpy(rng.permutation(total))

    out = []
    for t_o, t_a in zip(orig_tensors, agg_tensors):
        comb = torch.cat([t_o[orig_idx], t_a[agg_idx]], dim=0)
        out.append(comb[shuffle])
    return tuple(out)


def _eval_frame_model(
    model: nn.Module,
    ds: V3FrameDataset,
    norm_stats: V3NormalizationStats,
    arch: str,
) -> tuple[float, float, float]:
    """Evaluate normalized MSE and physical MAE/RMSE on a V3FrameDataset."""
    model.eval()
    a_mean = torch.tensor(norm_stats.action_mean, dtype=torch.float32)
    a_std = torch.tensor(norm_stats.action_std, dtype=torch.float32)
    with torch.no_grad():
        if arch == "v3_residual_anchor":
            pred_rad = model.forward_rad(ds.x, ds.qdes)  # type: ignore[attr-defined]
            pred_norm = (pred_rad - a_mean) / a_std
        else:
            pred_norm = model(ds.x)
            pred_rad = pred_norm * a_std + a_mean
        mse_norm = float(nn.functional.mse_loss(pred_norm, ds.y).item())
        diff_rad = (pred_rad - ds.raw_actions).numpy()
    return (
        mse_norm,
        float(np.mean(np.abs(diff_rad))),
        float(np.sqrt(np.mean(np.square(diff_rad)))),
    )


def _eval_pair_model(
    model: V3MLP,
    ds: V3AdjacentPairDataset,
    norm_stats: V3NormalizationStats,
    *,
    lam: float,
) -> tuple[float, float, float, float, float]:
    """Evaluate weighted total loss, action MSE, temporal MSE, MAE, and RMSE on pairs."""
    model.eval()
    a_std = torch.tensor(norm_stats.action_std, dtype=torch.float32)
    a_mean = torch.tensor(norm_stats.action_mean, dtype=torch.float32)
    with torch.no_grad():
        pt = model(ds.x_t)
        ptp1 = model(ds.x_tp1)
        tot, l_act, l_tmp = compute_temporal_consistency_loss(pt, ds.y_t, ptp1, ds.y_tp1, lam=lam)
        pred_rad = pt * a_std + a_mean
        true_rad = ds.y_t * a_std + a_mean
        diff = (pred_rad - true_rad).numpy()
    return (
        float(tot.item()),
        float(l_act.item()),
        float(l_tmp.item()),
        float(np.mean(np.abs(diff))),
        float(np.sqrt(np.mean(np.square(diff)))),
    )


def train_single_v3_experiment(
    spec: V3ExperimentSpec,
    orig_train: list[V3EpisodeData],
    orig_val: list[V3EpisodeData],
    agg_train: list[V3EpisodeData],
    agg_val: list[V3EpisodeData],
    verification_info: dict[str, Any],
    *,
    output_root: Path = DEFAULT_V3_ROOT,
) -> dict[str, Any]:
    """Train one V3 experiment cleanly and save under `output_root / spec.name`."""
    _set_seed(spec.seed)
    out_dir = output_root / spec.name

    # Normalization fit strictly on combined training split arrays.
    _, s_o, a_o = concat_v3_arrays(orig_train)
    _, s_a, a_a = concat_v3_arrays(agg_train)
    norm_stats = V3NormalizationStats.from_training_arrays(
        np.concatenate([s_o, s_a], axis=0),
        np.concatenate([a_o, a_a], axis=0),
    )

    orig_val_f = V3FrameDataset(orig_val, norm_stats)
    agg_val_f = V3FrameDataset(agg_val, norm_stats)

    if spec.architecture == "v3_mlp":
        model: nn.Module = V3MLP(hidden_dim=128)
    elif spec.architecture == "v3_residual_anchor":
        model = ResidualAnchor11DMLP(hidden_dim=128)
    elif spec.architecture == "v3_causal_conv":
        model = CausalConv1D11D(channels=48, head_dim=64)
    else:
        raise ValueError(f"Unknown architecture: {spec.architecture}")

    optimizer = torch.optim.Adam(model.parameters(), lr=spec.learning_rate)
    a_mean_t = torch.tensor(norm_stats.action_mean, dtype=torch.float32)
    a_std_t = torch.tensor(norm_stats.action_std, dtype=torch.float32)

    use_pairs = spec.temporal_lambda > 0.0
    if use_pairs:
        orig_tr_ds: Any = V3AdjacentPairDataset(orig_train, norm_stats)
        agg_tr_ds: Any = V3AdjacentPairDataset(agg_train, norm_stats)
        orig_val_p = V3AdjacentPairDataset(orig_val, norm_stats)
        agg_val_p = V3AdjacentPairDataset(agg_val, norm_stats)
        tr_orig_tuple = (orig_tr_ds.x_t, orig_tr_ds.y_t, orig_tr_ds.x_tp1, orig_tr_ds.y_tp1)
        tr_agg_tuple = (agg_tr_ds.x_t, agg_tr_ds.y_t, agg_tr_ds.x_tp1, agg_tr_ds.y_tp1)
    else:
        orig_tr_ds = V3FrameDataset(orig_train, norm_stats)
        agg_tr_ds = V3FrameDataset(agg_train, norm_stats)
        tr_orig_tuple = (orig_tr_ds.x, orig_tr_ds.y, orig_tr_ds.qdes, orig_tr_ds.raw_actions)
        tr_agg_tuple = (agg_tr_ds.x, agg_tr_ds.y, agg_tr_ds.qdes, agg_tr_ds.raw_actions)

    best_val_score = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    early_stopped = False
    history: list[dict[str, Any]] = []
    agg_frac = 1.0 - spec.orig_fraction

    for epoch in range(1, spec.epochs + 1):
        tensors = _sample_70_30_tensors(
            tr_orig_tuple,
            tr_agg_tuple,
            orig_fraction=spec.orig_fraction,
            seed=spec.seed,
            epoch=epoch,
        )
        n_samples = int(tensors[0].shape[0])
        model.train()
        running_loss = 0.0
        seen = 0

        for start in range(0, n_samples, spec.batch_size):
            end = min(n_samples, start + spec.batch_size)
            bs = end - start
            optimizer.zero_grad(set_to_none=True)

            if use_pairs:
                xt, yt, xtp1, ytp1 = (
                    tensors[0][start:end],
                    tensors[1][start:end],
                    tensors[2][start:end],
                    tensors[3][start:end],
                )
                pt = model(xt)
                ptp1 = model(xtp1)
                loss, _, _ = compute_temporal_consistency_loss(
                    pt, yt, ptp1, ytp1, lam=spec.temporal_lambda
                )
            else:
                xb, yb, qdes_b, raw_act_b = (
                    tensors[0][start:end],
                    tensors[1][start:end],
                    tensors[2][start:end],
                    tensors[3][start:end],
                )
                if spec.architecture == "v3_residual_anchor":
                    pred_rad = model.forward_rad(xb, qdes_b)  # type: ignore[attr-defined]
                    pred_norm = (pred_rad - a_mean_t) / a_std_t
                    loss = nn.functional.mse_loss(pred_norm, yb)
                else:
                    pred_norm = model(xb)
                    loss = nn.functional.mse_loss(pred_norm, yb)

            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(1, seen)
        val_mse_o, val_mae_o, val_rmse_o = _eval_frame_model(
            model, orig_val_f, norm_stats, spec.architecture
        )
        val_mse_a, val_mae_a, val_rmse_a = _eval_frame_model(
            model, agg_val_f, norm_stats, spec.architecture
        )

        if use_pairs:
            assert isinstance(model, V3MLP)
            vo_tot, _, vo_tmp, _, _ = _eval_pair_model(
                model, orig_val_p, norm_stats, lam=spec.temporal_lambda
            )
            va_tot, _, va_tmp, _, _ = _eval_pair_model(
                model, agg_val_p, norm_stats, lam=spec.temporal_lambda
            )
            val_score = spec.orig_fraction * vo_tot + agg_frac * va_tot
            val_tmp = spec.orig_fraction * vo_tmp + agg_frac * va_tmp
        else:
            val_score = spec.orig_fraction * val_mse_o + agg_frac * val_mse_a
            val_tmp = 0.0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_score": val_score,
                "val_mse_orig": val_mse_o,
                "val_mse_agg": val_mse_a,
                "val_mae_orig_rad": val_mae_o,
                "val_mae_agg_rad": val_mae_a,
                "val_rmse_orig_rad": val_rmse_o,
                "val_rmse_agg_rad": val_rmse_a,
                "val_temporal_mse": val_tmp,
            }
        )

        if val_score < best_val_score - 1e-6:
            best_val_score = val_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= spec.patience:
                early_stopped = True
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    model_cfg = {
        "name": spec.name,
        "architecture": spec.architecture,
        "window_size": V3_WINDOW_SIZE,
        "state_dim": V3_STATE_DIM,
        "action_dim": V3_ACTION_DIM,
        "schema": list(V3_SCHEMA_NAMES),
        "parameter_count": model.count_parameters(),  # type: ignore[operator]
        "temporal_lambda": spec.temporal_lambda,
        "learning_rate": spec.learning_rate,
        "batch_size": spec.batch_size,
        "orig_fraction": spec.orig_fraction,
        "seed": spec.seed,
    }
    metadata = {
        "model_version": spec.name,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "best_val_score": best_val_score,
        "best_metrics": history[best_epoch - 1] if best_epoch > 0 else history[-1],
        "orig_train_ids": [e.episode_index for e in orig_train],
        "orig_val_ids": [e.episode_index for e in orig_val],
        "agg_train_ids": [e.episode_index for e in agg_train],
        "agg_val_ids": [e.episode_index for e in agg_val],
    }
    manifest = {
        "verification": verification_info,
        "eval_excluded": True,
        "splits": {
            "orig_train_episodes": len(orig_train),
            "orig_val_episodes": len(orig_val),
            "agg_train_episodes": len(agg_train),
            "agg_val_episodes": len(agg_val),
            "orig_train_frames": sum(e.states.shape[0] for e in orig_train),
            "orig_val_frames": sum(e.states.shape[0] for e in orig_val),
            "agg_train_frames": sum(e.states.shape[0] for e in agg_train),
            "agg_val_frames": sum(e.states.shape[0] for e in agg_val),
        },
    }
    ckpt_path = save_v3_checkpoint(
        out_dir, model, norm_stats, model_cfg, metadata, history, manifest
    )
    return {
        "name": spec.name,
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "early_stopped": early_stopped,
        "parameter_count": model_cfg["parameter_count"],
        "best_metrics": metadata["best_metrics"],
    }


def default_v3_experiments() -> list[V3ExperimentSpec]:
    return [
        V3ExperimentSpec(name="v3_a", architecture="v3_mlp", temporal_lambda=0.0),
        V3ExperimentSpec(name="v3_b_lam005", architecture="v3_mlp", temporal_lambda=0.05),
        V3ExperimentSpec(name="v3_b_lam010", architecture="v3_mlp", temporal_lambda=0.10),
        V3ExperimentSpec(name="v3_b_lam020", architecture="v3_mlp", temporal_lambda=0.20),
        V3ExperimentSpec(name="v3_c", architecture="v3_residual_anchor", temporal_lambda=0.0),
        V3ExperimentSpec(name="v3_conv", architecture="v3_causal_conv", temporal_lambda=0.0),
    ]


def train_all_v3_models(
    *,
    output_root: Path = DEFAULT_V3_ROOT,
    epochs: int = 160,
    patience: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify 11-D datasets cleanly, split episodes, and train all V3 architectures."""
    built = verify_and_build_11d_datasets()
    eps = built["episodes"]
    splits = split_11d_episodes(
        eps["orig"], eps["agg"], val_fraction=0.2, seed=seed, eval_eps=eps["eval"]
    )
    summaries = []
    for base_spec in default_v3_experiments():
        spec = V3ExperimentSpec(
            name=base_spec.name,
            architecture=base_spec.architecture,
            temporal_lambda=base_spec.temporal_lambda,
            learning_rate=base_spec.learning_rate,
            batch_size=base_spec.batch_size,
            epochs=epochs,
            patience=patience,
            orig_fraction=base_spec.orig_fraction,
            seed=seed,
        )
        res = train_single_v3_experiment(
            spec,
            splits["orig_train"],
            splits["orig_val"],
            splits["agg_train"],
            splits["agg_val"],
            built["verification"],
            output_root=output_root,
        )
        summaries.append(res)
        bm = res["best_metrics"]
        print(
            f"{spec.name:12s} | params={res['parameter_count']:5d} | ep={res['best_epoch']:3d}/{res['epochs_ran']:3d} | "
            f"orig_val_mae={bm['val_mae_orig_rad']:.5f} | agg_val_mae={bm['val_mae_agg_rad']:.5f}"
        )

    out_summary = {
        "verification": built["verification"],
        "models": summaries,
    }
    (output_root / "v3_training_summary.json").write_text(
        json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
    )
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 10F V3 experiments.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_V3_ROOT)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_all_v3_models(
        output_root=args.output_root,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
