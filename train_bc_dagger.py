"""Train second-generation TemporalBCMLP (Milestone 10C) on original + DAgger data."""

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
from torch.utils.data import DataLoader

from r3ai.bc_dagger_data import (
    AggregatedEpisodeData,
    MixedEpochDataset,
    PreWindowedBCDataset,
    concat_episodes_arrays,
    load_and_verify_dagger_episodes,
    load_and_verify_original_episodes,
    split_original_and_dagger_episodes,
)
from r3ai.bc_model import (
    ACTION_DIM,
    BCModelConfig,
    HIDDEN_DIM,
    NormalizationStats,
    STATE_DIM,
    TemporalBCMLP,
    WINDOW_SIZE,
    save_bc_checkpoint,
)

DEFAULT_DAGGER_V2_DIR = Path("artifacts/bc_dagger_v2")


@dataclass(frozen=True)
class DaggerEpochMetrics:
    """Recorded metrics per epoch for DAgger BC v2."""

    epoch: int
    train_mse: float
    val_mse_weighted: float
    val_mse_orig: float
    val_mse_agg: float
    val_mae_orig_rad: float
    val_mae_agg_rad: float
    val_rmse_orig_rad: float
    val_rmse_agg_rad: float


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _evaluate_prewindowed(
    model: TemporalBCMLP,
    dataset: PreWindowedBCDataset,
    norm_stats: NormalizationStats,
    criterion: nn.Module,
    *,
    batch_size: int,
    device: str,
) -> tuple[float, float, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_sq = 0.0
    total_el = 0
    preds_norm: list[np.ndarray] = []
    trues_norm: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            n_el = yb.numel()
            total_sq += float(loss.item()) * n_el
            total_el += n_el
            preds_norm.append(out.detach().cpu().numpy())
            trues_norm.append(yb.detach().cpu().numpy())

    mse_norm = total_sq / max(1, total_el)
    pred_rad = norm_stats.denormalize_actions(np.concatenate(preds_norm, axis=0))
    true_rad = norm_stats.denormalize_actions(np.concatenate(trues_norm, axis=0))
    diff = pred_rad - true_rad
    return (
        mse_norm,
        float(np.mean(np.abs(diff))),
        float(np.sqrt(np.mean(np.square(diff)))),
    )


def train_dagger_bc_from_splits(
    orig_train: list[AggregatedEpisodeData],
    orig_val: list[AggregatedEpisodeData],
    agg_train: list[AggregatedEpisodeData],
    agg_val: list[AggregatedEpisodeData],
    *,
    output_dir: str | Path = DEFAULT_DAGGER_V2_DIR,
    checkpoint_name: str = "bc_dagger_checkpoint.pt",
    orig_sampling_fraction: float = 0.70,
    learning_rate: float = 0.0005,
    batch_size: int = 64,
    epochs: int = 200,
    patience: int = 20,
    min_delta: float = 1e-6,
    seed: int = 42,
    device: str = "auto",
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train TemporalBCMLP with 70/30 original+DAgger mixing and save all v2 artifacts."""
    out_dir = Path(output_dir)
    if out_dir.resolve() == Path("artifacts/bc").resolve():
        raise ValueError("Refusing to write DAgger v2 model into original artifacts/bc directory.")

    if not orig_train or not orig_val or not agg_train or not agg_val:
        raise ValueError("All four splits (orig/agg x train/val) must be non-empty.")

    orig_train_ids = sorted(e.episode_index for e in orig_train)
    orig_val_ids = sorted(e.episode_index for e in orig_val)
    agg_train_ids = sorted(e.episode_index for e in agg_train)
    agg_val_ids = sorted(e.episode_index for e in agg_val)
    if set(orig_train_ids) & set(orig_val_ids):
        raise ValueError("Overlap detected between orig_train and orig_val episodes.")
    if set(agg_train_ids) & set(agg_val_ids):
        raise ValueError("Overlap detected between agg_train and agg_val episodes.")

    _set_reproducible_seed(seed)
    run_device = _resolve_device(device)

    # Fit normalization strictly on combined training split samples (zero val/eval leakage).
    _, raw_orig_s, raw_orig_a = concat_episodes_arrays(orig_train)
    _, raw_agg_s, raw_agg_a = concat_episodes_arrays(agg_train)
    combined_train_states = np.concatenate([raw_orig_s, raw_agg_s], axis=0)
    combined_train_actions = np.concatenate([raw_orig_a, raw_agg_a], axis=0)
    norm_stats = NormalizationStats.from_training_arrays(
        combined_train_states,
        combined_train_actions,
    )

    orig_train_ds = PreWindowedBCDataset(orig_train, norm_stats)
    agg_train_ds = PreWindowedBCDataset(agg_train, norm_stats)
    orig_val_ds = PreWindowedBCDataset(orig_val, norm_stats)
    agg_val_ds = PreWindowedBCDataset(agg_val, norm_stats)

    mixed_train_ds = MixedEpochDataset(
        orig_train_ds,
        agg_train_ds,
        orig_fraction=orig_sampling_fraction,
        seed=seed,
    )

    model_cfg = BCModelConfig(
        window_size=WINDOW_SIZE,
        state_dim=STATE_DIM,
        hidden_dim=HIDDEN_DIM,
        action_dim=ACTION_DIM,
    )
    model = TemporalBCMLP(model_cfg).to(run_device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    agg_fraction = 1.0 - orig_sampling_fraction
    best_val_mse = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_metrics: DaggerEpochMetrics | None = None
    epochs_no_improve = 0
    early_stopped = False
    history: list[DaggerEpochMetrics] = []

    for epoch in range(1, epochs + 1):
        mixed_train_ds.resample_epoch(epoch=epoch)
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)
        train_loader = DataLoader(
            mixed_train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        model.train()
        running_loss = 0.0
        seen_elements = 0
        for xb, yb in train_loader:
            xb = xb.to(run_device)
            yb = yb.to(run_device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            n_el = yb.numel()
            running_loss += float(loss.item()) * n_el
            seen_elements += n_el

        train_mse = running_loss / max(1, seen_elements)
        val_mse_orig, val_mae_orig, val_rmse_orig = _evaluate_prewindowed(
            model, orig_val_ds, norm_stats, criterion, batch_size=batch_size, device=run_device
        )
        val_mse_agg, val_mae_agg, val_rmse_agg = _evaluate_prewindowed(
            model, agg_val_ds, norm_stats, criterion, batch_size=batch_size, device=run_device
        )
        val_mse_weighted = orig_sampling_fraction * val_mse_orig + agg_fraction * val_mse_agg

        ep_metrics = DaggerEpochMetrics(
            epoch=epoch,
            train_mse=train_mse,
            val_mse_weighted=val_mse_weighted,
            val_mse_orig=val_mse_orig,
            val_mse_agg=val_mse_agg,
            val_mae_orig_rad=val_mae_orig,
            val_mae_agg_rad=val_mae_agg,
            val_rmse_orig_rad=val_rmse_orig,
            val_rmse_agg_rad=val_rmse_agg,
        )
        history.append(ep_metrics)

        if val_mse_weighted < best_val_mse - min_delta:
            best_val_mse = val_mse_weighted
            best_epoch = epoch
            best_metrics = ep_metrics
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                early_stopped = True
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_metadata: dict[str, Any] = {
        "model_version": "bc_dagger_v2",
        "seed": seed,
        "device": run_device,
        "orig_sampling_fraction": orig_sampling_fraction,
        "agg_sampling_fraction": agg_fraction,
        "realized_epoch_orig_fraction": mixed_train_ds.realized_orig_fraction,
        "realized_epoch_agg_fraction": mixed_train_ds.realized_agg_fraction,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "best_val_mse_weighted": best_val_mse,
        "best_metrics": asdict(best_metrics) if best_metrics is not None else None,
        "orig_train_episode_indices": orig_train_ids,
        "orig_val_episode_indices": orig_val_ids,
        "agg_train_episode_indices": agg_train_ids,
        "agg_val_episode_indices": agg_val_ids,
        "val_episode_indices": orig_val_ids,
        "original_window_strategy": "within_episode_left_edge_replication",
        "dagger_window_strategy": "exact_captured_4x9_rollout_windows",
    }
    ckpt_path = save_bc_checkpoint(
        out_dir / checkpoint_name,
        model,
        norm_stats,
        extra_metadata=ckpt_metadata,
    )

    history_payload = {
        "seed": seed,
        "device": run_device,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "best_val_mse_weighted": best_val_mse,
        "best_metrics": asdict(best_metrics) if best_metrics is not None else None,
        "history": [asdict(m) for m in history],
    }
    (out_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "model_config.json").write_text(
        json.dumps(
            {
                **model_cfg.to_dict(),
                "input_dim": model_cfg.input_dim,
                "parameter_count": model.count_parameters(),
                "orig_sampling_fraction": orig_sampling_fraction,
                "agg_sampling_fraction": agg_fraction,
                "optimizer": "Adam",
                "loss": "MSELoss",
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "patience": patience,
                "min_delta": min_delta,
                "seed": seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "eval_excluded": True,
        "eval_dir_excluded": "traces_eval",
        "splits": {
            "orig_train": {
                "episodes": orig_train_ids,
                "num_episodes": len(orig_train),
                "num_frames": len(orig_train_ds),
                "categories": {
                    cat: sum(1 for e in orig_train if e.category == cat)
                    for cat in sorted({e.category for e in orig_train})
                },
            },
            "orig_val": {
                "episodes": orig_val_ids,
                "num_episodes": len(orig_val),
                "num_frames": len(orig_val_ds),
                "categories": {
                    cat: sum(1 for e in orig_val if e.category == cat)
                    for cat in sorted({e.category for e in orig_val})
                },
            },
            "agg_train": {
                "episodes": agg_train_ids,
                "num_episodes": len(agg_train),
                "num_frames": len(agg_train_ds),
                "categories": {
                    cat: sum(1 for e in agg_train if e.category == cat)
                    for cat in sorted({e.category for e in agg_train})
                },
            },
            "agg_val": {
                "episodes": agg_val_ids,
                "num_episodes": len(agg_val),
                "num_frames": len(agg_val_ds),
                "categories": {
                    cat: sum(1 for e in agg_val if e.category == cat)
                    for cat in sorted({e.category for e in agg_val})
                },
            },
        },
        "epoch_mixing": {
            "target_orig_fraction": orig_sampling_fraction,
            "target_agg_fraction": agg_fraction,
            "draws_per_epoch": mixed_train_ds.total_draws,
            "orig_draws_per_epoch": mixed_train_ds.n_orig_draws,
            "agg_draws_per_epoch": mixed_train_ds.n_agg_draws,
            "realized_orig_fraction": mixed_train_ds.realized_orig_fraction,
            "realized_agg_fraction": mixed_train_ds.realized_agg_fraction,
        },
        **(extra_manifest or {}),
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "checkpoint_path": str(ckpt_path),
        "output_dir": str(out_dir),
        "training_summary": history_payload,
        "manifest": manifest,
    }


def train_dagger_bc(
    *,
    orig_traces_dir: str | Path = "traces",
    agg_traces_dir: str | Path = "traces_bc_agg",
    eval_traces_dir: str | Path = "traces_eval",
    output_dir: str | Path = DEFAULT_DAGGER_V2_DIR,
    orig_sampling_fraction: float = 0.70,
    learning_rate: float = 0.0005,
    batch_size: int = 64,
    epochs: int = 200,
    patience: int = 20,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    """Inspect datasets, build stratified episode splits, and train DAgger BC v2."""
    orig_eps, orig_summary = load_and_verify_original_episodes(orig_traces_dir)
    agg_eps, agg_summary = load_and_verify_dagger_episodes(agg_traces_dir)
    splits = split_original_and_dagger_episodes(
        orig_eps,
        agg_eps,
        val_fraction=0.2,
        seed=seed,
        eval_traces_dir=eval_traces_dir,
    )
    return train_dagger_bc_from_splits(
        splits["orig_train"],
        splits["orig_val"],
        splits["agg_train"],
        splits["agg_val"],
        output_dir=output_dir,
        orig_sampling_fraction=orig_sampling_fraction,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        seed=seed,
        device=device,
        extra_manifest={
            "source_inspections": {
                "original": orig_summary,
                "dagger": agg_summary,
            }
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 10C DAgger BC v2 model.")
    parser.add_argument("--orig-dir", type=Path, default=Path("traces"))
    parser.add_argument("--agg-dir", type=Path, default=Path("traces_bc_agg"))
    parser.add_argument("--eval-dir", type=Path, default=Path("traces_eval"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DAGGER_V2_DIR)
    parser.add_argument("--orig-fraction", type=float, default=0.70)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    res = train_dagger_bc(
        orig_traces_dir=args.orig_dir,
        agg_traces_dir=args.agg_dir,
        eval_traces_dir=args.eval_dir,
        output_dir=args.output_dir,
        orig_sampling_fraction=args.orig_fraction,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    ts = res["training_summary"]
    bm = ts["best_metrics"]
    print(
        f"DAgger v2 trained | ckpt={res['checkpoint_path']} | device={ts['device']} | "
        f"epochs={ts['epochs_ran']} (best={ts['best_epoch']}) | "
        f"val_mse_w={ts['best_val_mse_weighted']:.6f} | "
        f"orig_val_mae={bm['val_mae_orig_rad']:.5f} rad | agg_val_mae={bm['val_mae_agg_rad']:.5f} rad"
    )


if __name__ == "__main__":
    main()
