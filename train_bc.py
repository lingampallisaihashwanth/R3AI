"""Local PyTorch trainer for the R3AI 4-frame temporal-window Behavioral Cloning MLP."""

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

from r3ai.bc_dataset import (
    BCWindowDataset,
    EpisodeData,
    load_lerobot_episodes,
    prepare_windowed_arrays,
    split_episodes_stratified,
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
from r3ai.lerobot_converter import DEFAULT_REPO_ID


@dataclass(frozen=True)
class EpochMetrics:
    """Recorded losses and physical-unit metrics for one training epoch."""

    epoch: int
    train_mse: float
    val_mse: float
    train_mae_rad: float
    val_mae_rad: float
    val_rmse_rad: float


@dataclass(frozen=True)
class BCTrainingResult:
    """Summary of a completed local BC training run."""

    checkpoint_path: str
    output_dir: str
    device: str
    seed: int
    num_train_episodes: int
    num_val_episodes: int
    num_train_frames: int
    num_val_frames: int
    train_episode_indices: list[int]
    val_episode_indices: list[int]
    parameter_count: int
    epochs_ran: int
    best_epoch: int
    early_stopped: bool
    best_val_mse: float
    best_val_mae_rad: float
    best_val_rmse_rad: float
    final_train_mse: float
    history: list[dict[str, float | int]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize training summary to a JSON-compatible dictionary."""
        return asdict(self)


def _set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(requested: str) -> str:
    """Select local execution device without remote dependencies."""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _evaluate_loader_metrics(
    model: TemporalBCMLP,
    dataset: BCWindowDataset,
    norm_stats: NormalizationStats,
    criterion: nn.Module,
    *,
    batch_size: int,
    device: str,
) -> tuple[float, float, float]:
    """Compute normalized MSE plus denormalized MAE/RMSE (radians) over a dataset."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_sq_norm = 0.0
    total_elements = 0
    preds_norm: list[np.ndarray] = []
    targets_norm: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            n_el = yb.numel()
            total_sq_norm += float(loss.item()) * n_el
            total_elements += n_el
            preds_norm.append(out.detach().cpu().numpy())
            targets_norm.append(yb.detach().cpu().numpy())

    mse_norm = total_sq_norm / max(1, total_elements)
    pred_rad = norm_stats.denormalize_actions(np.concatenate(preds_norm, axis=0))
    true_rad = norm_stats.denormalize_actions(np.concatenate(targets_norm, axis=0))
    diff = pred_rad - true_rad
    mae_rad = float(np.mean(np.abs(diff)))
    rmse_rad = float(np.sqrt(np.mean(diff**2)))
    return mse_norm, mae_rad, rmse_rad


def train_bc_from_episodes(
    train_episodes: list[EpisodeData],
    val_episodes: list[EpisodeData],
    *,
    output_dir: str | Path = "artifacts/bc",
    epochs: int = 150,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    patience: int = 15,
    min_delta: float = 1e-6,
    seed: int = 42,
    device: str = "auto",
) -> BCTrainingResult:
    """Train `TemporalBCMLP` locally on disjoint episode splits with early stopping."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}.")
    if not train_episodes or not val_episodes:
        raise ValueError("Both train_episodes and val_episodes must be non-empty.")

    train_ids = sorted(ep.episode_index for ep in train_episodes)
    val_ids = sorted(ep.episode_index for ep in val_episodes)
    if set(train_ids) & set(val_ids):
        raise ValueError("Train and validation episodes must be strictly disjoint.")

    _set_reproducible_seed(seed)
    run_device = _resolve_device(device)

    # Fit normalization statistics ONLY on training episode samples.
    _, raw_train_states, raw_train_actions, _ = prepare_windowed_arrays(
        train_episodes, window_size=WINDOW_SIZE
    )
    norm_stats = NormalizationStats.from_training_arrays(raw_train_states, raw_train_actions)

    train_ds = BCWindowDataset(train_episodes, norm_stats, window_size=WINDOW_SIZE)
    val_ds = BCWindowDataset(val_episodes, norm_stats, window_size=WINDOW_SIZE)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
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

    best_val_mse = float("inf")
    best_val_mae_rad = float("inf")
    best_val_rmse_rad = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    early_stopped = False
    history: list[EpochMetrics] = []

    for epoch in range(1, epochs + 1):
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
        _, train_mae_rad, _ = _evaluate_loader_metrics(
            model, train_ds, norm_stats, criterion, batch_size=batch_size, device=run_device
        )
        val_mse, val_mae_rad, val_rmse_rad = _evaluate_loader_metrics(
            model, val_ds, norm_stats, criterion, batch_size=batch_size, device=run_device
        )

        history.append(
            EpochMetrics(
                epoch=epoch,
                train_mse=train_mse,
                val_mse=val_mse,
                train_mae_rad=train_mae_rad,
                val_mae_rad=val_mae_rad,
                val_rmse_rad=val_rmse_rad,
            )
        )

        if val_mse < best_val_mse - min_delta:
            best_val_mse = val_mse
            best_val_mae_rad = val_mae_rad
            best_val_rmse_rad = val_rmse_rad
            best_epoch = epoch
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

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_metadata: dict[str, Any] = {
        "seed": seed,
        "device": run_device,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "patience": patience,
        "min_delta": min_delta,
        "train_episode_indices": train_ids,
        "val_episode_indices": val_ids,
        "best_val_mse": best_val_mse,
        "best_val_mae_rad": best_val_mae_rad,
        "best_val_rmse_rad": best_val_rmse_rad,
        "first_frame_padding": "left_edge_replication",
    }
    ckpt_path = save_bc_checkpoint(
        out_dir / "bc_checkpoint.pt",
        model,
        norm_stats,
        extra_metadata=ckpt_metadata,
    )

    history_dicts = [asdict(item) for item in history]
    (out_dir / "training_history.json").write_text(
        json.dumps(history_dicts, indent=2), encoding="utf-8"
    )

    result = BCTrainingResult(
        checkpoint_path=str(ckpt_path),
        output_dir=str(out_dir),
        device=run_device,
        seed=seed,
        num_train_episodes=len(train_episodes),
        num_val_episodes=len(val_episodes),
        num_train_frames=len(train_ds),
        num_val_frames=len(val_ds),
        train_episode_indices=train_ids,
        val_episode_indices=val_ids,
        parameter_count=model.count_parameters(),
        epochs_ran=len(history),
        best_epoch=best_epoch,
        early_stopped=early_stopped,
        best_val_mse=best_val_mse,
        best_val_mae_rad=best_val_mae_rad,
        best_val_rmse_rad=best_val_rmse_rad,
        final_train_mse=history[-1].train_mse,
        history=history_dicts,
    )
    (out_dir / "training_summary.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    return result


def train_bc(
    dataset_dir: str | Path = "lerobot_dataset",
    *,
    repo_id: str = DEFAULT_REPO_ID,
    output_dir: str | Path = "artifacts/bc",
    val_fraction: float = 0.2,
    epochs: int = 150,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    patience: int = 15,
    min_delta: float = 1e-6,
    seed: int = 42,
    device: str = "auto",
) -> BCTrainingResult:
    """Load `LeRobotDataset`, split by complete episodes, normalize, and train BC MLP."""
    episodes, _ = load_lerobot_episodes(dataset_dir, repo_id=repo_id)
    train_eps, val_eps = split_episodes_stratified(
        episodes, val_fraction=val_fraction, seed=seed
    )
    return train_bc_from_episodes(
        train_eps,
        val_eps,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        patience=patience,
        min_delta=min_delta,
        seed=seed,
        device=device,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for local Behavioral Cloning training."""
    parser = argparse.ArgumentParser(
        description="Train R3AI 4-frame temporal-window BC MLP locally on LeRobotDataset."
    )
    parser.add_argument("--dataset-dir", default="lerobot_dataset")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--output-dir", default="artifacts/bc")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    res = train_bc(
        dataset_dir=args.dataset_dir,
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
        device=args.device,
    )
    print(
        f"BC training complete ({res.device}): "
        f"train={res.num_train_episodes} eps ({res.num_train_frames} frames), "
        f"val={res.num_val_episodes} eps ({res.num_val_frames} frames), "
        f"params={res.parameter_count}, epochs={res.epochs_ran}, "
        f"best_epoch={res.best_epoch}, early_stopped={res.early_stopped}, "
        f"best_val_mse={res.best_val_mse:.6f}, "
        f"best_val_mae={res.best_val_mae_rad:.6f} rad, "
        f"best_val_rmse={res.best_val_rmse_rad:.6f} rad"
    )
    print(f"Saved checkpoint: {res.checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
