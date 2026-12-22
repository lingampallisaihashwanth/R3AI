"""Offline action-prediction evaluator for the R3AI Behavioral Cloning MLP."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r3ai.bc_dataset import (
    EpisodeData,
    build_episode_temporal_windows,
    load_eval_trace_episodes,
    load_lerobot_episodes,
)
from r3ai.bc_model import (
    NormalizationStats,
    TemporalBCMLP,
    WINDOW_SIZE,
    load_bc_checkpoint,
)
from r3ai.lerobot_converter import DEFAULT_REPO_ID


@dataclass(frozen=True)
class OfflineActionMetrics:
    """Offline action prediction error metrics (in physical actuator radians)."""

    num_episodes: int
    num_frames: int
    mae_rad: float
    rmse_rad: float
    max_abs_error_rad: float
    shoulder_mae_rad: float
    elbow_mae_rad: float
    shoulder_rmse_rad: float
    elbow_rmse_rad: float
    shoulder_max_abs_error_rad: float
    elbow_max_abs_error_rad: float


def compute_action_metrics(
    pred_actions_rad: np.ndarray,
    true_actions_rad: np.ndarray,
    *,
    num_episodes: int = 0,
) -> OfflineActionMetrics:
    """Compute overall and per-joint MAE, RMSE, and max absolute error in radians."""
    pred = np.asarray(pred_actions_rad, dtype=np.float64)
    true = np.asarray(true_actions_rad, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 2 or pred.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {pred.shape} vs {true.shape}.")
    if pred.shape[0] == 0:
        raise ValueError("Cannot compute metrics on zero samples.")

    err = pred - true
    abs_err = np.abs(err)
    return OfflineActionMetrics(
        num_episodes=int(num_episodes),
        num_frames=int(pred.shape[0]),
        mae_rad=float(np.mean(abs_err)),
        rmse_rad=float(np.sqrt(np.mean(err**2))),
        max_abs_error_rad=float(np.max(abs_err)),
        shoulder_mae_rad=float(np.mean(abs_err[:, 0])),
        elbow_mae_rad=float(np.mean(abs_err[:, 1])),
        shoulder_rmse_rad=float(np.sqrt(np.mean(err[:, 0] ** 2))),
        elbow_rmse_rad=float(np.sqrt(np.mean(err[:, 1] ** 2))),
        shoulder_max_abs_error_rad=float(np.max(abs_err[:, 0])),
        elbow_max_abs_error_rad=float(np.max(abs_err[:, 1])),
    )


def predict_episode_actions(
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    episode: EpisodeData,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Predict denormalized `(T, 2)` actions (radians) for one episode chronologically."""
    windows = build_episode_temporal_windows(episode.states, window_size=WINDOW_SIZE)
    norm_x = norm_stats.normalize_state_windows(windows)
    x_tensor = torch.from_numpy(norm_x).to(device)
    model.eval()
    with torch.no_grad():
        norm_pred = model(x_tensor).detach().cpu().numpy()
    return norm_stats.denormalize_actions(norm_pred)


def _evaluate_episode_group(
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    episodes: list[EpisodeData],
    *,
    device: str = "cpu",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Evaluate a list of episodes and return aggregate + per-episode metric dicts."""
    if not episodes:
        return None, []

    preds_all: list[np.ndarray] = []
    trues_all: list[np.ndarray] = []
    per_episode: list[dict[str, Any]] = []

    for ep in episodes:
        ep_pred = predict_episode_actions(model, norm_stats, ep, device=device)
        ep_true = ep.actions
        preds_all.append(ep_pred)
        trues_all.append(ep_true)
        ep_metrics = asdict(compute_action_metrics(ep_pred, ep_true, num_episodes=1))
        ep_metrics["episode_index"] = ep.episode_index
        ep_metrics["category"] = ep.category
        ep_metrics["task"] = ep.task
        ep_metrics["has_disturbance"] = ep.has_disturbance
        per_episode.append(ep_metrics)

    agg = asdict(
        compute_action_metrics(
            np.concatenate(preds_all, axis=0),
            np.concatenate(trues_all, axis=0),
            num_episodes=len(episodes),
        )
    )
    return agg, per_episode


def _evaluate_disturbance_state_breakdown(
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    disturbance_episodes: list[EpisodeData],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Separate nominal vs supervisor-override (WARNING/CRITICAL/SAFE_HOLD) frames."""
    if not disturbance_episodes:
        return {}

    preds_nom: list[np.ndarray] = []
    trues_nom: list[np.ndarray] = []
    preds_non_nom: list[np.ndarray] = []
    trues_non_nom: list[np.ndarray] = []
    preds_hold: list[np.ndarray] = []
    trues_hold: list[np.ndarray] = []

    for ep in disturbance_episodes:
        ep_pred = predict_episode_actions(model, norm_stats, ep, device=device)
        ep_true = ep.actions
        nom_mask = np.array(
            [
                d == "NORMAL" and r == "NORMAL"
                for d, r in zip(ep.divergence_states, ep.recovery_states)
            ],
            dtype=bool,
        )
        hold_mask = np.array([r == "SAFE_HOLD" for r in ep.recovery_states], dtype=bool)
        non_nom_mask = ~nom_mask

        if np.any(nom_mask):
            preds_nom.append(ep_pred[nom_mask])
            trues_nom.append(ep_true[nom_mask])
        if np.any(non_nom_mask):
            preds_non_nom.append(ep_pred[non_nom_mask])
            trues_non_nom.append(ep_true[non_nom_mask])
        if np.any(hold_mask):
            preds_hold.append(ep_pred[hold_mask])
            trues_hold.append(ep_true[hold_mask])

    breakdown: dict[str, Any] = {}
    if preds_nom:
        breakdown["nominal_normal_frames"] = asdict(
            compute_action_metrics(
                np.concatenate(preds_nom, axis=0),
                np.concatenate(trues_nom, axis=0),
                num_episodes=len(disturbance_episodes),
            )
        )
    if preds_non_nom:
        breakdown["non_normal_or_recovery_frames"] = asdict(
            compute_action_metrics(
                np.concatenate(preds_non_nom, axis=0),
                np.concatenate(trues_non_nom, axis=0),
                num_episodes=len(disturbance_episodes),
            )
        )
    if preds_hold:
        breakdown["safe_hold_frames_only"] = asdict(
            compute_action_metrics(
                np.concatenate(preds_hold, axis=0),
                np.concatenate(trues_hold, axis=0),
                num_episodes=len(disturbance_episodes),
            )
        )
    return breakdown


def evaluate_bc(
    checkpoint_path: str | Path = "artifacts/bc/bc_checkpoint.pt",
    *,
    eval_traces_dir: str | Path = "traces_eval",
    dataset_dir: str | Path | None = "lerobot_dataset",
    repo_id: str = DEFAULT_REPO_ID,
    output_json: str | Path | None = "artifacts/bc/bc_eval_report.json",
    device: str = "cpu",
) -> dict[str, Any]:
    """Run offline evaluation separately on validation, eval_generalization, and disturbances."""
    model, norm_stats, metadata = load_bc_checkpoint(checkpoint_path, device=device)

    val_summary = None
    val_per_episode: list[dict[str, Any]] = []
    val_ids = set(metadata.get("val_episode_indices", []))
    if dataset_dir is not None and Path(dataset_dir).exists() and val_ids:
        all_eps, _ = load_lerobot_episodes(dataset_dir, repo_id=repo_id)
        val_eps = [ep for ep in all_eps if ep.episode_index in val_ids]
        val_summary, val_per_episode = _evaluate_episode_group(
            model, norm_stats, val_eps, device=device
        )

    eval_episodes = load_eval_trace_episodes(eval_traces_dir)
    gen_episodes = [ep for ep in eval_episodes if ep.category == "eval_generalization"]
    dist_episodes = [ep for ep in eval_episodes if ep.has_disturbance or "disturbance" in ep.category]
    small_dist_episodes = [ep for ep in dist_episodes if ep.category == "eval_small_disturbance"]
    large_dist_episodes = [ep for ep in dist_episodes if ep.category == "eval_large_disturbance"]

    gen_summary, gen_per_episode = _evaluate_episode_group(
        model, norm_stats, gen_episodes, device=device
    )
    dist_summary, dist_per_episode = _evaluate_episode_group(
        model, norm_stats, dist_episodes, device=device
    )
    small_dist_summary, _ = _evaluate_episode_group(
        model, norm_stats, small_dist_episodes, device=device
    )
    large_dist_summary, _ = _evaluate_episode_group(
        model, norm_stats, large_dist_episodes, device=device
    )
    dist_state_breakdown = _evaluate_disturbance_state_breakdown(
        model, norm_stats, dist_episodes, device=device
    )

    report: dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "eval_traces_dir": str(eval_traces_dir),
        "scope_disclaimer": (
            "Offline open-loop action prediction only (MSE/MAE/RMSE against logged "
            "applied_action). Closed-loop MuJoCo simulation tracking and recovery "
            "safety were NOT evaluated because the learned policy is not connected to "
            "the simulator."
        ),
        "validation_split": {
            "summary": val_summary,
            "per_episode": val_per_episode,
        },
        "eval_generalization": {
            "summary": gen_summary,
            "per_episode": gen_per_episode,
        },
        "eval_disturbance": {
            "overall_summary": dist_summary,
            "small_disturbance_summary": small_dist_summary,
            "large_disturbance_summary": large_dist_summary,
            "supervisor_state_breakdown": dist_state_breakdown,
            "per_episode": dist_per_episode,
        },
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline Behavioral Cloning evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained R3AI BC MLP offline on held-out traces_eval episodes."
    )
    parser.add_argument("--checkpoint", default="artifacts/bc/bc_checkpoint.pt")
    parser.add_argument("--eval-traces-dir", default="traces_eval")
    parser.add_argument("--dataset-dir", default="lerobot_dataset")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--output-json", default="artifacts/bc/bc_eval_report.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args(argv)

    report = evaluate_bc(
        checkpoint_path=args.checkpoint,
        eval_traces_dir=args.eval_traces_dir,
        dataset_dir=args.dataset_dir,
        repo_id=args.repo_id,
        output_json=args.output_json,
        device=args.device,
    )

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    for label, section in (
        ("Validation Split (lerobot_dataset)", report["validation_split"]["summary"]),
        ("Held-Out eval_generalization", report["eval_generalization"]["summary"]),
        ("Held-Out Disturbance (overall)", report["eval_disturbance"]["overall_summary"]),
        ("  - eval_small_disturbance", report["eval_disturbance"]["small_disturbance_summary"]),
        ("  - eval_large_disturbance", report["eval_disturbance"]["large_disturbance_summary"]),
    ):
        if section is None:
            continue
        print(
            f"{label:36s}: eps={section['num_episodes']:2d}, frames={section['num_frames']:4d}, "
            f"MAE={section['mae_rad']:.5f} rad, RMSE={section['rmse_rad']:.5f} rad, "
            f"MaxErr={section['max_abs_error_rad']:.5f} rad"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
