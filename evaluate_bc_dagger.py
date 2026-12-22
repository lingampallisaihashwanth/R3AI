"""Offline comparison between Original BC and DAgger BC v2 (Milestone 10C Step 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r3ai.bc_dagger_data import (
    AggregatedEpisodeData,
    load_and_verify_dagger_episodes,
    load_and_verify_original_episodes,
    split_original_and_dagger_episodes,
)
from r3ai.bc_dataset import EpisodeData, build_episode_temporal_windows, load_eval_trace_episodes
from r3ai.bc_model import NormalizationStats, TemporalBCMLP, WINDOW_SIZE, load_bc_checkpoint

ORIG_CKPT = Path("artifacts/bc/bc_checkpoint.pt")
V2_CKPT = Path("artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt")
DEFAULT_EVAL_JSON = Path("artifacts/bc_dagger_v2/evaluation_results.json")


def compute_detailed_metrics(
    pred_actions_rad: np.ndarray,
    true_actions_rad: np.ndarray,
    *,
    num_episodes: int,
) -> dict[str, Any]:
    """Compute MAE, RMSE, P95, P99, Max, plus per-joint MAE in radians."""
    pred = np.asarray(pred_actions_rad, dtype=np.float64)
    true = np.asarray(true_actions_rad, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 2 or pred.shape[1] != 2 or pred.shape[0] == 0:
        raise ValueError(f"Invalid prediction/target arrays: {pred.shape} vs {true.shape}")

    err = pred - true
    abs_err = np.abs(err)
    flat_abs = abs_err.reshape(-1)
    return {
        "num_episodes": int(num_episodes),
        "num_frames": int(pred.shape[0]),
        "mae_rad": float(np.mean(abs_err)),
        "rmse_rad": float(np.sqrt(np.mean(np.square(err)))),
        "p95_abs_error_rad": float(np.percentile(flat_abs, 95)),
        "p99_abs_error_rad": float(np.percentile(flat_abs, 99)),
        "max_abs_error_rad": float(np.max(abs_err)),
        "shoulder_mae_rad": float(np.mean(abs_err[:, 0])),
        "elbow_mae_rad": float(np.mean(abs_err[:, 1])),
        "shoulder_max_abs_error_rad": float(np.max(abs_err[:, 0])),
        "elbow_max_abs_error_rad": float(np.max(abs_err[:, 1])),
    }


def _predict_windows(
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    windows: np.ndarray,
    *,
    device: str = "cpu",
) -> np.ndarray:
    norm_x = norm_stats.normalize_state_windows(windows)
    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(norm_x).to(device)).detach().cpu().numpy()
    return norm_stats.denormalize_actions(pred_norm)


def _eval_aggregated_group(
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    episodes: list[AggregatedEpisodeData],
    *,
    device: str = "cpu",
) -> dict[str, Any] | None:
    if not episodes:
        return None
    preds = [_predict_windows(model, norm_stats, ep.windows, device=device) for ep in episodes]
    trues = [ep.actions for ep in episodes]
    return compute_detailed_metrics(
        np.concatenate(preds, axis=0),
        np.concatenate(trues, axis=0),
        num_episodes=len(episodes),
    )


def _eval_trace_eval_group(
    model: TemporalBCMLP,
    norm_stats: NormalizationStats,
    episodes: list[EpisodeData],
    *,
    device: str = "cpu",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not episodes:
        return None, {}

    preds_all: list[np.ndarray] = []
    trues_all: list[np.ndarray] = []
    by_state: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "NORMAL": ([], []),
        "WARNING": ([], []),
        "CRITICAL": ([], []),
        "SAFE_HOLD": ([], []),
        "VALIDATING": ([], []),
    }

    for ep in episodes:
        wins = build_episode_temporal_windows(ep.states, window_size=WINDOW_SIZE)
        pred = _predict_windows(model, norm_stats, wins, device=device)
        true = ep.actions
        preds_all.append(pred)
        trues_all.append(true)

        for idx, (div_s, rec_s) in enumerate(zip(ep.divergence_states, ep.recovery_states)):
            # Separate supervisory states cleanly so NORMAL never mixes with WARNING / recovery.
            if rec_s == "SAFE_HOLD":
                bucket = "SAFE_HOLD"
            elif rec_s == "VALIDATING":
                bucket = "VALIDATING"
            elif div_s == "CRITICAL":
                bucket = "CRITICAL"
            elif div_s == "WARNING":
                bucket = "WARNING"
            else:
                bucket = "NORMAL"
            by_state[bucket][0].append(pred[idx : idx + 1])
            by_state[bucket][1].append(true[idx : idx + 1])

    agg = compute_detailed_metrics(
        np.concatenate(preds_all, axis=0),
        np.concatenate(trues_all, axis=0),
        num_episodes=len(episodes),
    )
    state_metrics: dict[str, Any] = {}
    for state_name, (plist, tlist) in by_state.items():
        if plist:
            state_metrics[state_name] = compute_detailed_metrics(
                np.concatenate(plist, axis=0),
                np.concatenate(tlist, axis=0),
                num_episodes=len(episodes),
            )
    return agg, state_metrics


def evaluate_both_models_offline(
    *,
    orig_checkpoint: str | Path = ORIG_CKPT,
    v2_checkpoint: str | Path = V2_CKPT,
    orig_traces_dir: str | Path = "traces",
    agg_traces_dir: str | Path = "traces_bc_agg",
    eval_traces_dir: str | Path = "traces_eval",
    output_json: str | Path | None = DEFAULT_EVAL_JSON,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Compare Original BC and DAgger BC v2 across identical validation and test slices."""
    orig_model, orig_stats, orig_meta = load_bc_checkpoint(orig_checkpoint, device=device)
    v2_model, v2_stats, v2_meta = load_bc_checkpoint(v2_checkpoint, device=device)

    orig_eps, _ = load_and_verify_original_episodes(orig_traces_dir)
    agg_eps, _ = load_and_verify_dagger_episodes(agg_traces_dir)
    splits = split_original_and_dagger_episodes(
        orig_eps, agg_eps, val_fraction=0.2, seed=seed, eval_traces_dir=eval_traces_dir
    )

    eval_eps = load_eval_trace_episodes(eval_traces_dir)
    gen_eps = [ep for ep in eval_eps if ep.category == "eval_generalization"]
    small_dist_eps = [ep for ep in eval_eps if ep.category == "eval_small_disturbance"]
    large_dist_eps = [ep for ep in eval_eps if ep.category == "eval_large_disturbance"]

    def _run_model_suite(model: TemporalBCMLP, stats: NormalizationStats) -> dict[str, Any]:
        orig_val_m = _eval_aggregated_group(model, stats, splits["orig_val"], device=device)
        agg_val_m = _eval_aggregated_group(model, stats, splits["agg_val"], device=device)
        comb_val_m = _eval_aggregated_group(
            model, stats, splits["orig_val"] + splits["agg_val"], device=device
        )
        gen_m, _ = _eval_trace_eval_group(model, stats, gen_eps, device=device)
        small_m, small_states = _eval_trace_eval_group(model, stats, small_dist_eps, device=device)
        large_m, large_states = _eval_trace_eval_group(model, stats, large_dist_eps, device=device)
        _, all_dist_states = _eval_trace_eval_group(
            model, stats, small_dist_eps + large_dist_eps, device=device
        )
        return {
            "val_original": orig_val_m,
            "val_dagger": agg_val_m,
            "val_combined": comb_val_m,
            "eval_generalization": gen_m,
            "eval_small_disturbance": {
                "overall": small_m,
                "by_supervisor_state": small_states,
            },
            "eval_large_disturbance": {
                "overall": large_m,
                "by_supervisor_state": large_states,
            },
            "eval_all_disturbances_by_state": all_dist_states,
        }

    report: dict[str, Any] = {
        "orig_checkpoint": str(orig_checkpoint),
        "v2_checkpoint": str(v2_checkpoint),
        "split_episode_indices": {
            "orig_val": [e.episode_index for e in splits["orig_val"]],
            "agg_val": [e.episode_index for e in splits["agg_val"]],
            "orig_ckpt_val_indices": orig_meta.get("val_episode_indices"),
            "v2_ckpt_val_indices": v2_meta.get("val_episode_indices"),
        },
        "original_bc": _run_model_suite(orig_model, orig_stats),
        "dagger_bc_v2": _run_model_suite(v2_model, v2_stats),
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Original BC and DAgger BC v2 offline.")
    parser.add_argument("--orig-checkpoint", type=Path, default=ORIG_CKPT)
    parser.add_argument("--v2-checkpoint", type=Path, default=V2_CKPT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_EVAL_JSON)
    args = parser.parse_args()

    res = evaluate_both_models_offline(
        orig_checkpoint=args.orig_checkpoint,
        v2_checkpoint=args.v2_checkpoint,
        output_json=args.output_json,
    )
    for label in ("val_original", "val_dagger", "val_combined", "eval_generalization"):
        o = res["original_bc"][label]
        v = res["dagger_bc_v2"][label]
        print(
            f"{label:20s} | Orig MAE={o['mae_rad']:.5f} P95={o['p95_abs_error_rad']:.5f} Max={o['max_abs_error_rad']:.5f} | "
            f"V2 MAE={v['mae_rad']:.5f} P95={v['p95_abs_error_rad']:.5f} Max={v['max_abs_error_rad']:.5f}"
        )


if __name__ == "__main__":
    main()
