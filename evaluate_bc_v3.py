"""Fair Step 7 offline comparison across Original BC, DAgger BC v2, and all V3 models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from r3ai.bc_v3_runtime import (
    PureNumpyV3Predictor,
    V3EpisodeData,
    split_11d_episodes,
    verify_and_build_11d_datasets,
)
from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    load_shadow_weights_and_stats,
)

DEFAULT_V3_OFFLINE_JSON = Path("artifacts/bc_v3/offline_comparison.json")


class _Pure9DPredictor:
    def __init__(self, ckpt_path: str | Path, stats_path: str | Path) -> None:
        weights, stats, _ = load_shadow_weights_and_stats(ckpt_path, stats_path)
        self._w1_t = np.ascontiguousarray(weights["net.0.weight"].T, dtype=np.float32)
        self._b1 = np.ascontiguousarray(weights["net.0.bias"], dtype=np.float32)
        self._w2_t = np.ascontiguousarray(weights["net.2.weight"].T, dtype=np.float32)
        self._b2 = np.ascontiguousarray(weights["net.2.bias"], dtype=np.float32)
        self._w3_t = np.ascontiguousarray(weights["net.4.weight"].T, dtype=np.float32)
        self._b3 = np.ascontiguousarray(weights["net.4.bias"], dtype=np.float32)
        self._stats = stats

    def predict(self, window_4x11: np.ndarray) -> np.ndarray:
        w9 = window_4x11[:, :9]
        norm_w = (w9 - self._stats.state_mean) / self._stats.state_std
        x = norm_w.reshape(36)
        h1 = np.maximum(0.0, x @ self._w1_t + self._b1)
        h2 = np.maximum(0.0, h1 @ self._w2_t + self._b2)
        out_n = h2 @ self._w3_t + self._b3
        return (out_n * self._stats.action_std + self._stats.action_mean).astype(np.float32)


def _evaluate_model_on_episodes(
    predictor: Any,
    episodes: list[V3EpisodeData],
    *,
    rev_eps: float = 0.005,
) -> dict[str, Any]:
    """Compute offline MAE, RMSE, action-delta MAE, reversal freq, P95/P99/Max action change."""
    if not episodes:
        return {}
    preds_all: list[np.ndarray] = []
    trues_all: list[np.ndarray] = []
    pred_deltas_all: list[np.ndarray] = []
    true_deltas_all: list[np.ndarray] = []
    reversals = 0
    rev_slots = 0

    for ep in episodes:
        ep_preds = np.stack([predictor.predict(w) for w in ep.windows], axis=0).astype(np.float64)
        ep_trues = ep.actions.astype(np.float64)
        preds_all.append(ep_preds)
        trues_all.append(ep_trues)

        if len(ep_preds) >= 2:
            dp = np.diff(ep_preds, axis=0)
            dt = np.diff(ep_trues, axis=0)
            pred_deltas_all.append(dp)
            true_deltas_all.append(dt)
            if len(dp) >= 2:
                for j in range(2):
                    p = dp[:-1, j]
                    c = dp[1:, j]
                    sig = (np.abs(p) > rev_eps) & (np.abs(c) > rev_eps)
                    reversals += int(np.sum(sig & ((p * c) < 0.0)))
                rev_slots += 2 * (len(dp) - 1)

    preds_cat = np.concatenate(preds_all, axis=0)
    trues_cat = np.concatenate(trues_all, axis=0)
    err = np.abs(preds_cat - trues_cat)

    dp_cat = np.concatenate(pred_deltas_all, axis=0)
    dt_cat = np.concatenate(true_deltas_all, axis=0)
    abs_dp = np.abs(dp_cat).reshape(-1)
    delta_err = np.abs(dp_cat - dt_cat)

    return {
        "episodes": len(episodes),
        "frames": int(len(preds_cat)),
        "action_mae_rad": float(np.mean(err)),
        "action_rmse_rad": float(np.sqrt(np.mean(np.square(preds_cat - trues_cat)))),
        "action_max_err_rad": float(np.max(err)),
        "action_delta_mae_rad": float(np.mean(delta_err)),
        "reversal_count": int(reversals),
        "reversal_frequency": float(reversals / max(1, rev_slots)),
        "mean_action_change_rad": float(np.mean(abs_dp)),
        "p95_action_change_rad": float(np.percentile(abs_dp, 95)),
        "p99_action_change_rad": float(np.percentile(abs_dp, 99)),
        "max_action_change_rad": float(np.max(abs_dp)),
    }


def evaluate_all_models_offline(
    *,
    v3_root: Path = Path("artifacts/bc_v3"),
    output_json: Path = DEFAULT_V3_OFFLINE_JSON,
    seed: int = 42,
) -> dict[str, Any]:
    built = verify_and_build_11d_datasets()
    eps = built["episodes"]
    splits = split_11d_episodes(
        eps["orig"], eps["agg"], val_fraction=0.2, seed=seed, eval_eps=eps["eval"]
    )
    gen_eps = [e for e in eps["eval"] if e.category == "eval_generalization"]
    small_d = [e for e in eps["eval"] if e.category == "eval_small_disturbance"]
    large_d = [e for e in eps["eval"] if e.category == "eval_large_disturbance"]

    models: dict[str, Any] = {
        "original_bc": _Pure9DPredictor(DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH),
        "dagger_bc_v2": _Pure9DPredictor(
            Path("artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt"),
            Path("artifacts/bc_dagger_v2/normalization_stats.json"),
        ),
    }
    for name in ("v3_a", "v3_b_lam005", "v3_b_lam010", "v3_b_lam020", "v3_c", "v3_conv"):
        ckpt = v3_root / name / "checkpoint.pt"
        stats = v3_root / name / "normalization_stats.json"
        if ckpt.exists():
            models[name] = PureNumpyV3Predictor(ckpt, stats)

    slices = {
        "val_original": splits["orig_val"],
        "val_dagger": splits["agg_val"],
        "val_combined": splits["orig_val"] + splits["agg_val"],
        "eval_generalization": gen_eps,
        "eval_small_disturbance": small_d,
        "eval_large_disturbance": large_d,
    }

    report: dict[str, Any] = {
        "verification": built["verification"],
        "teacher_reference": {
            s_name: _evaluate_model_on_episodes(
                type("_T", (), {"predict": staticmethod(lambda _w: np.zeros(2))}), s_eps
            )
            for s_name, s_eps in ()
        },
        "models": {},
    }
    # Record ground-truth teacher delta reference on each slice.
    for s_name, s_eps in slices.items():
        # Reuse evaluator on actual actions using a dummy exact wrapper over ep.actions? Simple helper:
        tr_d = np.concatenate([np.diff(e.actions, axis=0) for e in s_eps], axis=0)
        abs_tr = np.abs(tr_d).reshape(-1)
        rev = 0
        slots = 0
        for e in s_eps:
            if len(e.actions) >= 3:
                d = np.diff(e.actions, axis=0)
                for j in range(2):
                    sig = (np.abs(d[:-1, j]) > 0.005) & (np.abs(d[1:, j]) > 0.005)
                    rev += int(np.sum(sig & ((d[:-1, j] * d[1:, j]) < 0.0)))
                slots += 2 * (len(d) - 1)
        report["teacher_reference"][s_name] = {
            "mean_action_change_rad": float(np.mean(abs_tr)),
            "p95_action_change_rad": float(np.percentile(abs_tr, 95)),
            "p99_action_change_rad": float(np.percentile(abs_tr, 99)),
            "max_action_change_rad": float(np.max(abs_tr)),
            "reversal_frequency": float(rev / max(1, slots)),
        }

    for m_name, pred in models.items():
        report["models"][m_name] = {
            s_name: _evaluate_model_on_episodes(pred, s_eps) for s_name, s_eps in slices.items()
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline comparison of BC v1/v2 and V3 models.")
    parser.add_argument("--v3-root", type=Path, default=Path("artifacts/bc_v3"))
    parser.add_argument("--output-json", type=Path, default=DEFAULT_V3_OFFLINE_JSON)
    args = parser.parse_args()

    res = evaluate_all_models_offline(v3_root=args.v3_root, output_json=args.output_json)
    for slice_key in ("val_combined", "eval_generalization"):
        print(f"=== Offline Slice: {slice_key} ===")
        tref = res["teacher_reference"][slice_key]
        print(
            f"  {'teacher':14s} | p95_du={tref['p95_action_change_rad']:.5f} p99_du={tref['p99_action_change_rad']:.5f} "
            f"max_du={tref['max_action_change_rad']:.5f} rev={tref['reversal_frequency']:.5f}"
        )
        for m_name, m_slices in res["models"].items():
            s = m_slices[slice_key]
            print(
                f"  {m_name:14s} | mae={s['action_mae_rad']:.5f} rmse={s['action_rmse_rad']:.5f} "
                f"du_mae={s['action_delta_mae_rad']:.5f} p95_du={s['p95_action_change_rad']:.5f} "
                f"max_du={s['max_action_change_rad']:.5f} rev={s['reversal_frequency']:.5f}"
            )


if __name__ == "__main__":
    main()
