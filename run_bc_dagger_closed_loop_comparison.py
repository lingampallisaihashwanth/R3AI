"""3-way matched disturbance-free comparison: Controller vs Original BC vs DAgger BC v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from r3ai.bc_controller import BCControlConfig
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH
from run_bc_closed_loop_experiment import _aggregate_arm, _run_single_arm
from run_shadow_eval import build_shadow_scenarios

V2_CKPT = Path("artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt")
V2_STATS = Path("artifacts/bc_dagger_v2/normalization_stats.json")
DEFAULT_COMPARISON_JSON = Path("artifacts/bc_dagger_v2/closed_loop_comparison.json")


def _strip_private(ep: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(ep)
    cleaned.pop("_q_err_flat", None)
    cleaned.pop("_ee_err", None)
    if "bc" in cleaned:
        bc_copy = dict(cleaned["bc"])
        bc_copy.pop("latencies_ms", None)
        cleaned["bc"] = bc_copy
    return cleaned


def run_three_way_comparison(
    *,
    orig_checkpoint: Path = DEFAULT_CHECKPOINT_PATH,
    orig_stats: Path = DEFAULT_NORM_STATS_PATH,
    v2_checkpoint: Path = V2_CKPT,
    v2_stats: Path = V2_STATS,
    output_json: Path = DEFAULT_COMPARISON_JSON,
    max_input_abs_z: float = 4.0,
) -> dict[str, Any]:
    all_specs = build_shadow_scenarios("traces_eval")
    nominal_specs = [s for s in all_specs if not s.is_disturbance_scenario]

    orig_bc_cfg = BCControlConfig(
        checkpoint_path=orig_checkpoint,
        norm_stats_path=orig_stats,
        max_input_abs_z=max_input_abs_z,
    )
    v2_bc_cfg = BCControlConfig(
        checkpoint_path=v2_checkpoint,
        norm_stats_path=v2_stats,
        max_input_abs_z=max_input_abs_z,
    )

    baseline_eps: list[dict[str, Any]] = []
    orig_bc_eps: list[dict[str, Any]] = []
    v2_bc_eps: list[dict[str, Any]] = []

    for spec in nominal_specs:
        baseline_eps.append(_run_single_arm(spec, enable_bc=False, bc_config=None))
        orig_bc_eps.append(_run_single_arm(spec, enable_bc=True, bc_config=orig_bc_cfg))
        v2_bc_eps.append(_run_single_arm(spec, enable_bc=True, bc_config=v2_bc_cfg))

    baseline_agg = _aggregate_arm(baseline_eps, is_bc=False)
    orig_bc_agg = _aggregate_arm(orig_bc_eps, is_bc=True)
    v2_bc_agg = _aggregate_arm(v2_bc_eps, is_bc=True)

    b_clean = [_strip_private(e) for e in baseline_eps]
    o_clean = [_strip_private(e) for e in orig_bc_eps]
    v_clean = [_strip_private(e) for e in v2_bc_eps]

    report = {
        "experiment": "Milestone 10C Matched 3-Way Disturbance-Free Closed-Loop Comparison",
        "num_scenarios": len(nominal_specs),
        "bc_safety_config": {
            "window_size": v2_bc_cfg.window_size,
            "warmup_duration_s": v2_bc_cfg.warmup_duration_s,
            "warmup_frames": v2_bc_cfg.warmup_frames,
            "max_inference_latency_ms": v2_bc_cfg.max_inference_latency_ms,
            "max_input_abs_z": v2_bc_cfg.max_input_abs_z,
            "default_ctrl_limit_rad": v2_bc_cfg.default_ctrl_limit_rad,
            "max_slew_rad": v2_bc_cfg.max_slew_rad,
        },
        "baseline_controller": baseline_agg,
        "original_bc": orig_bc_agg,
        "dagger_bc_v2": v2_bc_agg,
        "per_episode": [
            {
                "episode_index": b["episode_index"],
                "category": b["category"],
                "duration_s": b["duration_s"],
                "baseline_joint_mae_rad": b["joint_mae_rad"],
                "orig_bc_joint_mae_rad": o["joint_mae_rad"],
                "v2_bc_joint_mae_rad": v["joint_mae_rad"],
                "baseline_joint_max_rad": b["joint_max_err_rad"],
                "orig_bc_joint_max_rad": o["joint_max_err_rad"],
                "v2_bc_joint_max_rad": v["joint_max_err_rad"],
                "baseline_ee_mae_m": b["ee_mae_m"],
                "orig_bc_ee_mae_m": o["ee_mae_m"],
                "v2_bc_ee_mae_m": v["ee_mae_m"],
                "orig_bc_steps": o["bc"]["bc_enabled_steps"],
                "v2_bc_steps": v["bc"]["bc_enabled_steps"],
                "orig_bc_fallbacks": o["bc"]["fallback_count"],
                "v2_bc_fallbacks": v["bc"]["fallback_count"],
                "orig_bc_fallback_reasons": [
                    ev["reason"] for ev in o["bc"]["events"] if ev["event_type"] == "FALLBACK"
                ],
                "v2_bc_fallback_reasons": [
                    ev["reason"] for ev in v["bc"]["events"] if ev["event_type"] == "FALLBACK"
                ],
                "orig_bc_fallback_time_s": next(
                    (ev["sim_time"] for ev in o["bc"]["events"] if ev["event_type"] == "FALLBACK"),
                    None,
                ),
                "v2_bc_fallback_time_s": next(
                    (ev["sim_time"] for ev in v["bc"]["events"] if ev["event_type"] == "FALLBACK"),
                    None,
                ),
            }
            for b, o, v in zip(b_clean, o_clean, v_clean)
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way closed-loop comparison.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_COMPARISON_JSON)
    parser.add_argument("--max-input-abs-z", type=float, default=4.0)
    args = parser.parse_args()

    r = run_three_way_comparison(
        output_json=args.output_json,
        max_input_abs_z=args.max_input_abs_z,
    )
    for key, label in (
        ("baseline_controller", "Controller"),
        ("original_bc", "Original BC"),
        ("dagger_bc_v2", "DAgger BC v2"),
    ):
        a = r[key]
        bc_info = ""
        if "bc_control" in a:
            bc = a["bc_control"]
            bc_info = (
                f" | bc_steps={bc['bc_enabled_steps']} | fallbacks={bc['fallback_count']} | "
                f"lat_mean={bc['latency_mean_ms']:.4f}ms"
            )
        print(
            f"{label:13s} | joint_mae={a['joint_mae_rad']:.5f} | joint_rmse={a['joint_rmse_rad']:.5f} | "
            f"joint_max={a['joint_max_err_rad']:.5f} | ee_mae={a['ee_mae_m']*1000:.2f}mm | "
            f"warn_ev={a['total_divergence_events']} | crit={a['total_critical_steps']} | "
            f"safe_hold={a['total_recovery_entries']}{bc_info}"
        )


if __name__ == "__main__":
    main()
