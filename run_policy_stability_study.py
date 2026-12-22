"""Run Milestone 10E policy stability, oscillation, and shadow smoothing study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from r3ai.policy_stability import DEFAULT_STABILITY_JSON, run_policy_stability_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 10E stability investigation.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_STABILITY_JSON)
    args = parser.parse_args()

    res = run_policy_stability_study(output_json=args.output_json)
    s1 = res["step1_slew_oscillation_analysis"]
    s2 = res["step2_desired_velocity_verification"]
    s3 = res["step3_temporal_consistency"]
    s5 = res["step5_shadow_smoothing"]

    print("=== Step 1: 30 Slew Events ===")
    print(
        f"total={s1['total_slew_events']} (M10C={s1['m10c_count']}, M10D={s1['m10d_count']}) | "
        f"rev_vs_prev={s1['reversed_vs_prev_bc_step_count']} | opp_teacher={s1['opposite_teacher_direction_count']} | "
        f"bc_delta mean/max={s1['bc_delta_mean']}/{s1['bc_delta_max']} | "
        f"teacher_delta mean/max={s1['teacher_delta_mean']}/{s1['teacher_delta_max']} | "
        f"ratio={s1['ratio_bc_over_teacher_delta_mean']}x | "
        f"qd_jump mean/max={s1['intra_window_qd_jump_mean_rad_s']}/{s1['intra_window_qd_jump_max_rad_s']} rad/s | "
        f"smooth_qd_shift mean/max={s1['pred_shift_if_qd_smoothed_mean_rad']}/{s1['pred_shift_if_qd_smoothed_max_rad']} rad"
    )
    print("=== Step 2: Desired Velocity ===")
    print(json.dumps(s2))
    print("=== Step 3: Temporal Consistency ===")
    for k in ("teacher", "original_bc", "dagger_bc_v2"):
        print(f"  {k:12s}: {s3[k]}")
    print("  qd_spike_gain:", s3["qd_spike_amplification_gain"])
    print("=== Step 5: Shadow Smoothing Candidates ===")
    for k, v in s5["candidates"].items():
        print(f"  {k:18s}: mae={v['mae_rad']:.5f} rmse={v['rmse_rad']:.5f} max_err={v['max_err_rad']:.5f} mean_du={v['mean_abs_delta_rad']:.5f} p95_du={v['p95_abs_delta_rad']:.5f} max_du={v['max_abs_delta_rad']:.5f} rev_rate={v['reversal_rate_per_step']:.5f} >0.25={v['deltas_gt_0_25_count']}")


if __name__ == "__main__":
    main()
