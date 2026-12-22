"""CLI runner for Milestone 11A Multi-Task Reference Trajectory Generalization."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.bc_v3_qualification import V3_C_DIR
from r3ai.multi_task_generalization import (
    DEFAULT_MULTI_TASK_JSON,
    run_multi_task_generalization_study,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 11A Multi-Task Generalization study.")
    parser.add_argument("--v3-c-dir", type=Path, default=V3_C_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_MULTI_TASK_JSON)
    args = parser.parse_args()

    res = run_multi_task_generalization_study(v3_c_dir=args.v3_c_dir, output_json=args.output_json)
    print(f"=== Milestone 11A Complete ({res['num_scenarios']} multi-task scenarios) ===")
    print("Reference consistency verified:", res["reference_consistency"]["all_verified"])
    print("Post-run hash verified:", res["post_run_hash_verified"])

    sh = res["shadow_generalization"]
    print(f"\n=== Step 4 Shadow Results (gate={sh['shadow_gate_passed']}) ===")
    ov = sh["overall"]
    print(
        f"  OVERALL ({ov['frames']} frames): MAE={ov['action_mae_rad']:.5f} "
        f"RMSE={ov['action_rmse_rad']:.5f} P95={ov['action_p95_rad']:.5f} "
        f"P99={ov['action_p99_rad']:.5f} Max={ov['action_max_err_rad']:.5f} "
        f"du_MAE={ov['action_delta_mae_rad']:.5f} lat={ov['latency_mean_ms']:.4f}ms"
    )
    for fam, bv in sh["by_family"].items():
        print(
            f"  {fam:26s}: MAE={bv['action_mae_rad']:.5f} RMSE={bv['action_rmse_rad']:.5f} "
            f"P95={bv['action_p95_rad']:.5f} Max={bv['action_max_err_rad']:.5f} du_MAE={bv['action_delta_mae_rad']:.5f}"
        )

    print("\n=== Step 5 Closed-Loop Results ===")
    ref = res["closed_loop_reference"]
    bc = res["closed_loop_bc_v3_c"]
    print(f"  Reference Overall MAE={ref['overall_full_episode']['joint_mae_rad']:.5f} EE={ref['overall_full_episode']['ee_mae_m']*1000:.2f}mm")
    print(
        f"  BC v3-C   Overall MAE={bc['overall_full_episode']['joint_mae_rad']:.5f} "
        f"EE={bc['overall_full_episode']['ee_mae_m']*1000:.2f}mm | "
        f"Uptime={bc['uptime_and_fallbacks']['bc_post_warmup_uptime_pct']:.2f}% | "
        f"Fallbacks={bc['uptime_and_fallbacks']['fallbacks']} | Safety={bc['safety_checks']}"
    )
    for fam in res["families"]:
        rf = ref["by_family"][fam]["full_episode"]
        bf = bc["by_family"][fam]
        b_ep = bf["full_episode"]
        print(
            f"  {fam:26s}: Ref_MAE={rf['joint_mae_rad']:.5f} | "
            f"BC_FullMAE={b_ep['joint_mae_rad']:.5f} Max={b_ep['joint_max_err_rad']:.5f} "
            f"EE={b_ep['ee_mae_m']*1000:.2f}mm | Uptime={bf['bc_uptime_pct']:6.2f}% fb={bf['fallbacks']}"
        )

    pr = res["closed_loop_safety_probes"]
    print("\n=== Non-Sinusoidal Safety Probes ===")
    print("  Safety:", pr["safety_checks"], "| Completions:", pr["overall_full_episode"]["recovery_completions"])
    for ep in pr["per_episode"]:
        print(" ", ep)


if __name__ == "__main__":
    main()
