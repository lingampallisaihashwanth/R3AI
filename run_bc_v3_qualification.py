"""CLI runner for Milestone 10G: BC v3-C Independent Qualification."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.bc_v3_qualification import (
    DEFAULT_QUAL_MANIFEST_JSON,
    DEFAULT_QUAL_RESULTS_JSON,
    V3_C_DIR,
    run_v3_c_qualification,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 10G BC v3-C Independent Qualification.")
    parser.add_argument("--v3-c-dir", type=Path, default=V3_C_DIR)
    parser.add_argument("--manifest-json", type=Path, default=DEFAULT_QUAL_MANIFEST_JSON)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_QUAL_RESULTS_JSON)
    args = parser.parse_args()

    res = run_v3_c_qualification(
        v3_c_dir=args.v3_c_dir,
        manifest_json=args.manifest_json,
        results_json=args.results_json,
    )
    print(f"=== Milestone 10G Qualification Complete ({res['num_scenarios']} scenarios) ===")
    print("Category counts:", res["category_counts"])
    print("Post-run hash verified:", res["post_run_hash_verified"])
    for arm in res["arms"]:
        all_s = arm["all_60_scenarios"]
        df = arm["disturbance_and_fault_free_45_scenarios"]
        lg = arm["long_duration_15s_5_scenarios"]
        up = arm["uptime_and_fallbacks"]
        bc_only = arm["segregated_by_writer"]["bc_policy"]
        print(
            f"\nARM={arm['arm']:20s} | All60 MAE={all_s['joint_mae_rad']:.5f} | "
            f"DF45 MAE={df['joint_mae_rad']:.5f} | 15s MAE={lg['joint_mae_rad']:.5f} | "
            f"BC Uptime={up['bc_post_warmup_uptime_pct']:.2f}% ({up['bc_duration_s']:.2f}s) | "
            f"Fallbacks={up['fallbacks_all']}"
        )
        if bc_only["frames"] > 0:
            du = bc_only["action_deltas"]
            print(
                f"  BC-ONLY ({bc_only['frames']} frames): MAE={bc_only['joint_mae_rad']:.5f} "
                f"RMSE={bc_only['joint_rmse_rad']:.5f} P95={bc_only['joint_p95_rad']:.5f} "
                f"P99={bc_only['joint_p99_rad']:.5f} Max={bc_only['joint_max_err_rad']:.5f} "
                f"EE={bc_only['ee_mae_m']*1000:.2f}mm | du_p95={du['p95_abs_du_rad']:.5f} "
                f"du_max={du['max_abs_du_rad']:.5f} rev={du['reversal_frequency']:.5f}"
            )
    print("\n=== Generalization Audit (v3_c) ===")
    for p in res["generalization_audit"]["probes"]:
        print(
            f"  {p['probe']:34s}: uptime={p['bc_uptime_pct']:6.2f}% "
            f"bc_mae={str(round(p['bc_only_joint_mae_rad'], 5)) if p['bc_only_joint_mae_rad'] is not None else 'None':8s} "
            f"fb={p['fallbacks']}"
        )


if __name__ == "__main__":
    main()
