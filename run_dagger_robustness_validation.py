"""Run Milestone 10D independent robustness, slew forensics, and extended validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.dagger_robustness import (
    DEFAULT_ROBUSTNESS_JSON,
    run_independent_robustness_validation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 10D independent validation suite.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_ROBUSTNESS_JSON)
    args = parser.parse_args()

    r = run_independent_robustness_validation(output_json=args.output_json)
    print("=== Disturbance-Free (14 Fresh Scenarios) ===")
    for k, lbl in (("controller", "Controller"), ("original_bc", "Orig BC"), ("dagger_bc_v2", "DAgger V2")):
        a = r["disturbance_free_14ep"][k]
        extra = ""
        if "bc_control" in a:
            bc = a["bc_control"]
            extra = f" | dur={bc['bc_control_duration_s']:.2f}s | fb={bc['fallback_count']} {bc['fallback_reasons']} | lat={bc['latency_mean_ms']:.4f}ms"
        print(
            f"{lbl:10s} | mae={a['joint_mae_rad']:.5f} | rmse={a['joint_rmse_rad']:.5f} | p95={a['joint_p95_rad']:.5f} | "
            f"p99={a['joint_p99_rad']:.5f} | max={a['joint_max_err_rad']:.5f} | ee_mae={a['ee_mae_m']*1000:.2f}mm | "
            f"warn={a['warning_events']} | crit={a['critical_steps']} | hold={a['safe_hold_entries']}{extra}"
        )

    print("=== All 20 Fresh Scenarios (Including Disturbances) ===")
    for k, lbl in (("controller", "Controller"), ("original_bc", "Orig BC"), ("dagger_bc_v2", "DAgger V2")):
        a = r["all_20ep"][k]
        print(
            f"{lbl:10s} | mae={a['joint_mae_rad']:.5f} | rmse={a['joint_rmse_rad']:.5f} | p95={a['joint_p95_rad']:.5f} | "
            f"p99={a['joint_p99_rad']:.5f} | max={a['joint_max_err_rad']:.5f} | ee_mae={a['ee_mae_m']*1000:.2f}mm | "
            f"warn={a['warning_events']} | crit={a['critical_steps']} | hold={a['safe_hold_entries']} (comp={a['recovery_completions']})"
        )

    ext = r["extended_duration_15s"]
    print(
        f"=== Extended 15s ===\n"
        f"Orig longest BC={ext['orig_longest_uninterrupted_bc_s']:.2f}s (mean fb={ext['orig_mean_first_fallback_s']:.2f}s) | "
        f"V2 longest BC={ext['v2_longest_uninterrupted_bc_s']:.2f}s (mean fb={ext['v2_mean_first_fallback_s']:.2f}s)"
    )
    print(
        f"=== Slew Investigation ===\n"
        f"M10C slew events={r['slew_investigation']['milestone_10c_slew_count']} | "
        f"M10D slew events={r['slew_investigation']['milestone_10d_slew_count']}"
    )
    print("Safety checks:", r["safety_verification"])


if __name__ == "__main__":
    main()
