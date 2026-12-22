"""CLI entry point for R3AI Milestone 11: Sim-to-Real Readiness Assessment."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.sim_to_real_readiness import (
    DEFAULT_SIM_TO_REAL_OUTPUT_DIR,
    run_sim_to_real_assessment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone 11 Sim-to-Real Readiness Assessment & generate reports.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SIM_TO_REAL_OUTPUT_DIR,
        help="Directory to write readiness JSON, CSV, Markdown reports and roadmap.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_sim_to_real_assessment(output_dir=args.output_dir)
    s = res["summary"]
    print(f"=== Sim-to-Real Readiness Assessment Complete ({s['overall_status']}) ===")
    print(
        f"Score: {s['composite_score_out_of_5']}/5.0 | Pillars: {s['dimensions_ready']} READY, "
        f"{s['dimensions_partial']} PARTIAL, {s['dimensions_not_ready']} NOT_READY"
    )
    print(
        f"Fault Stress Scenarios: {s['stress_scenarios_run']} | Bounds OK: {s['stress_all_bounds_respected']} "
        f"| Risks: {s['risk_counts']}"
    )


if __name__ == "__main__":
    main()
