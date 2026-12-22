"""CLI entry point for R3AI Milestone 11.5: Safety State-Machine Hardening."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.safety_hardening import (
    DEFAULT_SAFETY_HARDENING_OUTPUT_DIR,
    run_safety_hardening_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone 11.5 safety state-machine hardening evaluation and generate reports.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SAFETY_HARDENING_OUTPUT_DIR,
        help="Directory to write safety hardening JSON, CSV, and Markdown reports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_safety_hardening_evaluation(output_dir=args.output_dir)
    s = res["summary"]
    print(f"=== Safety State-Machine Hardening Evaluation Complete ({s['scenarios_total']} scenarios) ===")
    print(
        f"Latches: {s['total_fault_latch_entries']} | Resets (Req/Rej/Acc): "
        f"{s['total_reset_requests']}/{s['total_reset_rejections']}/{s['total_reset_acceptances']} "
        f"| Override Violations: {s['total_override_violations']} | Bounds OK: {s['all_bounds_respected']}"
    )


if __name__ == "__main__":
    main()
