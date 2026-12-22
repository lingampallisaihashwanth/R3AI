"""CLI entry point for R3AI Milestone 9: Robustness and Generalization Testing."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.robustness_eval import (
    DEFAULT_ROBUSTNESS_OUTPUT_DIR,
    run_robustness_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled MuJoCo disturbance robustness & generalization evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ROBUSTNESS_OUTPUT_DIR,
        help="Directory to store robustness JSON, CSV, Markdown reports and traces.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-scenario progress output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_robustness_evaluation(
        output_dir=args.output_dir,
        verbose=not args.quiet,
    )
    s = result["summary"]
    print(f"=== Robustness & Generalization Evaluation Complete ({s['episodes']} scenarios) ===")
    print(
        f"Critical: {s['critical_triggered']} | SAFE_HOLD episodes: {s['safe_hold_triggered']} "
        f"| Succeeded: {s['successful_recoveries']} | Failed: {s['failed_recoveries']} "
        f"| Warn-only: {s['warning_only_episodes']} | No-trigger: {s['no_trigger_episodes']}"
    )
    print(
        f"Bounds Respected: {s['all_bounds_respected']} | Mislabeled nominal: {s['mislabeled_nominal_count']} "
        f"| Errors/Warnings: {s['validation_error_count']}/{s['validation_warning_count']}"
    )


if __name__ == "__main__":
    main()
