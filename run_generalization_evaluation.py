"""CLI entry point for R3AI Milestone 10: Generalization Testing."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.generalization_eval import (
    DEFAULT_GENERALIZATION_OUTPUT_DIR,
    run_generalization_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone 10 MuJoCo recovery generalization evaluation across 6 dimensions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_GENERALIZATION_OUTPUT_DIR,
        help="Directory to write generalization JSON, CSV, and Markdown reports.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-scenario progress output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_generalization_evaluation(
        output_dir=args.output_dir,
        verbose=not args.quiet,
    )
    s = result["summary"]
    print(f"=== Generalization Evaluation Complete ({s['episodes']} scenarios) ===")
    print(
        f"Critical: {s['critical_triggered']} | SAFE_HOLD episodes: {s['safe_hold_triggered']} "
        f"| Succeeded: {s['successful_recoveries']} | Failed: {s['failed_recoveries']} "
        f"| Expect Met: {s['expectation_met_count']}/{s['episodes']}"
    )
    print(
        f"False Alarm Episodes: {s['false_alarm_episodes']} "
        f"(W={s['total_false_alarm_warnings']}, C={s['total_false_alarm_criticals']}, H={s['total_false_alarm_safe_hold_entries']}) "
        f"| Bounds OK: {s['all_bounds_respected']} | Mislabeled nominal: {s['mislabeled_nominal_count']}"
    )


if __name__ == "__main__":
    main()
