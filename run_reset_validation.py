"""CLI entry point for R3AI FAULT_LATCHED Explicit-Reset Validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.reset_validation import (
    DEFAULT_RESET_VALIDATION_OUTPUT_DIR,
    run_reset_validation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run explicit-reset workflow verification for RecoveryState.FAULT_LATCHED.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESET_VALIDATION_OUTPUT_DIR,
        help="Directory to write reset validation JSON, CSV, and Markdown reports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_reset_validation(output_dir=args.output_dir)
    s = res["summary"]
    print(f"=== FAULT_LATCHED Reset Validation Complete ({s['checks_passed']}/{s['checks_total']} passed) ===")
    print(
        f"Resets -> Requested: {s['total_reset_requests']}, "
        f"Rejected: {s['total_reset_rejections']}, Accepted: {s['total_reset_acceptances']}"
    )


if __name__ == "__main__":
    main()
