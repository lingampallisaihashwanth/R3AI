"""CLI entry point for R3AI Milestone 12: Final End-to-End Research Demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.final_demo import DEFAULT_FINAL_DEMO_OUTPUT_DIR, run_final_demonstration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible end-to-end R3AI Milestone 12 research demonstration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FINAL_DEMO_OUTPUT_DIR,
        help="Directory to write synchronized traces, logs, diagrams, CSV/JSON metrics & research report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_final_demonstration(output_dir=args.output_dir)
    s = res["summary"]
    print(f"=== R3AI Milestone 12 Final Demonstration Complete ({s['num_frames']} frames, {s['duration_s']}s) ===")
    print(f"Recovery sequence: {' -> '.join(s['recovery_states_sequence'])}")
    print(
        f"Resets (Req/Rej/Acc): {s['reset_requests']}/{s['reset_rejections']}/{s['reset_acceptances']} "
        f"| Final: {s['final_recovery_state']} | Bounds OK: {s['bounds_respected']}"
    )


if __name__ == "__main__":
    main()
