"""CLI runner for Milestone 11B BC v3-C Operating Envelope Qualification."""

from __future__ import annotations

import argparse
from pathlib import Path

from r3ai.bc_v3_qualification import V3_C_DIR
from r3ai.operating_envelope import DEFAULT_ENVELOPE_JSON, run_operating_envelope_qualification


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 11B Operating Envelope Qualification.")
    parser.add_argument("--v3-c-dir", type=Path, default=V3_C_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_ENVELOPE_JSON)
    args = parser.parse_args()

    res = run_operating_envelope_qualification(v3_c_dir=args.v3_c_dir, output_json=args.output_json)
    print(f"=== Milestone 11B Complete ({res['num_scenarios']} envelope scenarios) ===")
    print("Continuity:", res["continuity"])
    print("Post-run hash verified:", res["post_run_hash_verified"])
    print("Class counts:", res["summary"]["class_counts"])
    print("Safety totals:", res["summary"]["safety_totals"])
    print("\n=== Sweep Axis Summary ===")
    for ax, info in res["summary"]["by_sweep_axis"].items():
        print(
            f"  {ax:30s}: clean={info['supported_clean_values']} "
            f"lag={info['degraded_high_lag_values']} gated={info['gated_cases']}"
        )


if __name__ == "__main__":
    main()
