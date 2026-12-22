"""Run Milestone 10B DAgger demonstration collection and data-quality validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from r3ai.dagger_pipeline import (
    DEFAULT_DAGGER_DIR,
    collect_dagger_dataset,
    validate_dagger_dataset,
)
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH

DEFAULT_REPORT_JSON = Path("artifacts/bc/dagger_collection_report.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect and validate non-mutating DAgger traces under traces_bc_agg/."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DAGGER_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--norm-stats", type=Path, default=DEFAULT_NORM_STATS_PATH)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = parser.parse_args()

    collection_summary = collect_dagger_dataset(
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        norm_stats_path=args.norm_stats,
        clean=True,
    )
    validation_summary = validate_dagger_dataset(
        agg_dir=args.output_dir,
        orig_traces_dir="traces",
        norm_stats_path=args.norm_stats,
    )

    combined = {
        "collection": collection_summary,
        "validation": validation_summary,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

    exp = collection_summary["expert_verification"]
    val = validation_summary
    cmp_orig = val["comparison_vs_original_traces"]
    print(
        f"Expert check | verified={exp['verified']} | live_diff={exp['max_live_compute_vs_apply_diff']:.2e} | "
        f"scratch_diff={exp['max_scratch_state_vs_apply_diff']:.2e}"
    )
    print(
        f"Collected    | dir={args.output_dir} | eps={val['episodes']} | frames={val['total_frames']} | "
        f"duplicates=({val['duplicate_observation_states']},{val['duplicate_observation_windows']})"
    )
    print(
        f"Validation   | max_qdes_diff={val['max_desired_pos_diff_rad']:.2e} | "
        f"max_expert_fwd_diff={val['max_expert_vs_fresh_fwd_diff_rad']:.5f} rad | "
        f"bc_mae={val['bc_prediction_error']['mae_rad']:.5f} rad | "
        f"nn_z_mean={cmp_orig['agg_to_orig_nn_z_dist_mean']:.4f}"
    )


if __name__ == "__main__":
    main()
