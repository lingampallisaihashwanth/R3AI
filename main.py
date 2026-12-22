"""CLI entry point for R3AI simulation, divergence monitoring, and recovery."""

from __future__ import annotations

import argparse

from dataclasses import asdict

from r3ai.bc_controller import BCControlConfig
from r3ai.bc_v3_runtime import (
    DEFAULT_V3_C_CHECKPOINT_PATH,
    DEFAULT_V3_C_NORM_STATS_PATH,
    BCV3ControlConfig,
)
from r3ai.disturbance import DisturbanceConfig
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import classify_episode_category
from supervisor.divergence_monitor import DivergenceConfig
from supervisor.recovery_manager import RecoveryConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="R3AI: Two-joint robotic arm MuJoCo simulation with supervision and recovery.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run physics and monitoring without opening the viewer window.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Simulation duration in seconds (default: until window closes, or 5s if --headless).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run as fast as possible without real-time pacing.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress periodic telemetry prints.",
    )
    parser.add_argument(
        "--disturbance",
        action="store_true",
        help="Inject a controlled external torque disturbance to demonstrate divergence and recovery.",
    )
    parser.add_argument(
        "--disturbance-preset",
        choices=["small", "large"],
        default="large",
        help="Preset disturbance severity when --disturbance is enabled (default: large).",
    )
    parser.add_argument(
        "--disturbance-joint",
        choices=["shoulder", "elbow"],
        default="shoulder",
        help="Joint to disturb when --disturbance is enabled (default: shoulder).",
    )
    parser.add_argument(
        "--disturbance-start",
        type=float,
        default=1.0,
        help="Disturbance start time in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--disturbance-duration",
        type=float,
        default=1.2,
        help="Disturbance duration in seconds (default: 1.2).",
    )
    parser.add_argument(
        "--disturbance-torque",
        type=float,
        default=None,
        help="Override disturbance torque in Nm (overrides --disturbance-preset).",
    )
    parser.add_argument(
        "--warning-threshold",
        type=float,
        default=0.12,
        help="Divergence WARNING threshold in radians (default: 0.12).",
    )
    parser.add_argument(
        "--critical-threshold",
        type=float,
        default=0.32,
        help="Divergence CRITICAL threshold in radians (default: 0.32).",
    )
    parser.add_argument(
        "--consecutive-samples",
        type=int,
        default=5,
        help="Consecutive abnormal samples required before alerting (default: 5).",
    )
    parser.add_argument(
        "--divergence-log",
        type=str,
        default=None,
        help="Optional path to append timestamped divergence transition logs.",
    )
    parser.add_argument(
        "--no-recovery",
        action="store_true",
        help="Disable RecoveryManager SAFE_HOLD takeover (run passive divergence monitoring only).",
    )
    parser.add_argument(
        "--recovery-stable-samples",
        type=int,
        default=20,
        help="Consecutive stable samples required before leaving recovery (default: 20).",
    )
    parser.add_argument(
        "--recovery-hold-duration",
        type=float,
        default=0.50,
        help="Minimum SAFE_HOLD duration in seconds before returning to NORMAL (default: 0.50).",
    )
    parser.add_argument(
        "--recovery-log",
        type=str,
        default=None,
        help="Optional path to append timestamped recovery transition logs.",
    )
    parser.add_argument(
        "--latch-faults",
        action="store_true",
        help="Latch critical faults into FAULT_LATCHED requiring explicit reset (disabled by default).",
    )
    parser.add_argument(
        "--record-trace",
        action="store_true",
        help="Record synchronized 50 Hz state-action episode traces as JSONL under --trace-dir.",
    )
    parser.add_argument(
        "--trace-dir",
        type=str,
        default="traces",
        help="Directory to store recorded episode JSONL and metadata files (default: traces).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="track sinusoidal joint trajectory",
        help="Task description saved in episode trace metadata.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=None,
        help="Explicit episode index (default: auto-increment in --trace-dir).",
    )
    parser.add_argument(
        "--shadow-eval",
        action="store_true",
        help="Run trained BC MLP in read-only 50 Hz shadow mode without controlling actuators.",
    )
    parser.add_argument(
        "--shadow-checkpoint",
        type=str,
        default="artifacts/bc/bc_checkpoint.pt",
        help="Path to trained BC checkpoint for --shadow-eval.",
    )
    parser.add_argument(
        "--shadow-norm-stats",
        type=str,
        default="artifacts/bc/normalization_stats.json",
        help="Path to training normalization stats JSON for --shadow-eval.",
    )
    bc_group = parser.add_mutually_exclusive_group()
    bc_group.add_argument(
        "--bc-control",
        action="store_true",
        help=(
            "Enable supervised 9-D BC closed-loop policy control in MuJoCo simulation "
            "(disabled by default; RecoveryManager and SineWaveController remain primary/fallback)."
        ),
    )
    bc_group.add_argument(
        "--bc-v3-control",
        action="store_true",
        help=(
            "Enable supervised frozen Residual-Anchor BC v3-C control (11-D, 4-frame history) in MuJoCo simulation "
            "(disabled by default; preserves 0.06s warmup, slew/bounds/OOD gates, DivergenceMonitor & RecoveryManager)."
        ),
    )
    parser.add_argument(
        "--bc-v3-checkpoint",
        type=str,
        default=str(DEFAULT_V3_C_CHECKPOINT_PATH),
        help=(
            "Path to frozen BC v3-C checkpoint for --bc-v3-control "
            f"(default: {DEFAULT_V3_C_CHECKPOINT_PATH.as_posix()})."
        ),
    )
    parser.add_argument(
        "--bc-v3-norm-stats",
        type=str,
        default=str(DEFAULT_V3_C_NORM_STATS_PATH),
        help=(
            "Path to frozen BC v3-C normalization stats JSON for --bc-v3-control "
            f"(default: {DEFAULT_V3_C_NORM_STATS_PATH.as_posix()})."
        ),
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help=(
            "Launch the read-only 10 Hz dark monitoring dashboard alongside the MuJoCo simulation "
            "(disabled by default; never alters controls or supervision)."
        ),
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8765,
        help="Preferred TCP port on 127.0.0.1 for --dashboard (default: 8765; auto-fallbacks if busy).",
    )
    parser.add_argument(
        "--no-dashboard-browser",
        action="store_true",
        help="Start --dashboard server without automatically opening a browser tab.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    disturbance: DisturbanceConfig | None = None
    if args.disturbance:
        preset_torque = 20.0 if args.disturbance_preset == "small" else 48.0
        torque = args.disturbance_torque if args.disturbance_torque is not None else preset_torque
        disturbance = DisturbanceConfig(
            joint_name=args.disturbance_joint,
            start_time_s=args.disturbance_start,
            duration_s=args.disturbance_duration,
            torque_nm=torque,
        )

    divergence_config = DivergenceConfig(
        warning_threshold_rad=args.warning_threshold,
        critical_threshold_rad=args.critical_threshold,
        consecutive_warning_samples=args.consecutive_samples,
        consecutive_critical_samples=args.consecutive_samples,
        log_file=args.divergence_log,
    )

    recovery_config = RecoveryConfig(
        min_hold_duration_s=args.recovery_hold_duration,
        required_stable_samples=args.recovery_stable_samples,
        latch_critical_faults=args.latch_faults,
        log_file=args.recovery_log,
    )

    bc_control_config: BCControlConfig | None = None
    if args.bc_control:
        bc_control_config = BCControlConfig(
            checkpoint_path=args.shadow_checkpoint,
            norm_stats_path=args.shadow_norm_stats,
        )

    bc_v3_control_config: BCV3ControlConfig | None = None
    if args.bc_v3_control:
        bc_v3_control_config = BCV3ControlConfig(
            checkpoint_path=args.bc_v3_checkpoint,
            norm_stats_path=args.bc_v3_norm_stats,
        )

    config = SimulationConfig(
        show_viewer=not args.headless,
        duration_s=args.duration,
        realtime=not args.fast,
        verbose=not args.quiet,
        divergence_config=divergence_config,
        enable_recovery_manager=not args.no_recovery,
        recovery_config=recovery_config,
        disturbance=disturbance,
        episode_category=classify_episode_category(
            [asdict(disturbance)] if disturbance is not None else [],
            "nominal",
        ),
        enable_trace_recording=args.record_trace,
        trace_dir=args.trace_dir,
        task_description=args.task,
        episode_index=args.episode_index,
        enable_shadow_eval=args.shadow_eval,
        shadow_checkpoint_path=args.shadow_checkpoint,
        shadow_norm_stats_path=args.shadow_norm_stats,
        enable_bc_control=args.bc_control,
        bc_control_config=bc_control_config,
        enable_bc_v3_control=args.bc_v3_control,
        bc_v3_control_config=bc_v3_control_config,
        enable_dashboard=args.dashboard,
        dashboard_port=args.dashboard_port,
        dashboard_open_browser=not args.no_dashboard_browser,
    )
    run_simulation(config)


if __name__ == "__main__":
    main()
