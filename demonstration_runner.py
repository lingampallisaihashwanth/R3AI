"""Reproducible demonstration scenario generator for R3AI (Milestone 7)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random

from r3ai.controller import SineWaveController
from r3ai.dataset_audit import DatasetAuditReport, audit_traces_dir
from r3ai.disturbance import DisturbanceConfig
from r3ai.simulation import SimulationConfig, run_simulation
from r3ai.trace_recorder import TraceEpisodeMetadata, TraceRecorder


@dataclass(frozen=True)
class DemonstrationSpec:
    """Fully specified, seed-reproducible simulation episode configuration."""

    seed: int
    category: str
    task_description: str
    duration_s: float
    initial_qpos: tuple[float, float]
    shoulder_center: float
    shoulder_amplitude: float
    shoulder_freq_hz: float
    shoulder_phase_rad: float
    elbow_center: float
    elbow_amplitude: float
    elbow_freq_hz: float
    elbow_phase_rad: float
    corrective_blend_duration_s: float = 0.0
    disturbance: DisturbanceConfig | None = None


@dataclass(frozen=True)
class DemonstrationRunResult:
    """Summary returned by `generate_demonstrations`."""

    train_episodes: list[TraceEpisodeMetadata]
    eval_episodes: list[TraceEpisodeMetadata]
    train_audit: DatasetAuditReport
    eval_audit: DatasetAuditReport


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def build_training_specs(
    *,
    base_seed: int = 1000,
    n_multi_start: int = 18,
    n_varied_trajectory: int = 18,
    n_corrective: int = 8,
) -> list[DemonstrationSpec]:
    """Build deterministic training demonstration specifications across three categories."""
    specs: list[DemonstrationSpec] = []

    # 1. Multi-start episodes: diverse initial joint angles, smooth matched trajectories.
    for i in range(n_multi_start):
        seed = base_seed + i
        rng = random.Random(seed)
        q_sh = rng.uniform(-1.55, 1.55)
        q_el = rng.uniform(-1.55, 1.55)
        amp_sh = rng.uniform(0.35, 0.70)
        amp_el = rng.uniform(0.35, 0.70)
        freq_sh = rng.uniform(0.28, 0.45)
        freq_el = rng.uniform(0.32, 0.55)
        phase_sh = rng.choice([-math.pi / 2.0, math.pi / 2.0])
        phase_el = rng.choice([-math.pi / 2.0, math.pi / 2.0])

        # Choose center so target_at(0) == (q_sh, q_el) while keeping |center| + amp <= 1.95.
        center_sh = _clamp(q_sh - amp_sh * math.sin(phase_sh), -1.95 + amp_sh, 1.95 - amp_sh)
        center_el = _clamp(q_el - amp_el * math.sin(phase_el), -1.95 + amp_el, 1.95 - amp_el)
        start_sh = center_sh + amp_sh * math.sin(phase_sh)
        start_el = center_el + amp_el * math.sin(phase_el)
        duration = round(rng.uniform(3.5, 5.5), 1)

        specs.append(
            DemonstrationSpec(
                seed=seed,
                category="multi_start",
                task_description="track trajectory from diverse initial pose",
                duration_s=duration,
                initial_qpos=(start_sh, start_el),
                shoulder_center=center_sh,
                shoulder_amplitude=amp_sh,
                shoulder_freq_hz=freq_sh,
                shoulder_phase_rad=phase_sh,
                elbow_center=center_el,
                elbow_amplitude=amp_el,
                elbow_freq_hz=freq_el,
                elbow_phase_rad=phase_el,
            )
        )

    # 2. Varied-trajectory episodes: diverse amplitudes, frequencies, phases, and durations.
    for i in range(n_varied_trajectory):
        seed = base_seed + 1000 + i
        rng = random.Random(seed)
        amp_sh = rng.uniform(0.35, 1.00)
        amp_el = rng.uniform(0.35, 1.00)
        center_sh = rng.uniform(-1.85 + amp_sh, 1.85 - amp_sh)
        center_el = rng.uniform(-1.85 + amp_el, 1.85 - amp_el)
        freq_sh = rng.uniform(0.20, 0.60)
        freq_el = rng.uniform(0.25, 0.70)
        phase_sh = rng.uniform(-math.pi, math.pi)
        phase_el = rng.uniform(-math.pi, math.pi)

        start_sh = _clamp(center_sh + amp_sh * math.sin(phase_sh), -2.0, 2.0)
        start_el = _clamp(center_el + amp_el * math.sin(phase_el), -2.0, 2.0)
        duration = round(rng.uniform(3.5, 6.0), 1)

        specs.append(
            DemonstrationSpec(
                seed=seed,
                category="varied_trajectory",
                task_description="track varied amplitude, frequency, and phase trajectory",
                duration_s=duration,
                initial_qpos=(start_sh, start_el),
                shoulder_center=center_sh,
                shoulder_amplitude=amp_sh,
                shoulder_freq_hz=freq_sh,
                shoulder_phase_rad=phase_sh,
                elbow_center=center_el,
                elbow_amplitude=amp_el,
                elbow_freq_hz=freq_el,
                elbow_phase_rad=phase_el,
            )
        )

    # 3. Corrective movement episodes: off-trajectory initial poses smoothly converging via blend.
    for i in range(n_corrective):
        seed = base_seed + 2000 + i
        rng = random.Random(seed)
        amp_sh = rng.uniform(0.45, 0.80)
        amp_el = rng.uniform(0.45, 0.80)
        center_sh = rng.uniform(-0.6, 0.6)
        center_el = rng.uniform(-0.8, 0.4)
        freq_sh = rng.uniform(0.25, 0.45)
        freq_el = rng.uniform(0.30, 0.55)
        phase_sh = rng.uniform(-math.pi / 2.0, math.pi / 2.0)
        phase_el = rng.uniform(-math.pi / 2.0, math.pi / 2.0)

        target0_sh = center_sh + amp_sh * math.sin(phase_sh)
        target0_el = center_el + amp_el * math.sin(phase_el)
        offset_sh = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.85)
        offset_el = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.85)

        start_sh = _clamp(target0_sh + offset_sh, -1.85, 1.85)
        start_el = _clamp(target0_el + offset_el, -1.85, 1.85)
        duration = round(rng.uniform(4.0, 5.0), 1)

        specs.append(
            DemonstrationSpec(
                seed=seed,
                category="corrective_movement",
                task_description="correct initial pose offset onto target trajectory",
                duration_s=duration,
                initial_qpos=(start_sh, start_el),
                shoulder_center=center_sh,
                shoulder_amplitude=amp_sh,
                shoulder_freq_hz=freq_sh,
                shoulder_phase_rad=phase_sh,
                elbow_center=center_el,
                elbow_amplitude=amp_el,
                elbow_freq_hz=freq_el,
                elbow_phase_rad=phase_el,
                corrective_blend_duration_s=1.2,
            )
        )

    return specs


def build_eval_specs(*, base_seed: int = 9000, n_eval: int = 8) -> list[DemonstrationSpec]:
    """Build reserved held-out evaluation scenarios (never mixed with training data)."""
    specs: list[DemonstrationSpec] = []

    for i in range(n_eval):
        seed = base_seed + i
        rng = random.Random(seed)
        amp_sh = rng.uniform(0.45, 0.85)
        amp_el = rng.uniform(0.45, 0.85)
        center_sh = rng.uniform(-0.7, 0.7)
        center_el = rng.uniform(-0.9, 0.5)
        freq_sh = rng.uniform(0.25, 0.55)
        freq_el = rng.uniform(0.30, 0.60)
        phase_sh = rng.uniform(-math.pi, math.pi)
        phase_el = rng.uniform(-math.pi, math.pi)

        target0_sh = center_sh + amp_sh * math.sin(phase_sh)
        target0_el = center_el + amp_el * math.sin(phase_el)

        if i < 4:
            category = "eval_generalization"
            task = "held-out trajectory generalization evaluation"
            blend = 0.8
            start_sh = _clamp(target0_sh + rng.uniform(-0.4, 0.4), -1.8, 1.8)
            start_el = _clamp(target0_el + rng.uniform(-0.4, 0.4), -1.8, 1.8)
            disturbance = None
            duration = 4.5
        elif i < 6:
            category = "eval_small_disturbance"
            task = "held-out small disturbance evaluation"
            blend = 0.0
            start_sh = _clamp(target0_sh, -1.8, 1.8)
            start_el = _clamp(target0_el, -1.8, 1.8)
            disturbance = DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.2,
                duration_s=1.0,
                torque_nm=20.0,
            )
            duration = 4.5
        else:
            category = "eval_large_disturbance"
            task = "held-out critical disturbance recovery evaluation"
            blend = 0.0
            start_sh = _clamp(target0_sh, -1.8, 1.8)
            start_el = _clamp(target0_el, -1.8, 1.8)
            disturbance = DisturbanceConfig(
                joint_name="shoulder",
                start_time_s=1.2,
                duration_s=1.0,
                torque_nm=48.0,
            )
            duration = 5.5

        specs.append(
            DemonstrationSpec(
                seed=seed,
                category=category,
                task_description=task,
                duration_s=duration,
                initial_qpos=(start_sh, start_el),
                shoulder_center=center_sh,
                shoulder_amplitude=amp_sh,
                shoulder_freq_hz=freq_sh,
                shoulder_phase_rad=phase_sh,
                elbow_center=center_el,
                elbow_amplitude=amp_el,
                elbow_freq_hz=freq_el,
                elbow_phase_rad=phase_el,
                corrective_blend_duration_s=blend,
                disturbance=disturbance,
            )
        )

    return specs


def _run_spec_list(
    specs: list[DemonstrationSpec],
    output_dir: Path,
    verbose: bool = False,
) -> list[TraceEpisodeMetadata]:
    recorder = TraceRecorder(output_dir=output_dir, recording_hz=50.0)
    recorded: list[TraceEpisodeMetadata] = []

    for spec in specs:
        controller = SineWaveController(
            shoulder_center=spec.shoulder_center,
            shoulder_amplitude=spec.shoulder_amplitude,
            shoulder_freq_hz=spec.shoulder_freq_hz,
            elbow_center=spec.elbow_center,
            elbow_amplitude=spec.elbow_amplitude,
            elbow_freq_hz=spec.elbow_freq_hz,
            enable_feedforward=True,
            shoulder_phase_rad=spec.shoulder_phase_rad,
            elbow_phase_rad=spec.elbow_phase_rad,
        )
        sim_cfg = SimulationConfig(
            show_viewer=False,
            duration_s=spec.duration_s,
            monitor_hz=50.0,
            recording_hz=50.0,
            realtime=False,
            verbose=False,
            enable_trace_recording=True,
            trace_dir=output_dir,
            task_description=spec.task_description,
            initial_qpos=spec.initial_qpos,
            corrective_blend_duration_s=spec.corrective_blend_duration_s,
            seed=spec.seed,
            episode_category=spec.category,
            disturbance=spec.disturbance,
        )
        run_simulation(sim_cfg, controller=controller, trace_recorder=recorder)
        meta = recorder.get_recorded_episodes()[-1]
        recorded.append(meta)
        if verbose:
            print(
                f"Recorded {output_dir / meta.trace_file} | "
                f"cat={meta.episode_category} | seed={meta.seed} | "
                f"frames={meta.num_frames} | reason={meta.episode_termination_reason}"
            )

    return recorded


def generate_demonstrations(
    *,
    train_dir: str | Path = "traces",
    eval_dir: str | Path = "traces_eval",
    n_multi_start: int = 18,
    n_varied_trajectory: int = 18,
    n_corrective: int = 8,
    n_eval: int = 8,
    base_seed: int = 1000,
    eval_seed: int = 9000,
    verbose: bool = True,
) -> DemonstrationRunResult:
    """Generate separate training and evaluation demonstrations, then audit both splits."""
    train_path = Path(train_dir)
    eval_path = Path(eval_dir)
    if train_path.resolve() == eval_path.resolve():
        raise ValueError("train_dir and eval_dir must be separate directories")

    train_specs = build_training_specs(
        base_seed=base_seed,
        n_multi_start=n_multi_start,
        n_varied_trajectory=n_varied_trajectory,
        n_corrective=n_corrective,
    )
    eval_specs = build_eval_specs(base_seed=eval_seed, n_eval=n_eval)

    train_episodes = _run_spec_list(train_specs, train_path, verbose=verbose)
    eval_episodes = _run_spec_list(eval_specs, eval_path, verbose=verbose)

    train_audit = audit_traces_dir(train_path)
    eval_audit = audit_traces_dir(eval_path)

    if verbose:
        print(
            f"Training audit ({train_path}): episodes={train_audit.num_episodes}, "
            f"frames={train_audit.total_frames}, integrity={train_audit.integrity_passed}, "
            f"readiness={train_audit.readiness_status}"
        )
        print(
            f"Evaluation audit ({eval_path}): episodes={eval_audit.num_episodes}, "
            f"frames={eval_audit.total_frames}, integrity={eval_audit.integrity_passed}"
        )

    return DemonstrationRunResult(
        train_episodes=train_episodes,
        eval_episodes=eval_episodes,
        train_audit=train_audit,
        eval_audit=eval_audit,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="R3AI Milestone 7: Generate reproducible demonstration and evaluation traces.",
    )
    parser.add_argument("--train-dir", type=str, default="traces")
    parser.add_argument("--eval-dir", type=str, default="traces_eval")
    parser.add_argument("--multi-start", type=int, default=18)
    parser.add_argument("--varied-trajectory", type=int, default=18)
    parser.add_argument("--corrective", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_demonstrations(
        train_dir=args.train_dir,
        eval_dir=args.eval_dir,
        n_multi_start=args.multi_start,
        n_varied_trajectory=args.varied_trajectory,
        n_corrective=args.corrective,
        n_eval=args.eval_episodes,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
