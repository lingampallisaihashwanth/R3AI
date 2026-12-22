"""Persistent JSONL trace recorder for synchronized MuJoCo state-action episodes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any, IO

try:
    from r3ai.robot import ACTUATOR_NAMES, JOINT_NAMES
except ModuleNotFoundError as _exc:  # pragma: no cover - .venv-lerobot has no mujoco
    if _exc.name != "mujoco":
        raise
    JOINT_NAMES = ("shoulder", "elbow")
    ACTUATOR_NAMES = ("shoulder_servo", "elbow_servo")

_EPISODE_PATTERN = re.compile(r"^episode_(\d+)\.jsonl$")


@dataclass(frozen=True)
class TraceFrame:
    """Single synchronized state-action frame captured immediately before mj_step."""

    episode_index: int
    frame_index: int
    sim_time: float
    joint_positions: list[float]
    joint_velocities: list[float]
    desired_joint_positions: list[float]
    end_effector_pos: list[float]
    applied_action: list[float]
    divergence_state: str
    recovery_state: str
    is_observation_fresh: bool

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class TraceEpisodeMetadata:
    """Metadata describing a recorded simulation episode."""

    episode_index: int
    task_description: str
    physics_frequency_hz: float
    recording_frequency_hz: float
    initial_joint_positions: list[float]
    controller_config: dict[str, Any]
    disturbance_config: list[dict[str, Any]]
    episode_termination_reason: str
    complete: bool
    num_frames: int
    duration_s: float
    joint_names: list[str]
    actuator_names: list[str]
    trace_file: str
    created_at_wall_time: str
    seed: int | None = None
    episode_category: str = "nominal"
    trajectory_parameters: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary representation."""
        return asdict(self)


def _validate_vector(name: str, values: list[float], expected_len: int) -> list[float]:
    if len(values) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(values)}")
    out = [float(v) for v in values]
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} contains non-finite values: {out}")
    return out


def classify_episode_category(
    disturbance_config: Sequence[dict[str, Any]] | None,
    requested_category: str | None = "nominal",
) -> str:
    """Resolve episode category so active disturbances are never mislabeled 'nominal'."""
    req = "" if requested_category is None else str(requested_category).strip()
    if req and req != "nominal":
        return req

    active = [
        d
        for d in (disturbance_config or [])
        if isinstance(d, dict) and abs(float(d.get("torque_nm", 0.0))) > 0.0
    ]
    if not active:
        return "nominal"
    if len(active) > 1:
        return "disturbance_multi"

    joint = str(active[0].get("joint_name", "")).strip().lower()
    mag = abs(float(active[0].get("torque_nm", 0.0)))
    severity = "small" if mag < 30.0 else "large"
    if joint in {"shoulder", "elbow"}:
        return f"disturbance_{joint}_{severity}"
    return f"disturbance_{severity}"


class TraceRecorder:
    """Streams synchronized simulation episode frames to JSONL + atomic metadata JSON."""

    def __init__(
        self,
        output_dir: str | Path = "traces",
        recording_hz: float = 50.0,
    ) -> None:
        if recording_hz <= 0.0:
            raise ValueError("recording_hz must be positive")
        self.output_dir = Path(output_dir)
        self.recording_hz = float(recording_hz)

        self._active_meta: TraceEpisodeMetadata | None = None
        self._active_file: IO[str] | None = None
        self._active_trace_path: Path | None = None
        self._active_meta_path: Path | None = None
        self._frame_count: int = 0
        self._first_sim_time: float | None = None
        self._last_sim_time: float | None = None
        self._finalized_episodes: list[TraceEpisodeMetadata] = []

    def __enter__(self) -> TraceRecorder:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._active_file is not None:
            reason = f"error:{exc_type.__name__}" if exc_type is not None else "incomplete"
            self.finalize_episode(termination_reason=reason, complete=False)

    @property
    def is_recording(self) -> bool:
        """Return True while an episode is actively open."""
        return self._active_file is not None

    def next_episode_index(self) -> int:
        """Return the next unused integer episode index in `output_dir`."""
        if not self.output_dir.exists():
            return 0
        max_idx = -1
        for entry in self.output_dir.iterdir():
            match = _EPISODE_PATTERN.match(entry.name)
            if match:
                max_idx = max(max_idx, int(match.group(1)))
        return max_idx + 1

    def start_episode(
        self,
        *,
        task_description: str,
        physics_frequency_hz: float,
        initial_joint_positions: list[float],
        controller_config: dict[str, Any],
        disturbance_config: list[dict[str, Any]],
        episode_index: int | None = None,
        seed: int | None = None,
        episode_category: str = "nominal",
        trajectory_parameters: dict[str, Any] | None = None,
    ) -> TraceEpisodeMetadata:
        """Open a new episode JSONL trace file and write initial in-progress metadata."""
        if self.is_recording:
            self.finalize_episode(termination_reason="interrupted_by_new_episode", complete=False)

        if physics_frequency_hz <= 0.0:
            raise ValueError("physics_frequency_hz must be positive")

        ratio = physics_frequency_hz / self.recording_hz
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"recording_frequency_hz ({self.recording_hz}) must evenly divide "
                f"physics_frequency_hz ({physics_frequency_hz})"
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        ep_idx = self.next_episode_index() if episode_index is None else int(episode_index)
        if ep_idx < 0:
            raise ValueError("episode_index must be >= 0")

        init_q = _validate_vector("initial_joint_positions", initial_joint_positions, len(JOINT_NAMES))
        trace_filename = f"episode_{ep_idx:04d}.jsonl"
        meta_filename = f"episode_{ep_idx:04d}.meta.json"
        trace_path = self.output_dir / trace_filename
        meta_path = self.output_dir / meta_filename

        resolved_category = classify_episode_category(disturbance_config, episode_category)
        meta = TraceEpisodeMetadata(
            episode_index=ep_idx,
            task_description=str(task_description),
            physics_frequency_hz=float(physics_frequency_hz),
            recording_frequency_hz=self.recording_hz,
            initial_joint_positions=init_q,
            controller_config=dict(controller_config),
            disturbance_config=[dict(d) for d in disturbance_config],
            episode_termination_reason="incomplete",
            complete=False,
            num_frames=0,
            duration_s=0.0,
            joint_names=list(JOINT_NAMES),
            actuator_names=list(ACTUATOR_NAMES),
            trace_file=trace_filename,
            created_at_wall_time=datetime.now().isoformat(timespec="milliseconds"),
            seed=seed,
            episode_category=resolved_category,
            trajectory_parameters=dict(trajectory_parameters) if trajectory_parameters is not None else {},
        )

        self._active_meta = meta
        self._active_trace_path = trace_path
        self._active_meta_path = meta_path
        self._frame_count = 0
        self._first_sim_time = None
        self._last_sim_time = None

        self._write_metadata_atomic(meta_path, meta)
        self._active_file = trace_path.open("w", encoding="utf-8")
        return meta

    def record_frame(
        self,
        *,
        sim_time: float,
        joint_positions: list[float],
        joint_velocities: list[float],
        desired_joint_positions: list[float],
        end_effector_pos: list[float],
        applied_action: list[float],
        divergence_state: str,
        recovery_state: str,
        is_observation_fresh: bool,
    ) -> TraceFrame:
        """Validate and flush a single frame to the active episode JSONL file."""
        if self._active_file is None or self._active_meta is None:
            raise RuntimeError("Cannot record_frame before start_episode()")

        sim_t = float(sim_time)
        if not math.isfinite(sim_t):
            raise ValueError(f"sim_time must be finite, got {sim_t}")
        if self._last_sim_time is not None and sim_t <= self._last_sim_time:
            raise ValueError(
                f"sim_time must be strictly increasing ({sim_t} <= {self._last_sim_time})"
            )

        frame = TraceFrame(
            episode_index=self._active_meta.episode_index,
            frame_index=self._frame_count,
            sim_time=sim_t,
            joint_positions=_validate_vector("joint_positions", joint_positions, 2),
            joint_velocities=_validate_vector("joint_velocities", joint_velocities, 2),
            desired_joint_positions=_validate_vector(
                "desired_joint_positions", desired_joint_positions, 2
            ),
            end_effector_pos=_validate_vector("end_effector_pos", end_effector_pos, 3),
            applied_action=_validate_vector("applied_action", applied_action, 2),
            divergence_state=str(divergence_state),
            recovery_state=str(recovery_state),
            is_observation_fresh=bool(is_observation_fresh),
        )

        self._active_file.write(json.dumps(frame.to_dict(), separators=(",", ":")) + "\n")
        self._active_file.flush()

        if self._first_sim_time is None:
            self._first_sim_time = sim_t
        self._last_sim_time = sim_t
        self._frame_count += 1
        return frame

    def finalize_episode(
        self,
        termination_reason: str = "completed",
        complete: bool = True,
    ) -> TraceEpisodeMetadata | None:
        """Close the active JSONL stream and atomically update episode metadata."""
        if self._active_meta is None or self._active_meta_path is None:
            return None

        if self._active_file is not None:
            try:
                self._active_file.flush()
            finally:
                self._active_file.close()
                self._active_file = None

        duration_s = (
            float(self._last_sim_time - self._first_sim_time)
            if self._first_sim_time is not None and self._last_sim_time is not None
            else 0.0
        )

        final_meta = TraceEpisodeMetadata(
            episode_index=self._active_meta.episode_index,
            task_description=self._active_meta.task_description,
            physics_frequency_hz=self._active_meta.physics_frequency_hz,
            recording_frequency_hz=self._active_meta.recording_frequency_hz,
            initial_joint_positions=list(self._active_meta.initial_joint_positions),
            controller_config=dict(self._active_meta.controller_config),
            disturbance_config=[dict(d) for d in self._active_meta.disturbance_config],
            episode_termination_reason=str(termination_reason),
            complete=bool(complete),
            num_frames=self._frame_count,
            duration_s=duration_s,
            joint_names=list(self._active_meta.joint_names),
            actuator_names=list(self._active_meta.actuator_names),
            trace_file=self._active_meta.trace_file,
            created_at_wall_time=self._active_meta.created_at_wall_time,
            seed=self._active_meta.seed,
            episode_category=self._active_meta.episode_category,
            trajectory_parameters=dict(self._active_meta.trajectory_parameters or {}),
        )
        self._write_metadata_atomic(self._active_meta_path, final_meta)
        self._finalized_episodes.append(final_meta)

        self._active_meta = None
        self._active_trace_path = None
        self._active_meta_path = None
        return final_meta

    def get_recorded_episodes(self) -> list[TraceEpisodeMetadata]:
        """Return metadata for all episodes finalized by this recorder instance."""
        return list(self._finalized_episodes)

    @staticmethod
    def _write_metadata_atomic(path: Path, metadata: TraceEpisodeMetadata) -> None:
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(metadata.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(path)


def load_trace_frames(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Load all JSONL frame objects from an episode trace file."""
    path = Path(jsonl_path)
    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                frames.append(json.loads(stripped))
    return frames


def load_trace_metadata(meta_path: str | Path) -> dict[str, Any]:
    """Load an episode metadata JSON file."""
    return json.loads(Path(meta_path).read_text(encoding="utf-8"))
