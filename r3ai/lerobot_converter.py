"""Convert validated R3AI simulation JSONL traces to a local Hugging Face LeRobotDataset.

Schema & Controller Reference Notes (Milestone 8):
--------------------------------------------------
1. Observation state (`observation.state`, shape ``(9,)``, dtype ``float32``):
   - ``shoulder_position`` (rad)
   - ``elbow_position`` (rad)
   - ``shoulder_velocity`` (rad/s)
   - ``elbow_velocity`` (rad/s)
   - ``desired_shoulder_position`` (rad)
   - ``desired_elbow_position`` (rad)
   - ``end_effector_x``, ``end_effector_y``, ``end_effector_z`` (m, world frame)

2. Action (`action`, shape ``(2,)``, dtype ``float32``):
   - ``shoulder_actuator_ctrl`` (rad, ``shoulder_servo.ctrl[0]``)
   - ``elbow_actuator_ctrl`` (rad, ``elbow_servo.ctrl[0]``)

   In ``r3ai/robot.py``, both actuators are MuJoCo position servos
   (``set_to_position``) with ``ctrllimited=True`` and ``ctrlrange=[-2.25, +2.25]``
   radians, clipped in torque to ``forcerange=[-60, 60]`` N*m (shoulder, ``kp=120``)
   and ``[-40, 40]`` N*m (elbow, ``kp=80``). Labels use ``applied_action`` captured
   immediately before ``mj_step()`` after controller, disturbance, and recovery logic.

3. Reference Input & Representation Caveat:
   ``SineWaveController.apply()`` in ``r3ai/controller.py`` computes:
       ``ctrl_val = q_des + ((kv + damping) * qd_des + qfrc_bias) / kp``
   where ``q_des`` (``desired_joint_positions``) is present in ``observation.state``
   and ``qfrc_bias`` is a deterministic function of ``(q, qdot)`` (also in
   ``observation.state``), **except** ``qd_des`` (``target_velocity_at(sim_time)``)
   is NOT present in the 9-D ``observation.state`` nor recorded in JSONL traces.
   Accordingly:
   - Single-frame memoryless policies cannot observe ``qd_des`` directly, leaving a
     feedforward residual of ``(kv + damping) * qd_des / kp`` radians.
   - Sequence/chunked policies with >=2 observation steps can infer ``qd_des``
     approximately via finite differences of ``desired_joint_positions``.
   - Including ``desired_joint_positions`` makes this schema a
     reference-conditioned trajectory-tracking imitation dataset rather than a
     purely goal-conditioned policy input.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from r3ai.trace_recorder import load_trace_frames, load_trace_metadata

try:
    from r3ai.robot import JOINT_LIMIT_RAD
except ModuleNotFoundError as _exc:  # pragma: no cover - .venv-lerobot has no mujoco
    if _exc.name != "mujoco":
        raise
    JOINT_LIMIT_RAD = 2.25


DEFAULT_REPO_ID = "local/r3ai_two_joint_arm"
DEFAULT_ROBOT_TYPE = "r3ai_two_joint_arm"
DEFAULT_FPS = 50
TIMESTAMP_TOLERANCE_S = 1e-4

OBSERVATION_STATE_NAMES: list[str] = [
    "shoulder_position",
    "elbow_position",
    "shoulder_velocity",
    "elbow_velocity",
    "desired_shoulder_position",
    "desired_elbow_position",
    "end_effector_x",
    "end_effector_y",
    "end_effector_z",
]

ACTION_NAMES: list[str] = [
    "shoulder_actuator_ctrl",
    "elbow_actuator_ctrl",
]

LEROBOT_FEATURES: dict[str, dict[str, Any]] = {
    "observation.state": {
        "dtype": "float32",
        "shape": (len(OBSERVATION_STATE_NAMES),),
        "names": list(OBSERVATION_STATE_NAMES),
    },
    "action": {
        "dtype": "float32",
        "shape": (len(ACTION_NAMES),),
        "names": list(ACTION_NAMES),
    },
}


@dataclass(frozen=True)
class SourceEpisode:
    """Validated source trace episode loaded from JSONL + metadata."""

    episode_index: int
    task: str
    jsonl_path: Path
    meta_path: Path
    metadata: dict[str, Any]
    frames: list[dict[str, Any]]


@dataclass(frozen=True)
class ConversionResult:
    """Summary returned after converting R3AI traces into a LeRobotDataset."""

    repo_id: str
    output_dir: str
    source_dir: str
    lerobot_version: str
    fps: int
    use_videos: bool
    num_episodes: int
    num_frames: int
    tasks: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize conversion summary to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ValidationResult:
    """Summary returned after loading and validating a converted LeRobotDataset."""

    passed: bool
    lerobot_version: str
    codebase_version: str
    dataset_dir: str
    repo_id: str
    fps: int
    robot_type: str | None
    use_videos: bool
    num_episodes: int
    num_frames: int
    feature_schemas: dict[str, dict[str, Any]]
    tasks: list[str]
    nan_or_inf_count: int
    max_state_abs_diff: float
    max_action_abs_diff: float
    max_timestamp_abs_diff: float
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation summary to a JSON-friendly dictionary."""
        return asdict(self)


def _import_lerobot_dataset() -> tuple[Any, str]:
    """Import ``LeRobotDataset`` lazily so R3AI's core `.venv` stays decoupled."""
    try:
        import lerobot
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:  # pragma: no cover - hit only outside .venv-lerobot
        raise ImportError(
            "LeRobot is required for dataset conversion. Run this script inside `.venv-lerobot`."
        ) from exc
    return LeRobotDataset, str(getattr(lerobot, "__version__", "unknown"))


def _ensure_safe_training_source(traces_dir: Path, disallow_eval_dir: bool = True) -> None:
    """Guard against converting missing folders or held-out evaluation traces."""
    if not traces_dir.exists() or not traces_dir.is_dir():
        raise FileNotFoundError(f"Training trace directory does not exist: {traces_dir}")
    if disallow_eval_dir and "eval" in traces_dir.name.lower():
        raise ValueError(
            f"Refusing to convert evaluation directory '{traces_dir}' as training data."
        )


def extract_state_and_action(
    frame: dict[str, Any],
    *,
    action_limit_rad: float = JOINT_LIMIT_RAD,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack one JSONL trace frame into `(9,) float32` state and `(2,) float32` action."""
    q = frame.get("joint_positions")
    qd = frame.get("joint_velocities")
    q_des = frame.get("desired_joint_positions")
    ee = frame.get("end_effector_pos")
    act = frame.get("applied_action")

    expected_lengths = (
        ("joint_positions", q, 2),
        ("joint_velocities", qd, 2),
        ("desired_joint_positions", q_des, 2),
        ("end_effector_pos", ee, 3),
        ("applied_action", act, 2),
    )
    for field_name, value, expected_len in expected_lengths:
        if not isinstance(value, (list, tuple)) or len(value) != expected_len:
            raise ValueError(
                f"Field '{field_name}' expected length {expected_len}, got {value!r}."
            )

    state = np.array(
        [
            q[0],
            q[1],
            qd[0],
            qd[1],
            q_des[0],
            q_des[1],
            ee[0],
            ee[1],
            ee[2],
        ],
        dtype=np.float32,
    )
    action = np.array([act[0], act[1]], dtype=np.float32)

    if not np.all(np.isfinite(state)):
        raise ValueError("Non-finite value detected in observation.state.")
    if not np.all(np.isfinite(action)):
        raise ValueError("Non-finite value detected in action.")
    if np.any(np.abs(action) > float(action_limit_rad) + 1e-5):
        raise ValueError(
            f"Action {action.tolist()} exceeds actuator ctrl limit +/-{action_limit_rad} rad."
        )
    return state, action


def load_source_episodes(
    traces_dir: str | Path,
    *,
    expected_fps: int = DEFAULT_FPS,
    require_clean_frames: bool = True,
    disallow_eval_dir: bool = True,
) -> list[SourceEpisode]:
    """Load and verify all source JSONL + metadata episodes in deterministic order."""
    src = Path(traces_dir)
    _ensure_safe_training_source(src, disallow_eval_dir=disallow_eval_dir)

    jsonl_files = sorted(src.glob("episode_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No episode_*.jsonl trace files found in {src}")

    episodes: list[SourceEpisode] = []
    seen_indices: set[int] = set()
    dt = 1.0 / float(expected_fps)

    for jsonl_path in jsonl_files:
        meta_path = jsonl_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata file for trace: {meta_path}")

        metadata = load_trace_metadata(meta_path)
        if not metadata.get("complete", False):
            raise ValueError(f"Incomplete trace episode cannot be converted: {meta_path}")

        rec_hz = metadata.get("recording_frequency_hz")
        if rec_hz is None or abs(float(rec_hz) - float(expected_fps)) > 1e-6:
            raise ValueError(
                f"{meta_path}: expected recording_frequency_hz={expected_fps}, got {rec_hz}"
            )

        task = str(metadata.get("task_description", "")).strip()
        if not task:
            raise ValueError(f"{meta_path}: task_description must be non-empty.")

        ep_idx = int(metadata["episode_index"])
        if ep_idx in seen_indices:
            raise ValueError(f"Duplicate episode_index {ep_idx} in {src}")
        seen_indices.add(ep_idx)

        frames = load_trace_frames(jsonl_path)
        if not frames:
            raise ValueError(f"Trace episode contains zero frames: {jsonl_path}")

        num_frames_meta = metadata.get("num_frames")
        if num_frames_meta is not None and int(num_frames_meta) != len(frames):
            raise ValueError(
                f"{meta_path}: num_frames ({num_frames_meta}) != JSONL line count ({len(frames)})."
            )

        for expected_frame_idx, frame in enumerate(frames):
            if int(frame["episode_index"]) != ep_idx:
                raise ValueError(
                    f"{jsonl_path}: frame {expected_frame_idx} episode_index mismatch "
                    f"({frame['episode_index']} != {ep_idx})."
                )
            if int(frame["frame_index"]) != expected_frame_idx:
                raise ValueError(
                    f"{jsonl_path}: expected frame_index {expected_frame_idx}, "
                    f"got {frame['frame_index']}."
                )
            sim_time = float(frame["sim_time"])
            expected_time = expected_frame_idx * dt
            if abs(sim_time - expected_time) > TIMESTAMP_TOLERANCE_S:
                raise ValueError(
                    f"{jsonl_path}: frame {expected_frame_idx} sim_time {sim_time:.6f} "
                    f"diverges from 50 Hz schedule {expected_time:.6f}."
                )
            if not bool(frame.get("is_observation_fresh", False)):
                raise ValueError(
                    f"{jsonl_path}: frame {expected_frame_idx} has stale observation."
                )
            if require_clean_frames:
                if frame.get("divergence_state") != "NORMAL":
                    raise ValueError(
                        f"{jsonl_path}: frame {expected_frame_idx} divergence_state="
                        f"{frame.get('divergence_state')!r} != 'NORMAL'."
                    )
                if frame.get("recovery_state") != "NORMAL":
                    raise ValueError(
                        f"{jsonl_path}: frame {expected_frame_idx} recovery_state="
                        f"{frame.get('recovery_state')!r} != 'NORMAL'."
                    )
            # Validate vector shapes, finiteness, and actuator bounds upfront.
            extract_state_and_action(frame)

        episodes.append(
            SourceEpisode(
                episode_index=ep_idx,
                task=task,
                jsonl_path=jsonl_path,
                meta_path=meta_path,
                metadata=metadata,
                frames=frames,
            )
        )

    episodes.sort(key=lambda ep: ep.episode_index)
    expected_ep_indices = list(range(len(episodes)))
    actual_ep_indices = [ep.episode_index for ep in episodes]
    if actual_ep_indices != expected_ep_indices:
        raise ValueError(
            f"Episode indices must be contiguous 0..{len(episodes) - 1}, got {actual_ep_indices}."
        )
    return episodes


def convert_traces_to_lerobot(
    traces_dir: str | Path = "traces",
    output_dir: str | Path = "lerobot_dataset",
    *,
    repo_id: str = DEFAULT_REPO_ID,
    robot_type: str = DEFAULT_ROBOT_TYPE,
    fps: int = DEFAULT_FPS,
    overwrite: bool = False,
    require_clean_frames: bool = True,
    disallow_eval_dir: bool = True,
) -> ConversionResult:
    """Convert validated R3AI JSONL traces into a local LeRobotDataset (use_videos=False)."""
    LeRobotDataset, lerobot_version = _import_lerobot_dataset()

    src_dir = Path(traces_dir)
    dst_dir = Path(output_dir)

    if dst_dir.resolve() == src_dir.resolve():
        raise ValueError("Output dataset directory must differ from source traces directory.")

    episodes = load_source_episodes(
        src_dir,
        expected_fps=fps,
        require_clean_frames=require_clean_frames,
        disallow_eval_dir=disallow_eval_dir,
    )

    if dst_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output dataset directory already exists: {dst_dir}. "
                "Pass overwrite=True (or --overwrite) to replace it."
            )
        shutil.rmtree(dst_dir)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=int(fps),
        features=LEROBOT_FEATURES,
        root=dst_dir,
        robot_type=robot_type,
        use_videos=False,
        tolerance_s=TIMESTAMP_TOLERANCE_S,
    )

    total_frames = 0
    seen_tasks: dict[str, None] = {}
    errors: list[str] = []

    try:
        for ep in episodes:
            seen_tasks[ep.task] = None
            for frame in ep.frames:
                state, action = extract_state_and_action(frame)
                dataset.add_frame(
                    {
                        "observation.state": state,
                        "action": action,
                        "task": ep.task,
                    }
                )
                total_frames += 1
            dataset.save_episode()
    finally:
        dataset.finalize()

    return ConversionResult(
        repo_id=repo_id,
        output_dir=str(dst_dir),
        source_dir=str(src_dir),
        lerobot_version=lerobot_version,
        fps=int(fps),
        use_videos=False,
        num_episodes=len(episodes),
        num_frames=total_frames,
        tasks=list(seen_tasks.keys()),
        errors=errors,
    )


def _tensor_or_array_to_numpy(value: Any) -> np.ndarray:
    """Convert a PyTorch tensor or array-like item to a NumPy ndarray without copying when possible."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def validate_lerobot_dataset(
    traces_dir: str | Path,
    dataset_dir: str | Path,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    expected_fps: int = DEFAULT_FPS,
    disallow_eval_dir: bool = True,
) -> ValidationResult:
    """Load the converted LeRobotDataset from disk and verify parity against source JSONL traces."""
    LeRobotDataset, lerobot_version = _import_lerobot_dataset()

    src_dir = Path(traces_dir)
    dst_dir = Path(dataset_dir)
    episodes = load_source_episodes(
        src_dir,
        expected_fps=expected_fps,
        require_clean_frames=False,
        disallow_eval_dir=disallow_eval_dir,
    )

    dataset = LeRobotDataset(repo_id=repo_id, root=dst_dir, download_videos=False)
    errors: list[str] = []

    expected_total_frames = sum(len(ep.frames) for ep in episodes)
    if dataset.num_episodes != len(episodes):
        errors.append(
            f"Episode count mismatch: dataset has {dataset.num_episodes}, source has {len(episodes)}."
        )
    if dataset.num_frames != expected_total_frames or len(dataset) != expected_total_frames:
        errors.append(
            f"Frame count mismatch: dataset has {dataset.num_frames}/{len(dataset)}, "
            f"source has {expected_total_frames}."
        )
    if int(dataset.fps) != int(expected_fps):
        errors.append(f"FPS mismatch: dataset has {dataset.fps}, expected {expected_fps}.")

    info_features = dataset.meta.info.get("features", {})
    for feat_key, expected_spec in LEROBOT_FEATURES.items():
        actual_spec = info_features.get(feat_key)
        if actual_spec is None:
            errors.append(f"Missing feature '{feat_key}' in dataset.meta.info['features'].")
            continue
        if actual_spec.get("dtype") != expected_spec["dtype"]:
            errors.append(
                f"Feature '{feat_key}' dtype mismatch: {actual_spec.get('dtype')} != {expected_spec['dtype']}."
            )
        if tuple(actual_spec.get("shape", ())) != tuple(expected_spec["shape"]):
            errors.append(
                f"Feature '{feat_key}' shape mismatch: {actual_spec.get('shape')} != {list(expected_spec['shape'])}."
            )
        if list(actual_spec.get("names", [])) != list(expected_spec["names"]):
            errors.append(
                f"Feature '{feat_key}' names mismatch: {actual_spec.get('names')} != {expected_spec['names']}."
            )

    if len(dataset.meta.video_keys) > 0:
        errors.append(f"Expected no video keys (use_videos=False), got {dataset.meta.video_keys}.")

    # Verify episode boundary table in dataset.meta.episodes.
    ep_table = dataset.meta.episodes
    if ep_table is None or len(ep_table) != len(episodes):
        errors.append("dataset.meta.episodes table length does not match expected episode count.")
    else:
        running_offset = 0
        for idx, ep in enumerate(episodes):
            ep_row = ep_table[idx]
            ep_len = len(ep.frames)
            if int(ep_row["episode_index"]) != ep.episode_index:
                errors.append(
                    f"Episode metadata row {idx}: episode_index {ep_row['episode_index']} != {ep.episode_index}."
                )
            if int(ep_row["length"]) != ep_len:
                errors.append(
                    f"Episode {ep.episode_index}: length {ep_row['length']} != {ep_len}."
                )
            if int(ep_row["dataset_from_index"]) != running_offset or int(ep_row["dataset_to_index"]) != running_offset + ep_len:
                errors.append(
                    f"Episode {ep.episode_index}: boundary [{ep_row['dataset_from_index']}, {ep_row['dataset_to_index']}) "
                    f"!= [{running_offset}, {running_offset + ep_len})."
                )
            running_offset += ep_len

    # Verify task labels in metadata.
    expected_tasks = {ep.task for ep in episodes}
    actual_tasks = set(dataset.meta.tasks.index.tolist()) if dataset.meta.tasks is not None else set()
    if actual_tasks != expected_tasks:
        errors.append(f"Task set mismatch: dataset={sorted(actual_tasks)} vs source={sorted(expected_tasks)}.")

    # Exhaustively compare every frame in the loaded LeRobotDataset against the JSONL sources.
    nan_or_inf_count = 0
    max_state_abs_diff = 0.0
    max_action_abs_diff = 0.0
    max_timestamp_abs_diff = 0.0

    global_idx = 0
    for ep in episodes:
        for frame in ep.frames:
            if global_idx >= len(dataset):
                errors.append(f"Dataset truncated early before global index {global_idx}.")
                break
            sample = dataset[global_idx]
            expected_state, expected_action = extract_state_and_action(frame)

            obs_state = _tensor_or_array_to_numpy(sample["observation.state"])
            act_val = _tensor_or_array_to_numpy(sample["action"])

            if obs_state.shape != (9,) or act_val.shape != (2,):
                errors.append(
                    f"Sample {global_idx}: bad runtime tensor shapes {obs_state.shape}, {act_val.shape}."
                )
            if not np.all(np.isfinite(obs_state)) or not np.all(np.isfinite(act_val)):
                nan_or_inf_count += 1

            state_diff = float(np.max(np.abs(obs_state.astype(np.float32) - expected_state)))
            act_diff = float(np.max(np.abs(act_val.astype(np.float32) - expected_action)))
            max_state_abs_diff = max(max_state_abs_diff, state_diff)
            max_action_abs_diff = max(max_action_abs_diff, act_diff)

            if state_diff > 1e-6 or act_diff > 1e-6:
                errors.append(
                    f"Sample {global_idx} (ep {ep.episode_index}, frame {frame['frame_index']}): "
                    f"value mismatch state_diff={state_diff:.3e}, act_diff={act_diff:.3e}."
                )

            sample_ep_idx = int(_tensor_or_array_to_numpy(sample["episode_index"]).item())
            sample_frame_idx = int(_tensor_or_array_to_numpy(sample["frame_index"]).item())
            sample_ts = float(_tensor_or_array_to_numpy(sample["timestamp"]).item())
            sample_task = str(sample["task"])

            if sample_ep_idx != ep.episode_index:
                errors.append(f"Sample {global_idx}: episode_index {sample_ep_idx} != {ep.episode_index}.")
            if sample_frame_idx != int(frame["frame_index"]):
                errors.append(f"Sample {global_idx}: frame_index {sample_frame_idx} != {frame['frame_index']}.")
            ts_diff = abs(sample_ts - float(frame["sim_time"]))
            max_timestamp_abs_diff = max(max_timestamp_abs_diff, ts_diff)
            if ts_diff > TIMESTAMP_TOLERANCE_S:
                errors.append(
                    f"Sample {global_idx}: timestamp {sample_ts:.6f} diverges from sim_time {frame['sim_time']:.6f}."
                )
            if sample_task != ep.task:
                errors.append(f"Sample {global_idx}: task {sample_task!r} != {ep.task!r}.")

            global_idx += 1

    if nan_or_inf_count > 0:
        errors.append(f"Found {nan_or_inf_count} frames containing NaN or Inf.")

    feature_summary = {
        key: {
            "dtype": info_features[key].get("dtype"),
            "shape": list(info_features[key].get("shape", ())),
            "names": list(info_features[key].get("names", [])),
        }
        for key in LEROBOT_FEATURES
        if key in info_features
    }

    return ValidationResult(
        passed=len(errors) == 0,
        lerobot_version=lerobot_version,
        codebase_version=str(dataset.meta.info.get("codebase_version", "unknown")),
        dataset_dir=str(dst_dir),
        repo_id=repo_id,
        fps=int(dataset.fps),
        robot_type=dataset.meta.robot_type,
        use_videos=bool(len(dataset.meta.video_keys) > 0),
        num_episodes=int(dataset.num_episodes),
        num_frames=int(dataset.num_frames),
        feature_schemas=feature_summary,
        tasks=sorted(actual_tasks),
        nan_or_inf_count=nan_or_inf_count,
        max_state_abs_diff=max_state_abs_diff,
        max_action_abs_diff=max_action_abs_diff,
        max_timestamp_abs_diff=max_timestamp_abs_diff,
        errors=errors,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to convert `traces/` and validate the output `LeRobotDataset`."""
    parser = argparse.ArgumentParser(
        description="Convert validated R3AI JSONL traces into a local LeRobotDataset."
    )
    parser.add_argument("--traces-dir", default="traces", help="Source training traces folder.")
    parser.add_argument(
        "--output-dir", default="lerobot_dataset", help="Local LeRobotDataset target folder."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Local dataset repo_id.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output-dir.")
    parser.add_argument(
        "--skip-validate", action="store_true", help="Skip post-conversion dataset validation."
    )
    parser.add_argument(
        "--json", action="store_true", help="Print full JSON conversion and validation summary."
    )
    args = parser.parse_args(argv)

    conv = convert_traces_to_lerobot(
        traces_dir=args.traces_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        overwrite=args.overwrite,
    )
    val: ValidationResult | None = None
    if not args.skip_validate:
        val = validate_lerobot_dataset(
            traces_dir=args.traces_dir,
            dataset_dir=args.output_dir,
            repo_id=args.repo_id,
        )

    if args.json:
        import json

        payload: dict[str, Any] = {"conversion": conv.to_dict()}
        if val is not None:
            payload["validation"] = val.to_dict()
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Converted {conv.num_episodes} episodes / {conv.num_frames} frames "
            f"from {conv.source_dir} -> {conv.output_dir} (lerobot {conv.lerobot_version})."
        )
        if val is not None:
            print(
                f"Validation {'PASSED' if val.passed else 'FAILED'}: "
                f"episodes={val.num_episodes}, frames={val.num_frames}, "
                f"max_state_diff={val.max_state_abs_diff:.3e}, "
                f"max_action_diff={val.max_action_abs_diff:.3e}, "
                f"max_ts_diff={val.max_timestamp_abs_diff:.3e}, "
                f"nan_or_inf={val.nan_or_inf_count}"
            )

    if val is not None and not val.passed:
        for err in val.errors[:20]:
            print(f"ERROR: {err}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
