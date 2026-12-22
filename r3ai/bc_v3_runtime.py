"""Pure-NumPy 11-D dataset builder, verifier, checkpoint loader, and supervised V3 runtime."""

from __future__ import annotations

import collections
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
import io
import json
import logging
import math
from pathlib import Path
import statistics
import time
from typing import Any
import zipfile

import numpy as np

from r3ai.shadow_policy import _RestrictedTorchUnpickler
from r3ai.trace_recorder import load_trace_frames, load_trace_metadata

try:
    import mujoco
    from r3ai.controller import SineWaveController
    from r3ai.robot import ACTUATOR_NAMES, JOINT_LIMIT_RAD, JOINT_NAMES
    from supervisor.divergence_monitor import DivergenceState
    from supervisor.recovery_manager import RecoveryState
except ModuleNotFoundError as _exc:  # pragma: no cover - .venv-lerobot has no mujoco
    if _exc.name != "mujoco":
        raise
    mujoco = None  # type: ignore[assignment]
    SineWaveController = None  # type: ignore[misc, assignment]
    DivergenceState = Any  # type: ignore[misc, assignment]
    RecoveryState = Any  # type: ignore[misc, assignment]
    JOINT_LIMIT_RAD = 2.25
    JOINT_NAMES = ("shoulder", "elbow")
    ACTUATOR_NAMES = ("shoulder_servo", "elbow_servo")

V3_WINDOW_SIZE = 4
V3_STATE_DIM = 11
V3_ACTION_DIM = 2
V3_MIN_STD_EPS = 1e-6
DEFAULT_V3_C_CHECKPOINT_PATH = Path("artifacts/bc_v3/v3_c/checkpoint.pt")
DEFAULT_V3_C_NORM_STATS_PATH = Path("artifacts/bc_v3/v3_c/normalization_stats.json")

# Exact Step 1 ordered 11-D observation feature schema.
V3_SCHEMA_NAMES = (
    "q_shoulder",
    "q_elbow",
    "qd_shoulder",
    "qd_elbow",
    "qdes_shoulder",
    "qdes_elbow",
    "ee_x",
    "ee_y",
    "ee_z",
    "qd_des_shoulder",
    "qd_des_elbow",
)

logger = logging.getLogger("r3ai.bc_v3")


def reference_target_and_velocity(
    controller_cfg: dict[str, Any],
    initial_qpos: Sequence[float] | None,
    sim_time: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Evaluate exact analytical (q_des, qd_des) matching SineWaveController without mujoco."""
    sc = float(controller_cfg["shoulder_center"])
    sa = float(controller_cfg["shoulder_amplitude"])
    sf = float(controller_cfg["shoulder_freq_hz"])
    sp = float(controller_cfg.get("shoulder_phase_rad", 0.0))
    ec = float(controller_cfg["elbow_center"])
    ea = float(controller_cfg["elbow_amplitude"])
    ef = float(controller_cfg["elbow_freq_hz"])
    ep = float(controller_cfg.get("elbow_phase_rad", 0.0))

    w_sh = 2.0 * math.pi * sf
    w_el = 2.0 * math.pi * ef
    arg_sh = w_sh * float(sim_time) + sp
    arg_el = w_el * float(sim_time) + ep

    raw_pos_sh = sc + sa * math.sin(arg_sh)
    raw_pos_el = ec + ea * math.sin(arg_el)
    vel_sh = sa * w_sh * math.cos(arg_sh)
    vel_el = ea * w_el * math.cos(arg_el)

    pos_sh, pos_el = raw_pos_sh, raw_pos_el
    blend_s = float(controller_cfg.get("corrective_blend_duration_s", 0.0))
    if blend_s > 0.0 and initial_qpos is not None and 0.0 <= float(sim_time) < blend_s:
        b_sh = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, float(initial_qpos[0])))
        b_el = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, float(initial_qpos[1])))
        phase = math.pi * (float(sim_time) / blend_s)
        alpha = 0.5 * (1.0 - math.cos(phase))
        alpha_dot = 0.5 * (math.pi / blend_s) * math.sin(phase)
        vel_sh = alpha_dot * (raw_pos_sh - b_sh) + alpha * vel_sh
        vel_el = alpha_dot * (raw_pos_el - b_el) + alpha * vel_el
        pos_sh = b_sh + alpha * (raw_pos_sh - b_sh)
        pos_el = b_el + alpha * (raw_pos_el - b_el)

    pos_sh = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, pos_sh))
    pos_el = max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, pos_el))
    return (pos_sh, pos_el), (vel_sh, vel_el)


@dataclass(frozen=True)
class V3NormalizationStats:
    """Mean/std stats fit strictly on 11-D training split arrays."""

    state_mean: list[float]
    state_std: list[float]
    action_mean: list[float]
    action_std: list[float]

    def __post_init__(self) -> None:
        if len(self.state_mean) != V3_STATE_DIM or len(self.state_std) != V3_STATE_DIM:
            raise ValueError(f"Expected {V3_STATE_DIM}-D state stats.")
        if len(self.action_mean) != V3_ACTION_DIM or len(self.action_std) != V3_ACTION_DIM:
            raise ValueError(f"Expected {V3_ACTION_DIM}-D action stats.")

    @classmethod
    def from_training_arrays(
        cls,
        train_states: np.ndarray,
        train_actions: np.ndarray,
        *,
        min_std: float = V3_MIN_STD_EPS,
    ) -> "V3NormalizationStats":
        states = np.asarray(train_states, dtype=np.float64)
        actions = np.asarray(train_actions, dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != V3_STATE_DIM:
            raise ValueError(f"Expected (N, {V3_STATE_DIM}) states, got {states.shape}.")
        if actions.ndim != 2 or actions.shape[1] != V3_ACTION_DIM:
            raise ValueError(f"Expected (N, {V3_ACTION_DIM}) actions, got {actions.shape}.")
        s_mean = states.mean(axis=0)
        s_std = np.where(states.std(axis=0) < min_std, 1.0, states.std(axis=0))
        a_mean = actions.mean(axis=0)
        a_std = np.where(actions.std(axis=0) < min_std, 1.0, actions.std(axis=0))
        return cls(
            state_mean=s_mean.astype(np.float32).tolist(),
            state_std=s_std.astype(np.float32).tolist(),
            action_mean=a_mean.astype(np.float32).tolist(),
            action_std=a_std.astype(np.float32).tolist(),
        )

    def normalize_windows(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float32)
        mean = np.asarray(self.state_mean, dtype=np.float32)
        std = np.asarray(self.state_std, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] == V3_STATE_DIM:
            return ((arr - mean.reshape(1, 1, V3_STATE_DIM)) / std.reshape(1, 1, V3_STATE_DIM)).astype(np.float32)
        if arr.ndim == 2 and arr.shape[1] == V3_WINDOW_SIZE * V3_STATE_DIM:
            r = arr.reshape(arr.shape[0], V3_WINDOW_SIZE, V3_STATE_DIM)
            normed = (r - mean.reshape(1, 1, V3_STATE_DIM)) / std.reshape(1, 1, V3_STATE_DIM)
            return normed.reshape(arr.shape[0], -1).astype(np.float32)
        raise ValueError(f"Unsupported window shape: {arr.shape}")

    def normalize_actions(self, actions: np.ndarray) -> np.ndarray:
        arr = np.asarray(actions, dtype=np.float32)
        return ((arr - np.asarray(self.action_mean, dtype=np.float32)) / np.asarray(self.action_std, dtype=np.float32)).astype(np.float32)

    def denormalize_actions(self, norm_actions: np.ndarray) -> np.ndarray:
        arr = np.asarray(norm_actions, dtype=np.float32)
        return (arr * np.asarray(self.action_std, dtype=np.float32) + np.asarray(self.action_mean, dtype=np.float32)).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return asdict(self)


@dataclass(frozen=True)
class V3EpisodeData:
    """Verified 11-D episode holding `(T, 4, 11)` causal windows and teacher labels."""

    source: str  # "original" | "dagger" | "eval"
    episode_index: int
    episode_key: str
    category: str
    task: str
    states: np.ndarray  # (T, 11) float32
    windows: np.ndarray  # (T, 4, 11) float32
    actions: np.ndarray  # (T, 2) float32
    timestamps: np.ndarray  # (T,) float64
    frame_indices: np.ndarray  # (T,) int64
    divergence_states: tuple[str, ...]
    recovery_states: tuple[str, ...]
    has_disturbance: bool = False
    seed: int | None = None


def build_11d_left_replicated_windows(states_11d: np.ndarray) -> np.ndarray:
    """Build within-episode `(T, 4, 11)` causal windows using left-edge replication."""
    arr = np.asarray(states_11d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != V3_STATE_DIM or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (T, {V3_STATE_DIM}) array, got {arr.shape}.")
    num_t = arr.shape[0]
    wins = np.empty((num_t, V3_WINDOW_SIZE, V3_STATE_DIM), dtype=np.float32)
    for t in range(num_t):
        idxs = [max(0, t - (V3_WINDOW_SIZE - 1 - k)) for k in range(V3_WINDOW_SIZE)]
        wins[t] = arr[idxs]
    return wins


def _load_one_verified_episode(
    jsonl_path: Path,
    meta_path: Path,
    *,
    source: str,
) -> tuple[V3EpisodeData, float, float]:
    """Load one trace episode, reconstruct exact `qd_des`, and verify `q_des` match."""
    meta = load_trace_metadata(meta_path)
    frames = load_trace_frames(jsonl_path)
    if not frames:
        raise ValueError(f"Empty JSONL file: {jsonl_path}")

    ep_idx = int(meta["episode_index"])
    cat = str(meta.get("episode_category", "nominal"))
    task = str(meta.get("task_description", ""))
    ctrl_cfg = meta["controller_config"]
    init_q = meta.get("initial_joint_positions")
    has_dist = len(meta.get("disturbance_config", [])) > 0

    # When mujoco is available, cross-verify reference_target_and_velocity against SineWaveController.
    sw_ctrl = None
    if SineWaveController is not None:
        sw_ctrl = SineWaveController(
            shoulder_center=float(ctrl_cfg["shoulder_center"]),
            shoulder_amplitude=float(ctrl_cfg["shoulder_amplitude"]),
            shoulder_freq_hz=float(ctrl_cfg["shoulder_freq_hz"]),
            shoulder_phase_rad=float(ctrl_cfg.get("shoulder_phase_rad", 0.0)),
            elbow_center=float(ctrl_cfg["elbow_center"]),
            elbow_amplitude=float(ctrl_cfg["elbow_amplitude"]),
            elbow_freq_hz=float(ctrl_cfg["elbow_freq_hz"]),
            elbow_phase_rad=float(ctrl_cfg.get("elbow_phase_rad", 0.0)),
            enable_feedforward=bool(ctrl_cfg.get("enable_feedforward", True)),
        )
        bs = float(ctrl_cfg.get("corrective_blend_duration_s", 0.0))
        if bs > 0.0 and init_q is not None:
            sw_ctrl.begin_blend_from(
                {"shoulder": float(init_q[0]), "elbow": float(init_q[1])},
                sim_time=0.0,
                blend_duration_s=bs,
            )

    states: list[np.ndarray] = []
    windows: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    timestamps: list[float] = []
    frame_indices: list[int] = []
    div_states: list[str] = []
    rec_states: list[str] = []

    max_qdes_err = 0.0
    max_sw_parity_err = 0.0
    ever_non_normal_recovery = False

    for expected_idx, fr in enumerate(frames):
        if int(fr["frame_index"]) != expected_idx:
            raise ValueError(f"{jsonl_path}: non-chronological frame_index at {expected_idx}")
        sim_t = float(fr["sim_time"])
        q_des_rec, qd_des_rec = reference_target_and_velocity(ctrl_cfg, init_q, sim_t)

        if sw_ctrl is not None:
            sw_pos = sw_ctrl.target_at(sim_t)
            sw_vel = sw_ctrl.target_velocity_at(sim_t)
            p_err = max(
                abs(q_des_rec[0] - sw_pos.shoulder_rad),
                abs(q_des_rec[1] - sw_pos.elbow_rad),
                abs(qd_des_rec[0] - sw_vel.shoulder_rad),
                abs(qd_des_rec[1] - sw_vel.elbow_rad),
            )
            max_sw_parity_err = max(max_sw_parity_err, p_err)
            if p_err > 1e-12:
                raise RuntimeError(f"Trajectory oracle mismatch vs SineWaveController: {p_err}")

        div_s = str(fr.get("divergence_state", "NORMAL"))
        rec_s = str(fr.get("recovery_state", "NORMAL"))

        if source == "dagger":
            obs9 = np.asarray(fr["observation_state"], dtype=np.float32)
            win9 = np.asarray(fr["observation_window"], dtype=np.float32)
            act = np.asarray(fr["expert_action"], dtype=np.float32)
            if obs9.shape != (9,) or win9.shape != (4, 9) or act.shape != (2,):
                raise ValueError(f"{jsonl_path}: bad shapes in DAgger frame {expected_idx}")

            qdes_err = max(
                abs(float(obs9[4]) - q_des_rec[0]),
                abs(float(obs9[5]) - q_des_rec[1]),
            )
            max_qdes_err = max(max_qdes_err, qdes_err)
            if qdes_err > 1e-5:
                raise ValueError(f"{jsonl_path}: desired_joint_positions mismatch {qdes_err}")

            state_11 = np.concatenate(
                [obs9, np.asarray(qd_des_rec, dtype=np.float32)], axis=0
            )
            win_11 = np.empty((4, V3_STATE_DIM), dtype=np.float32)
            for m in range(4):
                t_sub = max(0.0, sim_t - 0.02 * (3 - m))
                q_sub, qd_sub = reference_target_and_velocity(ctrl_cfg, init_q, t_sub)
                sub_err = max(abs(float(win9[m, 4]) - q_sub[0]), abs(float(win9[m, 5]) - q_sub[1]))
                if sub_err > 1e-4:
                    raise ValueError(
                        f"{jsonl_path} frame {expected_idx} sub {m}: window q_des mismatch {sub_err}"
                    )
                win_11[m, :9] = win9[m]
                win_11[m, 9:] = np.asarray(qd_sub, dtype=np.float32)
            windows.append(win_11)
        else:
            q_v = [float(x) for x in fr["joint_positions"]]
            qd_v = [float(x) for x in fr["joint_velocities"]]
            qdes_v = [float(x) for x in fr["desired_joint_positions"]]
            ee_v = [float(x) for x in fr["end_effector_pos"]]
            act = np.asarray(fr["applied_action"], dtype=np.float32)
            if len(q_v) != 2 or len(qd_v) != 2 or len(qdes_v) != 2 or len(ee_v) != 3 or act.shape != (2,):
                raise ValueError(f"{jsonl_path}: bad shapes in frame {expected_idx}")

            # RecoveryManager SAFE_HOLD/VALIDATING (and post-recovery resume blend) override desired positions;
            # on all clean nominal/unrecovered frames, qdes_v must match controller.target_at(sim_t) strictly.
            if rec_s != "NORMAL":
                ever_non_normal_recovery = True
            if not ever_non_normal_recovery and rec_s == "NORMAL":
                qdes_err = max(abs(qdes_v[0] - q_des_rec[0]), abs(qdes_v[1] - q_des_rec[1]))
                max_qdes_err = max(max_qdes_err, qdes_err)
                if qdes_err > 1e-5:
                    raise ValueError(f"{jsonl_path}: q_des mismatch {qdes_err} at frame {expected_idx}")

            state_11 = np.asarray(
                q_v + qd_v + qdes_v + ee_v + list(qd_des_rec), dtype=np.float32
            )

        if not (np.all(np.isfinite(state_11)) and np.all(np.isfinite(act))):
            raise ValueError(f"{jsonl_path}: non-finite values at frame {expected_idx}")

        states.append(state_11)
        actions.append(act)
        timestamps.append(sim_t)
        frame_indices.append(expected_idx)
        div_states.append(div_s)
        rec_states.append(rec_s)

    ts_arr = np.asarray(timestamps, dtype=np.float64)
    diffs = np.diff(ts_arr)
    if len(diffs) > 0 and (np.any(diffs <= 0.0) or float(np.max(np.abs(diffs - 0.02))) > 1e-5):
        raise ValueError(f"{jsonl_path}: timestamps violate 50 Hz monotonicity")

    states_arr = np.stack(states, axis=0).astype(np.float32)
    actions_arr = np.stack(actions, axis=0).astype(np.float32)
    windows_arr = (
        np.stack(windows, axis=0).astype(np.float32)
        if source == "dagger"
        else build_11d_left_replicated_windows(states_arr)
    )

    ep = V3EpisodeData(
        source=source,
        episode_index=ep_idx,
        episode_key=f"{source[:4]}_{ep_idx:04d}",
        category=cat,
        task=task,
        states=states_arr,
        windows=windows_arr,
        actions=actions_arr,
        timestamps=ts_arr,
        frame_indices=np.asarray(frame_indices, dtype=np.int64),
        divergence_states=tuple(div_states),
        recovery_states=tuple(rec_states),
        has_disturbance=has_dist,
        seed=meta.get("seed"),
    )
    return ep, max_qdes_err, max_sw_parity_err


def verify_and_build_11d_datasets(
    *,
    orig_dir: str | Path = "traces",
    agg_dir: str | Path = "traces_bc_agg",
    eval_dir: str | Path = "traces_eval",
) -> dict[str, Any]:
    """Load, reconstruct exact qd_des, and validate 11-D datasets for orig, agg, and eval."""
    results: dict[str, list[V3EpisodeData]] = {}
    stats_out: dict[str, Any] = {"schema": list(V3_SCHEMA_NAMES)}

    for key, src_name, folder in (
        ("orig", "original", Path(orig_dir)),
        ("agg", "dagger", Path(agg_dir)),
        ("eval", "eval", Path(eval_dir)),
    ):
        eps: list[V3EpisodeData] = []
        max_qdes = 0.0
        max_parity = 0.0
        for p in sorted(folder.glob("episode_*.jsonl")):
            ep, q_e, p_e = _load_one_verified_episode(
                p, p.with_suffix(".meta.json"), source=src_name
            )
            eps.append(ep)
            max_qdes = max(max_qdes, q_e)
            max_parity = max(max_parity, p_e)
        eps.sort(key=lambda e: e.episode_index)
        results[key] = eps
        stats_out[key] = {
            "dir": str(folder),
            "episodes": len(eps),
            "frames": int(sum(e.states.shape[0] for e in eps)),
            "max_qdes_reconstruction_err_rad": float(max_qdes),
            "max_sine_wave_controller_parity_err": float(max_parity),
        }

    return {"episodes": results, "verification": stats_out}


def _stratified_split_v3(
    episodes: list[V3EpisodeData],
    *,
    val_fraction: float,
    seed: int,
    stratify_by: str,
) -> tuple[list[V3EpisodeData], list[V3EpisodeData]]:
    groups: dict[str, list[V3EpisodeData]] = defaultdict(list)
    for ep in episodes:
        groups[ep.category if stratify_by == "category" else ep.task].append(ep)

    rng = np.random.default_rng(seed)
    train_eps: list[V3EpisodeData] = []
    val_eps: list[V3EpisodeData] = []
    for k in sorted(groups.keys()):
        group = sorted(groups[k], key=lambda e: e.episode_index)
        n = len(group)
        if n == 1:
            train_eps.extend(group)
            continue
        n_val = min(n - 1, max(1, int(round(n * val_fraction))))
        val_set = set(int(i) for i in rng.permutation(n)[:n_val])
        for idx, ep in enumerate(group):
            (val_eps if idx in val_set else train_eps).append(ep)
    train_eps.sort(key=lambda e: e.episode_index)
    val_eps.sort(key=lambda e: e.episode_index)
    return train_eps, val_eps


def split_11d_episodes(
    orig_eps: list[V3EpisodeData],
    agg_eps: list[V3EpisodeData],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
    eval_eps: list[V3EpisodeData] | None = None,
) -> dict[str, list[V3EpisodeData]]:
    """Split orig and dagger 11-D episodes disjointly preserving Milestone 9B/10C splits."""
    orig_train, orig_val = _stratified_split_v3(
        orig_eps, val_fraction=val_fraction, seed=seed, stratify_by="task"
    )
    agg_train, agg_val = _stratified_split_v3(
        agg_eps, val_fraction=val_fraction, seed=seed, stratify_by="category"
    )
    if eval_eps is not None:
        eval_seeds = {e.seed for e in eval_eps if e.seed is not None}
        train_seeds = {e.seed for e in orig_train + agg_train if e.seed is not None}
        if eval_seeds & train_seeds:
            raise RuntimeError(f"Evaluation seed leakage in V3 train split: {eval_seeds & train_seeds}")
    return {
        "orig_train": orig_train,
        "orig_val": orig_val,
        "agg_train": agg_train,
        "agg_val": agg_val,
    }


def _conv1d_valid_np(x_c_t: np.ndarray, weight_out_in_k: np.ndarray, bias_out: np.ndarray) -> np.ndarray:
    """Strict causal 1D valid convolution over `(C_in, T)` -> `(C_out, T - k + 1)`."""
    c_out, c_in, k_sz = weight_out_in_k.shape
    t_len = x_c_t.shape[1]
    t_out = t_len - k_sz + 1
    out = np.empty((c_out, t_out), dtype=np.float32)
    for step in range(t_out):
        patch = x_c_t[:, step : step + k_sz].reshape(-1)  # (c_in * k_sz,)
        out[:, step] = weight_out_in_k.reshape(c_out, -1) @ patch + bias_out
    return out


def load_v3_weights_and_stats(
    checkpoint_path: str | Path,
    norm_stats_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], V3NormalizationStats, dict[str, Any]]:
    """Load any Milestone 10F V3 checkpoint and stats purely in NumPy without torch."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"V3 checkpoint not found: {ckpt}")
    with zipfile.ZipFile(ckpt, "r") as zf:
        prefix = zf.namelist()[0].split("/")[0]
        pkl_bytes = zf.read(f"{prefix}/data.pkl")
        payload = _RestrictedTorchUnpickler(io.BytesIO(pkl_bytes), zf, prefix).load()

    state_dict = {k: np.asarray(v, dtype=np.float32) for k, v in payload["model_state_dict"].items()}
    ckpt_stats = V3NormalizationStats(**payload["normalization_stats"])
    if norm_stats_path is not None:
        json_raw = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))
        file_stats = V3NormalizationStats(**json_raw)
        if not np.allclose(ckpt_stats.state_mean, file_stats.state_mean, atol=1e-6):
            raise ValueError("Normalization stats mismatch between checkpoint and JSON.")
    meta = {
        "model_config": dict(payload.get("model_config", {})),
        "metadata": dict(payload.get("metadata", {})),
    }
    return state_dict, ckpt_stats, meta


class PureNumpyV3Predictor:
    """Fast pure-NumPy inference engine for all V3 architectures (MLP, Residual, CausalConv)."""

    def __init__(self, checkpoint_path: str | Path, norm_stats_path: str | Path | None = None) -> None:
        weights, stats, meta = load_v3_weights_and_stats(checkpoint_path, norm_stats_path)
        self.stats = stats
        self.arch = str(meta["model_config"].get("architecture", "v3_mlp"))
        self.meta = meta
        self._s_mean = np.asarray(stats.state_mean, dtype=np.float32)
        self._s_std = np.asarray(stats.state_std, dtype=np.float32)
        self._a_mean = np.asarray(stats.action_mean, dtype=np.float32)
        self._a_std = np.asarray(stats.action_std, dtype=np.float32)

        if self.arch in ("v3_mlp", "v3_residual_anchor"):
            self._w1_t = np.ascontiguousarray(weights["net.0.weight"].T, dtype=np.float32)
            self._b1 = np.ascontiguousarray(weights["net.0.bias"], dtype=np.float32)
            self._w2_t = np.ascontiguousarray(weights["net.2.weight"].T, dtype=np.float32)
            self._b2 = np.ascontiguousarray(weights["net.2.bias"], dtype=np.float32)
            self._w3_t = np.ascontiguousarray(weights["net.4.weight"].T, dtype=np.float32)
            self._b3 = np.ascontiguousarray(weights["net.4.bias"], dtype=np.float32)
        elif self.arch == "v3_causal_conv":
            self._c1_w = weights["conv.0.weight"]
            self._c1_b = weights["conv.0.bias"]
            self._c2_w = weights["conv.2.weight"]
            self._c2_b = weights["conv.2.bias"]
            self._c3_w = weights["conv.4.weight"]
            self._c3_b = weights["conv.4.bias"]
            self._h1_t = np.ascontiguousarray(weights["head.0.weight"].T, dtype=np.float32)
            self._hb1 = np.ascontiguousarray(weights["head.0.bias"], dtype=np.float32)
            self._h2_t = np.ascontiguousarray(weights["head.2.weight"].T, dtype=np.float32)
            self._hb2 = np.ascontiguousarray(weights["head.2.bias"], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported V3 architecture: {self.arch}")

    def predict(self, window_4x11: np.ndarray) -> np.ndarray:
        arr = np.asarray(window_4x11, dtype=np.float32)
        if arr.shape != (V3_WINDOW_SIZE, V3_STATE_DIM):
            raise ValueError(f"Expected ({V3_WINDOW_SIZE}, {V3_STATE_DIM}) window, got {arr.shape}")
        norm_w = (arr - self._s_mean) / self._s_std
        if self.arch == "v3_mlp":
            x = norm_w.reshape(44)
            h1 = np.maximum(0.0, x @ self._w1_t + self._b1)
            h2 = np.maximum(0.0, h1 @ self._w2_t + self._b2)
            out_norm = h2 @ self._w3_t + self._b3
            return (out_norm * self._a_std + self._a_mean).astype(np.float32)
        if self.arch == "v3_residual_anchor":
            x = norm_w.reshape(44)
            h1 = np.maximum(0.0, x @ self._w1_t + self._b1)
            h2 = np.maximum(0.0, h1 @ self._w2_t + self._b2)
            residual_rad = h2 @ self._w3_t + self._b3
            q_des = arr[-1, 4:6]
            return (q_des + residual_rad).astype(np.float32)
        # v3_causal_conv: input (11, 4)
        c_in = norm_w.T  # (11, 4)
        h1 = np.maximum(0.0, _conv1d_valid_np(c_in, self._c1_w, self._c1_b))
        h2 = np.maximum(0.0, _conv1d_valid_np(h1, self._c2_w, self._c2_b))
        h3 = np.maximum(0.0, _conv1d_valid_np(h2, self._c3_w, self._c3_b)).reshape(-1)
        f1 = np.maximum(0.0, h3 @ self._h1_t + self._hb1)
        out_norm = f1 @ self._h2_t + self._hb2
        return (out_norm * self._a_std + self._a_mean).astype(np.float32)


@dataclass(frozen=True)
class BCV3ControlConfig:
    """Identical Milestone 10A/10D safety configuration for 11-D V3 closed-loop control."""

    checkpoint_path: str | Path = DEFAULT_V3_C_CHECKPOINT_PATH
    norm_stats_path: str | Path | None = DEFAULT_V3_C_NORM_STATS_PATH
    window_size: int = V3_WINDOW_SIZE
    warmup_duration_s: float = 0.06
    warmup_frames: int = 4
    max_inference_latency_ms: float = 5.0
    max_input_abs_z: float = 4.0
    default_ctrl_limit_rad: float = JOINT_LIMIT_RAD
    max_slew_rad: float = 0.25
    require_fresh_observations: bool = True
    latch_fallback_for_episode: bool = True


class SupervisedBCV3Controller:
    """11-D supervised BC controller honoring identical safety gates and single-writer rules."""

    state_dim: int = V3_STATE_DIM

    def __init__(
        self,
        config: BCV3ControlConfig,
        *,
        predict_override: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = config
        self._predict_override = predict_override
        self._predictor = PureNumpyV3Predictor(config.checkpoint_path, config.norm_stats_path)
        self.norm_stats = self._predictor.stats
        self._s_mean = np.asarray(self.norm_stats.state_mean, dtype=np.float64)
        self._s_std = np.asarray(self.norm_stats.state_std, dtype=np.float64)

        self._history: collections.deque[np.ndarray] = collections.deque(maxlen=config.window_size)
        self._distinct_frames_observed = 0
        self._active = False
        self._latched_fallback = False
        self._active_command: dict[str, float] | None = None
        self._events: list[Any] = []
        self._records: list[Any] = []
        self._latencies_ms: list[float] = []
        self._enable_count = 0
        self._disable_count = 0
        self._fallback_count = 0
        self._saturation_count = 0
        self._writer_counts = {
            "sine_wave_controller": 0,
            "bc_policy": 0,
            "recovery_manager": 0,
        }

    @property
    def is_active(self) -> bool:
        return self._active and self._active_command is not None

    def reset_episode(self, episode_index: int = 0) -> None:
        del episode_index
        self._history.clear()
        self._distinct_frames_observed = 0
        self._active = False
        self._latched_fallback = False
        self._active_command = None
        self._events.clear()
        self._records.clear()
        self._latencies_ms.clear()
        self._enable_count = 0
        self._disable_count = 0
        self._fallback_count = 0
        self._saturation_count = 0
        self._writer_counts = {
            "sine_wave_controller": 0,
            "bc_policy": 0,
            "recovery_manager": 0,
        }

    def push_observation(self, observation_state: Sequence[float]) -> np.ndarray:
        vec = np.asarray(observation_state, dtype=np.float32)
        if vec.shape != (V3_STATE_DIM,):
            raise ValueError(f"Expected 11-D observation_state, got {vec.shape}.")
        if not self._history:
            for _ in range(self.config.window_size):
                self._history.append(vec.copy())
        else:
            self._history.append(vec.copy())
        self._distinct_frames_observed += 1
        return np.stack(list(self._history), axis=0).astype(np.float32)

    def is_warmup_complete(self, sim_time: float) -> bool:
        return (
            float(sim_time) >= self.config.warmup_duration_s - 1e-9
            and self._distinct_frames_observed >= self.config.warmup_frames
        )

    def _emit_event(self, sim_time: float, event_type: str, reason: str, detail: str) -> None:
        from r3ai.bc_controller import BCControlEvent

        ts = datetime.now().isoformat(timespec="milliseconds")
        msg = f"[{ts} | t={sim_time:6.2f}s] BCV3 {event_type} [{reason}]: {detail}"
        self._events.append(BCControlEvent(sim_time=float(sim_time), wall_timestamp=ts, event_type=event_type, reason=reason, message=msg))
        if event_type == "ENABLE":
            self._enable_count += 1
        elif event_type == "DISABLE":
            self._disable_count += 1
        elif event_type == "FALLBACK":
            self._fallback_count += 1

    def _trigger_fallback(self, *, sim_time: float, reason: str, detail: str) -> None:
        was_active = self._active
        self._active = False
        self._active_command = None
        if self.config.latch_fallback_for_episode:
            self._latched_fallback = True
        if was_active:
            self._emit_event(sim_time, "DISABLE", reason, detail)
        self._emit_event(sim_time, "FALLBACK", reason, detail)

    def notify_recovery_override(self, sim_time: float, recovery_state: RecoveryState) -> None:
        if self._active or self._active_command is not None:
            self._trigger_fallback(
                sim_time=sim_time,
                reason=f"RECOVERY_{recovery_state.value}",
                detail=f"RecoveryManager override ({recovery_state.value})",
            )

    def _ctrl_limits(self, model: Any) -> tuple[tuple[float, float], tuple[float, float]]:
        lim = float(self.config.default_ctrl_limit_rad)
        bounds = [(-lim, lim), (-lim, lim)]
        if model is not None:
            for idx, act_name in enumerate(ACTUATOR_NAMES):
                act_m = model.actuator(act_name)
                if bool(act_m.ctrllimited[0]):
                    bounds[idx] = (max(bounds[idx][0], float(act_m.ctrlrange[0])), min(bounds[idx][1], float(act_m.ctrlrange[1])))
        return bounds[0], bounds[1]

    def evaluate_step_50hz(
        self,
        *,
        sim_time: float,
        observation_state: Sequence[float],
        prev_applied_ctrl: Sequence[float],
        divergence_state: DivergenceState,
        recovery_state: RecoveryState,
        is_observation_fresh: bool,
        model: Any = None,
        sensor_values: Sequence[float] | None = None,
    ) -> tuple[bool, np.ndarray | None, float | None, str | None]:
        sim_t = float(sim_time)
        obs_arr = np.asarray(observation_state, dtype=np.float64)
        if obs_arr.shape != (V3_STATE_DIM,) or not np.all(np.isfinite(obs_arr)):
            self._trigger_fallback(sim_time=sim_t, reason="INVALID_INPUT", detail="Invalid 11-D input")
            return False, None, None, "INVALID_INPUT"
        if sensor_values is not None and not np.all(np.isfinite(np.asarray(sensor_values, dtype=np.float64))):
            self._trigger_fallback(sim_time=sim_t, reason="INVALID_SENSOR_INPUT", detail="Non-finite sensor")
            return False, None, None, "INVALID_SENSOR_INPUT"
        if recovery_state != RecoveryState.NORMAL:
            if not self._latched_fallback or self._active:
                self._trigger_fallback(sim_time=sim_t, reason=f"RECOVERY_{recovery_state.value}", detail=recovery_state.value)
            return False, None, None, f"RECOVERY_{recovery_state.value}"
        if divergence_state != DivergenceState.NORMAL:
            if not self._latched_fallback or self._active:
                self._trigger_fallback(sim_time=sim_t, reason=f"DIVERGENCE_{divergence_state.value}", detail=divergence_state.value)
            return False, None, None, f"DIVERGENCE_{divergence_state.value}"
        if self.config.require_fresh_observations and not is_observation_fresh:
            if not self._latched_fallback or self._active:
                self._trigger_fallback(sim_time=sim_t, reason="STALE_OBSERVATION", detail="Stale observation")
            return False, None, None, "STALE_OBSERVATION"

        window = self.push_observation(obs_arr.astype(np.float32))
        if not self.is_warmup_complete(sim_t):
            self._active = False
            self._active_command = None
            return False, None, None, None
        if self._latched_fallback:
            return False, None, None, "LATCHED_FALLBACK"

        max_z = float(np.max(np.abs((obs_arr - self._s_mean) / self._s_std)))
        if max_z > self.config.max_input_abs_z:
            self._trigger_fallback(sim_time=sim_t, reason="INPUT_OOD_RANGE", detail=f"|z|={max_z:.2f}")
            return False, None, None, "INPUT_OOD_RANGE"

        t0 = time.perf_counter()
        pred = (
            np.asarray(self._predict_override(window), dtype=np.float32)
            if self._predict_override is not None
            else self._predictor.predict(window)
        )
        lat_ms = float((time.perf_counter() - t0) * 1000.0)
        self._latencies_ms.append(lat_ms)
        if lat_ms > self.config.max_inference_latency_ms:
            self._trigger_fallback(sim_time=sim_t, reason="LATENCY_VIOLATION", detail=f"{lat_ms:.3f} ms")
            return False, None, lat_ms, "LATENCY_VIOLATION"
        if pred.shape != (2,) or not np.all(np.isfinite(pred)):
            self._trigger_fallback(sim_time=sim_t, reason="INVALID_PREDICTION", detail="Non-finite output")
            return False, pred, lat_ms, "INVALID_PREDICTION"

        b0, b1 = self._ctrl_limits(model)
        if not (b0[0] <= float(pred[0]) <= b0[1] and b1[0] <= float(pred[1]) <= b1[1]):
            self._trigger_fallback(sim_time=sim_t, reason="OUT_OF_BOUNDS_ACTION", detail="OOB action")
            return False, pred, lat_ms, "OUT_OF_BOUNDS_ACTION"

        slew = float(np.max(np.abs(pred.astype(np.float64) - np.asarray(prev_applied_ctrl, dtype=np.float64))))
        if not np.isfinite(slew) or slew > self.config.max_slew_rad:
            self._trigger_fallback(sim_time=sim_t, reason="SLEW_LIMIT_EXCEEDED", detail=f"delta={slew:.4f}")
            return False, pred, lat_ms, "SLEW_LIMIT_EXCEEDED"

        if not self._active:
            self._emit_event(sim_t, "ENABLE", "SUPERVISED_WARMUP_COMPLETE", f"t={sim_t:.2f}s")
        self._active = True
        self._active_command = {"shoulder": float(pred[0]), "elbow": float(pred[1])}
        return True, pred, lat_ms, None

    def apply_active_command(self, model: Any, data: Any) -> dict[str, float]:
        if not self.is_active or self._active_command is None:
            raise RuntimeError("apply_active_command called while BCV3 inactive.")
        b0, b1 = self._ctrl_limits(model)
        bounds = {"shoulder": b0, "elbow": b1}
        written: dict[str, float] = {}
        for jnt_name, act_name in zip(JOINT_NAMES, ACTUATOR_NAMES):
            lo, hi = bounds[jnt_name]
            clamped = max(lo, min(hi, float(self._active_command[jnt_name])))
            if abs(clamped - lo) <= 1e-6 or abs(clamped - hi) <= 1e-6:
                self._saturation_count += 1
            data.actuator(act_name).ctrl[0] = clamped
            written[jnt_name] = clamped
        return written

    def record_step_telemetry(
        self,
        *,
        active_writer: str,
        sim_time: float,
        warmup_complete: bool,
        divergence_state: str,
        recovery_state: str,
        is_observation_fresh: bool,
        observation_state: Sequence[float],
        reference_action: Sequence[float] | None,
        predicted_bc_action: Sequence[float] | None,
        applied_action: Sequence[float],
        inference_latency_ms: float | None,
        fallback_reason: str | None,
        record_50hz_row: bool,
    ) -> None:
        from r3ai.bc_controller import BCControlStepRecord

        self._writer_counts[active_writer] = self._writer_counts.get(active_writer, 0) + 1
        if record_50hz_row:
            self._records.append(
                BCControlStepRecord(
                    sim_time=float(sim_time),
                    active_writer=active_writer,
                    bc_enabled=(active_writer == "bc_policy"),
                    warmup_complete=bool(warmup_complete),
                    divergence_state=str(divergence_state),
                    recovery_state=str(recovery_state),
                    is_observation_fresh=bool(is_observation_fresh),
                    observation_state=[float(x) for x in observation_state],
                    reference_action=[float(x) for x in reference_action] if reference_action is not None else None,
                    predicted_bc_action=[float(x) for x in predicted_bc_action] if predicted_bc_action is not None else None,
                    applied_action=[float(x) for x in applied_action],
                    inference_latency_ms=float(inference_latency_ms) if inference_latency_ms is not None else None,
                    fallback_triggered=fallback_reason is not None and fallback_reason != "LATCHED_FALLBACK",
                    fallback_reason=fallback_reason,
                )
            )

    def get_events(self) -> list[Any]:
        return list(self._events)

    def get_records(self) -> list[Any]:
        return list(self._records)

    def get_writer_counts(self) -> dict[str, int]:
        return dict(self._writer_counts)

    def summary(self) -> Any:
        from r3ai.bc_controller import BCControlSummary

        lats = sorted(self._latencies_ms)
        if lats:
            lat_mean = float(statistics.fmean(lats))
            lat_med = float(statistics.median(lats))
            lat_p95 = float(lats[min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))])
            lat_max = float(max(lats))
        else:
            lat_mean = lat_med = lat_p95 = lat_max = 0.0
        return BCControlSummary(
            bc_enabled_steps=int(self._writer_counts.get("bc_policy", 0)),
            teacher_steps=int(self._writer_counts.get("sine_wave_controller", 0)),
            recovery_steps=int(self._writer_counts.get("recovery_manager", 0)),
            enable_count=self._enable_count,
            disable_count=self._disable_count,
            fallback_count=self._fallback_count,
            saturation_count=self._saturation_count,
            latency_mean_ms=lat_mean,
            latency_median_ms=lat_med,
            latency_p95_ms=lat_p95,
            latency_max_ms=lat_max,
            event_count=len(self._events),
        )
