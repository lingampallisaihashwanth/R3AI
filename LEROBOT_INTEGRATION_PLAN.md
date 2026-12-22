# R3AI → Hugging Face LeRobot Integration Plan

**Date:** 2026-12-17  
**Project Root:** `C:\Users\linga\Documents\R3AI\R3AI`  
**Status:** Preparation & Architecture Plan (no existing simulation, monitoring, or recovery logic modified; no packages installed).

---

## 1. Inspection of Existing Trace JSON Files

A full scan of `C:\Users\linga\Documents\R3AI\R3AI` (excluding `.venv`, `__pycache__`, and `.pytest_cache`) confirmed:

- **No trace JSON (or JSONL / Parquet / HDF5 / MCAP) files exist anywhere in the project.**
- All simulation and supervisor telemetry currently lives **only in memory** inside bounded `collections.deque` buffers:
  - `StateMonitor._history` (`r3ai/monitor.py`, default `maxlen=2000`, which truncates recordings after `40.0 s` at `50 Hz`)
  - `DivergenceMonitor._history` (`supervisor/divergence_monitor.py`, default `maxlen=2000`)
  - `RecoveryManager._history` (`supervisor/recovery_manager.py`, default `maxlen=2000`)
- The only disk persistence currently supported is optional plain-text transition logging (`--divergence-log`, `--recovery-log` in `main.py`), which records human-readable event strings rather than step-by-step trajectory traces.

**Implication:** Before exporting to `LeRobotDataset`, R3AI will need a lightweight, unbounded (streaming JSONL or per-episode list) trace recorder module that writes structured step records to disk without altering simulation/monitoring/recovery behavior.

---

## 2. Available State, Action, Timestamp, and Episode Fields

### 2.1 Available State Fields
From `RobotState` (`r3ai/state.py`), `DivergenceReading` (`supervisor/divergence_monitor.py`), and `RecoveryReading` (`supervisor/recovery_manager.py`):

| Source | Field | Type / Shape | Units & Bounds | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `RobotState` | `joint_positions` | `dict[str, float]` (`shoulder`, `elbow`) | `rad`, `[-2.25, +2.25]` | Read from `data.joint(name).qpos[0]` |
| `RobotState` | `joint_velocities` | `dict[str, float]` (`shoulder`, `elbow`) | `rad/s` | Read from `data.joint(name).qvel[0]` |
| `RobotState` | `end_effector_pos` | `tuple[float, float, float]` `(x, y, z)` | `m` (world frame) | Read from `data.site("end_effector").xpos` |
| `DivergenceReading` | `tracking_errors`, `abs_errors`, `filtered_abs_errors` | `dict[str, float]` | `rad` | Supervisory metrics (`commanded - actual`) |
| `DivergenceReading` | `state` | `DivergenceState` (`NORMAL`/`WARNING`/`CRITICAL`) | enum | Supervisory health state |
| `DivergenceReading` | `is_observation_fresh`, `is_stale`, `is_out_of_order` | `bool` | — | Observation freshness flags |
| `RecoveryReading` | `state`, `hold_targets`, `stable_streak` | enum / `dict` / `int` | — | Recovery takeover state (`NORMAL`/`SAFE_HOLD`/`VALIDATING`) |

### 2.2 Available Action Fields
Two distinct control representations exist in R3AI:

1. **Trajectory Reference (`SineWaveController.commanded_positions()`)**: `{"shoulder": q_des, "elbow": q_des}` in `rad` (`[-2.25, +2.25]`). During `NORMAL`, this is the desired joint target before velocity/damping/`qfrc_bias` feedforward.
2. **Actuator Control (`RobotState.ctrl_targets` = `data.actuator(name).ctrl[0]`)**: `{"shoulder_servo": u_sh, "elbow_servo": u_el}` in `rad` (`[-2.25, +2.25]`). During `NORMAL`, this includes feedforward compensation; during `SAFE_HOLD`/`VALIDATING`, this equals `RecoveryManager.bounded_commands`.

### 2.3 Available Timestamp Fields
- `RobotState.sim_time: float` — MuJoCo `data.time` (seconds, physics `timestep = 0.002 s`, sampled at `monitor_hz = 50.0 Hz` → `0.02 s` step).
- `DivergenceReading.observation_timestamp: float` and `observation_age_s: float` — sensor observation timestamp and age relative to `sim_time`.
- `DivergenceReading.wall_timestamp` / `RecoveryReading.wall_timestamp` — local ISO-8601 wall-clock strings (useful for logs, not deterministic dataset timing).

### 2.4 Available Episode Fields
- **None.** R3AI currently runs a single continuous `run_simulation()` loop and has no episode segmentation or episode metadata fields.

---

## 3. Missing Information Required for `LeRobotDataset`

To construct a valid Hugging Face `LeRobotDataset` (v3.0 format via `LeRobotDataset.create`, `add_frame`, `save_episode`, and `finalize`), the following items are currently missing:

1. **Structured Per-Step Trace Serialization:** An unbounded JSONL/Parquet trace writer that records every sampled frame without `deque(maxlen=2000)` truncation.
2. **Episode Lifecycle & Metadata:**
   - `episode_index` (`int64`), `frame_index` (`int64`), and `timestamp` (`float32`, starting at `0.0` at each episode start).
   - Explicit episode termination/truncation rules (`next.done` / fixed horizon / goal reached).
   - `task` (`str`): natural-language task string passed per frame to `dataset.add_frame(...)` (required by LeRobot dataset metadata).
   - Episode quality metadata (`disturbance_injected`, `fault_injected`, `recovery_activated`, `clean_episode` flag).
3. **Dataset Header Metadata:** `repo_id` (e.g., `"local/r3ai_two_joint_arm"`), `robot_type` (`"r3ai_two_joint_arm"`), `fps` (integer frame rate, e.g., `50` or `30`), and `use_videos` (`bool`).
4. **Vectorized `float32` Tensor Formatting:** Conversion from Python `dict[str, float]` (`float64`) to fixed-order `numpy.ndarray` (`dtype=np.float32`, 1D shape).
5. **Goal-Conditioned / Multi-Trajectory Task Design:** `SineWaveController` currently executes a single fixed open-loop sine wave. Training a meaningful policy in LeRobot requires varied demonstrations (e.g., randomized initial poses, varied reaching targets, or different motion tasks) rather than a single deterministic loop.
6. **Causal `(s_t, a_t)` Capture Order:** See Section 7 (Synchronization Requirements).

---

## 4. Camera Observations Assessment

- **Result: No camera observations exist in R3AI.**
- Inspection of `r3ai/robot.py` (`build_arm_spec()`) shows only a world light, floor plane, `arm_base`, `upper_arm`, `forearm`, and `end_effector` site—there are **no** `add_camera(...)` elements in the `MjSpec` and **no** `mujoco.Renderer` offscreen image capture in `r3ai/simulation.py`.
- `mujoco.viewer.launch_passive` in `r3ai/simulation.py` provides only an interactive desktop GUI window for human inspection.

**Impact on LeRobot Integration:**
- **Phase A (State-Only, Immediately Viable):** Set `use_videos=False` and omit `observation.images.*`. Low-dimensional policies (e.g., Diffusion Policy / ACT / MLP configured for state-only inputs) work directly with `observation.state` + `action`.
- **Phase B (Vision-Enabled, Optional Future Extension):** Add named MuJoCo cameras (e.g., a fixed `front_cam` overlooking the X-Z workspace and optional `wrist_cam` on `forearm`) plus `mujoco.Renderer(model, height=240, width=320)` capturing `(240, 320, 3)` `uint8` RGB frames synchronized with `observation.state`.

---

## 5. Proposed Mapping: R3AI Traces → `LeRobotDataset` Features

### 5.1 Intermediate R3AI Trace JSONL Record (Proposed Future Recorder Format)
Each line of a recorded episode trace file (`traces/episode_0000.jsonl`) would capture:

```json
{
  "episode_index": 0,
  "frame_index": 0,
  "sim_time": 0.0,
  "task": "track target trajectory with two-joint arm",
  "joint_names": ["shoulder", "elbow"],
  "joint_positions": [0.35, -0.70],
  "joint_velocities": [0.0, 0.0],
  "end_effector_pos": [0.017, 0.0, 1.411],
  "commanded_positions": [0.35, -0.70],
  "ctrl_targets": [0.35, -0.70],
  "divergence_state": "NORMAL",
  "recovery_state": "NORMAL",
  "is_observation_fresh": true
}
```

### 5.2 Target `LeRobotDataset` Features Schema

```python
features = {
    "observation.state": {
        "dtype": "float32",
        "shape": (7,),
        "names": [
            "shoulder.pos",
            "elbow.pos",
            "shoulder.vel",
            "elbow.vel",
            "ee.x",
            "ee.y",
            "ee.z",
        ],
    },
    "action": {
        "dtype": "float32",
        "shape": (2,),
        "names": [
            "shoulder_servo.ctrl",
            "elbow_servo.ctrl",
        ],
    },
    # Optional (only if Phase B cameras + mujoco.Renderer are added later):
    # "observation.images.front": {
    #     "dtype": "video",
    #     "shape": (240, 320, 3),
    #     "names": ["height", "width", "channels"],
    # },
}
```

**Field Mapping Rules:**
- **`observation.state` (`float32`, `(7,)`)** ← `[joint_positions["shoulder"], joint_positions["elbow"], joint_velocities["shoulder"], joint_velocities["elbow"], *end_effector_pos]`.
- **`action` (`float32`, `(2,)`)** ← `[ctrl_targets["shoulder_servo"], ctrl_targets["elbow_servo"]]` (consistent low-level actuator target actually sent to MuJoCo; alternatively `commanded_positions` if training a high-level reference generator on top of the feedforward controller—must never mix both in one dataset).
- **`task` (`str`)** ← Episode task description passed to `dataset.add_frame(...)`.
- **`timestamp` / `episode_index` / `frame_index` / `index`** ← Managed automatically by `LeRobotDataset.add_frame()` (or validated against `sim_time` spacing).
- **Supervisory flags (`divergence_state`, `recovery_state`, `is_observation_fresh`)** ← Used at export time to filter out corrupted/stale/emergency-hold segments from clean imitation demonstrations (or kept in an auxiliary dataset split for safety/recovery research).

---

## 6. Recommended LeRobot Version & Python Environment

### 6.1 Current R3AI Environment (Observed)
- **OS:** Windows (`Windows-10-10.0.26300-SP0`)
- **Hardware:** 16 GB RAM, NVIDIA RTX 2050 (4 GB VRAM)
- **Existing `.venv`:** Python `3.11.9`, `mujoco 4.2.0`, `numpy 2.4.6`, `pytest 9.2.0`

### 6.2 Recommended Compatible Stack
- **LeRobot:** `lerobot >= 0.4.0` (supporting the `LeRobotDataset` v3.0 Parquet/MP4 format and `finalize()` API; pin exact latest PyPI `0.4.x`/`0.5.x` version at install time).
- **Python:** **`3.11.9`** (matches existing `.venv` and satisfies `lerobot`'s `>=3.10` requirement).
- **PyTorch:** Install **CUDA-enabled PyTorch (`torch >= 2.6`, `cu124` or matching NVIDIA driver)** *before* `pip install lerobot` on Windows so pip does not fall back to CPU-only wheels.
- **NumPy & MuJoCo:** `lerobot` supports `numpy >= 2.0` and `mujoco >= 3.0`, compatible in principle with `numpy 2.4.6` and `mujoco 4.2.0`.
- **FFmpeg (Windows, needed only when `use_videos=True`):** Install static FFmpeg `7.1.x` (avoid 8.x) on `PATH` for PyAV/TorchCodec video encoding/decoding.
- **Environment Isolation Recommendation:** Create a dedicated `.venv-lerobot` (or verify dependency resolution in a test venv) rather than mutating R3AI's existing `.venv` directly, keeping Milestone 1–4 simulation/supervision tests isolated from heavy ML dependencies.
- **RTX 2050 (4 GB VRAM) & 16 GB RAM Constraints:**
  - State-only policies (`shape=(7,)` state, `shape=(2,)` action, `use_videos=False`) run lightly within 4 GB VRAM and 16 GB RAM.
  - If cameras are added later, restrict resolution to `240x320` or `224x224`, use small training batch sizes (`16`–`32`), and set DataLoader `num_workers=0` on Windows to avoid spawn memory duplication.

---

## 7. Dataset Quality and Synchronization Requirements

1. **Pre-Step vs. Post-Step Causal Alignment (`s_t` ↔ `a_t`):**
   - **Critical Finding in `r3ai/simulation.py` (`_step_and_monitor`):** Currently, the loop executes `apply_control(data)` → `mj_step(model, data)` → `read_robot_state(model, data)`. Thus `RobotState` at `step_index` reflects **`s_{t+1}`** (after the physics step) paired with **`a_t`** (from before the step).
   - **Requirement:** A future trace exporter MUST snapshot `observation.state` **`s_t` immediately before `mj_step`** and pair it with **`a_t`** applied for that step (`π(s_t) → a_t`), avoiding a 1-step (`20 ms`) causal shift.
2. **Integer Physics-to-Dataset Frame Ratio (`fps`):**
   - With `model.opt.timestep = 0.002 s` (`500 Hz`), `fps = 50` (`10` steps/frame) or `fps = 25` (`20` steps/frame) guarantees exact constant-interval sampling with zero jitter. Avoid `fps = 30` unless `timestep` is adjusted (e.g., `1/480` or `1/600`) to divide `fps` evenly.
3. **Freshness & Ordering Gate:**
   - Reject or quarantine any frame where `is_observation_fresh == False` (`is_stale` or `is_out_of_order`), or where `sim_time` delta deviates from `1 / fps` by more than `1e-4 s`.
4. **Supervisor Takeover Filtering:**
   - Clean policy training episodes should require `recovery_state == "NORMAL"` and `divergence_state == "NORMAL"` across all frames (or explicitly split recovery/disturbance episodes into a separate evaluation/safety dataset).
5. **Physical Validity & Completeness:**
   - Verify all values are finite (`np.isfinite`), `joint_positions` lie within `[-2.25, +2.25]` rad, `ctrl_targets` lie within `[-2.25, +2.25]` rad, every episode calls `dataset.save_episode()`, and every export run ends with `dataset.finalize()`.

---

## 8. Assumptions & Missing Information Summary

### Assumptions
1. **Control Interface Consistency:** Either `ctrl_targets` (raw servo position commands including feedforward) or `commanded_positions` (desired `q_des`) will be chosen as the single canonical `action` representation—assumed `ctrl_targets` if the trained policy replaces the full controller, or `commanded_positions` if the feedforward layer remains active underneath.
2. **Target `fps`:** Assumes `fps = 50` (matching current `monitor_hz = 50.0`) for state-only datasets, or `25`/`30` Hz if paired with future cameras.
3. **NVIDIA Driver Compatibility:** Assumes the Windows machine's NVIDIA driver for the RTX 2050 supports CUDA 12.x PyTorch wheels (`cu124`/`cu121`).

### Missing Information (To Be Resolved Before Implementation)
1. **Target Task Specification:** What concrete task(s) the LeRobot policy will learn (e.g., point-to-point reaching, trajectory tracking, obstacle avoidance, or fault-tolerant recovery).
2. **Demonstration Source:** Whether episodes will be generated via an analytical/MPC/IK expert controller in MuJoCo or human teleoperation.
3. **Vision Requirement:** Whether the planned policy is state-only (`use_videos=False`) or requires simulated RGB cameras (`front_cam`, `wrist_cam`) added to `MjSpec`.
4. **Hugging Face Hub Target:** Whether datasets will remain local-only or be pushed to a specific `repo_id` namespace.
5. **Exact PyTorch CUDA & `lerobot` Version Availability:** Exact CUDA toolkit/driver version on the Windows host (`nvidia-smi`) to pin the exact `torch` + `lerobot` wheel versions at installation time.
