# R3AI → LeRobotDataset Conversion Report (Milestone 8)

**Date:** 2026-12-17  
**Converter Module:** `r3ai/lerobot_converter.py`  
**Status:** **CONVERTED & VALIDATED (READY FOR STATE-BASED TRAINING EXPERIMENT)**

---

## 1. Environment & Package Versions

| Component | Details |
| :--- | :--- |
| **Conversion / LeRobot Environment** | `R3AI/.venv-lerobot` (isolated from `.venv`) |
| **Python Version (`.venv-lerobot`)** | `3.12.16` |
| **Core R3AI Environment (`.venv`)** | Untouched (`Python 3.11.9`, `mujoco 4.2.0`, `numpy 2.4.6`, `pytest 9.2.0`) |
| **LeRobot Package** | `lerobot[dataset]==0.7.1` (`lerobot 0.7.1`, dataset codebase version `v3.0`) |
| **Key Installed Dataset Stack** | `datasets==5.2.0`, `pyarrow==26.0.1`, `pandas==3.1.2`, `torch==2.15.0`, `numpy==2.5.5`, `huggingface-hub==2.7.0`, `jsonlines==4.0.0`, `av==15.1.0`, `torchcodec==0.17.0` |
| **Excluded Extras** | No hardware (`feetech`, `dynamixel`), camera (`intelrealsense`), simulation/RL, or Hub upload extras installed |

---

## 2. Dataset Paths & Strict Data Separation

| Role | Directory | Episodes | Frames | Included in Training Dataset? |
| :--- | :--- | :---: | :---: | :---: |
| **Training Source** | `R3AI/traces/` | 45 | 10,159 | **Yes** (preserved read-only) |
| **Held-Out Evaluation Source** | `R3AI/traces_eval/` | 8 | 1,908 | **No** (excluded & guarded) |
| **Converted LeRobotDataset** | `R3AI/lerobot_dataset/` (`repo_id="local/r3ai_two_joint_arm"`) | **45** | **10,159** | Generated local output (`splits: {"train": "0:45"}`) |

Safeguards implemented in `r3ai/lerobot_converter.py`:
- `load_source_episodes()` and `convert_traces_to_lerobot()` reject any source directory containing `"eval"` in its folder name when `disallow_eval_dir=True`.
- Validation confirms `"held-out trajectory generalization evaluation"` (the `traces_eval/` task string) is absent from `lerobot_dataset/meta/tasks.parquet`.
- Original `.jsonl` and `.meta.json` files in both `traces/` and `traces_eval/` remain unmodified.
- No files were uploaded to Hugging Face Hub.

---

## 3. Feature Schema & Controller Reference Analysis

### 3.1 Finalized `LeRobotDataset` Feature Schema

- **Dataset Config:** `fps=50`, `use_videos=False`, `robot_type="r3ai_two_joint_arm"`, `tolerance_s=1e-4`
- **User Features (`LEROBOT_FEATURES`):**

| Feature Key | Dtype | Shape | Ordered Vector Components & Units |
| :--- | :---: | :---: | :--- |
| `observation.state` | `float32` | `(9,)` | `[shoulder_position (rad), elbow_position (rad), shoulder_velocity (rad/s), elbow_velocity (rad/s), desired_shoulder_position (rad), desired_elbow_position (rad), end_effector_x (m), end_effector_y (m), end_effector_z (m)]` |
| `action` | `float32` | `(2,)` | `[shoulder_actuator_ctrl (rad), elbow_actuator_ctrl (rad)]` (from `applied_action`) |

- **Automatic LeRobot Default Columns:** `timestamp` (`float32`, `(1,)`), `frame_index` (`int64`, `(1,)`), `episode_index` (`int64`, `(1,)`), `index` (`int64`, `(1,)`), `task_index` (`int64`, `(1,)`), plus natural-language `task` mapping resolved from `meta/tasks.parquet`.

### 3.2 Units, Actuator Semantics & Unrepresented Reference Input Findings

1. **Actuator Meaning & Units:**
   In `r3ai/robot.py`, both actuators (`shoulder_servo`, `elbow_servo`) are MuJoCo position servos (`set_to_position`) with `ctrllimited=True`, `ctrlrange=[-2.25, +2.25]` **radians**. Inside MuJoCo, the servo command `ctrl` drives torque `tau = kp * (ctrl - q) - kv * qvel`, clipped to `forcerange=[-60, 60]` N·m (`shoulder_servo`, `kp=120.0`) and `[-40, 40]` N·m (`elbow_servo`, `kp=80.0`). Labels come directly from `applied_action` captured immediately before `mj_step()`.
2. **Additional Reference Input Dependency (`qd_des`) Not in `(9,)` `observation.state`:**
   `SineWaveController.apply()` in `r3ai/controller.py` computes:
   ```python
   ctrl_val = q_des + ((kv + damping) * qd_des + qfrc_bias) / kp
   ```
   - `q_des` (`desired_joint_positions`) **is** included in `observation.state`.
   - `qfrc_bias` (gravity + Coriolis generalized bias forces) is a deterministic function of `(q, qdot)`, which **are** included in `observation.state`.
   - **`qd_des` (`target_velocity_at(sim_time)`, desired joint velocity in rad/s) IS used by the controller for velocity-damping feedforward `(kv + damping) * qd_des / kp`, and is NOT in the finalized 9-D `observation.state` or JSONL traces.**
   - Per Milestone 8 constraints, missing features were **not invented or synthesized**; the schema stays exact at `(9,)` `float32`.
   - **Modeling Implication:** A single-frame memoryless policy (`observation_horizon=1`) cannot directly observe `qd_des`, leaving a bounded velocity-feedforward residual of `(kv + damping) * qd_des / kp`. Policies using a short observation history (`observation_horizon >= 2`, e.g., ACT / Diffusion / windowed MLP at 50 Hz) can infer `qd_des` implicitly from consecutive `desired_joint_positions` frames.
3. **Reference-Conditioned vs. Goal-Conditioned Imitation:**
   Because `observation.state` includes `desired_shoulder_position` and `desired_elbow_position` at time `t`, policies trained directly on this dataset imitate the closed-loop + feedforward tracking controller conditioned on reference setpoints rather than discovering trajectories purely from sparse final goals.

---

## 4. Conversion & Exhaustive Validation Results

Command executed inside `R3AI/` using `.venv-lerobot`:
```powershell
.\.venv-lerobot\Scripts\python.exe -m r3ai.lerobot_converter --traces-dir traces --output-dir lerobot_dataset --overwrite --json
```

### 4.1 Generated Files (`R3AI/lerobot_dataset/`)
- `data/chunk-000/file-000.parquet` (`782,453` bytes)
- `meta/info.json` (`1,979` bytes)
- `meta/stats.json` (`6,940` bytes)
- `meta/tasks.parquet` (`2,374` bytes)
- `meta/episodes/chunk-000/file-000.parquet` (`158,330` bytes)
- No `videos/` directory (`video_path: null`)

### 4.2 Validation Metrics (Verified Across All 45 Episodes / All 10,159 Frames)

| Check | Result |
| :--- | :--- |
| **Overall Validation (`validate_lerobot_dataset`)** | **PASSED** (`errors: []`) |
| **Loaded Episode Count** | **45** (`0` through `44`, contiguous boundaries verified) |
| **Loaded Frame Count** | **10,159** |
| **Frame Rate / Video Flag** | `fps = 50`, `use_videos = False`, `len(video_keys) = 0` |
| **NaN / Inf Count** | **0** across all 10,159 `observation.state` and `action` tensors |
| **Max `observation.state` Abs Diff vs JSONL (`float32`)** | `0.0` |
| **Max `action` Abs Diff vs JSONL (`float32`)** | `0.0` |
| **Max Timestamp Abs Diff (`timestamp` vs `sim_time`)** | `2.2888e-07` s (`<= 1e-4` s tolerance) |
| **Task Labels (`meta/tasks.parquet`)** | All 4 training tasks present and verified per frame:<br>1. `track sinusoidal joint trajectory`<br>2. `track trajectory from diverse initial pose`<br>3. `track varied amplitude, frequency, and phase trajectory`<br>4. `correct initial pose offset onto target trajectory` |
| **Conversion Errors** | **0** (`[]`) |

> **Runtime Note on `.venv-lerobot` Import Warning:** Importing `lerobot 0.7.1` logs `TorchCodec could not load the FFmpeg libraries... Falling back to 'pyav' as a default decoder.` This does not affect state-only conversion or loading (`use_videos=False`), as no video encoding or decoding is performed.

---

## 5. Automated Test Results

1. **Core R3AI Suite in `.venv` (`Python 3.11.9`):**
   - Command: `.\.venv\Scripts\pytest.exe -v`
   - Outcome: **`51 passed, 3 skipped in 12.35s`**
   - Details: All 48 pre-existing R3AI tests (Milestones 1–7) plus the 3 pure-NumPy/schema converter tests in `tests/test_lerobot_converter.py` passed; the 3 `LeRobotDataset` integration tests skipped via `pytest.importorskip("lerobot")` because `lerobot` is intentionally isolated in `.venv-lerobot`.
   - Supporting isolation compatibility change: `r3ai/__init__.py` and `r3ai/trace_recorder.py` were given a lightweight `ModuleNotFoundError` guard when `mujoco` is absent so `r3ai.lerobot_converter` and `r3ai.trace_recorder` can import cleanly in `.venv-lerobot` without altering `.venv` or MuJoCo simulation/monitor/recovery behavior.

2. **LeRobot Converter Suite in `.venv-lerobot` (`Python 3.12.16`, `lerobot 0.7.1`):**
   - Command: `.\.venv-lerobot\Scripts\pytest.exe -v tests\test_lerobot_converter.py`
   - Outcome: **`6 passed in 22.26s`** (`0` failed, `0` skipped)
   - Coverage: feature schema verification, `float32` vector packing & invalid-input rejection, blocking `*eval*` source folders, synthetic multi-episode `LeRobotDataset` conversion/validation roundtrip + overwrite guard, converter rejection of `traces_eval`, and full validation of `R3AI/lerobot_dataset/` against `R3AI/traces/`.

---

## 6. Remaining Limitations

1. **Omitted Desired Velocity (`qd_des`) in State Vector:** Feedforward servo compensation depends on `target_velocity_at(sim_time)`, which is absent from the `(9,)` `observation.state`; single-step memoryless policies face mild partial observability unless multi-step observation windows are used.
2. **State-Only Dataset (`use_videos=False`):** No camera observations are present in this dataset; vision-based VLA/image policies cannot be trained until cameras (`front_cam`, `wrist_cam`) are added in a future milestone.
3. **Nominal-Only Training Coverage:** All `45` training episodes (`10,159` frames) represent nominal/corrective `NORMAL` operation (intentional design for Milestone 7/8 clean imitation learning), so the dataset does not teach fault/recovery handling (`SAFE_HOLD`).
4. **Separate Environments:** `.venv` (MuJoCo 4.2.0, Python 3.11.9) runs simulation and Milestone 1–7 checks, while `.venv-lerobot` (LeRobot 0.7.1, Python 3.12.16) handles dataset conversion, validation, and future training.
