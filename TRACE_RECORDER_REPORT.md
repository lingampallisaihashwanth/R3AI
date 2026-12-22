# R3AI Milestone 5: Persistent Simulation Trace Recorder Report

**Date:** 2026-12-17  
**Environment:** Windows 11, Python 3.11.9 (`.venv`), `mujoco 4.2.0`, `numpy 2.4.6`, `pytest 9.2.0`  
**Scope:** Persistent `50 Hz` JSONL episode trace recording aligned with `500 Hz` MuJoCo physics, with pre-`mj_step()` state-action synchronization and safe handling of incomplete episodes. No cameras, no LeRobot installation, and no model training added.

---

## 1. Where the Recorder Captures State and Action

### Execution Order Inspection (`r3ai/simulation.py`)
In each `0.002 s` (`500 Hz`) physics step (`step_index = 1, 2, ...`):

1. **Control Application (`t`):**
   - If `recovery_manager.is_holding` is `True`, `recovery_manager.apply_hold_commands(model, data)` writes bounded safe-hold commands to `data.actuator(...).ctrl[0]`.
   - Otherwise, `controller.apply(data, model=model)` writes desired trajectory + velocity/damping/`qfrc_bias` feedforward commands to `data.actuator(...).ctrl[0]`.
2. **External Disturbance Application (`t`):**
   - If configured, `disturbance.apply(data)` sets `data.joint(...).qfrc_applied[0]`.
3. **Trace Capture Hook — IMMEDIATELY BEFORE `mujoco.mj_step(model, data)`:**
   - Triggered on `(step_index - 1) % record_every_steps == 0` (`record_every_steps = 10` for `50 Hz` recording vs. `500 Hz` physics → `step_index = 1, 11, 21, ...` corresponding to `sim_time = 0.00, 0.02, 0.04, ...`).
   - Because `mj_step(model, data)` has **not** executed yet:
     - `sim_time`, `joint_positions`, `joint_velocities`, and `end_effector_pos` represent exact state **`s(t)`**.
     - `applied_action` is read directly from MuJoCo (`[float(data.actuator(name).ctrl[0]) for name in ACTUATOR_NAMES]`), capturing the exact actuator command **`a(t)`** that drives the upcoming `mj_step`.
     - `desired_joint_positions` comes from the active command source (`recovery_manager` or `controller`) at `sim_time = t`.
     - `divergence_state`, `recovery_state`, and `is_observation_fresh` reflect the supervisor's state at `t` (evaluated at `t = 0.0` before the loop and at every `10`-step `50 Hz` monitor tick).
4. **Physics Integration (`mj_step`):**
   - `mujoco.mj_step(model, data)` advances `s(t)` under `a(t)` to `s(t + dt)`.
5. **Post-Step Monitoring (`step_index % 10 == 0`):**
   - `StateMonitor`, `DivergenceMonitor`, and `RecoveryManager` run identically to Milestones 1–4 without any behavioral changes.

**Guarantee:** State `s(t+1)` is **never** paired with action `a(t)`.

---

## 2. Recorded Files & Format (`traces/`)

- **Per-frame JSONL (`traces/episode_XXXX.jsonl`):** One JSON object per line, flushed immediately on every captured frame so data is preserved even if a run aborts mid-episode.
- **Episode metadata (`traces/episode_XXXX.meta.json`):** Written at episode start with `complete: false` and `episode_termination_reason: "incomplete"`, then atomically replaced via a `.tmp` file on `finalize_episode()` (inside `try ... finally` in `run_simulation()` and `TraceRecorder.__exit__`) with exact `num_frames`, `duration_s`, `complete`, and `episode_termination_reason` (`completed`, `viewer_closed`, `viewer_closed_early`, `interrupted`, `error:<ExcType>`, or `incomplete`).

---

## 3. Example Recorded Episode Frame (`traces/episode_0000.jsonl`)

Generated with:

```powershell
.\.venv\Scripts\python.exe main.py --headless --fast --duration 2.0 --record-trace --episode-index 0
```

**Frame 0 (`t = 0.00 s`):**

```json
{
  "episode_index": 0,
  "frame_index": 0,
  "sim_time": 0.0,
  "joint_positions": [0.35, -0.7],
  "joint_velocities": [0.0, 0.0],
  "desired_joint_positions": [0.35, -0.7],
  "end_effector_pos": [0.017144890372772573, 0.0, 1.4105922633507961],
  "applied_action": [0.4830500479317448, -0.6111672777826722],
  "divergence_state": "NORMAL",
  "recovery_state": "NORMAL",
  "is_observation_fresh": true
}
```

**Frame 5 (`t = 0.10 s`):**

```json
{
  "episode_index": 0,
  "frame_index": 5,
  "sim_time": 0.10000000000000007,
  "joint_positions": [0.48124837849407204, -0.4894591378247486],
  "joint_velocities": [1.9368833498271234, 2.4020528136634],
  "desired_joint_positions": [0.513607431047407, -0.4798203518405604],
  "end_effector_pos": [0.15574075962065798, 0.0, 1.410828692073777],
  "applied_action": [0.6360935779822771, -0.40106245379167416],
  "divergence_state": "NORMAL",
  "recovery_state": "NORMAL",
  "is_observation_fresh": true
}
```

**Episode Metadata (`traces/episode_0000.meta.json`):**

```json
{
  "episode_index": 0,
  "task_description": "track sinusoidal joint trajectory",
  "physics_frequency_hz": 500.0,
  "recording_frequency_hz": 50.0,
  "initial_joint_positions": [0.35, -0.7],
  "controller_config": {
    "type": "SineWaveController",
    "shoulder_center": 0.35,
    "shoulder_amplitude": 0.75,
    "shoulder_freq_hz": 0.35,
    "elbow_center": -0.7,
    "elbow_amplitude": 0.65,
    "elbow_freq_hz": 0.55,
    "enable_feedforward": true
  },
  "disturbance_config": [],
  "episode_termination_reason": "completed",
  "complete": true,
  "num_frames": 100,
  "duration_s": 1.9800000000000015,
  "joint_names": ["shoulder", "elbow"],
  "actuator_names": ["shoulder_servo", "elbow_servo"],
  "trace_file": "episode_0000.jsonl",
  "created_at_wall_time": "2026-12-17T11:20:01.865"
}
```

---

## 4. Test Results

Executed inside `C:\Users\linga\Documents\R3AI\R3AI`:

```powershell
.\.venv\Scripts\pytest.exe -v
```

**Result:** **42 passed in 5.65s** (0 failed, 0 skipped):
- Milestones 1–4 existing suite (`36` tests across `test_robot.py`, `test_monitor.py`, `test_simulation.py`, `test_divergence.py`, `test_recovery.py`, `test_reliability.py`, `test_improvements.py`): **36 / 36 passed**.
- Milestone 5 trace recorder tests (`tests/test_trace_recorder.py`, `6` tests): **6 / 6 passed**:
  - `test_sampling_frequency_timestamp_alignment_and_jsonl_validity`
  - `test_pre_step_state_action_synchronization_not_s_t_plus_1`
  - `test_episode_boundaries_and_auto_increment`
  - `test_disturbance_episode_records_actual_hold_actions_and_supervisor_states`
  - `test_incomplete_episode_handled_safely_on_interruption`
  - `test_non_divisible_recording_frequency_raises`

---

## 5. Remaining Notes / Problems

1. **IEEE-754 Accumulation in `sim_time`:** MuJoCo accumulates `data.time` by adding `0.002` per step (`0.10000000000000007` instead of exact `0.1`). Downstream `LeRobotDataset` converters should use `frame_index / recording_frequency_hz` or tolerate `1e-6 s` float drift when validating timestamps.
2. **One-Step `qfrc_bias` Latency in Feedforward Control:** At `step_index = 1 + 10k`, `data.qfrc_bias` reflects the bias computed during the previous `mj_step`'s `mj_step1` (`dt = 2 ms` prior) rather than a fresh `mj_forward()`. This is deterministic and identical to the live controller behavior (`0.00029 rad` difference at `t = 0.10 s`), and `applied_action` records the exact `ctrl` value applied to MuJoCo.
3. **Single-Trajectory Demonstration Diversity:** All recorded demonstrations currently follow the single `SineWaveController` trajectory unless randomized initial poses or goal-reaching policies are added in a later milestone.
4. **Hard Process Termination (`SIGKILL`):** Line-by-line `flush()` preserves every already-written JSONL frame on disk, though if the OS forcibly kills Python mid-write without running `finally`/`__exit__`, `.meta.json` will accurately remain `complete: false` with `num_frames: 0` and must be reconciled by counting lines in the `.jsonl` file during conversion.
