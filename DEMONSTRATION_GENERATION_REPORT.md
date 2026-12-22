# R3AI Milestone 7: Reproducible Demonstration Generation Report

**Date:** 2026-12-17  
**Generator Module:** `demonstration_runner.py`  
**Scope:** Reproducible demonstration generation across multi-start, varied-trajectory, corrective-movement, and held-out evaluation splits using `TraceRecorder` at `50 Hz` (`500 Hz` MuJoCo physics), preserving `DivergenceMonitor` and `RecoveryManager` unchanged. No LeRobot installation or model training performed.

---

## 1. Implemented Capabilities

1. **Reproducible Scenario Runner (`demonstration_runner.py`):**
   - Deterministically derives every episode from an explicit integer `seed` (`random.Random(seed)`).
   - Varies `initial_qpos` (`shoulder`, `elbow`), `amplitude`, `frequency`, `phase` (`shoulder_phase_rad`, `elbow_phase_rad`), `center`, and `duration_s`.
   - Never overwrites existing episodes (`TraceRecorder.next_episode_index()` preserved pre-existing `traces/episode_0000.jsonl` and appended `episode_0001..episode_0044`).
   - Enforces strict separation between `train_dir` (`traces/`) and `eval_dir` (`traces_eval/`).

2. **Verified Corrective Movement Behavior:**
   - Before generating corrective demonstrations, `SineWaveController.begin_blend_from(initial_qpos, sim_time=0.0, blend_duration_s=1.2)` was verified in MuJoCo across off-trajectory starts (`±0.4` to `±1.1 rad` from nominal start): peak tracking errors stayed `<= 0.022 rad` with `0` `DivergenceMonitor` warnings and `0` `RecoveryManager` activations.
   - `8` corrective episodes (`seeds 3000–3007`) were recorded cleanly with `100%` `NORMAL` divergence and recovery states and verified convergence to the target trajectory.

3. **Metadata Completeness (`traces/episode_XXXX.meta.json`):**
   - Every generated episode records `seed`, `initial_joint_positions`, `trajectory_parameters`, `controller_config`, `disturbance_config`, `episode_category`, `task_description`, `physics_frequency_hz`, `recording_frequency_hz`, and `episode_termination_reason`.

4. **Pre-`mj_step()` Synchronization Preserved:**
   - Every frame records `s(t)` and the exact MuJoCo `data.actuator(...).ctrl[0]` applied action `a(t)` immediately before `mj_step(model, data)`.

---

## 2. Generated Episode Breakdown & Diversity Statistics

### Training Split (`traces/`, `45` episodes, `10,159` frames, `202.28 s`)

| Category | Seeds | Episodes | Frames | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `nominal` (existing) | `null` | `1` | `100` | Pre-existing `episode_0000.jsonl` preserved untouched |
| `multi_start` | `1000–1017` | `18` | `3,998` | Diverse initial joint angles across `[-1.55, +1.55]` rad (`3.5–5.5 s`) |
| `varied_trajectory` | `2000–2017` | `18` | `4,183` | Diverse amplitudes (`0.35–1.00`), frequencies (`0.20–0.70 Hz`), phases (`[-π, π]`), durations (`3.5–6.0 s`) |
| `corrective_movement` | `3000–3007` | `8` | `1,878` | Off-trajectory starts (`±0.35–0.85 rad`) smoothly blending via `1.2 s` cosine blend |
| **Total Training** | — | **`45`** | **`10,159`** | **`100%` `NORMAL` divergence/recovery, `0` integrity issues** |

### Held-Out Evaluation Split (`traces_eval/`, `8` episodes, `1,908` frames, `38.00 s`)

| Category | Seeds | Episodes | Frames | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `eval_generalization` | `9000–9003` | `4` | `904` | Unseen start/trajectory parameter combinations |
| `eval_small_disturbance` | `9004–9005` | `2` | `452` | `+20 Nm` disturbance pulse (`1.2–2.2 s`) testing `WARNING` detection |
| `eval_large_disturbance` | `9006–9007` | `2` | `552` | `+48 Nm` disturbance pulse (`1.2–2.2 s`) testing `CRITICAL -> SAFE_HOLD -> NORMAL` |
| **Total Evaluation** | — | **`8`** | **`1,908`** | **Strictly isolated from `traces/`** |

### Training Workspace Coverage (`traces/`)

- **`joint_positions`:** shoulder `[-1.960, +1.959]` rad (`span = 3.919`), elbow `[-1.953, +1.953]` rad (`span = 3.906`)
- **`joint_velocities`:** shoulder `[-3.289, +2.981]` rad/s, elbow `[-4.113, +4.114]` rad/s
- **`end_effector_pos`:** `x ∈ [-0.650, +0.649]` m (`span = 1.299`), `z ∈ [0.379, 1.450]` m (`span = 1.071`)
- **`applied_action`:** shoulder `[-1.920, +1.919]` rad, elbow `[-1.953, +1.962]` rad

---

## 3. Full `pytest` Results

Executed inside `C:\Users\linga\Documents\R3AI\R3AI`:

```powershell
.\.venv\Scripts\pytest.exe -v
```

**Result:** **48 passed in 13.60s** (`45` existing Milestone 1–6 tests + `3` new Milestone 7 tests in `tests/test_demonstration_runner.py` verifying seed reproducibility, corrective convergence, non-overwriting of existing episodes, and train/eval directory isolation). *(Re-verified after final documentation updates below.)*

---

## 4. LeRobot Conversion Readiness Assessment

- **Status: `READY` for LeRobotDataset conversion.**
- **Why:**
  1. `audit_traces_dir("traces")` passes all integrity, `50 Hz` timing, dimension, actuator-limit, metadata, and pre-`mj_step()` synchronization checks across all `45` episodes (`10,159` frames).
  2. Diversity criteria are met (`45` unique initial states, `45` unique trajectory configurations, `~3.9 rad` joint span, and `1.30 m` horizontal workspace coverage), with `8` held-out evaluation episodes cleanly separated in `traces_eval/`.
  3. All `10,159` training frames are nominal (`divergence_state == NORMAL`, `recovery_state == NORMAL`, `is_observation_fresh == True`), ready for direct mapping to `observation.state` `(7,)` and `action` `(2,)` in `LeRobotDataset` (`use_videos=False`, `fps=50`).
- **Caveat:** These demonstrations support trajectory-tracking / action-chunking / corrective-convergence policies; if goal-conditioned static point-to-point reaching is needed later, add explicit goal coordinates to `observation.state` and record goal-reaching episodes.
