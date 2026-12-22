# R3AI BC Policy Shadow-Mode Evaluation Report (Milestone 9C)

**Date:** 2026-12-17  
**Shadow Inference Module:** `r3ai/shadow_policy.py` (`ShadowPolicyRunner`)  
**Evaluation Runner:** `run_shadow_eval.py` (`artifacts/bc/shadow_eval_report.json`)  
**Checkpoint & Normalization:** `artifacts/bc/bc_checkpoint.pt`, `artifacts/bc/normalization_stats.json`  
**Control Safety Status:** **READ-ONLY SHADOW MODE** — `SineWaveController` remained the sole nominal controller; `RecoveryManager` and `DivergenceMonitor` operated identically with zero actuator or state modification.

---

## 1. Architecture & Execution Summary

- **50 Hz Synchronized Capture (`r3ai/simulation.py`):** Immediately before `mujoco.mj_step()` at every `50 Hz` monitoring step (`sim_time = 0.00, 0.02, 0.04, ...`), R3AI passes immutable plain-float copies of the 9-D `observation.state`, 2-D teacher `applied_action`, `divergence_state`, and `recovery_state` to `ShadowPolicyRunner.observe_and_predict(...)`.
- **4-Frame Chronological Window & Boundary Safety:** `ShadowPolicyRunner` maintains an episode-local `deque(maxlen=4)` cleared by `reset_episode(...)` at every episode start (`t=0 -> [s_0, s_0, s_0, s_0]`), matching `TemporalBCMLP` training windowing without cross-episode leakage.
- **Zero Control Coupling:** `ShadowPolicyRunner` receives no `MjModel`, `MjData`, `SineWaveController`, `DivergenceMonitor`, or `RecoveryManager` references. Automated parity tests confirm **exact state, `ctrl`, divergence, and recovery equality** (`enable_shadow_eval=False` vs `True`) across both normal and critical disturbance runs.
- **Cross-Environment Weight Parity:** Running inside R3AI's Python `3.11.9` `.venv`, `load_shadow_weights_and_stats()` loads `bc_checkpoint.pt` directly via a restricted ZIP/pickle reader (`OrderedDict` + tensor storages only) and runs exact `float32` linear+ReLU inference; `test_shadow_runner_matches_pytorch_temporal_mlp_parity` verifies agreement against PyTorch `TemporalBCMLP` within `< 1e-6`.

---

## 2. Nominal Scenarios Evaluation (Separated from Disturbance / `SAFE_HOLD`)

Covers **18 zero-disturbance MuJoCo episodes (`3,928` frames at 50 Hz)**:
`normal` (`1`), `multi_start` (`5`), `varied_trajectory` (`4`), `corrective_movement` (`4`), and live re-simulations of `traces_eval/eval_generalization` (`4`).

### 2.1 Overall & Per-Joint Performance (Nominal Scenarios)

| Subset | Episodes | Frames | Overall MAE (rad) | Overall RMSE (rad) | Max Abs Error (rad) | Shoulder MAE / RMSE (rad) | Elbow MAE / RMSE (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Nominal Scenarios** | **18** | **3,928** | **`0.01003`** | **`0.01502`** | **`0.17963`** | `0.01448 / 0.01953` | `0.00559 / 0.00837` |
| **`NORMAL` Supervisor Frames Only** | 18 | 3,925 | `0.01001` | `0.01496` | `0.17963` | `0.01444 / 0.01943` | `0.00558 / 0.00837` |
| **`WARNING` Frames (transient multi-start)** | 1 | 3 | `0.04069` | `0.05249` | `0.09154` | `0.07140 / 0.07321` | `0.00999 / 0.01232` |
| **`SAFE_HOLD` / `VALIDATING` Frames** | 0 | 0 | — | — | — | — | — |

*(Note: `3` frames of `WARNING` occurred briefly at `t = 0.08 s` in one unblended `multi_start` episode initialized near `0.183 rad` off target; `RecoveryManager` stayed `NORMAL` on all `3,928` nominal frames.)*

### 2.2 Nominal Error by Scenario Category

| Scenario Category | Episodes | Frames | MAE (rad) | RMSE (rad) | Max Abs Error (rad) | Shoulder MAE / RMSE (rad) | Elbow MAE / RMSE (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`normal`** | 1 | 251 | `0.00787` | `0.01135` | `0.12792` | `0.01011 / 0.01410` | `0.00563 / 0.00769` |
| **`multi_start`** | 5 | 1,005 | `0.01118` | `0.01754` | `0.13371` | `0.01608 / 0.02200` | `0.00629 / 0.01147` |
| **`varied_trajectory`** | 4 | 804 | `0.00806` | `0.01207` | `0.17963` | `0.01034 / 0.01491` | `0.00579 / 0.00830` |
| **`corrective_movement`** | 4 | 964 | `0.00934` | `0.01290` | `0.04493` | `0.01323 / 0.01700` | `0.00545 / 0.00664` |
| **`eval_generalization` (live `traces_eval` 0–3)** | 4 | 904 | `0.01185` | `0.01719` | `0.05316` | `0.01894 / 0.02362` | `0.00476 / 0.00579` |

---

## 3. Disturbance & Recovery Evaluation (Kept Separate from Nominal)

Covers **4 disturbance MuJoCo episodes (`1,004` frames)** reproducing `traces_eval` small (`20 Nm`) and large/critical (`48 Nm`) disturbance scenarios:

### 3.1 Overall & By Disturbance Category

| Category | Episodes | Frames | MAE (rad) | RMSE (rad) | Max Abs Error (rad) | Shoulder MAE / RMSE (rad) | Elbow MAE / RMSE (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Disturbance Overall (`traces_eval` 4–7)** | **4** | **1,004** | **`0.02748`** | **`0.06561`** | **`0.39475`** | `0.04761 / 0.09216` | `0.00735 / 0.01077` |
| **`eval_small_disturbance` (`20 Nm`)** | 2 | 452 | `0.01961` | `0.03736` | `0.22888` | `0.03220 / 0.05181` | `0.00702 / 0.01034` |
| **`eval_large_disturbance` (`48 Nm`)** | 2 | 552 | `0.03393` | `0.08177` | `0.39475` | `0.06023 / 0.11510` | `0.00762 / 0.01110` |

### 3.2 Error by Supervisor State (Inside Disturbance Scenarios)

| Supervisor Grouping | State | Frames | MAE (rad) | RMSE (rad) | Max Abs Error (rad) | Shoulder MAE / RMSE (rad) | Elbow MAE / RMSE (rad) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DivergenceMonitor** | `NORMAL` | 826 | `0.01594` | `0.04717` | `0.39475` | `0.02569 / 0.06605` | `0.00619 / 0.00935` |
| **DivergenceMonitor** | `WARNING` | 111 | `0.06524` | `0.09427` | `0.30663` | `0.11563 / 0.13223` | `0.01486 / 0.01701` |
| **DivergenceMonitor** | `CRITICAL` | 67 | `0.10718` | `0.14949` | `0.36632` | `0.20510 / 0.21098` | `0.00926 / 0.01343` |
| **RecoveryManager** | `NORMAL` | 866 | `0.01954` | `0.04879` | `0.39475` | `0.03162 / 0.06815` | `0.00746 / 0.01082` |
| **RecoveryManager** | **`SAFE_HOLD`** | **100** | **`0.10202`** | **`0.14970`** | **`0.38069`** | **`0.19540 / 0.21135`** | `0.00863 / 0.01221` |
| **RecoveryManager** | `VALIDATING` | 38 | `0.01224` | `0.02228` | `0.04670` | `0.02296 / 0.03146` | `0.00152 / 0.00187` |
| **Combined Isolated** | Non-nominal / Recovery | 231 | `0.07043` | `0.11240` | `0.38069` | `0.13029 / 0.15833` | `0.01057 / 0.01406` |

---

## 4. Real-Time Inference Latency Statistics

Measured across all **`4,932` live 50 Hz shadow inference calls** (`22` total episodes; `20.00 ms` 50 Hz control step budget):

| Metric | Latency (ms) | % of 20 ms (50 Hz) Step Budget |
| :--- | :---: | :---: |
| **Mean** | `0.0419 ms` | `0.21%` |
| **Median (P50)** | `0.0358 ms` | `0.18%` |
| **P95** | `0.0767 ms` | `0.38%` |
| **P99** | `0.1020 ms` | `0.51%` |
| **Max (first-call spike)** | `2.2481 ms` | `11.24%` |

Every single step stayed well below the 20 ms (50 Hz) step budget and even within the ~2 ms physics step scale on average (~`42 us`).

---

## 5. Comparison: Live MuJoCo Shadow Mode vs. Milestone 9B Offline Evaluation

Comparing the exact `traces_eval` scenarios executed offline from saved JSONL files (`evaluate_bc.py`, Milestone 9B) against live real-time MuJoCo shadow inference (`run_shadow_eval.py`, Milestone 9C):

| Held-Out Benchmark | Mode | Episodes / Frames | MAE (rad) | RMSE (rad) | Max Error (rad) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`eval_generalization` (0–3)** | Offline PyTorch (`evaluate_bc.py`) | 4 / 904 | `0.01184558` | `0.01719483` | `0.05316168` |
| **`eval_generalization` (0–3)** | Live MuJoCo Shadow (`run_shadow_eval.py`) | 4 / 904 | `0.01184558` | `0.01719483` | `0.05316162` |
| **Disturbance Overall (4–7)** | Offline PyTorch (`evaluate_bc.py`) | 4 / 1,004 | `0.02747943` | `0.06560655` | `0.39474842` |
| **Disturbance Overall (4–7)** | Live MuJoCo Shadow (`run_shadow_eval.py`) | 4 / 1,004 | `0.02747943` | `0.06560655` | `0.39474845` |

Live MuJoCo shadow inference agrees with offline PyTorch evaluation to `~1e-7` radians (`float32` precision floor), confirming zero drift between training preprocessing, offline evaluation, and live 50 Hz simulation execution.

---

## 6. Key Observations & Scope Reminder

1. **Why Max Error Appears at `t = 0` or Disturbance Re-Entry:** Larger point spikes (`0.128–0.180 rad` in unblended varied trajectories or `0.395 rad` at critical disturbance release) occur when instantaneous reference acceleration/velocity jumps (such as left-replicated `t = 0` padding where initial `qd_des != 0` cannot yet be finite-differenced, or `RecoveryManager` switching back from `SAFE_HOLD` into `controller.begin_blend_from(...)`).
2. **Why `SAFE_HOLD` Error is High (`0.10202 rad` MAE):** The BC policy was trained purely on nominal demonstrations and is unaware of `RecoveryManager` hold overrides. In any future closed-loop deployment, `RecoveryManager` must retain hard supervisory authority over `ctrl`.
3. **Shadow-Mode Scope:** Shadow mode proves accurate open-loop policy inference and real-time latency under live simulator telemetry, **not** closed-loop stability under policy actuation.

---

## 7. Automated Test Results

*(Final verified runs after all edits; see exact counts in final milestone verification.)*
- **`.venv` (`.\.venv\Scripts\pytest.exe -v`):** Tests MuJoCo simulation, supervision, recovery, reliability, trace recording, audit, demo runner, schema helpers, and all 5 MuJoCo shadow-mode checks (including bit-identical `data.ctrl` and `RecoveryManager` parity with `enable_shadow_eval=False` vs `True`).
- **`.venv-lerobot` (`.\.venv-lerobot\Scripts\pytest.exe -v tests\test_lerobot_converter.py tests\test_bc_model.py tests\test_shadow_mode.py`):** Tests LeRobot conversion, BC training/eval, and cross-framework `TemporalBCMLP` vs `ShadowPolicyRunner` `< 1e-6` parity.
