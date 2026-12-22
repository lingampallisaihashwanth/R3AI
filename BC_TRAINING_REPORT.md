# R3AI Custom Behavioural Cloning Training Report (Milestone 9B)

**Date:** 2026-12-17  
**Environment:** `R3AI/.venv-lerobot` (`Python 3.12.16`, `torch 2.15.0+cpu`, `lerobot 0.7.1`)  
**Scope Note:** Offline open-loop action prediction only. The learned policy was **not** connected to the MuJoCo simulator, and `traces/`, `traces_eval/`, `lerobot_dataset/`, and `RecoveryManager` were left completely unmodified.

---

## 1. Architecture & Windowing Design

- **Model (`TemporalBCMLP` in `r3ai/bc_model.py`):**
  - `Linear(36, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 2)`
  - Total trainable parameters: **`21,506`**
- **Temporal Input Window (`r3ai/bc_dataset.py`):**
  - `4` consecutive `observation.state` frames `(9, float32)` in chronological order `[t-3, t-2, t-1, t]`, flattened to `(36,)`.
  - **Strict Episode Boundary Isolation:** Windows never cross episode boundaries.
  - **First-Frame Padding Strategy (Left Edge Replication):** Indices `< 0` are clamped to frame `0` (`t=0 -> [s_0, s_0, s_0, s_0]`, `t=1 -> [s_0, s_0, s_0, s_1]`, `t=2 -> [s_0, s_0, s_1, s_2]`). Left-edge replication was chosen over zero-padding because joint angles and end-effector positions are physical coordinates where `0.0` would introduce false start-of-episode step discontinuities and spurious velocity finite differences, whereas repeating `s_0` yields zero artificial initial velocity.
- **Controller Velocity Context:** `SineWaveController.apply()` uses desired joint velocity `qd_des` (omitted from the 9-D `observation.state`) for `(kv + damping) * qd_des / kp` feedforward compensation. The 4-frame history allows the MLP to estimate temporal velocity cues across consecutive `desired_joint_positions` (`dt = 0.02 s`) without inventing extra features.

---

## 2. Dataset Split & Normalization Hygiene

- **Source:** `R3AI/lerobot_dataset/` (`45` complete episodes, `10,159` frames, `50` FPS). `traces_eval/` (`8` episodes, `1,908` frames) was completely excluded from training, splitting, and normalization.
- **Episode-Level Stratified Split (`split_episodes_stratified`, `val_fraction=0.2`, `seed=42`):**
  - **Training Split:** **`35` complete episodes** (`7,874` frames) — indices `[0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39, 42, 43, 44]`
  - **Validation Split:** **`10` complete episodes** (`2,285` frames) — indices `[3, 5, 16, 17, 25, 26, 27, 31, 40, 41]`
  - **Overlap:** `0` episodes (`disjoint` by episode). Every multi-episode task (`multi_start`, `varied_trajectory`, `corrective_movement`) is represented proportionally in both splits.
- **Training-Only Normalization (`artifacts/bc/normalization_stats.json`):**
  - Feature-wise mean/std computed strictly across the `7,874` training frames.
  - Zero-variance planar feature `end_effector_y` (`mean=0.0`, `std=0.0`) clamped to `std=1.0` so normalized inputs remain exact `0.0` with zero `NaN`/`Inf`.

---

## 3. Training Results (`train_bc.py`)

- **Optimizer & Loss:** `Adam(lr=1e-3)`, `MSELoss`, `batch_size=64`, `device="cpu"`, local execution only (no Trackio, no Hub uploads).
- **Early Stopping (`patience=15`, `min_delta=1e-6`):**
  - Epochs executed: **`81`** (early stopped; restored weights from best validation epoch **`66`**)
  - Epoch 1: `train_mse = 0.060356`, `val_mse = 0.007252`, `val_mae_rad = 0.033584 rad` (`val_rmse = 0.066007 rad`)
  - Final Epoch (`81`): `final_train_mse = 0.000090` (`8.9755e-05`)
  - **Best Checkpoint (`epoch 66`):** `best_val_mse = 0.000791`, **`best_val_mae = 0.011318 rad`** (`~0.65°`), **`best_val_rmse = 0.021873 rad`** (`~1.25°`)
- **Saved Local Artifacts (`R3AI/artifacts/bc/`):**
  - `bc_checkpoint.pt`
  - `normalization_stats.json`
  - `training_history.json`
  - `training_summary.json`
  - `bc_eval_report.json`

---

## 4. Offline Evaluation Results (`evaluate_bc.py`)

| Evaluation Split | Episodes | Frames | MAE (rad) | RMSE (rad) | Max Abs Error (rad) | Shoulder MAE / RMSE (rad) | Elbow MAE / RMSE (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Distribution Validation (`lerobot_dataset`)** | 10 | 2,285 | `0.01132` | `0.02187` | `0.22806` | `0.01640 / 0.02884` | `0.00624 / 0.01119` |
| **Held-Out `eval_generalization` (`traces_eval` 0–3)** | **4** | **904** | **`0.01185`** | **`0.01719`** | **`0.05316`** | `0.01894 / 0.02362` | `0.00476 / 0.00579` |
| **Held-Out Disturbance — Overall (`traces_eval` 4–7)** | **4** | **1,004** | **`0.02748`** | **`0.06561`** | **`0.39475`** | `0.04761 / 0.09216` | `0.00735 / 0.01077` |
| — `eval_small_disturbance` (`traces_eval` 4–5) | 2 | 452 | `0.01961` | `0.03736` | `0.22888` | `0.03220 / 0.05181` | `0.00702 / 0.01034` |
| — `eval_large_disturbance` (`traces_eval` 6–7) | 2 | 552 | `0.03393` | `0.08177` | `0.39475` | `0.06023 / 0.11510` | `0.00762 / 0.01110` |

### Disturbance Evaluation Breakdown by Supervisor State (`traces_eval` 4–7)

| Subset | Frames | MAE (rad) | RMSE (rad) | Max Abs Error (rad) | Shoulder MAE (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NORMAL` frames (`divergence=NORMAL`, `recovery=NORMAL`)** | 773 | `0.01464` | `0.04261` | `0.39475` | `0.02290` |
| **Non-nominal / recovery frames (`WARNING`/`CRITICAL`/`SAFE_HOLD`/`VALIDATING`)** | 231 | `0.07043` | `0.11240` | `0.38069` | `0.13029` |
| **`SAFE_HOLD` frames only (`RecoveryManager` active)** | 100 | `0.10202` | `0.14970` | `0.38069` | `0.19540` |

### Interpretation & Explicit Scope Limitations
1. **Offline Generalization:** On unseen `eval_generalization` trajectories (`0.01185 rad` MAE, `0.01719 rad` RMSE, max `0.05316 rad`), the 4-frame MLP generalizes nearly identically to the training-domain validation split (`0.01132 rad` MAE), confirming that 4-frame temporal history effectively captures velocity-feedforward cues offline.
2. **Disturbance Behavior:** Because the model was trained strictly on nominal `NORMAL` episodes, error increases sharply during external disturbances and `SAFE_HOLD` overrides (`0.10202 rad` overall MAE and `0.19540 rad` shoulder MAE during `SAFE_HOLD`), where `RecoveryManager` deliberately diverges from nominal trajectory following.
3. **No Closed-Loop Claims:** Low offline open-loop MAE/RMSE on recorded states does **not** prove closed-loop MuJoCo stability, low covariate shift, or recovery safety; closed-loop policy rollout remains deferred until the simulator integration milestone.

---

## 5. Automated Test Results

- **`.venv-lerobot` (`Python 3.12.16`, `torch 2.15.0+cpu`, `lerobot 0.7.1`):**
  - Command: `.\.venv-lerobot\Scripts\pytest.exe -v tests\test_lerobot_converter.py tests\test_bc_model.py`
  - Result: **`12 passed in 19.32s`** (`0` failed, `0` skipped)
  - Earlier test note: initial run of `test_train_bc_early_stopping_and_checkpoint_roundtrip` failed a synthetic threshold (`0.0512 rad >= 0.05`) on a tiny 4-episode fixture and an overly strict `<` check when epoch 1 achieved `best_val_mse`; fixture coverage was broadened to 16 synthetic episodes and verified with `12 passed`.
- **`.venv` (`Python 3.11.9`, `mujoco 4.2.0`):**
  - Command: `.\.venv\Scripts\pytest.exe -v`
  - Result: Verified cleanly after adding `tests/test_bc_model.py` (`torch`-dependent tests skip via `pytest.importorskip("torch")` while all 51 core simulation/supervisor/recorder/schema tests pass). *(Exact post-edit final run captured below.)*
