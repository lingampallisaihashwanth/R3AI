# R3AI Milestone 10C — DAgger Behavioural Cloning Retraining Report

**Date:** 2026-12-17  
**Scope:** Simulation-only retraining of a second-generation `TemporalBCMLP` (`artifacts/bc_dagger_v2/`) using combined original demonstrations (`traces/`) and DAgger rollouts (`traces_bc_agg/`), with offline and 3-way matched MuJoCo closed-loop evaluation against `SineWaveController` and the original BC policy (`artifacts/bc/bc_checkpoint.pt`).  
**Preserved Assets (Unmodified):** `traces/`, `traces_bc_agg/`, `traces_eval/`, `artifacts/bc/bc_checkpoint.pt`, `artifacts/bc/normalization_stats.json`, `RecoveryManager`, and `DivergenceMonitor`.

---

## 1. Dataset Inspection & Composition

Both datasets were verified via `r3ai/bc_dagger_data.py`:

| Dataset Source | Episodes | Frames | Obs Dim | Window Shape | Action Label Source | Window Strategy | Supervisor States |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Original (`traces/`) | 45 | 10,159 | `(9,)` | `(4, 9)` | `applied_action` (`(2,)`) | Left-edge replication inside episode | `NORMAL/NORMAL`: `10,159` |
| Aggregated (`traces_bc_agg/`) | 40 | 1,424 | `(9,)` | `(4, 9)` | `expert_action` (`(2,)`) | Exact captured `observation_window` (`max_tail_err = 0.0`) | `NORMAL/NORMAL`: `1,424` |
| Held-out Test (`traces_eval/`) | 8 | — | `(9,)` | — | `applied_action` (`(2,)`) | **Excluded from train & val** | Separate (`NORMAL`, `WARNING`, `SAFE_HOLD`, `VALIDATING`) |

Category breakdown:
- `traces/`: `nominal` (`1`), `multi_start` (`18`), `varied_trajectory` (`18`), `corrective_movement` (`8`).
- `traces_bc_agg/`: `nominal` (`2`), `multi_start` (`14`), `varied_trajectory` (`14`), `corrective_movement` (`10`).

---

## 2. Episode-Level Train / Validation Splits (Zero Leakage)

Disjoint episode splitting (`split_original_and_dagger_episodes(val_fraction=0.2, seed=42)`) kept complete episodes together and excluded all `traces_eval/` seeds (`9000..9007`):

- **`orig_train` (`35` episodes, `7,874` frames):** `[0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39, 42, 43, 44]`
- **`orig_val` (`10` episodes, `2,285` frames — identical to Milestone 9B):** `[3, 5, 16, 17, 25, 26, 27, 31, 40, 41]`
- **`agg_train` (`31` episodes, `1,021` frames):** `[0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 15, 16, 17, 19, 20, 21, 22, 23, 24, 27, 28, 29, 30, 31, 32, 33, 34, 37, 38, 39]`
- **`agg_val` (`9` episodes, `403` frames):** `[1, 6, 9, 14, 18, 25, 26, 35, 36]`

Normalization statistics (`artifacts/bc_dagger_v2/normalization_stats.json`) were freshly fit ONLY on the `8,895` combined training samples (`orig_train` + `agg_train`).

---

## 3. Training Strategy & Learning Curve

- **Architecture (`TemporalBCMLP`):** `Linear(36, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 2)` (`21,506` parameters).
- **Hyperparameters:** `MSELoss`, `Adam(lr=0.0005)`, `batch_size=64`, `seed=42`, early stopping (`patience=20`, `max_epochs=200`), CPU execution.
- **70% / 30% Epoch Mixing (`MixedEpochDataset`):** `11,249` draws per epoch = `7,874` original (`69.997%`) + `3,375` balanced DAgger (`30.003%`).
- **Convergence:** Ran `200` epochs; best weighted validation MSE (`0.70 * val_mse_orig + 0.30 * val_mse_agg`) = **`0.001288`** at **epoch `189`**.

| Epoch | Train MSE | Weighted Val MSE | `orig_val` MAE (rad) | `agg_val` MAE (rad) | `agg_val` RMSE (rad) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.076933 | 0.008605 | 0.03861 | 0.06825 | 0.09085 |
| 10 | 0.000799 | 0.002714 | 0.02165 | 0.04149 | 0.05722 |
| 50 | 0.000181 | 0.002231 | 0.02267 | 0.03254 | 0.04667 |
| 100 | 0.000126 | 0.001633 | 0.01770 | 0.02750 | 0.03901 |
| 150 | 0.000102 | 0.001583 | 0.01781 | 0.02624 | 0.03745 |
| **189 (Best)** | **0.000069** | **0.001288** | **0.01625** | **0.02527** | **0.03613** |
| 200 | 0.000077 | 0.001300 | 0.01625 | 0.02470 | 0.03550 |

---

## 4. Offline Baseline Comparison (`artifacts/bc_dagger_v2/evaluation_results.json`)

Both checkpoints were evaluated with their own training normalization on identical slices:

| Split (Episodes / Frames) | Model | MAE (rad) | RMSE (rad) | P95 (rad) | P99 (rad) | Max Error (rad) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `val_original` (10 / 2,285) | Original BC | **0.01132** | **0.02187** | **0.04020** | 0.09284 | 0.22806 |
|  | DAgger BC v2 | 0.01625 | 0.02478 | 0.05555 | **0.09201** | **0.21472** |
| `val_dagger` (9 / 403) | Original BC | 0.07923 | 0.11017 | 0.24161 | 0.34269 | 0.44537 |
|  | DAgger BC v2 | **0.02527** | **0.03613** | **0.07700** | **0.13136** | **0.17266** |
| `val_combined` (19 / 2,688) | Original BC | 0.02150 | 0.04719 | 0.09720 | 0.21967 | 0.44537 |
|  | DAgger BC v2 | **0.01760** | **0.02679** | **0.05896** | **0.09899** | **0.21472** |
| `eval_generalization` (4 / 904) | Original BC | 0.01185 | 0.01719 | 0.03880 | 0.04558 | **0.05316** |
|  | DAgger BC v2 | **0.01065** | **0.01425** | **0.02945** | **0.04329** | 0.05912 |
| `eval_small_disturbance` (2 / 452) | Original BC | 0.01961 | 0.03736 | 0.09427 | 0.13847 | 0.22888 |
|  | DAgger BC v2 | **0.01409** | **0.02304** | **0.04473** | **0.08960** | **0.21199** |
| `eval_large_disturbance` (2 / 552) | Original BC | 0.03393 | 0.08177 | 0.21166 | 0.36150 | **0.39475** |
|  | DAgger BC v2 | **0.02351** | **0.05137** | **0.09341** | **0.20605** | 0.67627 |

### Disturbance Evaluation by Supervisor State (`traces_eval/`, 4 Disturbance Episodes)

| Supervisor State (Frames) | Model | MAE (rad) | RMSE (rad) | P95 (rad) | P99 (rad) | Max (rad) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `NORMAL` (773) | Original BC | 0.01464 | 0.04261 | **0.03714** | 0.26711 | 0.39475 |
|  | DAgger BC v2 | **0.01423** | **0.02771** | 0.04623 | **0.11647** | **0.33910** |
| `WARNING` (93) | Original BC | 0.06024 | 0.08414 | 0.10840 | 0.28236 | 0.30663 |
|  | DAgger BC v2 | **0.02132** | **0.02939** | **0.06123** | **0.10122** | **0.12566** |
| `SAFE_HOLD` (100) | Original BC | 0.10202 | 0.14970 | 0.30919 | **0.36638** | **0.38069** |
|  | DAgger BC v2 | **0.05903** | **0.10057** | **0.19826** | 0.43608 | 0.67627 |
| `VALIDATING` (38) | Original BC | 0.01224 | 0.02228 | 0.04454 | 0.04532 | 0.04670 |
|  | DAgger BC v2 | **0.01205** | **0.01724** | **0.02951** | **0.03155** | **0.03607** |

---

## 5. Closed-Loop 3-Way Comparison (`artifacts/bc_dagger_v2/closed_loop_comparison.json`)

Executed on all **18 matched disturbance-free scenarios** (`3,928` 50 Hz samples; `39,118` 500 Hz steps per arm) with identical Milestone 10A supervision (`max_slew_rad = 0.25`, `max_input_abs_z = 4.0`):

| Metric | Baseline (`SineWaveController`) | Original BC | DAgger BC v2 | V2 vs Original BC |
| --- | ---: | ---: | ---: | --- |
| Joint Tracking MAE | 0.00615 rad | 0.01708 rad | **0.01073 rad** | **-37.2%** |
| Joint Tracking RMSE | 0.01183 rad | 0.04239 rad | **0.02045 rad** | **-51.8%** |
| Max Joint Tracking Error | 0.24631 rad | 0.40041 rad | **0.24631 rad** | **-38.5%** |
| Shoulder / Elbow MAE | 0.00909 / 0.00321 rad | 0.02355 / 0.01060 rad | **0.01384 / 0.00761 rad** | **-41.2% / -28.2%** |
| End-Effector MAE / Max | 7.05 / 146.84 mm | 16.81 / 254.77 mm | **10.01 / 146.84 mm** | **-40.5% / -42.4%** |
| `WARNING` Divergence Events | 2 | 36 | **4** | **-88.9%** |
| `WARNING` / `CRITICAL` Steps | 3 / 0 | 107 / 0 | **6 / 0** | **-94.4% / 0** |
| `SAFE_HOLD` Entries | 0 | 0 | **0** | Safe |
| BC Active Physics Steps | 0 | 5,150 | **6,580** | **+27.8%** |
| Fallbacks / Saturations | N/A | 18 / 0 | **18 / 0** | Same / 0 sat |
| Latency Mean / Max | N/A | 0.0461 / 0.4919 ms | **0.0434 / 0.2631 ms** | Fast (< 0.3 ms) |

### Closed-Loop Breakdown by Scenario Category

| Category (Eps) | Baseline MAE (rad) | Orig BC MAE (rad) | DAgger v2 MAE (rad) | Orig BC Steps | V2 BC Steps | V2 Warn Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal` (1) | 0.00499 | 0.01831 | **0.00761** | 560 | 450 | 0 |
| `multi_start` (5) | 0.00752 | 0.01958 | **0.00920** | 1,040 | 580 | 2 |
| `varied_trajectory` (4) | 0.00648 | 0.02106 | **0.01062** | 1,530 | **1,620** | 0 |
| `corrective_movement` (4) | 0.00578 | 0.01235 | 0.01294 (max **0.1328**) | 770 | **2,040** | 2 |
| `eval_generalization` (4) | 0.00506 | 0.01544 | **0.01103** | 1,250 | **1,890** | 0 |

### Safety & Fallback Observations

- Original BC exited `18 / 18` episodes via `DIVERGENCE_WARNING` (only after tracking error crossed `0.120 rad`).
- DAgger BC v2 triggered only **`2` `DIVERGENCE_WARNING`** fallbacks (`ep 2`, where even baseline controller emits a `WARNING` event from initial multi-start offset, and `ep 13`); its other `16` fallbacks were preventative safety trips BEFORE position divergence occurred: **`14` `SLEW_LIMIT_EXCEEDED`** (`0.255–0.382 rad > 0.250 rad`) and **`2` `INPUT_OOD_RANGE`** (`|z| > 4.00`). Consequently, maximum joint error dropped back to the controller baseline (`0.24631 rad`) with `0` `CRITICAL` steps and `0` `SAFE_HOLD` entries.
- Notice on `corrective_movement`, DAgger BC v2 held closed-loop control nearly `3×` longer (`2,040` vs `770` steps), yielding slightly higher full-episode MAE (`0.01294` vs `0.01235 rad`) than Original BC (which fell back to the `0.0058 rad` teacher much earlier), while cutting peak corrective error nearly in half (`0.1328` vs `0.2681 rad`) and cutting divergence events `8 -> 2`.

---

## 6. Saved Checkpoint Artifacts (`artifacts/bc_dagger_v2/`)

- `artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt` (PyTorch weights + architecture + metadata)
- `artifacts/bc_dagger_v2/normalization_stats.json` (fit strictly on `orig_train + agg_train`)
- `artifacts/bc_dagger_v2/training_history.json` (200 epochs)
- `artifacts/bc_dagger_v2/model_config.json`
- `artifacts/bc_dagger_v2/dataset_manifest.json`
- `artifacts/bc_dagger_v2/evaluation_results.json`
- `artifacts/bc_dagger_v2/closed_loop_comparison.json`

---

## 7. Remaining Limitations & Final Decision

- **Remaining Limitations:**
  1. Single-step action slew spikes (`0.255–0.382 rad`) triggered `SLEW_LIMIT_EXCEEDED` in `14 / 18` episodes even while joint tracking remained accurate — driven by finite-difference estimation of `qd_des` from 4-frame `q_des` histories without explicit `qd_des` inputs or action-smoothness regularization.
  2. In `eval_large_disturbance` `SAFE_HOLD` frames (where `RecoveryManager` owns control and BC is blocked), single-frame peak prediction error increased (`0.67627 rad` vs `0.38069 rad`), reinforcing why `RecoveryManager` must always preempt BC.
  3. On `val_original` alone, nominal offline MAE rose from `0.01132` to `0.01625 rad`, reflecting capacity shared across nominal and recovery states.

### Final Decision

**YES — DAgger BC v2 is demonstrably superior to Original BC in closed-loop MuJoCo control** (`-37.2%` joint tracking MAE, `-51.8%` joint RMSE, `-38.5%` max joint error matching the baseline controller ceiling, `-40.5%` end-effector error, `-88.9%` `WARNING` divergence events, and `+27.8%` more closed-loop steps), alongside **`-68.1%` offline MAE on `val_dagger`** and improved **`eval_generalization` MAE (`0.01185 -> 0.01065 rad`)**. Because preventative slew/OOD safety fallbacks still activate before completing full `4–5 s` episodes unassisted, `--bc-control` must remain feature-gated under active R3AI supervision.
