# R3AI Milestone 10B — BC Dataset Aggregation Research & Collection Report

**Date:** 2026-12-17  
**Scope:** Closed-loop failure analysis, non-mutating teacher oracle verification, DAgger-style demonstration collection (`traces_bc_agg/`), data quality validation, and training pipeline design (no model retraining in this milestone).  
**Primary Artifacts:** `r3ai/controller.py`, `r3ai/simulation.py`, `r3ai/dagger_pipeline.py`, `run_dagger_collection.py`, `traces_bc_agg/`, `artifacts/bc/dagger_collection_report.json`, `tests/test_dagger_pipeline.py`.

---

## 1. Closed-Loop Failure Analysis (18 Milestone 10A Episodes)

Across all 18 matched disturbance-free closed-loop episodes (`515` active BC frames at `50 Hz`, `5,150` physics steps; BC enabled at `t = 0.06 s` in every episode):

- **First `WARNING` & Fallback Timing:**
  - Every single episode transitioned directly from BC control to `DIVERGENCE_WARNING` fallback (`18 / 18`, `0` `CRITICAL` steps, `0` `SAFE_HOLD` entries).
  - Earliest fallback: **`0.30 s`** (`0.24 s` BC-controlled duration).
  - Mean fallback: **`0.6322 s`** (`0.5722 s` BC-controlled duration).
  - Latest fallback: **`1.56 s`** (`1.50 s` BC-controlled duration, `varied_trajectory` ep 9; `normal` ep 0 held `1.12 s` until `t = 1.18 s`).
- **Pre-Fallback Joint Tracking Error:**
  - Shoulder tracking error peaked at **`0.1583–0.4004 rad`** before fallback and ranged from **`0.1317–0.3815 rad`** at the `WARNING` trigger tick (`0.23826 rad` mean shoulder error vs `0.00658 rad` in training traces).
  - Elbow tracking error at `WARNING` averaged **`0.08119 rad`** (`0.0109–0.1918 rad`, vs `0.00218 rad` in training traces).

### Covariate Shift & Feature Distribution Analysis

Comparison between the original training dataset (`traces/`: `45` episodes, `10,159` frames) and closed-loop BC states (`515` active frames; `18` fallback frames) under training `normalization_stats.json`:

1. **Joint-Space Manifold Deviation (Nearest-Neighbor Normalized Distance):**
   - Training self-NN distance in 9-D z-space: **`0.1077` mean** (`P95 = 0.2071`).
   - Active BC-controlled frames to training: **`0.5830` mean** (**5.4× larger**; `P95 = 0.9841`, `max = 1.4377`).
   - Fallback frames to training: **`0.7936` mean** (**7.4× larger**; `max = 1.8856`).
2. **Temporal Velocity Jerk (Largest Single-Feature Dynamic Shift):**
   - Although marginal min/max positions stay mostly inside training bounds (`max |z| = 2.936` at fallback, `bc_oob_rate <= 1.94%`), frame-to-frame velocity increments explode under closed-loop rollouts:
     - **`qd_shoulder` `50 Hz` delta `|qd[t] - qd[t-1]|`:** **`0.21626 rad/s`** mean under BC vs **`0.05430 rad/s`** in training (**`3.98×` shift**), with fallback mean `|z| = 1.5087` and mean shift `0.6865 σ`.
     - **`qd_elbow` `50 Hz` delta:** **`0.29554 rad/s`** mean vs **`0.07839 rad/s`** in training (**`3.77×` shift**), with peak fallback `|z| = 2.9356`.
     - **`ee_x` `50 Hz` delta:** **`0.01373 m`** mean vs **`0.00855 m`** in training (**`1.61×` shift**).
3. **Coupled Tracking Error Shift (`|q - q_des|`):**
   - Original `traces/` keeps `(q, q_des)` tightly coupled (`shoulder` mean `0.00658 rad`, max `0.05777 rad`; `elbow` mean `0.00218 rad`).
   - Closed-loop BC visits decoupled `(q, q_des)` states (`shoulder` mean `0.08599 rad`, **`13.1×` higher**; `elbow` mean `0.05210 rad`, **`23.9×` higher**).
   - Because `TemporalBCMLP` consumes 4-frame windows `[t-3..t]`, small initial prediction errors create unseen velocity oscillations (`qd` deltas ~4× training) and off-manifold `(q, q_des)` pairs that compound into `WARNING` divergence.

---

## 2. Non-Mutating Expert Action Generation Verification

Added pure non-mutating teacher methods to `SineWaveController` in `r3ai/controller.py`:

- `SineWaveController.compute_action(data, model=model)`: computes `(target, [ctrl_shoulder, ctrl_elbow])` using live `data.time`, `model` actuator/joint gains, and `data.joint(name).qfrc_bias[0]` **without** updating `self._last_target` or writing `data.ctrl`. `SineWaveController.apply()` delegates to `compute_action()` so physics control and expert labeling share identical arithmetic.
- `SineWaveController.compute_action_for_state(model, qpos, qvel, sim_time, scratch_data=...)`: computes exact teacher output for arbitrary standalone `(qpos, qvel, sim_time)` via `mj_forward` on a separate scratch `MjData`.

### Verification Results (`verify_expert_oracle_non_mutating()`)

- **Physics state & controller non-mutation:** Checked `qpos`, `qvel`, `ctrl`, `qfrc_bias`, `data.time`, and `controller._last_target` before/after `compute_action()` across **`2,000` physics steps** (`1,000` nominal + `1,000` corrective blend): **zero mutations detected**.
- **Exact match vs `SineWaveController.apply()`:**
  - Live `compute_action()` vs `apply()`: **`0.0` rad max difference** (`0.00e+00`) over all `2,000` steps.
  - Arbitrary random states (`100` states via `compute_action_for_state()` + `mj_forward` vs `apply()`): **`0.0` rad max difference** (`0.00e+00`).
- **Single-writer guarantee:** During collection (`r3ai/simulation.py` + `r3ai/dagger_pipeline.py`), `BCController` remains the sole writer to `data.ctrl`; `controller.compute_action()` only reads pre-step state (`t`) before `mj_step()`.

---

## 3. Dataset Aggregation (`traces_bc_agg/`)

Collected **40 closed-loop BC rollout episodes** (`1,424` synchronized `50 Hz` frames) into isolated **`traces_bc_agg/`** using training-only seeds **`10000..10309`** (disjoint from original `traces/` seeds `1000..3007`, Milestone 9C/10A benchmark seeds `5100..5303`, and `traces_eval/` seeds `9000..9007`). Both `traces/` (`45` episodes) and `traces_eval/` (`8` episodes) were left completely unmodified.

### Aggregated Collection Breakdown

| Category | Episodes | BC-Controlled Frames | Seed Range |
| --- | ---: | ---: | --- |
| `nominal` | 2 | 65 | `10000..10001` |
| `multi_start` | 14 | 415 | `10100..10113` |
| `varied_trajectory` | 14 | 548 | `10200..10213` |
| `corrective_movement` | 10 | 396 | `10300..10309` |
| **Total (`traces_bc_agg/`)** | **40** | **1,424** | `10000..10309` |

- **Fallback triggers observed during collection:** `39` `DIVERGENCE_WARNING` and `1` `INPUT_OOD_RANGE` (`|z| = 4.48 > 4.00`), all cleanly terminating active BC capture and restoring normal tracking via `SineWaveController`.
- **Exclusions:** Warmup (`t < 0.06 s`), post-fallback teacher frames, `WARNING`/`CRITICAL` frames, `SAFE_HOLD`/`VALIDATING` frames, stale observations, and any frame without valid bounded expert labels were excluded.
- **Per-frame schema recorded:** `episode_index`, `frame_index`, `sim_time`, `joint_positions` (2), `joint_velocities` (2), `desired_joint_positions` (2), `end_effector_pos` (3), `observation_state` (9), exact chronological `observation_window` `(4, 9)`, `expert_action` (2), `applied_action` / `bc_predicted_action` (2), `bc_prediction_error` (2), `bc_abs_error` (2), `active_writer`, `divergence_state`, `recovery_state`, `is_observation_fresh`. Episode `.meta.json` records `fallback_events`, `first_warning_time_s`, `exclusion_counts`, and controller/trajectory configs.

---

## 4. Data Quality & Distribution Comparison

Validated cleanly via `validate_dagger_dataset()` across all `40` JSONL files and `1,424` frames (`artifacts/bc/dagger_collection_report.json`):

- **Schema & bounds:** All frames have exact `(9,)`, `(4, 9)`, and `(2,)` dimensions, zero `NaN`/`Inf`, strict `50 Hz` (`0.020 s` +/- `1e-5`) monotonic timestamps within each episode, `active_writer == "bc_policy"`, `is_observation_fresh == True`, and `expert_action` / `applied_action` strictly inside `[-2.25, +2.25] rad`.
- **Window continuity:** Max discrepancy `win[-1] vs obs` and `win[-2] vs prev_obs` = **`2.34e-7`**.
- **Duplicate check:** **`0`** duplicate `observation_state` vectors and **`0`** duplicate `(4, 9)` `observation_window` sequences.
- **Independent offline label verification:** Reconstructing `SineWaveController` from `.meta.json` and calling `compute_action_for_state()` with fresh `mj_forward` across all `1,424` frames gave:
  - `max_desired_pos_diff_rad = 0.0` rad
  - `max_expert_vs_fresh_fwd_diff_rad = 0.00062` rad (exact expected `dt = 0.002 s` `mj_step` `qfrc_bias` integration lag relative to live pre-step `data.qfrc_bias`, confirming label correctness).
- **BC on-policy error vs teacher labels:** MAE = **`0.07899 rad`** (shoulder **`0.10354 rad`**, elbow **`0.05443 rad`**), RMSE = **`0.11149 rad`**, max = **`0.56175 rad`**.

### Original (`traces/`) vs Aggregated (`traces_bc_agg/`) Comparison

| Metric | Original `traces/` | Aggregated `traces_bc_agg/` |
| --- | ---: | ---: |
| Episodes / Frames | 45 / 10,159 | 40 / 1,424 |
| Coupled Shoulder Tracking Err Mean / Max | 0.00658 / 0.05777 rad | **0.07216 / 0.45336 rad** |
| Coupled Elbow Tracking Err Mean / Max | 0.00218 / 0.02873 rad | **0.05174 / 0.31018 rad** |
| NN Z-Dist to `traces/` (Mean / P95 / Max) | 0.1077 / 0.2071 / — | **0.5170 / 0.9624 / 1.9027** |
| `qd_shoulder` Range (`min .. max` rad/s) | `-3.289 .. +2.981` | `-4.056 .. +2.973` |
| `qd_elbow` Range (`min .. max` rad/s) | `-4.113 .. +4.114` | `-5.646 .. +5.927` |
| Expert Action Std `(shoulder, elbow)` | `(0.78010, 0.91744)` rad | `(0.56515, 0.51329)` rad |

The `1,424` aggregated frames (`~14%` of original training frame count) densely cover the exact high-leverage off-manifold `(q, q_des, qd)` drift band missing from original `traces/`.

---

## 5. Recommended DAgger Training & Evaluation Design (No Retraining Yet)

1. **Combined Dataset Composition & Sampling Strategy:**
   - Combine the original `45` episodes from `traces/` (`10,159` frames, `use_window` built via edge replication) with the `40` on-policy episodes from `traces_bc_agg/` (`1,424` frames, **using the exact saved `(4, 9)` `observation_window`** captured during real closed-loop warmup -> BC rollouts so initial DAgger states at `t = 0.06 s` are not falsely left-replicated).
   - Weight or oversample the `traces_bc_agg/` corrective recovery samples modestly (`~2–3×` sample weight or balanced mini-batch sampling, e.g., `70%` original + `30%` DAgger per batch) rather than naive unweighted `10,159 : 1,424` mixing (`88% : 12%`) so corrective recovery gradients are not diluted.
   - Optionally iterate **2–3 DAgger rounds** (`beta` mixing or closed-loop rollouts under checkpoint `k` -> label -> retrain `k+1`), verifying non-regression at each round.
2. **Episode-Level Train / Validation Split (Zero Episode Boundary Leakage):**
   - Preserve complete-episode disjoint splitting (`split_episodes_stratified` at `val_fraction = 0.2`, stratified separately over `traces/` categories and `traces_bc_agg/` categories, e.g. `36/9` split on original + `32/8` split on aggregated -> `68` train episodes, `17` val episodes). Never split frames within an episode across train/val.
3. **Normalization Strategy:**
   - **Recompute** `NormalizationStats` (`state_mean`, `state_std`, `action_mean`, `action_std`) strictly from the combined **training** split frames (`traces/` train + `traces_bc_agg/` train, saving versioned stats alongside any future v2 checkpoint so original Milestone 9B `artifacts/bc/bc_checkpoint.pt` & `normalization_stats.json` stay untouched). Keeping `ee_y` std guard (`1.0` when std `== 0`) prevents division by zero.
   - Optionally test whether widening `BCControlConfig.max_input_abs_z` slightly or keeping `4.0` under the updated training stats matches DAgger velocity ranges (`qd_elbow` up to `+/- 5.93 rad/s`).
4. **Preventing Evaluation Leakage:**
   - **Hard directory & seed separation:** `traces_eval/` (`8` episodes, seeds `9000..9007`) and the `run_shadow_eval.py` benchmark seeds (`5100..5303`) MUST never be added to training or DAgger collection. (`traces_bc_agg/` uses strictly disjoint seeds `10000..10309`).
   - Run DAgger validation loss monitoring on held-out DAgger+original validation episodes, but measure true generalization strictly in closed-loop MuJoCo simulation (`run_bc_closed_loop_experiment.py`) on `traces_eval/` and unseen test seeds.
5. **Evaluation Methodology:**
   - Track BOTH offline prediction accuracy on `traces_eval/` (guaranteeing no regression on `eval_generalization`) AND **closed-loop MuJoCo metrics** (`joint MAE`, `EE MAE`, mean BC autonomous duration before fallback, fallback rate, `WARNING`/`CRITICAL` counts, `SAFE_HOLD` entries, and latency) under matched initial conditions (`--bc-control`).

---

## 6. Automated Tests & Remaining Limitations

- **Tests executed in `.venv` (`tests/test_dagger_pipeline.py`):**
  1. `test_expert_oracle_is_non_mutating_and_bit_exact` (`2,000` rollout steps + `100` arbitrary states, `0.0` diff & zero mutation).
  2. `test_collection_refuses_protected_directories` (rejects `traces/`, `traces_eval/`, `lerobot_dataset/`).
  3. `test_collect_and_validate_synthetic_dagger_subset` (end-to-end collection + independent validation).
  4. `test_workspace_traces_bc_agg_if_present` (verifies `traces_bc_agg/` integrity + confirms `traces/` = 45 eps and `traces_eval/` = 8 eps unchanged).
- **Remaining Limitations:**
  1. **Single-Round DAgger Coverage (`1,424` frames):** Because the existing Milestone 9B policy falls back at `DIVERGENCE_WARNING` after `0.24–1.50 s`, this first collection captures drift trajectories up to ~`0.45 rad` tracking error; multi-round DAgger is needed once a retrained v2 policy sustains longer horizon tracking.
  2. **Observation Schema Missing `qd_des`:** As identified in Milestone 9A, the `9-D` `observation.state` omits explicit desired joint velocities (`target_velocity_at(t)`), forcing the 4-frame MLP to infer desired velocity via finite differences of `q_des`. Adding explicit `qd_des` or multi-step future `q_des` would directly eliminate velocity-estimation lag alongside DAgger.
  3. **No Retraining Performed Yet:** Existing `artifacts/bc/bc_checkpoint.pt` and `normalization_stats.json` remain unchanged per Milestone 10B scope.
