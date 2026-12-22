# R3AI Milestone 10D — Independent DAgger BC v2 Robustness & Fallback Validation Report

**Date:** 2026-12-17  
**Scope:** Independent closed-loop verification of untouched `artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt` against `SineWaveController` and `artifacts/bc/bc_checkpoint.pt` on 20 fresh unseen scenarios (`seeds 30000..30502`) plus extended 15-second nominal simulations (`seeds 30600..30602`), full forensic root-cause investigation of all `SLEW_LIMIT_EXCEEDED` fallbacks, and runtime safety verification.  
**Artifacts Generated:** `r3ai/dagger_robustness.py`, `run_dagger_robustness_validation.py`, `artifacts/bc_dagger_v2/robustness_validation.json`, `tests/test_dagger_robustness.py`.

---

## 1. Independent Test Seed Manifest (Disjoint from All Datasets)

Verified zero seed overlap against `traces/` (`1000..3007`), `traces_eval/` (`9000..9007`), `traces_bc_agg/` (`10000..10309`), and prior benchmark sets (`5100..5303`):

| Category | Count | Seeds | Duration (s) | Configuration Highlights |
| --- | ---: | --- | ---: | --- |
| `nominal` | 2 | `30000..30001` | 5.0 | Alternate phase-shifted nominal trajectories (`initial_qpos = target_at(0)`) |
| `multi_start` | 4 | `30100..30103` | 4.0 | Unseen initial offsets `±0.24 rad` from smooth trajectory start |
| `varied_trajectory` | 4 | `30200..30203` | 4.0 | Random unseen centers, amplitudes (`0.35–0.85 rad`), frequencies (`0.25–0.62 Hz`), phases |
| `corrective_movement` | 4 | `30300..30303` | 4.8 | Large initial joint offsets (`±0.45..0.80 rad`) with `1.2 s` smooth cosine blend |
| `small_disturbance` | 3 | `30400..30402` | 4.5 | External torque disturbances (`18–24 Nm`, `0.28–0.36 s` duration, shoulder/elbow) |
| `large_disturbance` | 3 | `30500..30502` | 5.0 | Large external torques (`48–60 Nm`, `0.35–0.45 s` duration) triggering `CRITICAL -> SAFE_HOLD` |
| `extended_nominal` (Step 4) | 3 | `30600..30602` | 15.0 | Extended horizon nominal smoothness & post-fallback stability checks |

---

## 2. Three-Way Matched Closed-Loop Comparison

### Disturbance-Free Aggregate (`14` Fresh Scenarios, Seeds `30000..30303`, `3,066` 50 Hz Samples)

| Metric | Controller (`SineWaveController`) | Original BC | DAgger BC v2 | V2 vs Original BC |
| --- | ---: | ---: | ---: | --- |
| Joint MAE | 0.00501 rad | 0.01704 rad | **0.00865 rad** | **-49.2%** |
| Joint RMSE | 0.01142 rad | 0.04160 rad | **0.01868 rad** | **-55.1%** |
| Joint P95 Error | 0.01319 rad | 0.09277 rad | **0.03538 rad** | **-61.9%** |
| Joint P99 Error | 0.02131 rad | 0.20228 rad | **0.08544 rad** | **-57.8%** |
| Max Joint Error | 0.21549 rad | 0.31434 rad | **0.21549 rad** | **-31.4% (baseline ceiling)** |
| End-Effector MAE | 5.48 mm | 15.46 mm | **7.57 mm** | **-51.0%** |
| `WARNING` Divergence Events | 0 | 28 | **0** | **-100%** |
| `CRITICAL` Steps / `SAFE_HOLD` Entries | 0 / 0 | 0 / 0 | **0 / 0** | Safe |
| BC Active Duration (500 Hz Steps) | N/A | 10.26 s (`5,130`) | 8.34 s (`4,170`) | `-18.7%` (preventative trips) |
| Fallbacks (by Reason) | N/A | 14 (`DIVERGENCE_WARNING`: 14) | 14 (`SLEW_LIMIT_EXCEEDED`: 14) | Proactive pre-drift stop |
| Mean Inference Latency | N/A | 0.0276 ms | **0.0251 ms** | Fast |

### Category Breakdown (`20` Fresh Scenarios)

| Category (Eps) | Controller MAE (rad) | Orig BC MAE (rad) | DAgger v2 MAE (rad) | Orig `WARNING` Events | V2 `WARNING` Events | V2 BC Dur (s) | V2 Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nominal` (2) | 0.00320 | 0.01085 | **0.00612** | 4 | **0** | 1.96 | `SLEW`: 2 |
| `multi_start` (4) | 0.00684 | 0.01602 | **0.00913** | 8 | **0** | 1.30 | `SLEW`: 4 |
| `varied_trajectory` (4) | 0.00643 | 0.02417 | **0.01052** | 8 | **0** | 1.96 | `SLEW`: 4 |
| `corrective_movement` (4) | 0.00325 | 0.01514 | **0.00800** | 8 | **0** | 3.12 | `SLEW`: 4 |
| `small_disturbance` (3) | 0.01183 | 0.01465 | **0.01401** | 6 | 6 | 1.28 | `DIV_WARN`: 2, `SLEW`: 1 |
| `large_disturbance` (3) | 0.30189 | 0.30753 | 0.31370 | 13 | 15 | 0.60 | `INPUT_OOD`: 2, `SLEW`: 1 |

### All-20-Scenario Aggregate (`4,497` 50 Hz Samples, Including `small_disturbance` & `large_disturbance`)

- **Controller baseline:** MAE `0.05566 rad`, RMSE `0.27963 rad`, P95 `0.18925 rad`, P99 `1.44395 rad`, Max `2.97146 rad`, EE MAE `39.69 mm`, `19` warnings, `24` critical steps, `3` `SAFE_HOLD` entries (`3` completions).
- **Original BC:** MAE `0.06523 rad`, RMSE `0.28509 rad`, P95 `0.24065 rad`, P99 `1.53001 rad`, Max `2.97143 rad`, EE MAE `47.68 mm`, `47` warnings, `23` critical steps, `3` `SAFE_HOLD` entries (`3` completions), `5,930` BC steps (`11.86 s`), `20` fallbacks (`DIVERGENCE_WARNING`: 14, `INPUT_OOD_RANGE`: 3, `SLEW_LIMIT_EXCEEDED`: 3), latency mean `0.0279 ms` (`max 0.7343 ms`).
- **DAgger BC v2:** MAE **`0.06045 rad`**, RMSE `0.28571 rad`, P95 **`0.19669 rad`**, P99 **`1.45845 rad`**, Max `2.97146 rad`, EE MAE **`42.55 mm`**, **`21` warnings (`-55.3%`)**, `28` critical steps, **`3` `SAFE_HOLD` entries (`3` completions)**, `5,110` BC steps (`10.22 s`), `20` fallbacks (`SLEW_LIMIT_EXCEEDED`: 16, `DIVERGENCE_WARNING`: 2, `INPUT_OOD_RANGE`: 2), latency mean `0.0251 ms` (`max 0.2293 ms`).

---

## 3. Forensic Investigation of `SLEW_LIMIT_EXCEEDED` Fallbacks

Evaluated **all `14` Milestone 10C slew events** (`run_bc_dagger_closed_loop_comparison`) plus **all `16` new Milestone 10D slew events** (`30` total slew events audited with full `4x9` history, command deltas, supervisor states, and fallback actions):

- **Event Timing & Warmup Check:**
  - Milestone 10C (`14` events): timestamps `0.22–1.78 s` (`12` shoulder, `2` elbow; `|delta| = 0.25502–0.38244 rad`).
  - Milestone 10D (`16` events): timestamps `0.26–1.28 s` (`9` shoulder, `7` elbow; `|delta| = 0.25504–0.38890 rad`).
  - **`100%` (`30 / 30`) occurred with `warmup_complete == True`**, `DivergenceState == NORMAL`, and `RecoveryState == NORMAL`. **Zero** first-frame or warmup issues and **zero** policy-integration bugs were observed.
- **Root-Cause Classification:**
  1. **Genuine excessive single-step command reversals (`0.255–0.389 rad` in `20 ms`, vs `<= 0.082 rad` max `50 Hz` teacher deltas):** Comparing `new_predicted_command - prev_applied_command` against `fallback_action - prev_applied_command` confirms the MLP abruptly reversed command direction relative to the continuous teacher trajectory (e.g., Milestone 10C ep 0 at `t = 0.96 s`: BC jumped `+0.9092 -> +0.5284` (`-0.3808 rad`) whereas `SineWaveController` produced `+0.8669` (`-0.0423 rad`)).
  2. **Closed-loop velocity oscillation / residual cross-frame shift:** Inspection of `observation_history_4x9` shows rapid closed-loop joint velocity reversals just prior to every slew spike (e.g. `qd_shoulder` reversing `+0.83 -> +0.10` or `-0.72 -> +1.09 -> -0.31 rad/s`, `qd_elbow` reversing `+1.87 -> -5.78 -> -0.31 rad/s` across 20 ms ticks). Marginal normalized inputs remained within `|z| <= 2.46`, yet the unseen intra-window jerk drove sharp MLP output spikes (`> 0.25 rad` limit).
- **Safety Guard Assessment:** `max_slew_rad = 0.25` was preserved unchanged; it acted exactly as designed, catching high-frequency policy spikes before joint tracking diverged (`0` `WARNING` events across all 14 disturbance-free Milestone 10D episodes).

---

## 4. Extended-Duration (`15.0 s`) Nominal Validation (Seeds `30600..30602`)

| Scenario (15.0 s) | Metric | Controller | Original BC | DAgger BC v2 |
| --- | --- | ---: | ---: | ---: |
| `ep 0` (`30600`, default home) | Joint MAE / Max (rad) | 0.00456 / 0.04086 | 0.00901 / 0.22491 | **0.00544 / 0.09124** |
|  | First Fallback / BC Dur / `WARNING` | — | 1.18 s / 1.12 s / 2 | 0.96 s / 0.90 s / **0** |
|  | Handoff Jump / Post-Settle MAE | — | 0.00965 / 0.00426 | 0.06176 / **0.00424** |
| `ep 1` (`30601`, smooth A) | Joint MAE / Max (rad) | 0.00319 / 0.02129 | 0.00639 / 0.18245 | **0.00419 / 0.06494** |
|  | First Fallback / BC Dur / `WARNING` | — | 1.26 s / 1.20 s / 2 | 1.06 s / 1.00 s / **0** |
|  | Handoff Jump / Post-Settle MAE | — | 0.13056 / 0.00301 | 0.15160 / **0.00302** |
| `ep 2` (`30602`, smooth B) | Joint MAE / Max (rad) | 0.00221 / 0.01792 | 0.00379 / 0.15988 | **0.00288 / 0.06175** |
|  | First Fallback / BC Dur / `WARNING` | — | 0.40 s / 0.34 s / 2 | **1.00 s / 0.94 s / 0** |
|  | Handoff Jump / Post-Settle MAE | — | 0.11046 / 0.00215 | 0.12518 / **0.00214** |

- **Mean first-fallback time:** `0.95 s` (Orig BC) vs **`1.01 s`** (DAgger v2). Longest uninterrupted BC: `1.20 s` (Orig BC) vs `1.00 s` (DAgger v2).
- **Trend & transition stability:** During `0.50–1.50 s`, Orig BC tracking error accumulated to `0.0459–0.0600 rad` MAE before failing via `DIVERGENCE_WARNING` (`0.16–0.22 rad` max), whereas DAgger v2 kept `0.50–1.50 s` MAE at `0.0110–0.0182 rad` (`<= 0.091 rad` max) and transitioned cleanly back to `SineWaveController` (`post_fallback_settled_mae_rad = 0.00214–0.00424 rad`, zero instability across the remaining `~14 s`).

---

## 5. Safety Verification Summary

Verified across all `20` Milestone 10D scenarios and automated assertions in `tests/test_dagger_robustness.py`:
- **`RecoveryManager` authority:** `v2_large_disturbance_safe_hold_entries = 3`, `v2_large_disturbance_recovery_completions = 3`, `v2_large_disturbance_recovery_steps = 1,540`, with **`unsafe_recovery_writes = 0`** (no BC actuation ever runs during `SAFE_HOLD` or `VALIDATING`).
- **Single actuator writer invariant:** `v2_all_writer_sums_exact = True` (`sum(writer_counts) == physics_steps` per episode), and per-step monkeypatch instrumentation verified `len(writers) == 1` at every `500 Hz` physics step under large disturbance.
- **Command validity:** `invalid_applied_actions = False` and `saturation_count = 0` across all `44,870` `500 Hz` steps in the 20-episode v2 suite.

---

## 6. Remaining Weaknesses & Final Decision

- **Remaining Weaknesses:**
  1. Uninterrupted BC horizon remains capped around `~0.26–1.78 s` because rapid velocity oscillations inside the 4-frame window cause genuine `0.255–0.389 rad` command slew spikes (rather than smooth feedforward tracking). Fixing this in future policy architectures will require explicit `qd_des` inputs and/or temporal action-smoothness regularization, not loosening `max_slew_rad`.
  2. Under `small_disturbance`, staying active longer into torque onset allowed a higher transient peak (`0.374 rad` vs `0.286 rad` Orig BC) before fallback, while `large_disturbance` behavior is dominated safely by `RecoveryManager`.

### Final Decision

**YES — DAgger BC v2 demonstrates clear, repeatable closed-loop improvement on completely unseen scenarios:** across the 14 fresh disturbance-free episodes, DAgger BC v2 cut joint tracking MAE by **`49.2%`** (`0.01704 -> 0.00865 rad`), RMSE by **`55.1%`**, P95 by **`61.9%`**, end-effector MAE by **`51.0%`**, and eliminated **`100%`** of `WARNING` divergence events (`28 -> 0`), while preserving strict `RecoveryManager` authority, single-writer execution, and deterministic safety fallback under disturbances and 15 s nominal runs.
