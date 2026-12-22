# R3AI Milestone 10E — DAgger BC v2 Policy Stability Investigation Report

**Date:** 2026-12-17  
**Scope:** Investigation of DAgger BC v2 command oscillations (`30` `SLEW_LIMIT_EXCEEDED` events), desired velocity feedforward extraction (`11-D` schema design), temporal action-delta consistency, architectural/loss design trade-offs, and strict shadow-only output-smoothing experiments.  
**Preserved Assets (Unmodified):** Original BC (`artifacts/bc/`), DAgger BC v2 (`artifacts/bc_dagger_v2/bc_dagger_checkpoint.pt`), `traces/`, `traces_bc_agg/`, `traces_eval/`, `RecoveryManager`, `DivergenceMonitor`, slew limit (`0.25 rad`), and actuator bounds (`±2.25 rad`).  
**Artifacts Generated:** `r3ai/policy_stability.py`, `run_policy_stability_study.py`, `artifacts/bc_dagger_v2/policy_stability_study.json`, `tests/test_policy_stability.py`.

---

## 1. Command Oscillation Root-Cause Analysis (All 30 Slew Events)

Replayed and analyzed all **`30` `SLEW_LIMIT_EXCEEDED` events** (`14` from Milestone 10C + `16` from Milestone 10D) alongside full `4x9` observation histories, counterfactual teacher actions, `qd_des`, and consecutive BC outputs:

| Metric Across All 30 Slew Events | Measured Value | Interpretation |
| --- | ---: | --- |
| Events Reversed vs Previous BC Step | `5 / 30` | Sharp 1-step sign flips occur directly in control output |
| Events Opposite Teacher Delta Direction | `6 / 30` | Policy accelerates opposite continuous reference curve |
| DAgger BC v2 `|Delta u|` (Mean / Max) | **`0.29526` / `0.38890 rad`** | Always violates `0.2500 rad` limit post-warmup (`t = 0.22–1.78 s`) |
| Counterfactual Teacher `|Delta u|` (Mean / Max) | **`0.02952` / `0.05550 rad`** | **Teacher is smooth (`11.57×` smaller `|Delta u|` on exact same ticks)** |
| Max Intra-Window `|Delta qd|` (Mean / Max) | **`3.3223` / `5.9039 rad/s`** | Large `20 ms` joint velocity jumps inside `window_4x9` before fallback |
| Counterfactual Output Shift if `qd` Smoothed to `qd_des` | **`0.18517` mean / `0.44045 rad` max** | Replacing oscillatory `qd` history shifts BC prediction by up to `0.44 rad`! |

### Causal Attribution Summary

- **NOT genuine teacher command dynamics:** On the exact 30 slew ticks, counterfactual `SineWaveController` deltas averaged only `0.02952 rad` (max `0.05550 rad` vs BC's `0.29526 rad` mean / `0.38890 rad` max).
- **NOT warmup or integration bugs:** `30 / 30` events occurred well after warmup (`t >= 0.22 s`) under valid supervisor states.
- **Primary Cause — Closed-Loop Velocity Jitter + Cross-Frame Reversals + Missing `qd_des`:**
  1. Without explicit `qd_des`, `TemporalBCMLP` relies on noisy `4-frame` differences to infer the controller feedforward velocity term.
  2. When trained on `traces_bc_agg/` (which contains rapid closed-loop `qd` oscillations), high-frequency velocity reversals (`3.32 rad/s` average intra-window jump) excite `0.19–0.44 rad` prediction spikes in the 4-frame MLP even while marginal `|z|` stays inside `[-4.0, +4.0]`.

---

## 2. Desired Velocity Investigation & Proposed 11-D Schema

Verified via `verify_desired_velocity_exactness()` (`800` physics steps across nominal and blended corrective trajectories):

- **Exact Analytical Availability:** `SineWaveController.apply()` uses `target_velocity_at(sim_time)` directly in `ctrl_val = q_des + ((kv + damping) * qd_des + bias_torque) / kp` (including cosine-blend derivative `alpha_dot * (pos - start) + alpha * vel`).
- **Verification (`compute_action` vs `apply`):** Reconstructing `applied_action` from `target_at(t)` + `target_velocity_at(t)` + `qfrc_bias` achieved **`0.0` rad exact match (`< 1e-12`)** with **zero mutation** to `SineWaveController` or MuJoCo `data`.
- **Finite-Difference Approximation Error:** Backward `50 Hz` finite differencing (`(q_des[t] - q_des[t-1]) / 0.02`) introduces up to **`0.07761 rad/s` lag error** (`qd_des` reaches `2.246 rad/s`), which directly injects feedforward phase error unless `qd_des` is observed explicitly.

### Proposed Future v3 Observation Schema (`11-D`, Untouched Existing Datasets)

- `0..1`: `q_shoulder`, `q_elbow` (actual joint positions, rad)
- `2..3`: `qd_shoulder`, `qd_elbow` (actual joint velocities, rad/s)
- `4..5`: `qdes_shoulder`, `qdes_elbow` (desired joint positions, rad)
- `6..7`: **`qd_des_shoulder`, `qd_des_elbow`** (**exact desired joint velocities, rad/s** via `target_velocity_at(t)`)
- `8..10`: `ee_x`, `ee_y`, `ee_z` (end-effector Cartesian coordinates, m)

---

## 3. Temporal Consistency Analysis (Aligned `3,960` 50 Hz Delta Steps)

Measured across the exact same teacher-driven `18` episodes (`14` Milestone 10D disturbance-free + `4` `eval_generalization`):

| Controller / Policy | Mean `|Delta u|` | P95 `|Delta u|` | P99 `|Delta u|` | Max `|Delta u|` | `|Delta u| > 0.15` | `|Delta u| > 0.25` | Reversals (`>0.005 rad`) | Reversal Rate / Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher (`SineWaveController`) | 0.02013 rad | 0.04225 rad | 0.05124 rad | **0.05672 rad** | 0 | 0 | **0** | **0.00000** |
| Original BC | 0.02067 rad | 0.04336 rad | 0.05296 rad | 0.20929 rad | 4 | 0 | 7 | 0.00089 |
| DAgger BC v2 | 0.02072 rad | 0.04389 rad | 0.05399 rad | **0.22178 rad** | **8** | 0 | **26** | **0.00330** |

- **Key Finding:** Even on smooth open-loop teacher states (with ZERO closed-loop drift!), DAgger BC v2 exhibits **`3.7×` more command reversals (`26` vs `7` vs `0` teacher)** and **`2×` more large action jumps `> 0.15 rad` (`8` vs `4`)** than Original BC. Its static `qd` perturbation gain is similar (`0.0991` vs `0.1062`), confirming that **temporal roughness learned across noisy DAgger 4-frame windows** drives closed-loop chattering.

---

## 4. Candidate v3 Architecture & Loss Design Trade-Offs

| Candidate Improvement | Mechanism & Expected Benefit | Trade-Offs & Validation Requirements |
| --- | --- | --- |
| **A. Explicit `qd_des` (`11-D` Obs)** | Eliminates `<= 0.078 rad/s` FD lag & high-frequency differentiation noise in feedforward estimation; shortens temporal window dependency (`2` or `4` frames). | Requires generating new `11-D` training/DAgger trace format (`traces_v3/`) rather than reusing `lerobot_dataset/` directly; must assert exact `target_velocity_at(t)` logging cleanly. |
| **B. Difference-Matched Consistency Loss** | `L = L_MSE + lambda * MSE(u_pred[t+1] - u_pred[t], u_true[t+1] - u_true[t])` directly penalizes the `26` spurious reversals without suppressing true sinusoidal slope `|Delta u| ~ 0.02–0.057 rad`. | Requires sequential `(t, t+1)` batch pairing strictly inside episode boundaries (`t + 1 < T`); requires ablation sweep (`lambda in {0.1, 0.25, 0.5}`) so smoothness never blurs corrective transient onset. |
| **C. Small Temporal Model vs MLP** | Comparing `(4, 11)` flattened MLP vs **Causal 1D-ConvNet / Residual-Anchor MLP (`u = q_des + f_theta(w)`)**: `q_des` anchor structurally removes low-frequency drift; 1D conv enforces smooth FIR temporal filtering over `qd`. | Keep NumPy/PyTorch forward pass `< 0.5 ms` at `50 Hz` (`<= ~30k` params) to avoid overfitting on `~10–12k` samples or breaking MuJoCo latency budgets. |

---

## 5. Shadow-Mode Output-Smoothing Experiments (Read-Only — Zero Actuator Writes)

Evaluated causal filters strictly in **shadow mode** over the DAgger BC v2 prediction stream (`3,978` aligned frames across `18` episodes; `data.ctrl`, slew limits, and supervisors untouched):

| Shadow Filter Candidate | MAE vs Teacher | RMSE | Max Err | Mean `|Delta u|` | P95 `|Delta u|` | Max `|Delta u|` | Reversal Rate | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v2_raw` (Unsmoothed) | **0.01004 rad** | 0.01458 rad | 0.20147 rad | 0.02072 rad | 0.04389 rad | 0.22178 rad | 0.00330 | Baseline v2 open-loop stream |
| `ema_0.70` | 0.01366 rad | 0.01859 rad | 0.18135 rad | 0.02051 rad | 0.04369 rad | 0.15525 rad | 0.00178 | **+36% MAE degradation** from phase lag |
| `ema_0.50` | 0.02337 rad | 0.02899 rad | 0.18135 rad | 0.02034 rad | 0.04340 rad | 0.11089 rad | 0.00152 | **+133% MAE degradation** from phase lag |
| `ema_0.35` | 0.03948 rad | 0.04713 rad | 0.18135 rad | 0.02011 rad | 0.04279 rad | 0.07762 rad | 0.00114 | **+293% MAE degradation** (severe lag) |
| **`slew_clip_0.12`** (`±0.12 rad/step`) | **0.01002 rad** | **0.01435 rad** | **0.18135 rad** | 0.02066 rad | 0.04390 rad | **0.12000 rad** | 0.00304 | Zero phase lag; trims spikes cleanly (`<= teacher 0.057`) |
| `ema_0.60_clip_0.15` | 0.01741 rad | 0.02255 rad | 0.18135 rad | 0.02044 rad | 0.04364 rad | 0.13307 rad | 0.00165 | Hybrid lag still hurts MAE (+73%) |

- **Empirical Takeaway:** Post-hoc **EMA smoothing is harmful** for this trajectory-tracking task because continuous sinusoidal feedforward commands change at up to `0.057 rad` per `20 ms`; even `alpha = 0.70` degrades MAE by `36%`. Conversely, tightening action-delta clipping (`0.12 rad`) adds zero phase lag and trims outlier jumps (`> 0.12 rad`), though small sub-threshold reversals (`rev_rate = 0.00304`) must be eliminated **at training time**.

---

## 6. Recommended Next Experiment & Risks

### Decision: Recommended v3 Experiment

Proceed with **v3 Retraining Combining `11-D` Exact Desired Velocity Observations (`A`) + Velocity-Matched Temporal Consistency Loss (`B`: `L = L_MSE + lambda * L_delta_match`) + Residual-Anchor (`q_des + f_theta`) Comparison (`C`)** in an isolated `artifacts/bc_v3/` run:
1. Record clean `11-D` teacher traces (`traces_v3/`) + `11-D` on-policy DAgger rollouts without altering `traces/`, `traces_bc_agg/`, or `traces_eval/`.
2. Train with same-episode `(t, t+1)` temporal difference matching (`lambda in {0.25, 0.50}`) and compare closed-loop metrics on `seeds 30000..30602` alongside the unmodified `0.25 rad` slew guard and `RecoveryManager`.

### Risks & Limitations

- Higher `lambda` values (`> 1.0`) may over-damp rapid corrective transients; validate separately on `corrective_movement` onset (`t = 0.06–0.30 s`).
- In closed-loop rollouts, rate-limiting predictions before actuation (`0.12 rad` clip) is NOT a substitute for smooth policy learning, since silently clipping divergent predictions can mask emerging policy instability that Milestone 10A/10D `SLEW_LIMIT_EXCEEDED` guards catch cleanly.
