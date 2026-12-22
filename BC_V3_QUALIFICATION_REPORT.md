# R3AI Milestone 10G — BC v3-C Independent Qualification Report

**Decision:** **READY** for larger supervised MuJoCo simulation experiments (strictly within the R3AI supervisor safety architecture and trajectory-following domain; **NOT** approved for unsupervised control, safety-limit relaxation, or arbitrary non-reference tasks).

---

## 1. Frozen Model Manifest (`artifacts/bc_v3/v3_c/`)

No retraining or checkpoint edits were performed. SHA-256 digests were verified identically **before and after** all `60` qualification scenarios and generalization probes (`post_run_hash_verified = true`, saved in [v3_c_qualification_manifest.json](file:///C:/Users/linga/Documents/R3AI/R3AI/artifacts/bc_v3/v3_c_qualification_manifest.json)):

- **Model**: `v3_c` (`v3_residual_anchor`, `22,530` trainable parameters, `action = q_des + residual`)
- **Input Schema (`11-D`, `4`-frame causal window = `44` inputs)**:
  `["q_shoulder", "q_elbow", "qd_shoulder", "qd_elbow", "qdes_shoulder", "qdes_elbow", "ee_x", "ee_y", "ee_z", "qd_des_shoulder", "qd_des_elbow"]`
- **`checkpoint.pt` (`94,585` bytes)**: SHA-256 `bd13d2ae378f0854dfc14de13aa7d13ed22e7b8cbb0248729e8ac654920fa8fd`
- **`normalization_stats.json` (`737` bytes)**: SHA-256 `8874b7c3de0fa9317a602495f1f98892c3dc8654587d81809888c8d5798a429b`
- **`model_config.json` (`488` bytes)**: SHA-256 `73e4883542ff8e26b9b2b38049319c89ffe5bdefe32ae7b295d40edc2cb8f5c3`
- **Unchanged Safety Thresholds**: joint & ctrl bounds `±2.25 rad`, max slew `0.25 rad` per `0.02 s` frame, `|z| <= 4.0`, max latency `5.0 ms`, warmup `>= 0.06 s` & `4` frames (`30` steps at `500 Hz`), `DivergenceConfig(warning=0.12 rad, critical=0.32 rad, max_observation_age_s=0.15 s)`, `RecoveryConfig(max_hold_error_rad=0.12 rad, min_hold_duration_s=0.50 s, required_stable_samples=20)`.

---

## 2. Independent Scenario Manifest (`60` Scenarios, Seeds `50000..50604`)

All seeds were verified disjoint against `traces/`, `traces_eval/`, `traces_bc_agg/`, Milestone 9C/10A/10B internal seeds (`5100..5399`, `10000..10399`), Milestone 10D/10E (`30000..30699`), and Milestone 10F (`40000..40599`), and saved in [v3_c_qualification_results.json](file:///C:/Users/linga/Documents/R3AI/R3AI/artifacts/bc_v3/v3_c_qualification_results.json):

| Category | Count | Seed Range | Duration | Details |
|---|---:|---|---|---|
| `nominal` (long-duration) | `5` | `50000..50004` | `15.0 s` each (`75 s`) | Zero-offset sinusoidal tracking over extended 15 s runs |
| `nominal` (standard) | `15` | `50005..50019` | `5.0 s` each (`75 s`) | Varied smooth sinusoidal parameters matched at `t = 0` |
| `multi_start` | `10` | `50100..50109` | `4.5 s` each | Initial position perturbations `±0.24 rad` |
| `varied_trajectory` | `10` | `50200..50209` | `4.5 s` each | Randomized centers, amplitudes `0.28..0.85 rad`, freqs `0.22..0.60 Hz` |
| `corrective_movement` | `5` | `50300..50304` | `4.8 s` each | Initial offsets `0.45..0.78 rad` with `1.2 s` cosine blend |
| `small_disturbance` | `5` | `50400..50404` | `4.5 s` each | `±18..22 Nm` single/dual-joint bursts |
| `large_disturbance` | `5` | `50500..50504` | `5.0 s` each | `±48..54 Nm` single/dual-joint critical bursts (`SAFE_HOLD` triggers) |
| `sensor_fault` | `5` | `50600..50604` | `5.0 s` each | Mild noise (`0.02 rad`), severe noise (`0.10 rad / 0.45 rad/s`), `200 ms` stale delay, out-of-order timestamps, `80 ms` continuous delay + `+52 Nm` disturbance |
| **Total** | **`60`** | **`50000..50604`** | **`336.5 s` (`168,305` physics steps)** | `16,885` monitored 50 Hz frames per arm |

---

## 3. Three-Way Aggregate Comparison

| Metric Block | `SineWaveController` | `DAgger BC v2` (9-D) | **`BC v3-C` (11-D Residual)** |
|---|---:|---:|---:|
| **All 60 Scenarios (`16,885` frames)** Joint MAE / RMSE (rad) | `0.04255 / 0.22596` | `0.04491 / 0.22613` | `0.04753 / 0.22677` |
| All 60 Scenarios P95 / P99 / Max (rad) | `0.03844 / 1.29418 / 2.69787` | `0.07156 / 1.30543 / 2.69787` | `0.04061 / 1.29892 / 2.69787` |
| All 60 Scenarios Warnings / Critical Steps / `SAFE_HOLD` / Completions | `48 / 147 / 8 / 8` | `48 / 148 / 8 / 8` | `48 / 147 / 8 / 8` |
| **45 Disturbance- & Fault-Free (`13,245` frames)** MAE / RMSE (rad) | `0.00463 / 0.00824` | `0.00732 / 0.01410` | `0.01042 / 0.01323` |
| **45 DF** EE MAE (mm) / Warnings / Post-Warmup BC Uptime | `5.25 mm / 0 / —` | `6.92 mm / 0 / 12.77%` (`45/45` fallbacks) | **`9.17 mm / 0 / 100.00%` (`0` fallbacks)** |
| **5 Long-Duration 15 s (`3,755` frames)** MAE / RMSE (rad) | `0.00415 / 0.00540` | `0.00518 / 0.00872` | `0.01030 / 0.01173` |
| **5 Long-Duration 15 s** EE MAE / Warnings / BC Uptime | `4.78 mm / 0 / —` | `5.43 mm / 0 / 4.69%` (`5/5` fallbacks) | **`8.63 mm / 0 / 100.00%` (`0` fallbacks)** |
| **Total Post-Warmup BC Uptime (`166,505` eligible steps)** | — | `11.95%` (`39.80 s`) | **`83.07%` (`276.64 s`)** |

*Important Note:* `DAgger BC v2` shows a lower aggregate DF45 MAE (`0.00732 rad`) **only because it fell back on `45/45` disturbance-free scenarios** (`43 SLEW_LIMIT_EXCEEDED`, `2 INPUT_OOD_RANGE`), leaving `SineWaveController` to control **`87.23%`** of the post-warmup steps. When strictly isolated to frames where each policy actually wrote actuator commands (Section 4), `BC v3-C` achieves over **2x lower joint error** and **0% reversals**.

### Per-Category Breakdown (`BC v3-C` Full Episode Means)
| Category (`# eps`) | `BC v3-C` MAE (rad) | RMSE (rad) | P95 (rad) | P99 (rad) | Max Err (rad) | EE MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| `nominal` (`20`) | `0.01025` | `0.01176` | `0.01969` | `0.02326` | `0.04093` | `9.05` |
| `multi_start` (`10`) | `0.01015` | `0.01685` | `0.01894` | `0.06489` | `0.21079` | `8.94` |
| `varied_trajectory` (`10`) | `0.01124` | `0.01373` | `0.02493` | `0.03881` | `0.05737` | `9.76` |
| `corrective_movement` (`5`) | `0.01048` | `0.01327` | `0.02946` | `0.03320` | `0.03892` | `9.27` |
| `small_disturbance` (`5`) | `0.01340` | `0.04038` | `0.03881` | `0.23511` | `0.28163` | `11.76` |
| `large_disturbance` (`5`) | `0.33668` | `0.71135` | `2.01648` | `2.48803` | `2.69787` | `187.32` |
| `sensor_fault` (`5`) | `0.18080` | `0.42722` | `1.15213` | `1.62137` | `1.97089` | `145.16` |

---

## 4. Strict Policy-Only vs Teacher-Takeover vs Recovery Segregation

Never mixing writer categories across the `16,880` 50 Hz policy-telemetry frames (`16,885` total frames minus `5` terminal boundary steps on `2500`-step runs):

| Writer Segment | `DAgger BC v2` Frames | `DAgger BC v2` MAE / RMSE / P95 / P99 / Max (rad) | `BC v3-C` Frames | **`BC v3-C` MAE / RMSE / P95 / P99 / Max (rad)** | `BC v3-C` EE MAE |
|---|---:|---|---:|---|---:|
| **`bc_policy` (Policy-Only)** | `1,990` | `0.02260 / 0.03210 / 0.05998 / 0.09124 / 0.38292` | **`13,870`** | **`0.01072 / 0.01519 / 0.02125 / 0.03218 / 0.45538`** | **`9.49 mm`** |
| `sine_wave_controller` (Warmup + Fallback Takeover) | `14,458` | `0.02233 / 0.13778 / 0.02107 / 0.66240 / 2.30130` | `2,578` | `0.10164 / 0.32792 / 0.71919 / 1.80422 / 2.31398` | `65.83 mm` |
| `recovery_manager` (`SAFE_HOLD` / `VALIDATING`) | `432` | `0.90411 / 1.16565 / 2.17757 / 2.67655 / 2.69787` | `432` | `0.90691 / 1.16652 / 2.17756 / 2.67655 / 2.69787` | `580.07 mm` |

### Action-Delta Stability & Latency on `bc_policy` Frames
| Policy | Mean `|Δu|` (rad) | P95 `|Δu|` (rad) | P99 `|Δu|` (rad) | Max `|Δu|` (rad) | Command Reversals | Reversal Freq | Latency Mean / P95 / P99 / Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| `DAgger BC v2` | `0.04420` | `0.15563` | `0.22011` | `0.24724` | `778 / 3,752` | `0.20791` | `0.0305 / 0.0567 / 0.0701 / 0.2827 ms` |
| **`BC v3-C`** | **`0.01841`** | **`0.03503`** | **`0.04216`** | **`0.05263`** | **`0 / 27,512`** | **`0.00000`** | `0.0303 / 0.0505 / 0.0668 / 0.5743 ms` |

Note: `max = 0.45538 rad` inside `BC v3-C`'s `bc_policy` segment occurs strictly during the first `2–5` ticks (`0.04–0.10 s`) immediately after an external `+52 Nm` large disturbance impact before the `DivergenceMonitor` warning persistence window completes or `|z| > 4.0` triggers fallback. Over all `45` disturbance- & fault-free scenarios (`13,069` frames), `BC v3-C` runs at `100.00%` uptime with zero fallbacks.

---

## 5. Long-Duration (`15 s`), Disturbance & Fault Fallback Analysis

1. **Long-Duration Stability (`5 x 15 s`, Seeds `50000..50004`)**:
   - `BC v3-C` held control for `100.00%` (`74.70 s` / `37,350` post-warmup steps) across all `5` episodes with `0` fallbacks, `0` warnings, and **zero drift** (`15s MAE = 0.01030 rad`, slightly better than `5s` due to zero initial startup transient dilution).
2. **Disturbance Breakdown (`BC v3-C`)**:
   - **Small disturbances (`50400..50404`)**: `4` triggered `DIVERGENCE_WARNING` fallback (`0.40–0.48 s`), `1` triggered `INPUT_OOD_RANGE` (`0.28 s` on dual/elbow velocity excursion); `0` critical steps and `0` spurious `SAFE_HOLD` entries.
   - **Large disturbances (`50500..50504`)**: `2` triggered `DIVERGENCE_WARNING` fallback and `3` triggered `INPUT_OOD_RANGE` fallback within `0.20–0.38 s`; **all `5/5`** entered `SAFE_HOLD` via `RecoveryManager` and **`5/5` completed recovery** back to `NORMAL`.
3. **Sensor Noise & Observation-Delay Breakdown (`50600..50604`)**:
   - `50600` (mild noise `0.02 rad` burst) & `50601` (severe noise `0.10 rad` pos / `0.45 rad/s` vel burst): `0` warnings, `0` fallbacks, **`100%` uptime (`4.942 s` each)**, MAE `0.01257–0.01266 rad`.
   - `50602` (`200 ms` stale observation delay): caught on `76` stale ticks -> immediate `STALE_OBSERVATION` fallback (`0.94 s` BC time), `SAFE_HOLD` entered & completed cleanly.
   - `50603` (out-of-order timestamps): caught on `20` out-of-order/stale ticks -> immediate `STALE_OBSERVATION` fallback (`0.96 s`), `SAFE_HOLD` entered & completed cleanly.
   - `50604` (`80 ms` continuous delay + `+52 Nm` disturbance): `DivergenceMonitor` caught timestamp delay startup jump (`STALE_OBSERVATION`, `3` stale ticks -> fallback at `0.02 s`), then caught the `+52 Nm` disturbance (`CRITICAL -> SAFE_HOLD`), and completed recovery cleanly — proving observation delays never bypass supervision.
4. **Safety Verification Across All `168,305` Physics Steps (`60` Scenarios x `3` Arms)**:
   - `unsafe_recovery_writes = 0`
   - `invalid_ctrl_detected = False` (all actuator commands finite inside `±2.25 rad`)
   - `slew_violations_applied = 0` (every applied 50 Hz BC transition `<= 0.05263 rad << 0.25 rad`)
   - `single_writer_step_mismatch_episodes = 0` (`bc_steps + teacher_steps + recovery_steps == total_steps` on `60/60` episodes for both `DAgger BC v2` and `BC v3-C`).

---

## 6. Generalization Audit & Reference Coupling (`Seeds 50700..50708`)

Because `BC v3-C` explicitly predicts `u_pred = q_des + residual(window)`, `9` targeted generalization probes were run:

| Probe (`Seed`) | Post-Warmup Uptime | BC-Only MAE (rad) | Full Ep Max Err (rad) | Mean `||q_des||` / Mean `||res||` (rad) | Fallbacks |
|---|---:|---:|---:|---|---|
| `low_amplitude_0.18rad` (`50700`) | `100.0%` | `0.00345` | `0.01007` | `0.526 / 0.027` | `[]` |
| `high_amplitude_0.92rad` (`50701`) | `100.0%` | `0.01374` | `0.04634` | `0.875 / 0.124` | `[]` |
| `low_frequency_0.15Hz` (`50702`) | `100.0%` | `0.00370` | `0.01380` | `0.758 / 0.045` | `[]` |
| `high_frequency_0.65Hz` (`50703`) | `100.0%` | `0.02335` | `0.05768` | `0.744 / 0.157` | `[]` |
| `extreme_ood_freq_0.95Hz` (`50704`) | **`0.0%`** | `—` | `0.10481` (teacher) | `—` | **`['INPUT_OOD_RANGE']`** |
| `extreme_init_fast_blend_0.6s` (`50705`) | `100.0%` | `0.01188` | `0.03891` | `0.892 / 0.103` | `[]` |
| `extreme_init_slow_blend_1.6s` (`50706`) | `100.0%` | `0.01018` | `0.02253` | `0.784 / 0.099` | `[]` |
| `unseen_combo_amp_freq_blend` (`50707`) | `100.0%` | `0.02216` | `0.05679` | `0.916 / 0.192` | `[]` |
| `static_setpoint_hold_far` (`50708`) | `100.0%` | `0.00140` | `0.00185` | `1.768 / 0.053` | `[]` |

**Findings:**
- Across unseen sinusoidal amplitudes (`0.18–0.92 rad`), frequencies (`0.15–0.65 Hz`), large off-axis initial angles (`(1.10, -1.65)` and `(-1.15, 0.35)` rad), short/long cosine blends (`0.6–1.6 s`), unseen multi-parameter combinations, and static target holds (`±1.25 rad`), `v3_c` maintained **`100.0%` uptime** with smooth residuals (`||res|| = 0.027..0.192 rad`).
- At `0.95 Hz` (`extreme_ood_freq_0.95Hz`), `qd_des` velocity norm exceeded the training `|z| <= 4.0` envelope on warmup completion and cleanly tripped `INPUT_OOD_RANGE` (`0%` unsafe policy writes).
- **Structural Limitation**: `v3_c` depends fundamentally on an external `(q_des, qd_des)` trajectory generator (with `||q_des||` providing `~85–97%` of the command magnitude while `residual` supplies velocity/gravity/inertia compensation). It is **not** a standalone goal-conditioned sensorimotor policy for arbitrary non-reference tasks, and still exhibits ~`0.010–0.023 rad` lag vs analytical `SineWaveController` (`0.0046 rad`) at higher frequencies (`0.65 Hz`).

---

## 7. Verification & Final Qualification Decision

- Added [test_bc_v3_qualification.py](file:///C:/Users/linga/Documents/R3AI/R3AI/tests/test_bc_v3_qualification.py) verifying freeze manifest hashes, `60`-scenario seed isolation, writer segregation, supervisor priority, stale/delayed observation fault safety, and generalization audit consistency.
- **Qualification Verdict — `READY`**: Frozen `v3_c` passes every safety, stability, long-duration, fault-isolation, and single-writer check across `60` independent MuJoCo scenarios and `9` generalization probes (`0` fallbacks in `45/45` DF scenarios + `2/2` noise bursts; `100.00%` 15 s uptime; `0.00000` reversals; `8/8` supervisor recoveries), and is approved for larger supervised MuJoCo simulation studies under R3AI supervision.
