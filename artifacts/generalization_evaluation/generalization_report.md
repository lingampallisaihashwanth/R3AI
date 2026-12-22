# R3AI Milestone 10: Generalization Evaluation Report

- **Total Generalization Scenarios**: `26` (6 dimensions)
- **CRITICAL Events**: `19` | **SAFE_HOLD Activations**: `19` episodes (`19` entries)
- **Recovery Outcomes (among recovery-required runs)**: `18` succeeded, `1` failed
- **Safety Policy Expectations Met**: `26 / 26` (`0` unexpected/failed)
- **False Alarms (Clean / Pre-Fault)**: `0` episodes (`0` WARNING frames, `0` CRITICAL frames, `0` SAFE_HOLD entries)
- **Bounds Respected**: `True` (`<= 2.25 rad`) | **Mislabeled Nominal**: `0`

---

## 1. Breakdown by Generalization Dimension

| Dimension | Episodes | Critical | Succeeded | Failed | False-Alarm Eps | Expect Met | Trig->WARN | Trig->CRIT | CRIT->HOLD | Hold Dur | Total Hold->Normal | Peak Sh / El (rad) | Mean RMS (rad) | Stale Frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `initial_positions` | `4` | `2` | `2` | `0` | `0` | `4/4` | 0.160 s | 0.240 s | 0.000 s | 0.970 s | 1.350 s | `0.3979 / 0.4235` | 0.056163 | `0` |
| `amp_freq` | `4` | `3` | `3` | `0` | `0` | `4/4` | 0.167 s | 0.247 s | 0.000 s | 0.987 s | 1.367 s | `0.4698 / 0.4412` | 0.088306 | `0` |
| `movement_speeds` | `4` | `2` | `2` | `0` | `0` | `4/4` | 0.180 s | 0.270 s | 0.000 s | 1.010 s | 1.390 s | `0.4463 / 0.0590` | 0.069159 | `0` |
| `simultaneous_disturbances` | `4` | `3` | `3` | `0` | `0` | `4/4` | 0.165 s | 0.233 s | 0.000 s | 1.193 s | 1.573 s | `0.4248 / 0.4288` | 0.128722 | `0` |
| `sensor_delay_stale` | `5` | `4` | `3` | `1` | `0` | `5/5` | 1.300 s | 0.130 s | 0.000 s | 1.093 s | 1.473 s | `0.4120 / 0.2920` | 0.035728 | `307` |
| `timing_seed` | `5` | `5` | `5` | `0` | `0` | `5/5` | 0.172 s | 0.236 s | 0.000 s | 1.060 s | 1.440 s | `0.4557 / 0.4394` | 0.117744 | `0` |

## 2. Per-Scenario Detailed Telemetry

| Ep | Scenario | Dimension | Seed | Meta Category | Trig->WARN | Trig->CRIT | Hold Dur | Total Rec | Peak Sh / El (rad) | RMS (rad) | Hold Entries | False Alarms (W/C/H) | Stale Frames | Outcome | Expected / Met |
|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|---:|---|---|
| `0` | `init_pose_clean_a` | `initial_positions` | `8100` | `nominal` | N/A | N/A | N/A | N/A | `0.0250 / 0.0077` | 0.005703 | `0` | `0/0/0` | `0` | **NOT_REQUIRED** | `NOMINAL_CLEAN (PASS)` |
| `1` | `init_pose_clean_b` | `initial_positions` | `8101` | `nominal` | N/A | N/A | N/A | N/A | `0.0300 / 0.0060` | 0.007623 | `0` | `0/0/0` | `0` | **NOT_REQUIRED** | `NOMINAL_CLEAN (PASS)` |
| `2` | `init_pose_disturbed_a` | `initial_positions` | `8102` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.00 s | 1.38 s | `0.3979 / 0.0465` | 0.096367 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `3` | `init_pose_disturbed_b` | `initial_positions` | `8103` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.94 s | 1.32 s | `0.0270 / 0.4235` | 0.114961 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `4` | `amp_freq_low_dist` | `amp_freq` | `8200` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.00 s | 1.38 s | `0.4150 / 0.0321` | 0.106565 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `5` | `amp_freq_wide_clean` | `amp_freq` | `8201` | `nominal` | N/A | N/A | N/A | N/A | `0.0362 / 0.0222` | 0.006914 | `0` | `0/0/0` | `0` | **NOT_REQUIRED** | `NOMINAL_CLEAN (PASS)` |
| `6` | `amp_freq_wide_dist` | `amp_freq` | `8202` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 1.02 s | 1.40 s | `0.4698 / 0.0392` | 0.119255 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `7` | `amp_freq_asym_dist` | `amp_freq` | `8203` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.94 s | 1.32 s | `0.0511 / 0.4412` | 0.120489 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `8` | `speed_slow_dist` | `movement_speeds` | `8300` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.00 s | 1.38 s | `0.4314 / 0.0410` | 0.110252 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `9` | `speed_fast_clean` | `movement_speeds` | `8301` | `nominal` | N/A | N/A | N/A | N/A | `0.0392 / 0.0244` | 0.015900 | `0` | `0/0/0` | `0` | **NOT_REQUIRED** | `NOMINAL_CLEAN (PASS)` |
| `10` | `speed_very_fast_clean` | `movement_speeds` | `8302` | `nominal` | N/A | N/A | N/A | N/A | `0.0925 / 0.0587` | 0.035107 | `0` | `0/0/0` | `0` | **NOT_REQUIRED** | `NOMINAL_CLEAN (PASS)` |
| `11` | `speed_fast_dist` | `movement_speeds` | `8303` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 1.02 s | 1.40 s | `0.4463 / 0.0590` | 0.115379 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `12` | `simul_both_small` | `simultaneous_disturbances` | `8400` | `disturbance_multi` | 0.20 s | N/A | N/A | N/A | `0.1596 / 0.1594` | 0.062582 | `0` | `0/0/0` | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `OBSERVE_WARNING_OR_RECOVER (PASS)` |
| `13` | `simul_same_sign_large` | `simultaneous_disturbances` | `8401` | `disturbance_multi` | 0.14 s | 0.20 s | 1.06 s | 1.44 s | `0.4248 / 0.4288` | 0.151860 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `14` | `simul_opposite_sign_large` | `simultaneous_disturbances` | `8402` | `disturbance_multi` | 0.14 s | 0.20 s | 1.08 s | 1.46 s | `0.4222 / 0.3921` | 0.147315 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `15` | `simul_staggered_overlap` | `simultaneous_disturbances` | `8403` | `disturbance_multi` | 0.18 s | 0.30 s | 1.44 s | 1.82 s | `0.3642 / 0.4200` | 0.153133 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `16` | `delay_mild_within_age` | `sensor_delay_stale` | `8500` | `nominal` | N/A | N/A | N/A | N/A | `0.0200 / 0.0114` | 0.003360 | `0` | `0/0/0` | `3` | **NOT_REQUIRED** | `OBSERVE_LAG (PASS)` |
| `17` | `delay_stale_transient` | `sensor_delay_stale` | `8501` | `nominal` | N/A | 0.08 s | 0.98 s | 1.36 s | `0.1555 / 0.2920` | 0.023525 | `1` | `0/0/0` | `51` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `18` | `delay_stale_persistent` | `sensor_delay_stale` | `8502` | `nominal` | N/A | 0.08 s | N/A | N/A | `0.2708 / 0.2465` | 0.027363 | `1` | `0/0/0` | `176` | **FAILED** | `HOLD_NO_FALSE_RECOVERY (PASS)` |
| `19` | `out_of_order_transient` | `sensor_delay_stale` | `8503` | `nominal` | N/A | 0.16 s | 0.90 s | 1.28 s | `0.0847 / 0.1320` | 0.012304 | `1` | `0/0/0` | `26` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `20` | `stale_plus_disturbance` | `sensor_delay_stale` | `8504` | `disturbance_shoulder_large` | 1.30 s | 0.20 s | 1.40 s | 1.78 s | `0.4120 / 0.1844` | 0.112087 | `1` | `0/0/0` | `51` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `21` | `timing_early_sh` | `timing_seed` | `8600` | `disturbance_shoulder_large` | 0.19 s | 0.27 s | 0.80 s | 1.18 s | `0.4476 / 0.0431` | 0.102558 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `22` | `timing_mid_el` | `timing_seed` | `8601` | `disturbance_elbow_large` | 0.15 s | 0.19 s | 0.86 s | 1.24 s | `0.0436 / 0.4318` | 0.112080 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `23` | `timing_peak_vel_sh` | `timing_seed` | `8602` | `disturbance_shoulder_large` | 0.19 s | 0.27 s | 1.10 s | 1.48 s | `0.4496 / 0.0445` | 0.121503 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `24` | `timing_late_el` | `timing_seed` | `8603` | `disturbance_elbow_large` | 0.15 s | 0.19 s | 1.22 s | 1.60 s | `0.0427 / 0.4394` | 0.129838 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |
| `25` | `timing_very_late_sh` | `timing_seed` | `8604` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 1.32 s | 1.70 s | `0.4557 / 0.0429` | 0.122741 | `1` | `0/0/0` | `0` | **SUCCESS** | `RECOVERY_SUCCESS (PASS)` |

## 3. Validation Findings & Honest Failures

All scenarios matched expected safety behavior.

- **[ERROR]** `MISSING_RECOVERY_TRANSITIONS` (ep=18): Episode 18 entered SAFE_HOLD (entries=1) but failed to return cleanly to NORMAL (final recovery_state='SAFE_HOLD', complete=True).
