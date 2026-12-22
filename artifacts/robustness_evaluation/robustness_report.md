# R3AI Milestone 9: Robustness and Generalization Evaluation Report

- **Total Controlled Scenarios**: `24`
- **CRITICAL Events Triggered**: `16` | **SAFE_HOLD Activations**: `16` episodes (`16` total entries)
- **Recovery Outcomes (when triggered)**: `16` succeeded, `0` failed (`8` WARNING-only, `0` no-trigger) -> Success rate: `100.0%`
- **Metadata Classification Check**: `0` mislabeled `nominal` disturbance episodes
- **Joint & Actuator Bounds Respected**: `True` (`<= 2.25 rad`)
- **Validation Errors / Warnings**: `0` errors, `0` warnings

---

## 1. Breakdown by Joint & Disturbance Severity

| Group | Episodes | Critical | Hold Entries | Succeeded | Failed | Warn-Only | Dist->WARN | Dist->CRIT | CRIT->HOLD | SAFE_HOLD Dur | Validation Dur | Total Hold->Normal | Peak Sh / El (rad) | Mean RMS (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `shoulder / small` | `3` | `0` | `0` | `0` | `0` | `3` | 0.253 s | N/A | N/A | N/A | N/A | N/A | `0.1769 / 0.0174` | 0.049056 |
| `shoulder / large` | `9` | `8` | `8` | `8` | `0` | `1` | 0.181 s | 0.274 s | 0.000 s | 1.177 s | 0.380 s | 1.558 s | `0.5275 / 0.0486` | 0.110010 |
| `elbow / small` | `3` | `0` | `0` | `0` | `0` | `3` | 0.180 s | N/A | N/A | N/A | N/A | N/A | `0.0257 / 0.1782` | 0.052262 |
| `elbow / large` | `9` | `8` | `8` | `8` | `0` | `1` | 0.141 s | 0.199 s | 0.000 s | 1.105 s | 0.380 s | 1.485 s | `0.0702 / 0.4419` | 0.115883 |

## 2. Breakdown by Disturbance Duration & Start Time

| Slice | Episodes | Critical | Succeeded | Failed | No-Trigger / Warn-Only | Mean Dist->CRIT | Mean Hold->Normal | Mean RMS (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal (0.6-1.2s)` | `20` | `14` | `14` | `0` | `6` | 0.237 s | 1.400 s | 0.096616 |
| `short (<=0.25s)` | `2` | `0` | `0` | `0` | `2` | N/A | N/A | 0.040704 |
| `sustained (>=2.0s)` | `2` | `2` | `2` | `0` | `0` | 0.230 s | 2.370 s | 0.161625 |
| `mid (1.0-2.5s)` | `20` | `12` | `12` | `0` | `8` | 0.235 s | 1.577 s | 0.094126 |
| `early (<1.0s)` | `2` | `2` | `2` | `0` | `0` | 0.240 s | 1.350 s | 0.123836 |
| `late (>2.5s)` | `2` | `2` | `2` | `0` | `0` | 0.240 s | 1.360 s | 0.103401 |

## 3. All Scenarios (Measured Physics & Supervisor Telemetry)

| Ep | Scenario | Joint / Torque | Window | Seed | Meta Category | Dist->WARN | Dist->CRIT | Hold Dur | Val Dur | Total Rec | Peak Sh / El (rad) | RMS (rad) | Entries | Status |
|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `0` | `shoulder_small_s0` | `shoulder` `20 Nm` | `1.50s + 1.00s` | `7100` | `disturbance_shoulder_small` | 0.26 s | N/A | N/A | N/A | N/A | `0.1669 / 0.0114` | 0.048031 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `1` | `shoulder_small_s1` | `shoulder` `20 Nm` | `1.50s + 1.00s` | `7101` | `disturbance_shoulder_small` | 0.26 s | N/A | N/A | N/A | N/A | `0.1731 / 0.0174` | 0.049137 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `2` | `shoulder_small_s2` | `shoulder` `20 Nm` | `1.50s + 1.00s` | `7102` | `disturbance_shoulder_small` | 0.24 s | N/A | N/A | N/A | N/A | `0.1769 / 0.0146` | 0.050001 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `3` | `shoulder_large_s0` | `shoulder` `48 Nm` | `1.50s + 1.20s` | `7200` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 1.22 s | 0.38 s | 1.60 s | `0.5168 / 0.0468` | 0.136190 | `1` | **SUCCESS** |
| `4` | `shoulder_large_s1` | `shoulder` `48 Nm` | `1.50s + 1.20s` | `7201` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.20 s | 0.38 s | 1.58 s | `0.3976 / 0.0336` | 0.114726 | `1` | **SUCCESS** |
| `5` | `shoulder_large_s2` | `shoulder` `48 Nm` | `1.50s + 1.20s` | `7202` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.20 s | 0.38 s | 1.58 s | `0.4475 / 0.0440` | 0.128137 | `1` | **SUCCESS** |
| `6` | `elbow_small_s0` | `elbow` `14 Nm` | `1.50s + 1.00s` | `7300` | `disturbance_elbow_small` | 0.18 s | N/A | N/A | N/A | N/A | `0.0257 / 0.1763` | 0.052021 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `7` | `elbow_small_s1` | `elbow` `14 Nm` | `1.50s + 1.00s` | `7301` | `disturbance_elbow_small` | 0.18 s | N/A | N/A | N/A | N/A | `0.0109 / 0.1782` | 0.052334 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `8` | `elbow_small_s2` | `elbow` `14 Nm` | `1.50s + 1.00s` | `7302` | `disturbance_elbow_small` | 0.18 s | N/A | N/A | N/A | N/A | `0.0107 / 0.1770` | 0.052431 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `9` | `elbow_large_s0` | `elbow` `34 Nm` | `1.50s + 1.20s` | `7400` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 1.14 s | 0.38 s | 1.52 s | `0.0380 / 0.4392` | 0.132341 | `1` | **SUCCESS** |
| `10` | `elbow_large_s1` | `elbow` `34 Nm` | `1.50s + 1.20s` | `7401` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 1.16 s | 0.38 s | 1.54 s | `0.0702 / 0.4413` | 0.133228 | `1` | **SUCCESS** |
| `11` | `elbow_large_s2` | `elbow` `34 Nm` | `1.50s + 1.20s` | `7402` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 1.16 s | 0.38 s | 1.54 s | `0.0529 / 0.4279` | 0.128476 | `1` | **SUCCESS** |
| `12` | `dur_short_shoulder` | `shoulder` `48 Nm` | `1.50s + 0.15s` | `7500` | `disturbance_shoulder_large` | 0.18 s | N/A | N/A | N/A | N/A | `0.3429 / 0.0396` | 0.036459 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `13` | `dur_short_elbow` | `elbow` `34 Nm` | `1.50s + 0.15s` | `7501` | `disturbance_elbow_large` | 0.14 s | N/A | N/A | N/A | N/A | `0.0331 / 0.4282` | 0.044950 | `0` | **WARNING_ONLY_NO_SAFE_HOLD** |
| `14` | `dur_med_shoulder` | `shoulder` `48 Nm` | `1.50s + 0.60s` | `7502` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.78 s | 0.38 s | 1.16 s | `0.5275 / 0.0486` | 0.089964 | `1` | **SUCCESS** |
| `15` | `dur_med_elbow` | `elbow` `34 Nm` | `1.50s + 0.60s` | `7503` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.56 s | 0.38 s | 0.94 s | `0.0365 / 0.4356` | 0.088836 | `1` | **SUCCESS** |
| `16` | `dur_long_shoulder` | `shoulder` `48 Nm` | `1.20s + 2.00s` | `7504` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 2.02 s | 0.38 s | 2.40 s | `0.4531 / 0.0262` | 0.161801 | `1` | **SUCCESS** |
| `17` | `dur_long_elbow` | `elbow` `34 Nm` | `1.20s + 2.00s` | `7505` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 1.96 s | 0.38 s | 2.34 s | `0.0583 / 0.4410` | 0.161448 | `1` | **SUCCESS** |
| `18` | `start_early_shoulder` | `shoulder` `48 Nm` | `0.40s + 1.00s` | `7600` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.00 s | 0.38 s | 1.38 s | `0.4598 / 0.0422` | 0.121502 | `1` | **SUCCESS** |
| `19` | `start_early_elbow` | `elbow` `34 Nm` | `0.40s + 1.00s` | `7601` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.94 s | 0.38 s | 1.32 s | `0.0583 / 0.4419` | 0.126169 | `1` | **SUCCESS** |
| `20` | `start_mid_shoulder` | `shoulder` `48 Nm` | `2.15s + 1.00s` | `7602` | `disturbance_shoulder_large` | 0.19 s | 0.29 s | 1.00 s | 0.38 s | 1.38 s | `0.4114 / 0.0245` | 0.105070 | `1` | **SUCCESS** |
| `21` | `start_mid_elbow` | `elbow` `34 Nm` | `2.15s + 1.00s` | `7603` | `disturbance_elbow_large` | 0.15 s | 0.19 s | 0.96 s | 0.38 s | 1.34 s | `0.0396 / 0.4286` | 0.116935 | `1` | **SUCCESS** |
| `22` | `start_late_shoulder` | `shoulder` `48 Nm` | `3.20s + 1.00s` | `7604` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 1.00 s | 0.38 s | 1.38 s | `0.4052 / 0.0424` | 0.096238 | `1` | **SUCCESS** |
| `23` | `start_late_elbow` | `elbow` `34 Nm` | `3.20s + 1.00s` | `7605` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.96 s | 0.38 s | 1.34 s | `0.0413 / 0.4379` | 0.110563 | `1` | **SUCCESS** |

## 4. Validation & Metadata Findings

Zero dataset validation errors or warnings.
