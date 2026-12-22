# R3AI Automated Recovery Performance Evaluation Report

- **Input Traces Directory**: `artifacts/robustness_evaluation/traces` (strictly read-only)
- **Total Episodes Evaluated**: `24` (`24` disturbance/recovery, `0` normal)
- **Recovery Outcomes**: `16` succeeded, `0` failed (Success rate: `100.0%`)
- **Validation Findings**: `0` errors, `0` warnings

---

## 1. Aggregate Recovery Performance Summary

| Metric | Value |
|---|---:|
| Mean Disturbance -> WARNING Latency | 0.175 s |
| Mean Disturbance -> CRITICAL Latency | 0.236 s |
| Mean CRITICAL -> SAFE_HOLD Latency | 0.000 s |
| Mean SAFE_HOLD Duration | 1.141 s |
| Mean Stability Validation Duration | 0.380 s |
| Mean Total SAFE_HOLD -> NORMAL Time | 1.521 s |
| Max Peak Shoulder Error | 0.527520 rad |
| Max Peak Elbow Error | 0.441908 rad |
| Mean Combined RMS Tracking Error | 0.097374 rad |
| Total SAFE_HOLD Entries | `16` |

---

## 2. Per-Episode Recovery Metrics (Simulation Timestamps)

| Ep | Metadata Label | Dist->WARN | Dist->CRIT | CRIT->HOLD | SAFE_HOLD Dur | Validation Dur | Total Rec Time | Peak Sh / El (rad) | RMS Err (rad) | Hold Entries | Status | Log Events (Div/Rec) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `0` | `disturbance_shoulder_small` | 0.26 s | — | — | — | — | — | `0.1669 / 0.0114` | 0.048031 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `1` | `disturbance_shoulder_small` | 0.26 s | — | — | — | — | — | `0.1731 / 0.0174` | 0.049137 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `2` | `disturbance_shoulder_small` | 0.24 s | — | — | — | — | — | `0.1769 / 0.0146` | 0.050001 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `3` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.00 s | 1.22 s | 0.38 s | 1.60 s | `0.5168 / 0.0468` | 0.136190 rad | `1` | **SUCCESS** | `6 / 7` |
| `4` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.20 s | 0.38 s | 1.58 s | `0.3976 / 0.0336` | 0.114726 rad | `1` | **SUCCESS** | `6 / 7` |
| `5` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.20 s | 0.38 s | 1.58 s | `0.4475 / 0.0440` | 0.128137 rad | `1` | **SUCCESS** | `6 / 7` |
| `6` | `disturbance_elbow_small` | 0.18 s | — | — | — | — | — | `0.0257 / 0.1763` | 0.052021 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `7` | `disturbance_elbow_small` | 0.18 s | — | — | — | — | — | `0.0109 / 0.1782` | 0.052334 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `8` | `disturbance_elbow_small` | 0.18 s | — | — | — | — | — | `0.0107 / 0.1770` | 0.052431 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `9` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 1.14 s | 0.38 s | 1.52 s | `0.0380 / 0.4392` | 0.132341 rad | `1` | **SUCCESS** | `5 / 6` |
| `10` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 1.16 s | 0.38 s | 1.54 s | `0.0702 / 0.4413` | 0.133228 rad | `1` | **SUCCESS** | `5 / 6` |
| `11` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 1.16 s | 0.38 s | 1.54 s | `0.0529 / 0.4279` | 0.128476 rad | `1` | **SUCCESS** | `3 / 4` |
| `12` | `disturbance_shoulder_large` | 0.18 s | — | — | — | — | — | `0.3429 / 0.0396` | 0.036459 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `13` | `disturbance_elbow_large` | 0.14 s | — | — | — | — | — | `0.0331 / 0.4282` | 0.044950 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `14` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.00 s | 0.78 s | 0.38 s | 1.16 s | `0.5275 / 0.0486` | 0.089964 rad | `1` | **SUCCESS** | `6 / 7` |
| `15` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 0.56 s | 0.38 s | 0.94 s | `0.0365 / 0.4356` | 0.088836 rad | `1` | **SUCCESS** | `3 / 4` |
| `16` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.00 s | 2.02 s | 0.38 s | 2.40 s | `0.4531 / 0.0262` | 0.161801 rad | `1` | **SUCCESS** | `6 / 7` |
| `17` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 1.96 s | 0.38 s | 2.34 s | `0.0583 / 0.4410` | 0.161448 rad | `1` | **SUCCESS** | `5 / 6` |
| `18` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.00 s | 0.38 s | 1.38 s | `0.4598 / 0.0422` | 0.121502 rad | `1` | **SUCCESS** | `6 / 7` |
| `19` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 0.94 s | 0.38 s | 1.32 s | `0.0583 / 0.4419` | 0.126169 rad | `1` | **SUCCESS** | `5 / 6` |
| `20` | `disturbance_shoulder_large` | 0.19 s | 0.29 s | 0.00 s | 1.00 s | 0.38 s | 1.38 s | `0.4114 / 0.0245` | 0.105070 rad | `1` | **SUCCESS** | `6 / 7` |
| `21` | `disturbance_elbow_large` | 0.15 s | 0.19 s | 0.00 s | 0.96 s | 0.38 s | 1.34 s | `0.0396 / 0.4286` | 0.116935 rad | `1` | **SUCCESS** | `5 / 6` |
| `22` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.00 s | 0.38 s | 1.38 s | `0.4052 / 0.0424` | 0.096238 rad | `1` | **SUCCESS** | `7 / 7` |
| `23` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 0.96 s | 0.38 s | 1.34 s | `0.0413 / 0.4379` | 0.110563 rad | `1` | **SUCCESS** | `3 / 4` |

---

## 3. Dataset Validation Findings

No dataset validation errors or warnings detected.
