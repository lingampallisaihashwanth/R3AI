# R3AI Automated Recovery Performance Evaluation Report

- **Input Traces Directory**: `artifacts/generalization_evaluation/traces` (strictly read-only)
- **Total Episodes Evaluated**: `26` (`20` disturbance/recovery, `6` normal)
- **Recovery Outcomes**: `18` succeeded, `1` failed (Success rate: `94.74%`)
- **Validation Findings**: `1` errors, `0` warnings

---

## 1. Aggregate Recovery Performance Summary

| Metric | Value |
|---|---:|
| Mean Disturbance -> WARNING Latency | 0.224 s |
| Mean Disturbance -> CRITICAL Latency | 0.228 s |
| Mean CRITICAL -> SAFE_HOLD Latency | 0.000 s |
| Mean SAFE_HOLD Duration | 1.060 s |
| Mean Stability Validation Duration | 0.380 s |
| Mean Total SAFE_HOLD -> NORMAL Time | 1.440 s |
| Max Peak Shoulder Error | 0.469804 rad |
| Max Peak Elbow Error | 0.441203 rad |
| Mean Combined RMS Tracking Error | 0.082183 rad |
| Total SAFE_HOLD Entries | `19` |

---

## 2. Per-Episode Recovery Metrics (Simulation Timestamps)

| Ep | Metadata Label | Dist->WARN | Dist->CRIT | CRIT->HOLD | SAFE_HOLD Dur | Validation Dur | Total Rec Time | Peak Sh / El (rad) | RMS Err (rad) | Hold Entries | Status | Log Events (Div/Rec) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `0` | `nominal` | — | — | — | — | — | — | `0.0250 / 0.0077` | 0.005703 rad | `0` | **NOT_REQUIRED** | `0 / 0` |
| `1` | `nominal` | — | — | — | — | — | — | `0.0300 / 0.0060` | 0.007623 rad | `0` | **NOT_REQUIRED** | `0 / 0` |
| `2` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.00 s | 0.38 s | 1.38 s | `0.3979 / 0.0465` | 0.096367 rad | `1` | **SUCCESS** | `7 / 7` |
| `3` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 0.94 s | 0.38 s | 1.32 s | `0.0270 / 0.4235` | 0.114961 rad | `1` | **SUCCESS** | `5 / 6` |
| `4` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.00 s | 0.38 s | 1.38 s | `0.4150 / 0.0321` | 0.106565 rad | `1` | **SUCCESS** | `6 / 7` |
| `5` | `nominal` | — | — | — | — | — | — | `0.0362 / 0.0222` | 0.006914 rad | `0` | **NOT_REQUIRED** | `0 / 0` |
| `6` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.00 s | 1.02 s | 0.38 s | 1.40 s | `0.4698 / 0.0392` | 0.119255 rad | `1` | **SUCCESS** | `6 / 7` |
| `7` | `disturbance_elbow_large` | 0.14 s | 0.20 s | 0.00 s | 0.94 s | 0.38 s | 1.32 s | `0.0511 / 0.4412` | 0.120489 rad | `1` | **SUCCESS** | `5 / 6` |
| `8` | `disturbance_shoulder_large` | 0.18 s | 0.28 s | 0.00 s | 1.00 s | 0.38 s | 1.38 s | `0.4314 / 0.0410` | 0.110252 rad | `1` | **SUCCESS** | `6 / 7` |
| `9` | `nominal` | — | — | — | — | — | — | `0.0392 / 0.0244` | 0.015900 rad | `0` | **NOT_REQUIRED** | `0 / 0` |
| `10` | `nominal` | — | — | — | — | — | — | `0.0925 / 0.0587` | 0.035107 rad | `0` | **NOT_REQUIRED** | `0 / 0` |
| `11` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.00 s | 1.02 s | 0.38 s | 1.40 s | `0.4463 / 0.0590` | 0.115379 rad | `1` | **SUCCESS** | `7 / 7` |
| `12` | `disturbance_multi` | 0.20 s | — | — | — | — | — | `0.1596 / 0.1594` | 0.062582 rad | `0` | **WARNING_ONLY_NO_SAFE_HOLD** | `2 / 1` |
| `13` | `disturbance_multi` | 0.14 s | 0.20 s | 0.00 s | 1.06 s | 0.38 s | 1.44 s | `0.4248 / 0.4288` | 0.151860 rad | `1` | **SUCCESS** | `4 / 5` |
| `14` | `disturbance_multi` | 0.14 s | 0.20 s | 0.00 s | 1.08 s | 0.38 s | 1.46 s | `0.4222 / 0.3921` | 0.147315 rad | `1` | **SUCCESS** | `6 / 7` |
| `15` | `disturbance_multi` | 0.18 s | 0.30 s | 0.00 s | 1.44 s | 0.38 s | 1.82 s | `0.3642 / 0.4200` | 0.153133 rad | `1` | **SUCCESS** | `6 / 6` |
| `16` | `nominal` | — | — | — | — | — | — | `0.0200 / 0.0114` | 0.003360 rad | `0` | **NOT_REQUIRED** | `0 / 0` |
| `17` | `nominal` | — | — | 0.00 s | 0.98 s | 0.38 s | 1.36 s | `0.1555 / 0.2920` | 0.023525 rad | `1` | **SUCCESS** | `2 / 3` |
| `18` | `nominal` | — | — | 0.00 s | — | — | — | `0.2708 / 0.2465` | 0.027363 rad | `1` | **FAILED** | `1 / 1` |
| `19` | `nominal` | — | — | 0.00 s | 0.90 s | 0.38 s | 1.28 s | `0.0847 / 0.1320` | 0.012304 rad | `1` | **SUCCESS** | `2 / 3` |
| `20` | `disturbance_shoulder_large` | 1.10 s | 0.00 s | — | 1.40 s | 0.38 s | 1.78 s | `0.4120 / 0.1844` | 0.112087 rad | `1` | **SUCCESS** | `3 / 4` |
| `21` | `disturbance_shoulder_large` | 0.19 s | 0.27 s | 0.00 s | 0.80 s | 0.38 s | 1.18 s | `0.4476 / 0.0431` | 0.102558 rad | `1` | **SUCCESS** | `6 / 7` |
| `22` | `disturbance_elbow_large` | 0.15 s | 0.19 s | 0.00 s | 0.86 s | 0.38 s | 1.24 s | `0.0436 / 0.4318` | 0.112080 rad | `1` | **SUCCESS** | `5 / 6` |
| `23` | `disturbance_shoulder_large` | 0.19 s | 0.27 s | 0.00 s | 1.10 s | 0.38 s | 1.48 s | `0.4496 / 0.0445` | 0.121503 rad | `1` | **SUCCESS** | `6 / 7` |
| `24` | `disturbance_elbow_large` | 0.15 s | 0.19 s | 0.00 s | 1.22 s | 0.38 s | 1.60 s | `0.0427 / 0.4394` | 0.129838 rad | `1` | **SUCCESS** | `3 / 4` |
| `25` | `disturbance_shoulder_large` | 0.18 s | 0.26 s | 0.00 s | 1.32 s | 0.38 s | 1.70 s | `0.4557 / 0.0429` | 0.122741 rad | `1` | **SUCCESS** | `6 / 7` |

---

## 3. Dataset Validation Findings

| Severity | Code | Episode | Description |
|---|---|---:|---|
| **ERROR** | `MISSING_RECOVERY_TRANSITIONS` | `18` | Episode 18 entered SAFE_HOLD (entries=1) but failed to return cleanly to NORMAL (final recovery_state='SAFE_HOLD', complete=True). |
