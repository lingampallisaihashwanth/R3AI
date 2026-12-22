# R3AI Automated Recovery Performance Evaluation Report

- **Input Traces Directory**: `traces_live` (strictly read-only)
- **Total Episodes Evaluated**: `2` (`2` disturbance/recovery, `0` normal)
- **Recovery Outcomes**: `2` succeeded, `0` failed (Success rate: `100.0%`)
- **Validation Findings**: `0` errors, `2` warnings

---

## 1. Aggregate Recovery Performance Summary

| Metric | Value |
|---|---:|
| Mean Disturbance -> WARNING Latency | 0.180 s |
| Mean Disturbance -> CRITICAL Latency | 0.280 s |
| Mean CRITICAL -> SAFE_HOLD Latency | 0.000 s |
| Mean SAFE_HOLD Duration | 1.200 s |
| Mean Stability Validation Duration | 0.380 s |
| Mean Total SAFE_HOLD -> NORMAL Time | 1.580 s |
| Max Peak Shoulder Error | 0.423921 rad |
| Max Peak Elbow Error | 0.026770 rad |
| Mean Combined RMS Tracking Error | 0.054620 rad |
| Total SAFE_HOLD Entries | `2` |

---

## 2. Per-Episode Recovery Metrics (Simulation Timestamps)

| Ep | Metadata Label | Dist->WARN | Dist->CRIT | CRIT->HOLD | SAFE_HOLD Dur | Validation Dur | Total Rec Time | Peak Sh / El (rad) | RMS Err (rad) | Hold Entries | Status | Log Events (Div/Rec) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `0` | `nominal` | 0.18 s | 0.28 s | 0.00 s | 1.20 s | 0.38 s | 1.58 s | `0.4239 / 0.0268` | 0.054620 rad | `1` | **SUCCESS** | `6 / 7` |
| `1` | `nominal` | 0.18 s | 0.28 s | 0.00 s | 1.20 s | 0.38 s | 1.58 s | `0.4239 / 0.0268` | 0.054620 rad | `1` | **SUCCESS** | `6 / 7` |

---

## 3. Dataset Validation Findings

| Severity | Code | Episode | Description |
|---|---|---:|---|
| **WARNING** | `DISTURBANCE_MISLABELED_NOMINAL` | `0` | Episode 0 has disturbance_config=[{'joint_name': 'shoulder', 'start_time_s': 5.0, 'duration_s': 1.2, 'torque_nm': 48.0}] but metadata episode_category='nominal'. |
| **WARNING** | `DISTURBANCE_MISLABELED_NOMINAL` | `1` | Episode 1 has disturbance_config=[{'joint_name': 'shoulder', 'start_time_s': 5.0, 'duration_s': 1.2, 'torque_nm': 48.0}] but metadata episode_category='nominal'. |
