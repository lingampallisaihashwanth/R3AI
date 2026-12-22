# R3AI `FAULT_LATCHED` Explicit-Reset Validation Report

> **Scope & Disclaimer:** Simulation-only verification of `RecoveryManager` (`FAULT_LATCHED`, `request_reset`, and `reset_requested=True`). No physical hardware connected; no real-world safety certification claimed.

## 1. Summary

- **Checks Passed**: `4 / 4`
- **Total Reset Requests**: `9` (`8` rejected, `1` accepted)

## 2. Verification Matrix (Criteria 1–6)

| Check ID | Verified Criterion | Passed | Requests / Rejected / Accepted | Final State |
|---|---|---|---|---|
| `rv01_reject_while_critical` | 1. Reject reset while divergence is CRITICAL | **PASS** | `1 / 1 / 0` | `FAULT_LATCHED` |
| `rv02_reject_while_stale_and_ooo` | 2. Reject reset while sensor data is stale / frozen / out-of-order | **PASS** | `3 / 3 / 0` | `FAULT_LATCHED` |
| `rv03_reject_while_pos_or_vel_unsafe` | 3. Reject reset while joint positions or velocities violate safety conditions | **PASS** | `4 / 4 / 0` | `FAULT_LATCHED` |
| `rv04_05_06_mujoco_full_reset_and_anti_override` | 4-6. Accept clean reset, transition FAULT_LATCHED->NORMAL, prevent controller/BC override | **PASS** | `1 / 0 / 1` | `NORMAL` |

## 3. Closed-Loop Anti-Override & Transition Telemetry (`rv04_05_06`)

- **Latched Timestamp**: `1.26 s`
- **Resumed `NORMAL` Timestamp (after explicit reset at `t=4.00s`)**: `4.0 s`
- **Controller / BC Override Writes While Latched**: `0` / `0`
- **`RecoveryManager` Hold Writes While Latched**: `1370`
- **Bounds Respected**: `True` (`<= +/-2.25 rad`)
