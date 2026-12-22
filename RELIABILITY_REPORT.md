# R3AI Reliability and Fault Testing Report (Milestones 1–4 + Hardening)

**Date:** 2026-12-17  
**Environment:** Windows 11, Python 3.11.9 (`.venv`), `mujoco 4.2.0`, `numpy 2.4.6`, `pytest 9.2.0`  
**Scope:** Simulation-only verification of Milestones 1–4 and the reliability hardening pass targeting sensor delay/freshness, temporary sensor noise, and normal tracking accuracy. No real hardware integration.

---

## 1. Automated Test Suite Summary

Executed command inside `C:\Users\linga\Documents\R3AI\R3AI`:

```powershell
.\.venv\Scripts\pytest.exe -v
```

**Result:** **36 passed in 7.19s** (0 failed, 0 skipped).

| Test File | Coverage | Tests Passed |
| :--- | :--- | :---: |
| `tests/test_robot.py` | `MjSpec` compilation, named joints/actuators/site, workspace floor clearance | 2 / 2 |
| `tests/test_monitor.py` | Independent buffer copying, bounded history, limit/speed/non-finite alerts | 3 / 3 |
| `tests/test_simulation.py` | Headless physics rollout, interactive GLFW viewer launch & clean shutdown | 2 / 2 |
| `tests/test_divergence.py` | Error calculation, normal baseline, false-alarm suppression, `WARNING`/`CRITICAL`, recovery, log output | 9 / 9 |
| `tests/test_recovery.py` | `WARNING`/`CRITICAL` handling, `SAFE_HOLD` command clamping, unstable abort, stability validation, persistent disturbance | 6 / 6 |
| `tests/test_reliability.py` | All 8 Milestone 4 reliability & fault-injection scenarios | 8 / 8 |
| `tests/test_improvements.py` | Timestamp staleness & out-of-order rejection, persistent delay lock, zero-mean noise suppression, feedforward tracking accuracy & MAE/RMS metrics, tighter threshold sensitivity | 6 / 6 |

---

## 2. Hardening Improvements Implemented

1. **Sensor Delay & Out-of-Order Timestamp Protection**
   - `SimulatedSensorFaults.observe_with_timestamp()` (`r3ai/faults.py`) returns explicit observation timestamps alongside delayed or out-of-order sensor samples.
   - `DivergenceMonitor.update()` (`supervisor/divergence_monitor.py`) checks `observation_timestamp` age (`max_observation_age_s = 0.15s`) and monotonicity (`obs_ts >= prev_obs_ts`), flagging `is_stale`, `is_out_of_order`, and `is_observation_fresh`, and escalating via both consecutive and sliding-window (`maxlen=10`) freshness fault counters.
   - `RecoveryManager.update()` (`supervisor/recovery_manager.py`) validates `freshness_ok` inside `_evaluate_stability()` and refuses to increment `stable_streak` or complete recovery when observations are stale or out-of-order.

2. **Temporary Sensor Noise Filtering**
   - Added a signed sliding-window error filter (`error_filter_window = 5`) in `DivergenceMonitor`. Escalation to `WARNING`/`CRITICAL` requires **both** the instantaneous error and the window-filtered signed error to exceed threshold, suppressing zero-mean oscillatory measurement noise and short spikes while preserving immediate sensitivity to sustained biases and physical disturbances.

3. **Normal Tracking Accuracy & Performance Metrics**
   - Root-cause investigation showed the original `0.1884 rad` shoulder lag came primarily from MuJoCo position-servo velocity damping (`kv = 10.227 Nms/rad` opposing `1.7 rad/s` motion → `0.145 rad` lag) plus gravity bias (`6.78 Nm` → `0.056 rad` lag).
   - Added analytical target velocity (`target_velocity_at`), damping, and `qfrc_bias` gravity feedforward to `SineWaveController.apply()` (`r3ai/controller.py`), clamped strictly within actuator `ctrlrange`.
   - Added `mean_abs_errors` (MAE) and `rms_errors` (RMS) on raw tracking errors to `DivergenceSummary`, and tightened default thresholds from `(0.25, 0.50)` rad to `(0.12, 0.32)` rad without hiding genuine failures.

---

## 3. Executed Fault & Reliability Scenario Results (Post-Improvement)

Executed via [run_diag.py](file:///C:/Users/linga/.gemini/antigravity/brain/396973c3-da1c-4247-b87a-bece095319ba/scratch/run_diag.py) at `50 Hz` monitor rate (`500 Hz` MuJoCo physics):

| Scenario | Peak Err `(sh, el)` [rad] | RMS Err `(sh, el)` [rad] | Max `\|qpos\|` | Freshness `(stale, ooo)` | Divergence `(W, C -> Final)` | Recovery `(SH, VF, OK -> Final)` | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Normal (with FF)** | `(0.038, 0.022)` | `(0.0084, 0.0045)` | `1.355` | `(0, 0)` | `W=0, C=0 -> NORMAL` | `SH=0, VF=0, OK=0 -> NORMAL` | **PASS** — `13.6x` lower shoulder RMS |
| **1b. Normal (no FF baseline)** | `(0.188, 0.093)` | `(0.1146, 0.0583)` | `1.362` | `(0, 0)` | `W=4, C=0 -> NORMAL` | `SH=0, VF=0, OK=0 -> NORMAL` | Measured baseline for comparison |
| **2a. Small dist (`+20 Nm`)** | `(0.166, 0.022)` | `(0.0815, 0.0051)` | `1.353` | `(0, 0)` | `W=1, C=0 -> NORMAL` | `SH=0, VF=0, OK=0 -> NORMAL` | **PASS** — `WARNING` only, no `SAFE_HOLD` |
| **2b. Large dist (`+48 Nm`)** | `(0.456, 0.037)` | `(0.1941, 0.0070)` | `1.480` | `(0, 0)` | `W=3, C=2 -> NORMAL` | `SH=1, VF=0, OK=1 -> NORMAL` | **PASS** — `SAFE_HOLD` -> validated `NORMAL` |
| **2c. Moderate dist (`+16 Nm`)** | `(0.132, 0.022)` | `(0.0649, 0.0049)` | `1.353` | `(0, 0)` | `W=1, C=0 -> NORMAL` | `SH=0, VF=0, OK=0 -> NORMAL` | **PASS** — caught by tighter `0.12 rad` threshold |
| **3. Both joints (`+45, -42 Nm`)** | `(0.423, 1.098)` | `(0.1754, 0.1313)` | `2.260` | `(0, 0)` | `W=3, C=2 -> NORMAL` | `SH=1, VF=0, OK=1 -> NORMAL` | **PASS** — safe hold & recovery |
| **4. Persistent dist (`+48 Nm`)** | `(0.456, 0.037)` | `(0.3933, 0.0062)` | `1.480` | `(0, 0)` | `W=2, C=2 -> CRITICAL` | `SH=1, VF=0, OK=0 -> SAFE_HOLD` | **PASS** — never declares recovery complete |
| **5a. Brief noise (`0.04s`)** | `(0.671, 1.104)` | `(0.0768, 0.1027)` | `1.353` | `(0, 0)` | `W=0, C=0 -> NORMAL` | `SH=0, VF=0, OK=0 -> NORMAL` | **PASS** — 0 false alarms |
| **5b. Sustained bias (`+0.65 rad`)** | `(1.012, 0.924)` | `(0.3325, 0.3213)` | `1.580` | `(0, 0)` | `W=1, C=1 -> NORMAL` | `SH=1, VF=0, OK=1 -> NORMAL` | **PASS** — sustained offset triggers `SAFE_HOLD` |
| **5c. Zero-mean noise (`std=0.55`)** | `(1.817, 1.202)` | `(0.3316, 0.2467)` | `1.355` | `(0, 0)` | `W=1, C=0 -> NORMAL` | `SH=0, VF=0, OK=0 -> NORMAL` | **PASS** — no unnecessary recovery cycles |
| **6a. Temp delay (`0.36s`, `1.2s`)** | `(0.255, 0.762)` | `(0.0520, 0.1534)` | `1.355` | `(61, 17)` | `W=0, C=1 -> NORMAL` | `SH=1, VF=0, OK=1 -> NORMAL` | **PASS** — detects delay, recovers when fresh |
| **6b. Persistent delay (`0.36s`)** | `(0.255, 0.762)` | `(0.0671, 0.1536)` | `1.175` | `(251, 17)` | `W=0, C=1 -> CRITICAL` | `SH=1, VF=0, OK=0 -> SAFE_HOLD` | **PASS** — cycling eliminated (`SH=1, OK=0`) |
| **6c. Out-of-order (`50%` lag)** | `(0.121, 0.172)` | `(0.0294, 0.0254)` | `1.355` | `(0, 30)` | `W=0, C=1 -> NORMAL` | `SH=1, VF=0, OK=1 -> NORMAL` | **PASS** — reordering detected & recovered |
| **7. Repeated dist (`+48/-48 Nm`)** | `(0.456, 0.037)` | `(0.1789, 0.0073)` | `1.480` | `(0, 0)` | `W=5, C=3 -> NORMAL` | `SH=1, VF=1, OK=1 -> NORMAL` | **PASS** — validation aborted (`VF=1`), recovered after |

---

## 4. Before vs. After Comparison of Previously Identified Weaknesses

| Weakness from Initial Report | Before Hardening | After Hardening |
| :--- | :--- | :--- |
| **Persistent observation delay (`6b`)** | Cycled `SAFE_HOLD -> NORMAL` `3x` (`SH=3, OK=3`) on stale stationary readings | Stays latched in `SAFE_HOLD` (`SH=1, OK=0`, `251` stale samples flagged) |
| **Zero-mean sensor noise (`5c`)** | Triggered unnecessary `SAFE_HOLD` (`SH=1, OK=1`) | Suppressed via signed window filter (`SH=0, OK=0 -> NORMAL`) |
| **Baseline shoulder tracking lag (`1`)** | `peak=0.188 rad`, `rms=0.1146 rad` (`1.3x` below `0.25` threshold) | `peak=0.038 rad`, `rms=0.0084 rad` (`3.1x` below tightened `0.12` threshold) |
| **Moderate disturbance visibility (`2c`)** | `+16 Nm` (`~0.132 rad`) hid below `0.25 rad` | Detected cleanly as `WARNING` without false alarms |

---

## 5. Remaining Considerations & Recommendations

1. **Feedforward Uses Exact Model `qfrc_bias`:** In simulation, `SineWaveController` reads `model` actuator gains and `data.qfrc_bias`. Before future hardware milestones, replace direct `MjModel`/`MjData` gain/bias lookups with a parameterized analytical dynamics model and explicit torque-constant calibration.
2. **Timestamp Spoofing vs. Clock Drift:** Current freshness validation trusts monotonic simulation/sensor timestamps; future real-time middleware should also check wall-clock jitter and sequence gaps.
3. **Recovery Retry Budget:** `RecoveryManager` now blocks completion during persistent faults and logs all validation failures, though a future milestone could add a configurable max-retry lockout requiring explicit operator reset after repeated faults within a short window.
