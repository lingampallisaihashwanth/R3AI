# R3AI Technical Research Report (Milestones 1–12)

> **Research & Simulation Disclaimer:** All results in this report were obtained exclusively inside MuJoCo simulation (`mujoco>=4.2.0`). No physical robot hardware was connected, and no real-world functional safety certification is claimed.

## 1. Executive Abstract

R3AI investigates a layered supervisory control and fault-containment architecture for a simulated 2-DOF planar robotic arm (`shoulder`, `elbow`) operating at `500 Hz` physics and `50 Hz` monitoring/supervision. Across twelve milestones, we progressed from physics modeling and trajectory control to sliding-window divergence detection, bounded `SAFE_HOLD` stability validation, persistent JSONL trace capture, LeRobot/PyTorch behavioral cloning (`BC v3-C`), 6-dimension generalization sweeps, sim-to-real readiness auditing, and safety state-machine hardening (`FAULT_LATCHED` with precondition-gated explicit resets).

In the Milestone 12 end-to-end demonstration, a single `8.0 s` continuous MuJoCo run cleanly exercises nominal tracking, a `48 Nm` shoulder disturbance with `SAFE_HOLD -> VALIDATING -> NORMAL` auto-recovery, a subsequent `34 Nm` elbow disturbance escalating to `FAULT_LATCHED`, rejection of a premature reset during active critical fault, acceptance of a post-stabilization explicit reset returning smoothly to `NORMAL`, and zero controller override violations across all `4,000` physics steps (`401` synchronized 50 Hz frames).

## 2. Architecture & Design Highlights

- **Plant (`r3ai/robot.py`)**: 2-DOF vertical arm (`0.35 m` upper arm, `0.30 m` forearm, `implicitfast`, `0.002 s` step, symmetric `+/-2.25 rad` joint/ctrl limits, `[-60, 60] Nm` shoulder & `[-40, 40] Nm` elbow servos).
- **Nominal Controller (`r3ai/controller.py`)**: Analytical `SineWaveController` + inverse-dynamics velocity/gravity feedforward and cosine recovery re-entry blending.
- **Divergence Monitor (`supervisor/divergence_monitor.py`)**: `50 Hz` tracking-error monitor with 5-sample moving average, 5-sample hysteresis (`0.12 rad` WARNING, `0.32 rad` CRITICAL), and timestamp freshness/out-of-order rejection (`max_observation_age_s = 0.15 s`).
- **Hardened Recovery Supervisor (`supervisor/recovery_manager.py`)**: Single-writer lock (`is_holding`), slew-rate-limited position hold (`0.05 rad/step`) inside `[lo + 0.05, hi - 0.05] rad`, multi-condition stability validation, `FAULT_LATCHED` fault memory (`latch_critical_faults` / `max_critical_before_latch`), and `request_reset()` gating against stale, faulted, or unstable states.
- **Synchronized Trace Pipeline (`r3ai/trace_recorder.py`)**: Pre-`mj_step` `s(t)/a(t)` snapshotting with zero off-by-one alignment skew and automatic disturbance episode classification (`disturbance_multi`, `disturbance_<joint>_<severity>`).
- **Frozen Reference Policy (`artifacts/bc_v3/v3_c/`)**: Residual-anchor 11-D 4-frame MLP preserved untouched (`SHA-256: bd13d2ae378f0854dfc14de13aa7d13ed22e7b8cbb0248729e8ac654920fa8fd`).

## 3. Milestone 12 End-to-End Demonstration Telemetry

| Phase | Window | Peak Sh / El (rad) | RMS Err (rad) | Transitions Observed |
|---|---|---|---:|---|
| `1. Normal Tracking` | `0.00–1.20s` | `0.0409 / 0.0268` | `0.01144` | `NORMAL` — Clean sinusoidal tracking before faults |
| `2. Shoulder Fault & SAFE_HOLD` | `1.20–3.60s` | `0.3942 / 0.0302` | `0.07785` | `NORMAL, SAFE_HOLD, VALIDATING, NORMAL` — Shoulder disturbance -> SAFE_HOLD -> VALIDATING -> NORMAL |
| `3. Elbow Fault & FAULT_LATCHED` | `3.60–4.18s` | `0.0612 / 0.4440` | `0.27485` | `NORMAL, FAULT_LATCHED` — Elbow disturbance escalates into FAULT_LATCHED |
| `4. Unsafe Reset Rejection` | `4.18–6.18s` | `0.0810 / 0.4383` | `0.16836` | `FAULT_LATCHED` — Premature reset rejected; held boundedly in FAULT_LATCHED |
| `5. Explicit Reset -> NORMAL` | `6.18–8.00s` | `0.0562 / 0.0121` | `0.00648` | `FAULT_LATCHED, NORMAL` — Valid explicit reset accepted; resumed blended NORMAL tracking |

## 4. Cross-Milestone Empirical Benchmarks (Verified Artifacts)

| Milestone / Benchmark | Scope | Observed Outcome | Key Metric |
|---|---:|---|---|
| **Milestone 8 (Recovery Evaluator)** | `2` | 2/2 recovered (100.0%) | mean Hold->Normal=1.58s, RMS=0.05462 rad |
| **Milestone 9 (Robustness Sweep)** | `24` | 16/16 critical recovered (8 warn-only) | bounds_ok=True, mislabeled=0 |
| **Milestone 10 (Generalization)** | `26` | 26/26 expectations met, false_alarms=0 | stale_frames=307, bounds_ok=True |
| **Milestone 11 (Sim-to-Real Readiness)** | `8` | CONDITIONAL_HIL_STAGING_ONLY (score 2.86/5.0) | risks={'CRITICAL': 1, 'HIGH': 6, 'MEDIUM': 2, 'LOW': 1}, bounds_ok=True |
| **Milestone 11.5 (Safety Hardening)** | `8` | latches=7, resets_rej/acc=3/5 | overrides=0, bounds_ok=True |
| **FAULT_LATCHED Reset Validation** | `4` | 4/4 criteria passed | resets_rej/acc=8/1 |

## 5. Known Limitations & Sim-to-Real Boundaries

1. **No Physical Hardware or Safety Certification**: All safety containment (`SAFE_HOLD`, `FAULT_LATCHED`, STO modeling) has been verified in MuJoCo physics only; physical deployment requires hardwired dual-channel Safe Torque Off (STO), drive-side heartbeats (`< 25 ms`), and IEC/ISO functional safety sign-off.
2. **Non-Real-Time Python Host & MuJoCo Coupling**: Current simulation runs in CPython (`time.sleep` pacing) and couples feedforward dynamics to `MjData.qfrc_bias`; hardware requires `ros2_control` `PREEMPT_RT` execution and identified rigid-body inverse dynamics.
3. **Position-Setpoint Hold Model**: `SAFE_HOLD`/`FAULT_LATCHED` commands bounded servo positions rather than independent motor current/thermal (`I^2*t`) limits or velocity clamps.
4. **Transient Impulse Filtering**: Short `0.15 s` high-torque pulses cross `0.32 rad` instantaneously without meeting the `5`-sample (`0.10 s`) filtered CRITICAL persistence window, yielding `WARNING` recovery rather than `SAFE_HOLD`.
5. **BC v3-C Simulation Scope**: Frozen `BC v3-C` was trained strictly on clean 500 Hz MuJoCo trajectories + nominal DAgger and remains feature-gated (`--bc-v3-control`) under strict supervisor priority.
