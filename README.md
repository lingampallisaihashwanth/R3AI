# R3AI — Resilient Robotic Recovery & Safe AI Supervision

> **Simulation-Only Research Platform:** All physics, behavioral cloning, supervision, fault-injection, and recovery experiments in this repository run exclusively inside **MuJoCo** simulation (`mujoco>=4.2.0`). No physical robot hardware has been connected, and no real-world functional safety certification is claimed.

R3AI is a layered supervisory control and fault-containment testbed for a simulated 2-DOF planar robotic arm (`shoulder`, `elbow`) running at `500 Hz` physics with deterministic `50 Hz` monitoring, divergence detection, bounded `SAFE_HOLD` containment, latched `FAULT_LATCHED` protection with precondition-gated explicit resets, synchronized trace capture, and supervised behavioral cloning (`BC v3-C`).

---

## Problem Statement & Research Objectives

Learning-based and classical robot controllers can experience abrupt tracking divergence under external torques, out-of-distribution trajectories, sensor noise, packet delays, or communication blackouts. Without an independent supervisory layer, normal trajectory controllers may continue issuing aggressive commands or resume unsafe motion prematurely after a transient fault clears.

**Core Objectives:**
1. **Physics-Driven 2-DOF Testbed:** Model an articulated `shoulder` + `elbow` arm in MuJoCo (`MjSpec`, `0.002 s` timestep) with analytical PD + gravity/velocity feedforward trajectory control.
2. **Real-Time Divergence Monitoring:** Detect sustained tracking deviations (`WARNING`, `CRITICAL`) and timestamp freshness faults (`STALE`, `OUT_OF_ORDER`) while suppressing transient single-sample noise false alarms.
3. **Hardened Safe Containment & Latched Fault Recovery:** Guarantee single-writer actuator authority during `SAFE_HOLD`, `VALIDATING`, and `FAULT_LATCHED`, rejecting unsafe/stale resets until stability conditions hold cleanly.
4. **Synchronized Imitation Learning Pipeline:** Record pre-`mj_step` `(s_t, a_t)` traces at `50 Hz`, convert cleanly to local `LeRobotDataset v3.0`, and supervise a frozen 11-D Residual-Anchor BC policy (`BC v3-C`) behind strict OOD, slew, latency, and supervisor fallback gates.
5. **Rigorous Evaluation & Sim-to-Real Gap Analysis:** Audit recovery latency, robustness, generalization, reset preconditions, and physical readiness honestly using reproducible JSON/CSV/Markdown artifacts.

---

## Interactive Simulation Preview

![MuJoCo 2-DOF Arm Simulation Window](screenshot.png)

*MuJoCo interactive simulation window showing the 2-DOF robotic arm (`shoulder` and `elbow` hinge joints, end-effector marker), live joint telemetry, and servo control targets.*

---

## Architecture & Safety State Machine

R3AI enforces strict single-writer actuator authority at every `500 Hz` physics step (`RecoveryManager > SupervisedBCV3Controller > SineWaveController`) and evaluates supervision at `50 Hz`:

```mermaid
flowchart LR
    CTRL["SineWaveController (500 Hz Reference + FF)"] --> MUX["Single-Writer Actuator Mux"]
    BC["SupervisedBCV3Controller (Optional, Feature-Gated)"] -->|"NORMAL Only + Warmup/OOD/Slew/Latency Gates"| MUX
    REC["RecoveryManager (SAFE_HOLD / VALIDATING / FAULT_LATCHED)"] -->|"Highest Priority (is_holding)"| MUX
    MUX -->|"ctrl (clamped +/-2.25 rad)"| SIM["MuJoCo Arm Physics (500 Hz)"]
    DIST["Controlled Disturbances (Shoulder / Elbow)"] -->|"qfrc_applied"| SIM
    SIM -->|"Pre-mj_step State + Action"| TRACE["TraceRecorder (50 Hz JSONL + Meta)"]
    SIM -->|"50 Hz Telemetry (q, qd, obs_ts)"| DIV["DivergenceMonitor (NORMAL / WARNING / CRITICAL)"]
    DIV -->|"Events + Freshness + DivergenceState"| REC
    OP["Operator / Test Reset Event"] -->|"Explicit Reset (request_reset)"| REC
    SIM -.->|"Read-Only 10 Hz Snapshots"| DASH["LiveDashboardServer (--dashboard)"]
```

### Disturbance Detection, `SAFE_HOLD`, `FAULT_LATCHED`, and Explicit Reset

- **Divergence Detection (`supervisor/divergence_monitor.py`)**:
  - Compares commanded vs. actual joint angles on a `50 Hz` monitor cadence using a `5`-sample moving-average filter (`error_filter_window=5`) and `5`-sample persistence hysteresis (`consecutive_warning_samples=5`, `consecutive_critical_samples=5`).
  - Default thresholds: `warning_threshold_rad = 0.12 rad`, `critical_threshold_rad = 0.32 rad`, `max_observation_age_s = 0.15 s`.
  - Rejects stale (`age > 0.15 s`), future-skewed, or out-of-order (`obs_ts < last_obs_ts`) sensor timestamps and escalates persistent freshness faults to `CRITICAL`.
- **`SAFE_HOLD` & `VALIDATING` (`supervisor/recovery_manager.py`)**:
  - On `CRITICAL` divergence, `RecoveryManager` takes exclusive control (`is_holding = True`), latches hold targets inside symmetric joint/ctrl safety margins (`±2.25 rad` with `0.05 rad` margin), and issues slew-limited hold commands (`max_command_step_rad = 0.05 rad/step`).
  - Automatic recovery requires `min_hold_duration_s = 0.50 s` plus `required_stable_samples = 20` consecutive checks verifying finite state, joint limits, `|hold_err| <= 0.12 rad`, joint speed `<= 0.15 rad/s`, `divergence_state == NORMAL`, and fresh timestamps.
- **`FAULT_LATCHED` & Explicit Reset Preconditions**:
  - When `latch_critical_faults=True` (`--latch-faults`), repeated faults hit `max_critical_before_latch` / `max_validation_failures_before_latch`, or `latch_fault()` is invoked, `RecoveryManager` locks into `RecoveryState.FAULT_LATCHED` (`is_latched = True`, `is_holding = True`).
  - `FAULT_LATCHED` **never clears automatically**, even if joints settle and divergence returns to `NORMAL`, and normal controllers (`SineWaveController` / BC policies) cannot write `data.ctrl` while holding.
  - Leaving `FAULT_LATCHED` requires an explicit reset (`request_reset()` or `update(..., reset_requested=True)`), which is **rejected (`RESET_REJECTED`)** if sensor observations are stale/out-of-order/missing, `CRITICAL`/non-`NORMAL` divergence persists, or joint limits, hold error, velocity (`> 0.15 rad/s`), or hold duration checks fail. Once clean & settled, accepted resets restore `NORMAL` (or enter `VALIDATING` until `required_stable_samples` complete).

See [artifacts/final_demonstration/ARCHITECTURE.md](artifacts/final_demonstration/ARCHITECTURE.md) for the full Mermaid state diagram.

---

## Installation & Windows Setup

Tested on Windows 11 with Python `3.11.9` (`mujoco 4.2.0`, `numpy 2.4.6`, `pytest 9.2.0`).

### 1. Core Simulation & Supervision Environment (`.venv`)
From inside the repository root (`R3AI/`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e . pytest
```

Dependencies declared in [pyproject.toml](pyproject.toml): `mujoco>=4.2.0`, `numpy>=2.0.0`.

### 2. Optional Isolated Dataset & PyTorch BC Environment (`.venv-lerobot`)
Only needed for `LeRobotDataset` conversion (`r3ai/lerobot_converter.py`) and local PyTorch training/evaluation scripts (`train_bc*.py`, `evaluate_bc*.py`):

```powershell
py -3.12 -m venv .venv-lerobot
.\.venv-lerobot\Scripts\python.exe -m pip install --upgrade pip
.\.venv-lerobot\Scripts\pip.exe install "lerobot[dataset]==0.7.1" torch pytest
```

*(Note: Hardware/camera extras are intentionally excluded, and training/evaluation run strictly locally with external experiment uploads disabled.)*

---

## Commands to Run MuJoCo Simulations & Evaluations

All commands below assume working directory `R3AI/`:

```powershell
# 1. Interactive MuJoCo viewer with nominal SineWaveController + monitoring
.\.venv\Scripts\python.exe main.py

# 2. Interactive critical shoulder disturbance -> SAFE_HOLD -> VALIDATING -> NORMAL
.\.venv\Scripts\python.exe main.py --disturbance --disturbance-preset large --duration 5.5

# 3. Interactive disturbance with FAULT_LATCHED enabled (locks hold until explicit reset)
.\.venv\Scripts\python.exe main.py --disturbance --disturbance-preset large --latch-faults --duration 6.0

# 4. Frozen 11-D Residual-Anchor BC v3-C policy in interactive MuJoCo viewer (supervised)
.\.venv\Scripts\python.exe main.py --bc-v3-control

# 5. Live BC v3-C + strictly read-only 10 Hz dark control-room dashboard (http://127.0.0.1:8765)
.\.venv\Scripts\python.exe main.py --bc-v3-control --dashboard --duration 60

# 6. Headless disturbance rollout with divergence, recovery logs, and 50 Hz JSONL recording
.\.venv\Scripts\python.exe main.py --headless --fast --duration 5.5 --disturbance --divergence-log divergence.log --recovery-log recovery.log --record-trace

# 7. Show all CLI options
.\.venv\Scripts\python.exe main.py --help
```

### Verification & Research Benchmark Runners

```powershell
# Milestone 8: Read-only automated recovery evaluator (writes artifacts/recovery_evaluation/)
.\.venv\Scripts\python.exe evaluate_recovery.py --traces-dir traces_live --output-dir artifacts/recovery_evaluation

# Milestone 9: 24-scenario controlled disturbance robustness sweep (writes artifacts/robustness_evaluation/)
.\.venv\Scripts\python.exe run_robustness_evaluation.py

# Milestone 10: 26-scenario 6-dimension generalization sweep (writes artifacts/generalization_evaluation/)
.\.venv\Scripts\python.exe run_generalization_evaluation.py

# Milestone 11: Sim-to-real readiness audit, stress tests & risk register (writes artifacts/sim_to_real_readiness/)
.\.venv\Scripts\python.exe run_sim_to_real_readiness.py

# Milestone 11.5 & Reset Validation: FAULT_LATCHED hardening + explicit-reset criteria
.\.venv\Scripts\python.exe run_safety_hardening_eval.py
.\.venv\Scripts\python.exe run_reset_validation.py

# Milestone 12: Reproducible 8.0s end-to-end research demonstration & reports (writes artifacts/final_demonstration/)
.\.venv\Scripts\python.exe run_final_demo.py
```

---

## Verified Experiment Results (Milestones 7–12)

All metrics below are taken directly from recorded simulation outputs and saved JSON/Markdown reports in this repository:

| Milestone | Experiment Scope | Verified Key Results | Technical Report |
|---|---|---|---|
| **M7 — Demo Generation** | `45` training (`10,159` frames) + `8` held-out eval (`1,908` frames) at `50 Hz` | `100%` pre-`mj_step` sync, `0` integrity errors, corrective cosine blending verified (`<= 0.022 rad` error) | [DEMONSTRATION_GENERATION_REPORT.md](DEMONSTRATION_GENERATION_REPORT.md) |
| **M8 (IL) — LeRobot Conversion** | `traces/` → local `LeRobotDataset v3.0` (`.venv-lerobot`, `lerobot 0.7.1`) | `45` episodes, `10,159` frames validated (`max diff < 1e-6`), eval split isolated | [LEROBOT_CONVERSION_REPORT.md](LEROBOT_CONVERSION_REPORT.md) |
| **M9B–M10G — Supervised BC v3-C** | Frozen 11-D Residual-Anchor MLP (`60` independent qualification runs, `336.5 s`) | `100%` post-warmup uptime on `45` disturbance-free runs (`0` fallbacks, `9.17 mm` EE MAE, `0.01042 rad` MAE); `8/8` `SAFE_HOLD` recoveries | [BC_V3_QUALIFICATION_REPORT.md](BC_V3_QUALIFICATION_REPORT.md) |
| **M11A–M11B — Multi-Task & Envelope** | `25` 5-family runs + `74` sweep runs for frozen `BC v3-C` | `100%` uptime & `0.00619 rad` MAE across 5 families; `56/74` clean-supported, `9/74` high-lag, `9/74` safety-gated | [BC_V3_OPERATING_ENVELOPE_REPORT.md](BC_V3_OPERATING_ENVELOPE_REPORT.md) |
| **M12A — Live Dashboard** | Read-only `10 Hz` HTTP control-room UI + viewer | Thread-safe `RLock` snapshots, `0` control interference, clean teardown | [R3AI_DASHBOARD_REPORT.md](R3AI_DASHBOARD_REPORT.md) |
| **M8 (Recovery) — Live Trace Audit** | Automated read-only audit of `traces_live/` | `2/2` (`100%`) recovered (`0.18 s` WARN, `0.28 s` CRIT, `1.58 s` Hold→Normal, `0.05462 rad` RMS); flagged `DISTURBANCE_MISLABELED_NOMINAL` | [recovery_report.md](artifacts/recovery_evaluation/recovery_report.md) |
| **M9 — Robustness Sweep** | `24` controlled scenarios (shoulder `20/48 Nm`, elbow `14/34 Nm`, varied durations/starts/seeds) | `16/16` (`100%`) critical runs recovered; `6` small + `2` `0.15 s` impulses stayed `WARNING`-only; `0` mislabeled nominal; bounds OK (`<= 2.25 rad`) | [robustness_report.md](artifacts/robustness_evaluation/robustness_report.md) |
| **M10 — Generalization Suite** | `26` scenarios across initial poses, amp/freq, speeds (`<= 4.0 rad/s`), dual-joint torques, stale/OOO sensors, timings | `26/26` safety expectations met; `0` false-alarm episodes; persistent `240 ms` stale held safely in `SAFE_HOLD` (`0` false completion) | [generalization_report.md](artifacts/generalization_evaluation/generalization_report.md) |
| **M11 — Sim-to-Real Readiness** | 7-pillar codebase audit + `8` comm/sensor fault stress runs | Score `2.86 / 5.0` (`CONDITIONAL_HIL_STAGING_ONLY`); `10` tracked risks (`1` CRITICAL, `6` HIGH); phased ROS 2 roadmap | [sim_to_real_readiness_report.md](artifacts/sim_to_real_readiness/sim_to_real_readiness_report.md) |
| **M11.5 & Reset Validation** | `8` safety hardening + `4` MuJoCo reset-criteria checks | `8/8` unsafe resets rejected (critical, stale/frozen/OOO, overspeed, out-of-bounds); `0` ctrl/BC overrides; clean `FAULT_LATCHED -> NORMAL` reset | [reset_validation_report.md](artifacts/reset_validation/reset_validation_report.md) |
| **M12 — Final E2E Demonstration** | Single `8.0 s` (`401`-frame) run combining shoulder `SAFE_HOLD` + elbow `FAULT_LATCHED` + resets | Sequence `NORMAL -> SAFE_HOLD -> VALIDATING -> NORMAL -> FAULT_LATCHED -> NORMAL`; `0` override writes; `bounds_respected=true` | [FINAL_RESEARCH_REPORT.md](artifacts/final_demonstration/FINAL_RESEARCH_REPORT.md) |

---

## Known Limitations & Scope Boundaries

1. **Simulation-Only Validation (No Physical Robot / No Certification):** All verification uses MuJoCo rigid-body physics. Nothing in this repository certifies physical human-robot safety or functional safety compliance (e.g., ISO 13849 / IEC 61508).
2. **Hardware Safety Hardware Required Before Actuation:** Real deployment requires a hardwired dual-channel **Emergency Stop / Safe Torque Off (STO)** relay, drive-side communication heartbeat watchdogs (`< 25 ms`), mechanical brakes/stops, and joint velocity/current (`I²t`) limits.
3. **Host Timing & MuJoCo Coupling:** Control runs in CPython (`time.sleep` pacing in viewer mode) without `PREEMPT_RT` guarantees, and `SineWaveController` reads `MjData.qfrc_bias` directly rather than an external rigid-body inverse-dynamics model and `ros2_control` transport.
4. **Transient Impulse Filtering Tradeoff:** Brief `0.15 s` high-torque pulses cross `0.32 rad` instantaneously without sustaining `5` filtered consecutive samples (`0.10 s`), clearing via `WARNING` without entering `SAFE_HOLD`.
5. **AI Policy Domain Constraints:** Frozen `BC v3-C` (`artifacts/bc_v3/v3_c/`) was trained solely on clean simulated trajectories and remains feature-gated (`--bc-v3-control`) behind mandatory OOD (`|z| <= 4.0`), slew (`0.25 rad`), latency (`5.0 ms`), and supervisor fallback checks.

---

## Repository Structure

```text
R3AI/
├── r3ai/                          # Robot MjSpec, controllers, disturbances, faults, recorder, BC v3-C & evaluators
├── supervisor/                    # DivergenceMonitor (NORMAL/WARNING/CRITICAL) & hardened RecoveryManager (SAFE_HOLD/FAULT_LATCHED)
├── tests/                         # Automated pytest suite (simulation, safety, ML/BC, robustness, generalization, reset & E2E)
├── artifacts/
│   ├── bc_v3/v3_c/                # Frozen 11-D Residual-Anchor BC v3-C checkpoint & normalization stats
│   ├── recovery_evaluation/       # Milestone 8 recovery evaluator outputs
│   ├── robustness_evaluation/     # Milestone 9 (24-scenario sweep reports)
│   ├── generalization_evaluation/ # Milestone 10 (26-scenario generalization reports)
│   ├── sim_to_real_readiness/     # Milestone 11 (readiness report, risk_register.csv, integration_roadmap.md)
│   ├── safety_hardening/          # Milestone 11.5 (latched state evaluation reports)
│   ├── reset_validation/          # FAULT_LATCHED explicit-reset verification reports
│   └── final_demonstration/       # Milestone 12 (ARCHITECTURE.md, EXPERIMENT_SUMMARY.md, FINAL_RESEARCH_REPORT.md, traces/)
├── main.py                        # Interactive/headless MuJoCo CLI (--bc-v3-control, --dashboard, --latch-faults)
├── evaluate_recovery.py           # Recovery evaluation CLI
├── run_robustness_evaluation.py   # Milestone 9 CLI
├── run_generalization_evaluation.py # Milestone 10 CLI
├── run_sim_to_real_readiness.py   # Milestone 11 CLI
├── run_safety_hardening_eval.py   # Milestone 11.5 CLI
├── run_reset_validation.py        # Explicit-reset verification CLI
├── run_final_demo.py              # Milestone 12 end-to-end demonstration CLI
├── screenshot.png                 # MuJoCo interactive arm simulation screenshot
└── pyproject.toml                 # Core package configuration
```

---

## Running Tests

```powershell
# Complete core & verification pytest suite (`.venv`)
.\.venv\Scripts\pytest.exe -v

# Final demonstration & safety state-machine suites
.\.venv\Scripts\pytest.exe -v tests\test_safety_hardening.py tests\test_reset_validation.py tests\test_final_demo.py
```

---

## Additional Milestone Technical Reports

- Early Milestones & Reliability: [RELIABILITY_REPORT.md](RELIABILITY_REPORT.md) | [TRACE_RECORDER_REPORT.md](TRACE_RECORDER_REPORT.md) | [DATASET_QUALITY_REPORT.md](DATASET_QUALITY_REPORT.md)
- LeRobot & BC Evolution: [LEROBOT_INTEGRATION_PLAN.md](LEROBOT_INTEGRATION_PLAN.md) | [POLICY_TRAINING_PREFLIGHT.md](POLICY_TRAINING_PREFLIGHT.md) | [BC_TRAINING_REPORT.md](BC_TRAINING_REPORT.md) | [BC_SHADOW_EVALUATION_REPORT.md](BC_SHADOW_EVALUATION_REPORT.md) | [BC_CLOSED_LOOP_READINESS_REPORT.md](BC_CLOSED_LOOP_READINESS_REPORT.md) | [BC_CLOSED_LOOP_REPORT.md](BC_CLOSED_LOOP_REPORT.md)
- DAgger & Stability Studies: [BC_DAGGER_DATASET_REPORT.md](BC_DAGGER_DATASET_REPORT.md) | [BC_DAGGER_TRAINING_REPORT.md](BC_DAGGER_TRAINING_REPORT.md) | [BC_DAGGER_ROBUSTNESS_REPORT.md](BC_DAGGER_ROBUSTNESS_REPORT.md) | [BC_POLICY_STABILITY_REPORT.md](BC_POLICY_STABILITY_REPORT.md) | [BC_V3_EXPERIMENT_REPORT.md](BC_V3_EXPERIMENT_REPORT.md) | [BC_MULTI_TASK_GENERALIZATION_REPORT.md](BC_MULTI_TASK_GENERALIZATION_REPORT.md)
- Integration Roadmap: [artifacts/sim_to_real_readiness/integration_roadmap.md](artifacts/sim_to_real_readiness/integration_roadmap.md)
