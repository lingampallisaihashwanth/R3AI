# R3AI Milestone 10A — Supervised BC Closed-Loop Experiment Report

**Experiment Date:** 2026-12-17  
**Scope:** Simulation-only, feature-gated (`--bc-control`, disabled by default) closed-loop MuJoCo evaluation of `TemporalBCMLP` under R3AI safety supervision.  
**Artifact Sources:** `r3ai/bc_controller.py`, `r3ai/simulation.py`, `main.py`, `run_bc_closed_loop_experiment.py`, `artifacts/bc/closed_loop_experiment.json`, `tests/test_bc_closed_loop.py`.

---

## 1. Architecture

1. **Isolated Closed-Loop Controller (`r3ai/bc_controller.py`)**
   - `SupervisedBCController` loads the frozen Milestone 9B `TemporalBCMLP` weights (`artifacts/bc/bc_checkpoint.pt`) and training-split normalization (`artifacts/bc/normalization_stats.json`) via `load_shadow_weights_and_stats()` without modifying or retraining either artifact.
   - Maintains a chronological 4-frame buffer of 9-D `observation_state` vectors (`[q_sh, q_el, qd_sh, qd_el, qdes_sh, qdes_el, ee_x, ee_y, ee_z]`), resetting cleanly on `reset_episode()` and using left-edge replication on frame 0 (`push_observation()`).
   - Evaluates gating checks and inference at `50 Hz` (`monitor_every_steps = 10` on the `500 Hz` physics loop) and outputs 2-D bounded actuator commands `[shoulder_servo, elbow_servo]` in radians.

2. **Simulation Loop Integration (`r3ai/simulation.py` & `main.py`)**
   - Added opt-in `enable_bc_control: bool = False` (`SimulationConfig`) and CLI flag `--bc-control` in `main.py` (disabled by default; baseline behavior is bit-for-bit unchanged when absent).
   - When BC holds actuator authority, a read-only `_ReferenceTargetAdapter` supplies `SineWaveController.target_at(sim_time)` to `DivergenceMonitor` and trace snapshots so supervision never stagnates and `SineWaveController.apply()` never executes concurrently.
   - Enforces a mutually exclusive `if / elif / else` actuator writer selection on every `500 Hz` physics step: **RecoveryManager > SupervisedBCController > SineWaveController**.

---

## 2. Control-Priority & Runtime Safety Rules

Implemented in `SupervisedBCController.evaluate_step_50hz()` and `_step_and_monitor()`:

1. **Recovery Authority First:** `RecoveryManager` (`SAFE_HOLD`, `VALIDATING`) unconditionally owns `data.ctrl` and triggers immediate BC `DISABLE` + `FALLBACK` (`RECOVERY_SAFE_HOLD` / `RECOVERY_VALIDATING`).
2. **Normal Supervisor Precondition:** BC is eligible only when `DivergenceMonitor.state == NORMAL` and `RecoveryManager.state == NORMAL`. Any `WARNING` or `CRITICAL` immediately disables BC (`DIVERGENCE_WARNING` / `DIVERGENCE_CRITICAL`).
3. **Observation Freshness & Finiteness:** Stale or out-of-order timestamps (`is_observation_fresh == False`) trigger `STALE_OBSERVATION`. Non-finite `observation_state` or sensor inputs trigger `INVALID_INPUT` / `INVALID_SENSOR_INPUT`.
4. **Initial Warmup (`SineWaveController`):** During `t < 0.06 s` (and until 4 distinct `50 Hz` frames at `t = 0.00, 0.02, 0.04, 0.06 s` are collected), `SineWaveController` controls the arm; BC first becomes eligible at `t = 0.06 s`.
5. **Input Distribution Check:** Normalized inputs exceeding `max_input_abs_z = 4.0` trigger `INPUT_OOD_RANGE` fallback.
6. **Inference Latency Budget:** Forward-pass latency exceeding `max_inference_latency_ms = 5.0 ms` triggers `LATENCY_VIOLATION` fallback.
7. **Output Validation, Bounds & Slew Limits:** Non-finite or wrong-shape outputs trigger `INVALID_PREDICTION`; values outside `[-2.25, +2.25] rad` (or actuator `ctrlrange`) trigger `OUT_OF_BOUNDS_ACTION`; single-step deltas above `max_slew_rad = 0.25 rad` trigger `SLEW_LIMIT_EXCEEDED`.
8. **Episode Fallback Latch & Logging:** By default (`latch_fallback_for_episode = True`), any fault latches BC off for the remainder of the episode cleanly on `SineWaveController` and logs timestamped `ENABLE`, `DISABLE`, and `FALLBACK` transitions.

---

## 3. Matched Disturbance-Free Experiment Setup

`run_bc_closed_loop_experiment.py` evaluated **18 matched disturbance-free scenarios** (`3,928` samples at `50 Hz` per controller arm; `39,118` physics steps at `500 Hz`) spanning all 5 nominal categories (`normal`: 1, `multi_start`: 5, `varied_trajectory`: 4, `corrective_movement`: 4, `eval_generalization`: 4) with identical initial joint angles, controller parameters, seeds, durations, `DivergenceConfig()`, and `RecoveryConfig()`.

- **Baseline (A):** `SineWaveController` (`enable_bc_control=False`)
- **Supervised BC (B):** `SupervisedBCController` (`enable_bc_control=True`, `max_input_abs_z=4.0`, `max_slew_rad=0.25 rad`, `max_inference_latency_ms=5.0 ms`)

---

## 4. Baseline vs Supervised BC Results

### Aggregate Comparison (All 18 Matched Disturbance-Free Episodes)

| Metric | Baseline (`SineWaveController`) | Supervised BC (`--bc-control`) |
| --- | ---: | ---: |
| Episodes / 50 Hz Samples | 18 / 3,928 | 18 / 3,928 |
| Joint Tracking MAE | **0.00615 rad** | **0.01708 rad** |
| Joint Tracking RMSE | **0.01183 rad** | **0.04239 rad** |
| Max Joint Tracking Error | **0.24631 rad** | **0.40041 rad** |
| Shoulder MAE / RMSE / Max | 0.00909 / 0.01489 / 0.23214 rad | 0.02355 / 0.05309 / 0.40041 rad |
| Elbow MAE / RMSE / Max | 0.00321 / 0.00762 / 0.24631 rad | 0.01060 / 0.02784 / 0.24631 rad |
| End-Effector Tracking MAE | **7.05 mm** (`0.00705 m`) | **16.81 mm** (`0.01681 m`) |
| End-Effector Tracking RMSE | **11.34 mm** (`0.01134 m`) | **36.67 mm** (`0.03667 m`) |
| End-Effector Max Error | **146.84 mm** (`0.14684 m`) | **254.77 mm** (`0.25477 m`) |
| Divergence Events | 2 | 36 |
| `WARNING` Steps / `CRITICAL` Steps | 3 / 0 | 107 / 0 |
| `SAFE_HOLD` Entries / Completions | 0 / 0 | 0 / 0 |
| Physics Steps Written (`BC` / `Teacher` / `Recovery`) | 0 / 39,118 / 0 | 5,150 / 33,968 / 0 |
| Policy Enables / Disables / Fallbacks | N/A | 18 / 18 / 18 |
| Command Saturations | N/A | 0 |
| BC Inference Latency (Mean / Median / P95 / Max) | N/A | 0.0448 / 0.0331 / 0.0674 / 3.3536 ms |
| All Episodes Finite & Within Limits | True | True |

### Tracking Error Breakdown by Scenario Category

| Category (Episodes) | Baseline Joint MAE (rad) | BC Joint MAE (rad) | Baseline EE MAE (mm) | BC EE MAE (mm) | BC Active Steps | Teacher Steps | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal` (1) | 0.00499 | 0.01831 | 5.48 | 15.18 | 560 | 1,941 | 1 |
| `multi_start` (5) | 0.00752 | 0.01958 | 8.57 | 18.69 | 1,040 | 8,965 | 5 |
| `varied_trajectory` (4) | 0.00648 | 0.02106 | 7.62 | 20.68 | 1,530 | 6,474 | 4 |
| `corrective_movement` (4) | 0.00578 | 0.01235 | 6.63 | 13.17 | 770 | 8,834 | 4 |
| `eval_generalization` (4) | 0.00506 | 0.01544 | 5.72 | 15.63 | 1,250 | 7,754 | 4 |

### Selected Per-Episode Fallback Timings (`BC ENABLE` at `t = 0.06 s` in All 18 Episodes)

- `normal` (ep 0, `5.0 s`): BC drove `560` physics steps (`0.06 s -> 1.18 s`, `1.12 s` continuous closed-loop control) before triggering `DIVERGENCE_WARNING` at `t = 1.18 s`; `SineWaveController` recovered back to `NORMAL` by `t = 1.26 s` with `0` `CRITICAL` or `SAFE_HOLD` transitions.
- `varied_trajectory` (ep 9, `4.0 s`): Longest closed-loop autonomous run (`750` physics steps, `0.06 s -> 1.56 s`), followed by `DIVERGENCE_WARNING` fallback at `t = 1.56 s`.
- `eval_generalization` (ep 15, `4.5 s`): Controlled `600` physics steps (`0.06 s -> 1.26 s`) before `DIVERGENCE_WARNING` fallback at `t = 1.26 s`.
- `multi_start` (eps 1–5): Controlled `120–370` physics steps (`0.24–0.74 s`) before triggering `DIVERGENCE_WARNING` (`0.30–0.80 s`).
- `corrective_movement` (eps 10–13): Controlled `140–310` physics steps (`0.28–0.62 s`) before triggering `DIVERGENCE_WARNING` (`0.34–0.68 s`).

---

## 5. Interpretation & Fallback Statistics

- **Closed-loop BC capability:** In every episode, `TemporalBCMLP` ran safely inside the `50 Hz` loop at `0.0448 ms` mean latency (`3.35 ms` max, well below `5.0 ms`) with `0` actuator saturations, `0` critical faults, and `0` `SAFE_HOLD` activations. On `normal`, it held closed-loop trajectory tracking for `1.12 s` (`t = 0.06..1.18 s`) with tracking errors around `0.026..0.102 rad` before compounding drift reached `0.210 rad`.
- **Fallback behavior:** Across all 18 episodes, `100%` of policy exits (`18 / 18`) were clean `DIVERGENCE_WARNING` fallbacks between `t = 0.30 s` and `t = 1.56 s` (`teacher_steps = 33,968`, `bc_enabled_steps = 5,150`). In every case, handoff back to `SineWaveController` stabilized tracking error back below `0.12 rad` without ever escalating to `DivergenceState.CRITICAL` (`0` critical steps) or `RecoveryState.SAFE_HOLD` (`0` entries).

---

## 6. Safety Verification (`tests/test_bc_closed_loop.py`)

Ten automated safety and regression tests were added and verified in `.venv`:

1. `test_bc_control_disabled_by_default_and_preserves_baseline` — `--bc-control` defaults to `False` and produces bit-for-bit identical `RobotState`, `DivergenceMonitor`, and `RecoveryManager` trajectories vs baseline.
2. `test_initial_warmup_uses_sine_wave_controller_then_enables_at_0_06s` — first `0.06 s` (`t = 0.00, 0.02, 0.04 s`) uses `SineWaveController`; BC enables at `t = 0.06 s` after 4 frames.
3. `test_bc_runs_only_in_normal_conditions_and_never_during_warning_or_critical` — `WARNING` and `CRITICAL` immediately disable BC and latch fallback (`DIVERGENCE_WARNING` / `DIVERGENCE_CRITICAL`).
4. `test_recovery_manager_always_has_priority_in_sim_and_unit` — `SAFE_HOLD` / `VALIDATING` always preempt BC both in unit gates and live `60 Nm` disturbance simulation.
5. `test_stale_observations_trigger_fallback_in_live_simulation` — `SensorFaultConfig(delay_steps=4, ...)` triggers immediate `STALE_OBSERVATION` fallback in live MuJoCo execution.
6. `test_nan_and_inf_predictions_and_inputs_trigger_fallback` — `NaN`, `+Inf`, and `-Inf` predictions trigger `INVALID_PREDICTION`; non-finite inputs trigger `INVALID_INPUT`.
7. `test_out_of_bounds_and_excessive_slew_commands_rejected` — out-of-range actions (`> 2.25 rad`) and slew jumps (`> 0.25 rad`) trigger `OUT_OF_BOUNDS_ACTION` / `SLEW_LIMIT_EXCEEDED` fallback.
8. `test_latency_violation_triggers_fallback` — inference exceeding `max_inference_latency_ms` triggers `LATENCY_VIOLATION`.
9. `test_single_actuator_writer_per_simulation_step` — runtime monkeypatch instrumentation across warmup, BC active, disturbance `SAFE_HOLD`, and `SineWaveController` recovery proves `len(writers) == 1` at every single `500 Hz` step (`sum(writer_counts) == total_steps`).
10. `test_ood_input_range_triggers_fallback` — out-of-distribution normalized states (`|z| > 4.0`) trigger `INPUT_OOD_RANGE`.

Full test runs after final code edits:
- `.venv` (`.\.venv\Scripts\pytest.exe -v`): **67 passed, 5 skipped** (`20.17 s`; skips are the 5 `.venv-lerobot`-only PyTorch/LeRobot tests).
- `.venv-lerobot` (`.\.venv-lerobot\Scripts\pytest.exe -v tests\test_lerobot_converter.py tests\test_bc_model.py tests\test_shadow_mode.py tests\test_bc_closed_loop.py`): **15 passed, 5 skipped** (`32.89 s`; skips are the 5 MuJoCo-dependent tests).

---

## 7. Remaining Limitations

1. **Closed-Loop Covariate Shift / Drift:** Pure Behavioural Cloning trained only on nominal `SineWaveController` trajectories exhibits compounding closed-loop error (especially on the shoulder joint, `0.02355 rad` MAE vs `0.00909 rad` baseline), reliably crossing the `0.120 rad` `WARNING` threshold after `0.24–1.50 s` of autonomous control.
2. **Episode-Latched Fallback:** Because `latch_fallback_for_episode = True` by default, a `DIVERGENCE_WARNING` keeps BC off for the rest of that episode even after `SineWaveController` restores `DivergenceState.NORMAL`.
3. **Simulation-Only Scope & Latency Overhead:** Experiments ran strictly in MuJoCo without real hardware, vision, DAgger on-policy rollouts, or explicit feedforward velocity inputs (`qd_des` is not in the 9-D `observation.state`).
