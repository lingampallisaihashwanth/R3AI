# R3AI Milestone 11.5: Safety State-Machine Hardening Report

> **Scope & Disclaimer:** Simulation-only verification of hardened `RecoveryManager` (`FAULT_LATCHED`, explicit reset gating, and anti-override authority). No physical hardware connected; does not claim real-world safety certification.

## 1. Hardening Summary

- **Scenarios Executed**: `8`
- **Total `FAULT_LATCHED` Entries**: `7`
- **Explicit Reset Requests**: `8` (`3` rejected while faulted/stale, `5` accepted when clean & settled)
- **Anti-Override Violations (`ctrl`/`BC` writes while holding/latched)**: `0`
- **Joint & Actuator Bounds Respected Across All Scenarios**: `True` (`<= +/-2.25 rad`)

## 2. State-Machine Design Changes

- **Latched Fault State (`RecoveryState.FAULT_LATCHED`)**: Critical faults (when `latch_critical_faults=True`), repeated criticals (`max_critical_before_latch`), repeated validation aborts (`max_validation_failures_before_latch`), or `latch_fault(...)` transition into `FAULT_LATCHED` and maintain `is_holding == True`.
- **No Auto-Resume Out of `FAULT_LATCHED`**: Even if physical joints settle and divergence returns to `NORMAL`, `_step_recovery_state` never leaves `FAULT_LATCHED` automatically.
- **Precondition-Gated Explicit Reset (`request_reset` / `reset_requested=True`)**: Rejects reset (`RESET_REJECTED`) whenever observations are stale (`> max_observation_age_s`), out-of-order, missing, non-finite, divergence fault remains (`!= NORMAL` or `CRITICAL`), joint speed/hold-error/limits fail, or hold duration has not elapsed. Once clean & settled (`>= required_stable_samples`), accepts (`EXPLICIT_RESET` -> `NORMAL`, or `VALIDATING` if remaining stability samples are needed).
- **Single-Writer Lockout**: `SimulationConfig` / `_step_and_monitor` routes actuator writes exclusively through `RecoveryManager.apply_hold_commands` whenever `is_holding` is `True`, blocking both `SineWaveController` and supervised BC policies.

## 3. Scenario Results

| Scenario | Latch Cfg | Hold / Latch Entries | First Latch | Resets (Req/Rej/Acc) | Final State | Stale/OOO | Peak Err (rad) | Ctrl/BC Override Writes | Bounds OK |
|---|---|---:|---:|---|---|---:|---:|---:|---|
| `sh01_auto_recovery_baseline` | `latch=False, rep=None` | `1 / 0` | N/A | `0 / 0 / 0` | **NORMAL** | `0` | `0.4557` | `0` | `True` |
| `sh02_latched_blocks_auto_recovery` | `latch=True, rep=None` | `1 / 1` | 1.26s | `0 / 0 / 0` | **FAULT_LATCHED** | `0` | `0.4557` | `0` | `True` |
| `sh03_explicit_reset_after_stabilization` | `latch=True, rep=None` | `1 / 1` | 1.26s | `1 / 0 / 1` | **NORMAL** | `0` | `0.4557` | `0` | `True` |
| `sh04_reset_rejected_while_critical` | `latch=True, rep=None` | `1 / 1` | 1.26s | `2 / 1 / 1` | **NORMAL** | `0` | `0.4558` | `0` | `True` |
| `sh05_comm_freeze_stale_reset_rejected` | `latch=True, rep=None` | `1 / 1` | 1.44s | `2 / 1 / 1` | **NORMAL** | `73` | `0.3813` | `0` | `True` |
| `sh06_stale_ooo_delay_latch_and_reset` | `latch=True, rep=None` | `1 / 1` | 1.30s | `2 / 1 / 1` | **NORMAL** | `62` | `0.3276` | `0` | `True` |
| `sh07_repeated_fault_escalates_to_latch` | `latch=False, rep=2` | `1 / 1` | 1.32s | `1 / 0 / 1` | **NORMAL** | `0` | `0.4817` | `0` | `True` |
| `sh08_normal_and_bc_v3_cannot_override_latch` | `latch=True, rep=None` | `1 / 1` | 1.48s | `0 / 0 / 0` | **FAULT_LATCHED** | `0` | `0.4469` | `0` | `True` |
