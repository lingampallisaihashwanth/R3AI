# R3AI Milestone 12: End-to-End Final Demonstration Summary

- **Episode Duration / Physics / Recording**: `8.00 s` (`500 Hz` physics, `50 Hz` trace, `401` frames)
- **Metadata Auto-Classification**: `disturbance_multi` (`0` nominal mislabel)
- **Divergence States Exercised**: `NORMAL -> WARNING -> CRITICAL -> WARNING -> NORMAL -> WARNING -> CRITICAL -> NORMAL` (`7` events)
- **Recovery States Exercised**: `NORMAL -> SAFE_HOLD -> VALIDATING -> NORMAL -> FAULT_LATCHED -> NORMAL` (`6` events)
- **Resets**: `2` requested (`1` rejected while faulted, `1` accepted cleanly)
- **Single-Writer Lockout**: `0` controller override writes during holding/latched phases (`1640` RecoveryManager hold writes)
- **Safety Bounds Respected**: `True` (`max |q| = 1.349608 rad`, `max |ctrl| = 1.349019 rad <= 2.25 rad`)

## Phase-by-Phase Measured Telemetry

| Phase | Window | Frames | Peak Sh / El Err (rad) | RMS Err (rad) | Divergence States | Recovery States | Key Outcome |
|---|---|---:|---|---:|---|---|---|
| `1. Normal Tracking` | `0.00–1.20s` | `60` | `0.0409 / 0.0268` | `0.01144` | `NORMAL` | `NORMAL` | Clean sinusoidal tracking before faults |
| `2. Shoulder Fault & SAFE_HOLD` | `1.20–3.60s` | `120` | `0.3942 / 0.0302` | `0.07785` | `NORMAL, WARNING, CRITICAL, WARNING, NORMAL` | `NORMAL, SAFE_HOLD, VALIDATING, NORMAL` | Shoulder disturbance -> SAFE_HOLD -> VALIDATING -> NORMAL |
| `3. Elbow Fault & FAULT_LATCHED` | `3.60–4.18s` | `29` | `0.0612 / 0.4440` | `0.27485` | `NORMAL, WARNING, CRITICAL` | `NORMAL, FAULT_LATCHED` | Elbow disturbance escalates into FAULT_LATCHED |
| `4. Unsafe Reset Rejection` | `4.18–6.18s` | `100` | `0.0810 / 0.4383` | `0.16836` | `CRITICAL, NORMAL` | `FAULT_LATCHED` | Premature reset rejected; held boundedly in FAULT_LATCHED |
| `5. Explicit Reset -> NORMAL` | `6.18–8.00s` | `92` | `0.0562 / 0.0121` | `0.00648` | `NORMAL` | `FAULT_LATCHED, NORMAL` | Valid explicit reset accepted; resumed blended NORMAL tracking |

## Explicit Reset Attempts Log

- `t=4.20s` -> **REJECTED** (`FAULT_LATCHED -> FAULT_LATCHED`): [2026-12-23T04:24:16.829 | t=  4.20s] Recovery FAULT_LATCHED -> FAULT_LATCHED [RESET_REJECTED]: Reset rejected: 'elbow' hold_err 0.438 > 0.120 rad; divergence_state is CRITICAL; hold_elapsed 0.40s < 0.50s (hold_targets: shoulder=+1.028 rad, elbow=+0.080 rad)
- `t=6.20s` -> **ACCEPTED** (`FAULT_LATCHED -> NORMAL`): [2026-12-23T04:24:16.878 | t=  6.20s] Recovery FAULT_LATCHED -> NORMAL [EXPLICIT_RESET]: Explicit reset accepted after 69 stable samples; returning to NORMAL (hold_targets: shoulder=+1.028 rad, elbow=+0.080 rad)

## Supervisor Event Streams

### Divergence Events
```text
[2026-12-23T04:24:16.741 | t=  1.38s] Divergence detected NORMAL -> WARNING: shoulder=0.317 rad (threshold=0.120 rad)
[2026-12-23T04:24:16.747 | t=  1.48s] Divergence detected WARNING -> CRITICAL: shoulder=0.386 rad (threshold=0.320 rad)
[2026-12-23T04:24:16.752 | t=  1.62s] Divergence detected CRITICAL -> WARNING: shoulder=0.176 rad (threshold=0.120 rad)
[2026-12-23T04:24:16.756 | t=  1.70s] Divergence recovered WARNING -> NORMAL (max_err=0.078 rad)
[2026-12-23T04:24:16.813 | t=  3.74s] Divergence detected NORMAL -> WARNING: elbow=0.406 rad (threshold=0.120 rad)
[2026-12-23T04:24:16.817 | t=  3.80s] Divergence detected WARNING -> CRITICAL: elbow=0.435 rad (threshold=0.320 rad)
[2026-12-23T04:24:16.844 | t=  4.80s] Divergence recovered CRITICAL -> NORMAL (max_err=0.059 rad)
```

### Recovery Events
```text
[2026-12-23T04:24:16.748 | t=  1.48s] Recovery NORMAL -> SAFE_HOLD [CRITICAL_DIVERGENCE_EVENT]: Critical divergence triggered SAFE_HOLD ([2026-12-23T04:24:16.747 | t=  1.48s] Divergence detected WARNING -> CRITICAL: shoulder=0.386 rad (threshold=0.320 rad)) (hold_targets: shoulder=+0.661 rad, elbow=-1.300 rad)
[2026-12-23T04:24:16.763 | t=  1.98s] Recovery SAFE_HOLD -> VALIDATING [STABILITY_ENTRY]: Robot stabilized in SAFE_HOLD; validating stability window (hold_targets: shoulder=+0.661 rad, elbow=-1.300 rad)
[2026-12-23T04:24:16.774 | t=  2.36s] Recovery VALIDATING -> NORMAL [STABILITY_VALIDATED]: Passed 20 consecutive stability checks; returning to NORMAL (hold_targets: shoulder=+0.661 rad, elbow=-1.300 rad)
[2026-12-23T04:24:16.818 | t=  3.80s] Recovery NORMAL -> FAULT_LATCHED [CRITICAL_DIVERGENCE_EVENT]: Critical divergence triggered SAFE_HOLD ([2026-12-23T04:24:16.817 | t=  3.80s] Divergence detected WARNING -> CRITICAL: elbow=0.435 rad (threshold=0.320 rad)) (latched; explicit reset required) (hold_targets: shoulder=+1.028 rad, elbow=+0.080 rad)
[2026-12-23T04:24:16.829 | t=  4.20s] Recovery FAULT_LATCHED -> FAULT_LATCHED [RESET_REJECTED]: Reset rejected: 'elbow' hold_err 0.438 > 0.120 rad; divergence_state is CRITICAL; hold_elapsed 0.40s < 0.50s (hold_targets: shoulder=+1.028 rad, elbow=+0.080 rad)
[2026-12-23T04:24:16.878 | t=  6.20s] Recovery FAULT_LATCHED -> NORMAL [EXPLICIT_RESET]: Explicit reset accepted after 69 stable samples; returning to NORMAL (hold_targets: shoulder=+1.028 rad, elbow=+0.080 rad)
```
