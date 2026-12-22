# R3AI Milestone 11B — BC v3-C Operating Envelope Qualification Report

**Decision:** The frozen Residual-Anchor **BC v3-C** policy ([artifacts/bc_v3/v3_c/](file:///C:/Users/linga/Documents/R3AI/R3AI/artifacts/bc_v3/v3_c/)) has an experimentally verified **`56 / 74` clean-supported**, **`9 / 74` high-lag (`100%` uptime)**, and **`9 / 74` safety-gated** (`7` `INPUT_OOD_RANGE`, `2` `DIVERGENCE_WARNING`) operating envelope across `74` controlled parameter sweeps (`seeds 70000..70724`), with **`0` unsafe recovery writes**, **`0` invalid commands**, and **`0` applied slew violations**.

> **Frozen Integrity:** No retraining or checkpoint edits (`post_run_hash_verified = true`, `checkpoint.pt` SHA-256 `bd13d2ae378f0854dfc14de13aa7d13ed22e7b8cbb0248729e8ac654920fa8fd`). Safety gates (`±2.25 rad`, `0.25 rad` slew, `|z| <= 4.0`, `5.0 ms` latency, `DivergenceConfig`, `RecoveryConfig`) remain untouched.

---

## 1. Experiment Configuration & Seed Manifest (`74` Scenarios)

All seeds (`70000..70724`) were verified disjoint against all prior datasets and Milestones 9C–11A (`5100..60999`). Reference continuity verified mathematically across all `74` sweeps (`max |FD - analytical qd_des| = 7.85e-8 rad/s`, `max 500 Hz Δq = 0.02081 rad`; full JSON in [v3_c_operating_envelope.json](file:///C:/Users/linga/Documents/R3AI/R3AI/artifacts/bc_v3/v3_c_operating_envelope.json)):

- **Sweep Axes (`5` trajectory families)**:
  1. `amplitude` (`70000..70006`, sinusoidal, `f = 0.35 Hz`, center `(0.0, -0.50)`): `0.15, 0.35, 0.55, 0.75, 0.95, 1.15, 1.35 rad`
  2. `frequency` (`70100..70106`, sinusoidal, `A = 0.60 rad`, center `(0.10, -0.55)`): `0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00 Hz`
  3. `ptp_duration` (`70200..70209`, quintic PtP): `1.40 rad` displacement at `[3.0, 2.0, 1.4, 1.0, 0.75, 0.55, 0.40] s` + `0.60 rad` displacement at `[0.80, 0.50, 0.35] s`
  4. `initial_shoulder` (`70300..70310`, sinusoidal): blended (`0.8 s`) at `[-1.60..+1.75] rad` + unblended offsets `[0.00..+0.40] rad`
  5. `initial_elbow` (`70400..70410`, sinusoidal): blended (`0.8 s`) at `[-1.75..+1.40] rad` + unblended offsets `[0.00..+0.40] rad`
  6. `blend_duration` (`70500..70507`, `(+0.65, -0.65)` rad offset): `[0.00, 0.12, 0.20, 0.30, 0.45, 0.65, 0.90, 1.40] s`
  7. `phase` (`70600..70605`, `A = 0.60 rad`, `0.40/0.45 Hz`): `6` diverse `(shoulder, elbow)` phase combinations
  8. `hold_workspace` (`70700..70704`), `piecewise_speed` (`70710..70713`), `coordinated_harmonic` (`70720..70724`): `14` nominal + extreme boundary tests.

**Deterministic Classification Rule**:
- `SUPPORTED_CLEAN`: `>= 99.9%` post-warmup BC uptime, `0` fallbacks, `0` warnings, BC-only MAE `<= 0.025 rad`, BC-only max error `<= 0.060 rad`.
- `DEGRADED_HIGH_LAG`: `>= 99.9%` uptime, `0` fallbacks, `0` warnings, BC-only MAE `> 0.025 rad` or max error `> 0.060 rad`.
- `GATED_OOD` / `GATED_DIVERGENCE` / `GATED_SLEW`: tripped `INPUT_OOD_RANGE`, `DIVERGENCE_*`, or `SLEW_LIMIT_EXCEEDED`.

---

## 2. Controlled Sweep Tables (BC-Only vs Fallback/Recovery Frames Segregated)

### A. Sinusoidal Amplitude Sweep (`f = 0.35 Hz`)
| Label | Class | Uptime (`s`) | BC-Only MAE / P95 / Max (rad) | BC EE MAE | Fallback |
|---|---|---:|---|---:|---|
| `amp_0.15rad` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00263 / 0.00450 / 0.00805` | `2.75 mm` | `None` |
| `amp_0.35rad` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00589 / 0.01035 / 0.01863` | `6.42 mm` | `None` |
| `amp_0.55rad` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00851 / 0.01433 / 0.02921` | `9.38 mm` | `None` |
| `amp_0.75rad` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.01186 / 0.02069 / 0.03981` | `12.98 mm` | `None` |
| `amp_0.95rad` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.01503 / 0.02579 / 0.05041` | `16.28 mm` | `None` |
| `amp_1.15rad` | `DEGRADED_HIGH_LAG` | `100.0% (4.44 s)` | `0.01824 / 0.03144 / 0.06103` | `19.54 mm` | `None` |
| `amp_1.35rad` | `DEGRADED_HIGH_LAG` | `100.0% (4.44 s)` | `0.02127 / 0.03878 / 0.07079` | `22.80 mm` | `None` |

### B. Sinusoidal Frequency Sweep (`A = 0.60 rad`)
| Label | Class | Uptime (`s`) | BC-Only MAE / P95 / Max (rad) | BC EE MAE | Fallback |
|---|---|---:|---|---:|---|
| `freq_0.15Hz` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00363 / 0.00665 / 0.01369` | `3.97 mm` | `None` |
| `freq_0.25Hz` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00612 / 0.00996 / 0.02270` | `6.71 mm` | `None` |
| `freq_0.40Hz` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.01063 / 0.01996 / 0.03612` | `11.53 mm` | `None` |
| `freq_0.55Hz` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.01792 / 0.03444 / 0.04938` | `19.41 mm` | `None` |
| `freq_0.70Hz` | `DEGRADED_HIGH_LAG` | `100.0% (4.44 s)` | `0.02596 / 0.05158 / 0.06238` | `28.03 mm` | `None` |
| `freq_0.85Hz` | `DEGRADED_HIGH_LAG` | `100.0% (4.44 s)` | `0.03635 / 0.07508 / 0.07927` | `39.15 mm` | `None` |
| `freq_1.00Hz` | `DEGRADED_HIGH_LAG` | `100.0% (4.44 s)` | `0.04973 / 0.10422 / 0.10936` | `53.67 mm` | `None` |

### C. Point-to-Point Duration Sweep (Two Displacements — Rejects Any Universal Speed Assumption)
| Sweep (`Displacement`) | Label | Class | Uptime (`s`) | BC-Only MAE / Max (rad) | Non-BC Frames / MAE | Fallback (`t`) |
|---|---|---|---:|---|---:|---|
| `1.40 rad` | `ptp_1.4rad_3.00s` | `SUPPORTED_CLEAN` | `100.0% (3.94 s)` | `0.00316 / 0.00800` | `3 / 0.00000` | `None` |
| `1.40 rad` | `ptp_1.4rad_2.00s` | `SUPPORTED_CLEAN` | `100.0% (3.44 s)` | `0.00362 / 0.01431` | `3 / 0.00000` | `None` |
| `1.40 rad` | `ptp_1.4rad_1.40s` | `SUPPORTED_CLEAN` | `100.0% (3.44 s)` | `0.00387 / 0.02298` | `3 / 0.00000` | `None` |
| `1.40 rad` | `ptp_1.4rad_1.00s` | `SUPPORTED_CLEAN` | `100.0% (3.44 s)` | `0.00457 / 0.03853` | `3 / 0.00000` | `None` |
| `1.40 rad` | `ptp_1.4rad_0.75s` | `DEGRADED_HIGH_LAG` | `100.0% (3.44 s)` | `0.00547 / 0.06087` | `3 / 0.00000` | `None` |
| `1.40 rad` | `ptp_1.4rad_0.55s` | `GATED_OOD` | `8.72% (0.30 s)` | `0.01431 / 0.09252` | `161 / 0.00377` | `INPUT_OOD_RANGE @ 0.36 s` |
| `1.40 rad` | `ptp_1.4rad_0.40s` | `GATED_OOD` | `5.81% (0.20 s)` | `0.00781 / 0.06829` | `166 / 0.02267` | `INPUT_OOD_RANGE @ 0.26 s` |
| `0.60 rad` | `ptp_0.6rad_0.80s` | `SUPPORTED_CLEAN` | `100.0% (3.44 s)` | `0.00271 / 0.02349` | `3 / 0.00000` | `None` |
| `0.60 rad` | `ptp_0.6rad_0.50s` | `SUPPORTED_CLEAN` | `100.0% (3.44 s)` | `0.00350 / 0.04812` | `3 / 0.00000` | `None` |
| `0.60 rad` | `ptp_0.6rad_0.35s` | `DEGRADED_HIGH_LAG` | `100.0% (3.44 s)` | `0.00439 / 0.08012` | `3 / 0.00000` | `None` |

### D. Cosine Blend Duration Sweep (`(+0.65, -0.65)` rad Initial Offset)
| Label | Class | Uptime (`s`) | BC-Only MAE / Max (rad) | Warnings / Non-BC MAE | Fallback (`t`) |
|---|---|---:|---|---|---|
| `blend_0.00s` | `GATED_DIVERGENCE` | `0.45% (0.02 s)` | `0.23830 / 0.37374` | `2 / 0.01222` (`225` fr) | `DIVERGENCE_WARNING @ 0.08 s` |
| `blend_0.12s` | `GATED_OOD` | `0.00% (0.00 s)` | `—` | `0 / 0.00533` (`226` fr) | `INPUT_OOD_RANGE @ 0.06 s` |
| `blend_0.20s` | `GATED_OOD` | `0.45% (0.02 s)` | `0.02942 / 0.04656` | `0 / 0.00456` (`225` fr) | `INPUT_OOD_RANGE @ 0.08 s` |
| **`blend_0.30s`** | **`SUPPORTED_CLEAN`** | **`100.0% (4.44 s)`** | **`0.00997 / 0.05124`** | `0 / 0.00466` | `None` |
| `blend_0.45s` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00971 / 0.04116` | `0 / 0.00214` | `None` |
| `blend_0.65s` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00915 / 0.03027` | `0 / 0.00107` | `None` |
| `blend_0.90s` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00851 / 0.01930` | `0 / 0.00060` | `None` |
| `blend_1.40s` | `SUPPORTED_CLEAN` | `100.0% (4.44 s)` | `0.00770 / 0.01564` | `0 / 0.00029` | `None` |

### E. Initial Conditions (`Shoulder & Elbow`), Phase & Additional Trajectory Families
- **Initial shoulder blended (`0.8 s` blend, `7` angles `[-1.60..+1.75]` rad)**: `[-1.00..+1.75] rad` `SUPPORTED_CLEAN` (`MAE 0.00811–0.01167 rad`), whereas `-1.60 rad` tripped `INPUT_OOD_RANGE` at `0.32 s` (`GATED_OOD`) as blend kinematics + low `ee_z` exceeded `|z| <= 4.0`.
- **Initial shoulder unblended (`0.0 s`)**: `+0.00, +0.10 rad` `SUPPORTED_CLEAN`, `+0.20 rad` `DEGRADED_HIGH_LAG` (`max 0.10306 rad`), `+0.40 rad` `GATED_DIVERGENCE` (`DIVERGENCE_WARNING` at `0.08 s`).
- **Initial elbow blended (`0.8 s` blend, `[-1.75..+1.40]`) & unblended (`[0.00..+0.40]`)**: all `11/11` `SUPPORTED_CLEAN` (`MAE 0.00818–0.01029 rad`).
- **Joint phase (`6` combos)**: `6/6` `SUPPORTED_CLEAN` (`100%` uptime, `MAE 0.01046–0.01202 rad`, `max <= 0.03684 rad`).
- **Hold workspace (`5` poses, `(0,0)` to `(-1.75, +1.65)`)**: `5/5` `SUPPORTED_CLEAN` (`MAE 0.00038–0.00642 rad`, `ee <= 2.47 mm`).
- **Piecewise smooth speed (`4` rates)**: `1.3 s` & `0.9 s` segments `SUPPORTED_CLEAN` (`MAE 0.00519–0.00841 rad`); `0.60 s` (`1.24 s` uptime) & `0.45 s` (`0.28 s` uptime) tripped `GATED_OOD` (`INPUT_OOD_RANGE`).
- **Coordinated harmonic (`5` cases)**: `1:1 @ 0.35 Hz` and `1:2 @ 0.30, 0.45, 0.60 Hz` `SUPPORTED_CLEAN` (`MAE 0.00885–0.02453 rad`); `1:2 @ 0.75 Hz` (`1.50 Hz` elbow) `DEGRADED_HIGH_LAG` (`MAE 0.03629 rad`, `max 0.07149 rad`).

---

## 3. Safety & Latency Results Across All `74` Scenarios

- `unsafe_recovery_writes = 0` | `invalid_ctrl_episodes = 0` (`±2.25 rad`) | `slew_violations_applied = 0` (`<= 0.25 rad`)
- Fallbacks triggered: **`7`** `INPUT_OOD_RANGE`, **`2`** `DIVERGENCE_WARNING`, **`0`** `SLEW_LIMIT_EXCEEDED`, `0` unexpected `SAFE_HOLD` triggers during smooth nominal sweeps.
- Inference latency across `74` scenarios: mean `0.0260 ms`, median P95 `0.0446 ms`, max observed `0.2344 ms` (all well under `5.0 ms`).

---

## 4. Experimentally Supported Operating Envelope (`BC v3-C` Decision)

| Operating Parameter / Domain | Verified `SUPPORTED_CLEAN` Envelope | Boundary Behavior Observed |
|---|---|---|
| **Sinusoidal amplitude (`0.35 Hz`)** | **`0.15 – 0.95 rad`** | `1.15–1.35 rad` remains `100%` uptime with `0.061–0.071 rad` peak lag |
| **Sinusoidal frequency (`A = 0.60 rad`)** | **`0.15 – 0.55 Hz`** | `0.70–1.00 Hz` remains `100%` uptime with `0.026–0.050 rad` MAE lag |
| **Coordinated two-joint harmonic** | **`1:1` at `0.35 Hz`; `1:2` at `<= 0.60 Hz` base** (`<= 1.20 Hz` elbow) | `1:2 @ 0.75 Hz` (`1.50 Hz` elbow) reaches `0.036 rad` MAE lag |
| **Point-to-point quintic duration** | **`>= 1.00 s`** (at `1.40 rad`); **`>= 0.50 s`** (at `0.60 rad`) | Depends on displacement + acceleration profile; `<= 0.55 s` (`1.4 rad`) triggers `INPUT_OOD_RANGE` |
| **Piecewise smooth segment moves** | **`>= 0.90 s`** transitions | `<= 0.60 s` moves exceed `|z| <= 4.0` and fall back via `INPUT_OOD_RANGE` |
| **Hold positions (stationary)** | **Full `[-1.75, +1.65]` rad workspace** | `<= 0.00642 rad` MAE (`<= 2.47 mm` EE) |
| **Joint trajectory phase** | **All phases `[-pi, +pi]`** (with matched `initial_qpos`) | Phase-invariant when initialized cleanly |
| **Cosine blend duration (`0.65 rad` offset)** | **`>= 0.30 s`** (`>= 0.65 s` recommended for `<= 0.03 rad` peak error) | `0.12–0.20 s` blends trigger `INPUT_OOD_RANGE`; `0.00 s` trips `DIVERGENCE_WARNING` |
| **Initial state (unblended vs `0.8 s` blend)** | Unblended offset `<= 0.10 rad` (shoulder); Blended `q0_sh in [-1.00, +1.75]`, `q0_el in [-1.75, +1.40]` | Shoulder `q0 = -1.60 rad` (`0.8 s` blend) trips `INPUT_OOD_RANGE`; unblended `>= 0.40 rad` shoulder offset trips `DIVERGENCE_WARNING` |

**Final Decision**: Operate frozen **BC v3-C** strictly within the `SUPPORTED_CLEAN` envelope above under live R3AI supervision (`--bc-v3-control`), keeping all existing safety gates (`|z| <= 4.0`, `0.25 rad` slew, `±2.25 rad` bounds, `DivergenceMonitor`, `RecoveryManager`) active so trajectories outside this envelope automatically revert cleanly to the reference controller.
