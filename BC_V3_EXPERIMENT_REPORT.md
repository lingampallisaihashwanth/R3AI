# R3AI Milestone 10F — BC v3 Stability-Aware Training Experiment Report

**Status:** COMPLETE — Decision: **SELECT `v3_c` (Residual-Anchor 11-D MLP)** as best overall hybrid closed-loop controller (`100%` post-warmup uptime across all `12` fresh disturbance-free scenarios, `0` fallbacks, `0` warnings, `0.0000` active command reversals, `0.01040 rad` joint MAE), and **`v3_conv` (`13,682` params, Causal 1D Conv)** as best pure end-to-end learned policy (`0.01104 rad` joint MAE, `0.00959 m` EE MAE, `0` fallbacks, `0.00096` reversal rate), with **`v3_b_lam020`** (`0.00058` reversal rate) best among flat `44 -> 128 -> 128 -> 2` MLPs.

> **Simulation-only verification:** No hardware connected, no external uploads, and no modifications to original `traces/`, `traces_bc_agg/`, `traces_eval/`, `artifacts/bc/`, `artifacts/bc_dagger_v2/`, `RecoveryManager`, `DivergenceMonitor`, slew limits (`0.25 rad` per `0.02 s` frame), or actuator bounds (`±2.25 rad`).

---

## 1. Exact 11-D Feature Validation & Data Reconstruction

Following Milestone 10E, exact desired joint velocities `[qd_des_shoulder, qd_des_elbow]` were reconstructed analytically from `SineWaveController.target_velocity_at(sim_time)` (including cosine initial blending when `blend_duration_s > 0`, with zero finite-difference approximation) and appended to the existing 9-D schema:

`[q_shoulder, q_elbow, qd_shoulder, qd_elbow, qdes_shoulder, qdes_elbow, ee_x, ee_y, ee_z, qd_des_shoulder, qd_des_elbow]`

All `(4, 11)` temporal windows were constructed strictly inside individual episodes using left-edge frame replication (`frames[0]` repeated before `t = 0`), never crossing episode boundaries.

| Dataset Source | Role | Episodes | Frames | Max `q_des` Recon Error (rad) | Max `SineWaveController` Parity Error |
|---|---|---:|---:|---:|---:|
| `traces/` | Original training + val | 45 (`35 train / 10 val`) | 10,159 (`7,874 / 2,285`) | `0.0` | `0.0` |
| `traces_bc_agg/` | DAgger training + val | 40 (`31 train / 9 val`) | 1,424 (`1,021 / 403`) | `5.952e-08` | `0.0` |
| `traces_eval/` | Strict held-out evaluation | 8 (`4 gen / 2 sm / 2 lg`) | 1,908 (`904 / 452 / 552`) | `0.0` | `0.0` |

Note: The `5.952e-08 rad` max reconstruction delta on `traces_bc_agg/` matches IEEE-754 `float32` vs `float64` JSON rounding from the originally logged `float32` observation windows; exact `SineWaveController` parity error across all three sources is `0.0`. Both `r3ai/bc_v3_runtime.py` (`SupervisedBCV3Controller`, `state_dim=11`) and [simulation.py](file:///C:/Users/linga/Documents/R3AI/R3AI/r3ai/simulation.py#L205-L227) feed live exact `controller.target_velocity_at(sim_t_pre)` at runtime while keeping `state_dim=9` paths untouched.

### Episode-Level Split & Dataset Composition
- **Combined training / validation:** `66` training episodes (`35` original `7,874` frames + `31` DAgger `1,021` frames = `8,895` frames) and `19` validation episodes (`10` original `2,285` frames + `9` DAgger `403` frames = `2,688` frames), matching the Milestone 10C episode split cleanly with `eval_excluded = true`.
- **Sampling strategy:** `70%` original (`traces/`) / `30%` DAgger (`traces_bc_agg/`) batch sampling (`orig_fraction=0.7`), fixed seed `42`, `batch_size=64`, `Adam(lr=0.0005)`.
- **Normalization:** Per-channel mean/std computed strictly from the `66` training episodes (`float32`), saved independently per model under `artifacts/bc_v3/<name>/normalization_stats.json`.

---

## 2. Model Architectures & Training Curves

Six experimental V3 models were trained (`train_bc_v3.py`, `.venv-lerobot` Python 3.12 / PyTorch):

| Model | Architecture | Loss Formulation | Params | Best Epoch / Ran | Early Stopped | Ep 1 Train Loss | Ep 1 Val Score | Best Train Loss | Best Val MAE Orig / Agg (rad) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `v3_a` | MLP `44->128->128->2` (ReLU) | MSE | 22,530 | `51 / 69` | Yes | `0.087850` | `0.003360` | `0.000030` | `0.00694 / 0.01200` |
| `v3_b_lam005` | MLP `44->128->128->2` (ReLU) | `L_action + 0.05 * L_temporal` | 22,530 | `151 / 160` | No (max 160) | `0.086006` | `0.003265` | `0.000020` | `0.00451 / 0.01013` |
| `v3_b_lam010` | MLP `44->128->128->2` (ReLU) | `L_action + 0.10 * L_temporal` | 22,530 | `105 / 123` | Yes | `0.086015` | `0.003265` | `0.000020` | `0.00516 / 0.01114` |
| `v3_b_lam020` | MLP `44->128->128->2` (ReLU) | `L_action + 0.20 * L_temporal` | 22,530 | `145 / 160` | No (max 160) | `0.086034` | `0.003275` | `0.000021` | `0.00443 / 0.01043` |
| `v3_c` | Residual-Anchor MLP (`q_des + f(x)`) | MSE against `applied_action` | 22,530 | `103 / 121` | Yes | `0.000807` | `0.000177` | `0.000002` | `0.00134 / 0.00208` |
| `v3_conv` | Causal 1D Conv (`11->48->48->48`, `k=2`, valid) + `48->64->2` | MSE | 13,682 | `140 / 158` | Yes | `0.198073` | `0.004375` | `0.000035` | `0.00461 / 0.00854` |

Note on `L_temporal`: computed strictly on valid adjacent pairs `(t, t+1)` belonging to the same episode via `build_episode_adjacent_pairs`, never pairing across episode boundaries.

---

## 3. Fair Offline & Command Stability Comparison

### Combined Validation Split (`val_combined`: `19` episodes, `2,688` frames)
Teacher smoothness reference on `val_combined`: `P95 Δu = 0.04591 rad`, `P99 Δu = 0.05569 rad`, `Max Δu = 0.05828 rad`, `reversal_frequency = 0.00000`.

| Model | Action MAE (rad) | Action RMSE (rad) | Max Err (rad) | Δu MAE (rad) | P95 Δu (rad) | P99 Δu (rad) | Max Δu (rad) | Reversal Freq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_bc` (9-D) | `0.02150` | `0.04719` | `0.44537` | `0.00412` | `0.05104` | `0.07160` | `0.19397` | `0.00226` |
| `dagger_bc_v2` (9-D) | `0.01760` | `0.02679` | `0.21472` | `0.00356` | `0.04805` | `0.06325` | `0.21377` | `0.00811` |
| `v3_a` (11-D MLP) | `0.00770` | `0.01151` | `0.10488` | `0.00189` | `0.04612` | `0.05682` | `0.09379` | `0.00151` |
| `v3_b_lam005` | `0.00536` | `0.00843` | `0.11397` | `0.00145` | `0.04583` | `0.05627` | `0.09538` | `0.00226` |
| `v3_b_lam010` | `0.00606` | `0.00940` | `0.11045` | `0.00159` | `0.04572` | `0.05666` | `0.09487` | `0.00208` |
| `v3_b_lam020` | `0.00533` | `0.00860` | `0.10772` | `0.00151` | `0.04618` | `0.05676` | `0.09331` | `0.00189` |
| **`v3_c` (Residual)** | **`0.00145`** | **`0.00205`** | **`0.01187`** | **`0.00035`** | `0.04587` | `0.05537` | **`0.06031`** | **`0.00000`** |
| `v3_conv` (13.7k Conv) | `0.00520` | `0.00850` | `0.09923` | `0.00129` | `0.04582` | `0.05516` | `0.06505` | `0.00038` |

### Held-Out `traces_eval/` Splits (`eval_generalization`: `904` frames; `eval_small_disturbance`: `452` frames; `eval_large_disturbance`: `552` frames)

| Model | `eval_gen` MAE | `eval_gen` RMSE | `eval_gen` Max Δu | `eval_gen` Rev | `eval_small` MAE | `eval_small` Max Δu | `eval_large` MAE | `eval_large` Max Δu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher reference | — | — | `0.05320` | `0.00000` | — | `0.05316` | — | `0.52011` |
| `original_bc` | `0.01185` | `0.01719` | `0.05596` | `0.00000` | `0.01961` | `0.20758` | `0.03393` | `0.54668` |
| `dagger_bc_v2` | `0.01065` | `0.01425` | `0.05538` | `0.00000` | `0.01409` | `0.18616` | **`0.02351`** | `0.59631` |
| `v3_a` | `0.00519` | `0.00673` | `0.05528` | `0.00000` | `0.01194` | `0.05741` | `0.04538` | `0.15440` |
| `v3_b_lam005` | `0.00364` | `0.00477` | `0.05598` | `0.00000` | `0.00904` | `0.05755` | `0.04477` | `0.14771` |
| `v3_b_lam010` | `0.00408` | `0.00546` | `0.05621` | `0.00000` | `0.01006` | `0.05745` | `0.04427` | `0.13661` |
| `v3_b_lam020` | `0.00363` | `0.00475` | `0.05446` | `0.00000` | `0.00952` | `0.05639` | `0.04376` | `0.15206` |
| **`v3_c`** | **`0.00088`** | **`0.00118`** | **`0.05345`** | `0.00000` | **`0.00099`** | **`0.05328`** | `0.03429` | `0.46170` |
| `v3_conv` | `0.00340` | `0.00433` | `0.05661` | `0.00000` | `0.00718` | `0.05546` | `0.04639` | `0.19702` |

Key observation: On `eval_large_disturbance` (which includes `SAFE_HOLD` and `VALIDATING` supervisor frames recorded outside nominal BC control), pure `v3_*` models do not replicate abrupt recovery hold transitions because no recovery-state examples were in nominal training data, whereas `v3_c` captures the `q_des` anchor and matches `original_bc` closely (`0.03429 rad` vs `0.03393 rad`). At runtime, `RecoveryManager` always owns `SAFE_HOLD`/`VALIDATING` so policy predictions are never executed there.

---

## 4. Matched Closed-Loop MuJoCo Comparison (`16` Independent Scenarios, Seeds `40000..40501`)

All `8` controllers ran on `16` fresh scenarios verified disjoint from all training, validation, DAgger, eval, and prior benchmark seeds:
- `12` disturbance-free (`51.60 s` total, of which **`50.904 s` / `25,452` steps** are post-warmup): `nominal` (`40000..40001`), `multi_start` (`40100..40103`), `varied_trajectory` (`40200..40203`), `corrective_movement` (`40300..40301`).
- `4` disturbance (`19.00 s` total): `small_disturbance` (`40400`: shoulder `+20 Nm`, `40401`: elbow `-22 Nm`) and `large_disturbance` (`40500`: shoulder `+52 Nm`, `40501`: elbow `-50 Nm`).

### Disturbance-Free Closed-Loop Tracking & Stability (`12` Scenarios, `50.904 s` Post-Warmup Window)

| Controller | Joint MAE (rad) | Joint RMSE (rad) | Joint P95 (rad) | Joint Max Err (rad) | EE MAE (mm) | Warnings | Active BC Time | Fallbacks | Active BC Mean Δu (rad) | Active BC Max Δu (rad) | Active BC Rev Rate | Mean Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `SineWaveController` | `0.00520` | `0.01027` | `0.01563` | `0.20552` | `5.92` | `0` | — (teacher) | — | — | — | — | — |
| `original_bc` (9-D) | `0.01713` | `0.04293` | `0.09235` | `0.38486` | `16.73` | `24` | `9.30 s` (`18.3%`) | `DIVERGENCE_WARNING: 12` | `0.02597` | `0.24535` | `0.01033` | `0.0209` |
| `dagger_bc_v2` (9-D) | `0.00948` | `0.01795` | `0.04028` | `0.20552` | `8.84` | `0` | `10.06 s` (`19.8%`) | `SLEW: 11, OOD: 1` (`12/12`) | `0.04649` | `0.24711` | `0.21033` | `0.0188` |
| `v3_a` (11-D MLP) | `0.01293` | `0.01735` | `0.03072` | `0.20552` | `10.54` | **`0`** | **`50.904 s` (`100%`)** | **`0` (`{}`)** | `0.01684` | `0.07024` | `0.00154` | `0.0200` |
| `v3_b_lam005` | `0.01235` | `0.01630` | `0.02611` | `0.20552` | `10.68` | **`0`** | **`50.904 s` (`100%`)** | **`0` (`{}`)** | `0.01682` | `0.09958` | `0.00135` | `0.0200` |
| `v3_b_lam010` | `0.01314` | `0.01725` | `0.02894` | `0.20552` | `11.14` | **`0`** | **`50.904 s` (`100%`)** | **`0` (`{}`)** | `0.01681` | `0.09536` | `0.00135` | `0.0209` |
| `v3_b_lam020` | `0.01249` | `0.01653` | `0.02779` | `0.20552` | `10.33` | **`0`** | **`50.904 s` (`100%`)** | **`0` (`{}`)** | `0.01680` | `0.11008` | `0.00058` | `0.0198` |
| **`v3_c` (Residual)** | **`0.01040`** | **`0.01434`** | **`0.02260`** | **`0.20552`** | `9.72` | **`0`** | **`50.904 s` (`100%`)** | **`0` (`{}`)** | `0.01681` | **`0.05125`** | **`0.00000`** | `0.0202` |
| `v3_conv` (13.7k Conv) | `0.01104` | `0.01500` | `0.02556` | `0.20552` | **`9.59`** | **`0`** | **`50.904 s` (`100%`)** | **`0` (`{}`)** | `0.01682` | `0.06330` | `0.00096` | `0.0446` |

*(Active BC `Δu` and reversal rate in the rightmost 3 columns are measured over all active BC ticks across all 16 episodes.)*

### All `16` Scenarios Including Small & Large Disturbances (`69.60 s` Total)

| Controller | Joint MAE (rad) | Joint RMSE (rad) | P95 Err (rad) | Warnings | Critical Steps | `SAFE_HOLD` Entries / Completions | Total Fallbacks (DF / Dist) | Unsafe Recovery Writes |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `SineWaveController` | `0.04890` | `0.22843` | `0.12782` | `13` | `13` | `2 / 2` | — | — |
| `original_bc` | `0.05507` | `0.22032` | `0.20770` | `35` | `9` | `2 / 2` | `16` (`12 DIVERGENCE_WARNING, 2 OOD, 2 SLEW`) | `0` |
| `dagger_bc_v2` | `0.05226` | `0.22915` | `0.13217` | `13` | `13` | `2 / 2` | `16` (`12 SLEW, 4 OOD`) | `0` |
| `v3_a` | `0.05510` | `0.23032` | `0.13076` | `13` | `12` | `2 / 2` | `4` (`2 DIVERGENCE_WARNING, 2 OOD` — only on disturbance eps) | `0` |
| `v3_b_lam005` | `0.05470` | `0.23065` | `0.13105` | `13` | `12` | `2 / 2` | `4` (`2 DIVERGENCE_WARNING, 2 OOD`) | `0` |
| `v3_b_lam010` | `0.05523` | `0.23063` | `0.13103` | `13` | `12` | `2 / 2` | `4` (`2 DIVERGENCE_WARNING, 2 OOD`) | `0` |
| `v3_b_lam020` | `0.05486` | `0.23099` | `0.13124` | `13` | `12` | `2 / 2` | `4` (`2 DIVERGENCE_WARNING, 2 OOD`) | `0` |
| **`v3_c`** | **`0.05279`** | **`0.22882`** | **`0.12706`** | **`13`** | **`13`** | **`2 / 2`** | `4` (`2 DIVERGENCE_WARNING, 2 OOD`) | **`0`** |
| `v3_conv` | `0.05358` | `0.22988` | `0.12923` | `13` | `12` | `2 / 2` | `4` (`2 DIVERGENCE_WARNING, 2 OOD`) | `0` |

Note why `dagger_bc_v2`'s aggregate disturbance-free MAE looked like `0.00948 rad`: it triggered `SLEW_LIMIT_EXCEEDED` on `11/12` episodes and `INPUT_OOD_RANGE` on `1/12`, running only `10.06 s` (`19.8%`) before `SineWaveController` took over the remaining `80.2%`. All six 11-D V3 models completed `100%` of disturbance-free control without a single fallback, warning, or slew violation, while immediately yielding to `SineWaveController` / `RecoveryManager` under small and large disturbances (`4` fallbacks matching the `4` disturbed episodes, `2/2` `SAFE_HOLD` completions, `0` unsafe writes, `0` invalid `ctrl`).

---

## 5. Residual-Anchor (`v3_c`) Architectural Analysis & Limitations

`v3_c` outputs `u_pred = q_des + f_theta(x_window)`, exploiting the fact that `SineWaveController` uses `u = clip(q_des + u_ff(q_des, qd_des), ±2.25)`. Because the dominant position target is supplied directly via `q_des`, the network only needs to learn feedforward velocity/inertia compensation (~`±0.12 rad` rather than `±2.25 rad`), yielding:
- Best disturbance-free closed-loop joint accuracy (`0.01040 rad` MAE, `0.01434 rad` RMSE, `0.02260 rad` P95),
- Strictly zero active command reversals (`0.00000`), and
- `Max Δu = 0.05125 rad` (well below teacher `0.05828 rad` and the `0.25 rad` slew gate).

**Documented Limitations of `v3_c`:**
1. **Hard coupling to an active reference generator (`q_des`)**: `v3_c` is a hybrid structured residual controller rather than an end-to-end sensorimotor policy; it relies on external `q_des` and cannot synthesize independent target trajectories without one.
2. **Saturation & large-disturbance clamping assumptions**: Because `q_des` bypasses the MLP output head, if `q_des` were near `±2.25 rad` or during recovery transitions where desired position diverges from held posture, additive residuals must remain clipped by the runtime actuator guard and recovery supervisor (`RecoveryManager` already blocks BC control outside `NORMAL`).
3. **Pure-learned alternatives verified**: `v3_conv` (`13,682` params, `0.01104 rad` MAE, `9.59 mm` EE MAE, `0.00096` rev rate) and `v3_b_lam020` (`22,530` params, `0.01249 rad` MAE, `0.00058` rev rate) achieve zero-fallback full-duration `50.904 s` control *without* `q_des` skip connections, proving exact `qd_des` observability—rather than residual anchoring alone—solved the Milestone 10D/10E oscillation failure.

---

## 6. Verification & Final Decision

- **Test coverage:** Added [test_bc_v3.py](file:///C:/Users/linga/Documents/R3AI/R3AI/tests/test_bc_v3.py) covering analytical `qd_des` reconstruction (`0.0` / `float32` parity), `SineWaveController` parity, `11-D` dimensions, episode-local `(4, 11)` windows, temporal loss boundary exclusion + formula correctness, residual-anchor math, independent `artifacts/bc_v3/` checkpoints (original BC and DAgger v2 SHA/mtimes preserved), `traces_eval/` exclusion, deterministic reproducibility, and live MuJoCo safety under disturbances.
- **Final Recommendation:**
  - **Primary Closed-Loop Model:** **`v3_c` (`artifacts/bc_v3/v3_c/`)** — best closed-loop accuracy (`0.01040 rad` joint MAE, `0.01434 rad` RMSE), `100%` (`50.904 s`) disturbance-free uptime, `0` fallbacks, `0.00000` active command reversals, `0.0202 ms` mean latency, and `0` unsafe recovery interactions.
  - **Primary Pure End-to-End Model (no `q_des` skip connection):** **`v3_conv` (`artifacts/bc_v3/v3_conv/`)** (`13,682` params, `0.01104 rad` MAE, `9.59 mm` EE MAE, `0` fallbacks, `0.0446 ms` latency) with **`v3_b_lam020`** (`0.00058` reversal rate, `0.0198 ms` latency) as the best pure `44->128->128->2` MLP.
  - **Remaining Limitations:** Pure feedforward/learned tracking (`0.01040–0.01293 rad` MAE) still trails the analytical PD+FF `SineWaveController` (`0.00520 rad`) due to minor `0.003–0.005 rad` lag across multi-start cosine blends and steady sinusoidal turns; additionally, closed-loop BC remains strictly gated to `NORMAL` state and yields to the supervisor on disturbances (`±20–52 Nm`).
