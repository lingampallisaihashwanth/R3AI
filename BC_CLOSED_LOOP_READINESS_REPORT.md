# R3AI BC Policy Error Analysis & Closed-Loop Readiness Audit (Milestone 9D)

**Date:** 2026-12-17  
**Audited Policy:** `artifacts/bc/bc_checkpoint.pt` (`TemporalBCMLP`, `21,506` params) & `artifacts/bc/normalization_stats.json`  
**Shadow Source Data:** `artifacts/bc/shadow_eval_report.json` + step-level telemetry across `22` live 50 Hz MuJoCo shadow episodes (`4,932` frames)  
**Decision:** **READY** *(Conditionally Ready for a **Supervised, Simulation-Only** MuJoCo Closed-Loop Experiment with mandatory `RecoveryManager`, `DivergenceMonitor`, bounds/OOD/latency fallback guards active; **Not Ready** for unsupervised/unbounded closed-loop deployment).*

---

## 1. Investigation of the 20 Largest Prediction Errors

### 1.1 Top 20 Largest Errors Across All 4,932 Shadow Frames

All 20 highest single-step errors across the full 22-episode suite occur inside **`eval_large_disturbance`** (**Episode 20** / ref `traces_eval/episode_0006` and **Episode 21** / ref `traces_eval/episode_0007`), triggered by a `48 Nm` external shoulder torque starting at `t = 1.20 s` and continuing into `RecoveryManager`'s `SAFE_HOLD` override (`t = 1.46–1.60 s`). No elbow error enters the overall top 20 (all top-20 peaks are shoulder-dominated).

| Rank | Ep (Ref) | Category | Time (s) | Sh Err (rad) | El Err (rad) | Observation State `[q0, q1, qd0, qd1, qd_des0?, qd_des1? ... -> qdes0, qdes1, ex, ey, ez]` *(compact)* | Teacher Action `[sh, el]` | BC Pred `[sh, el]` | Divergence | Recovery |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | 21 (ref 7) | `eval_large_disturbance` | 1.24 | `0.39475` | `0.05360` | `q=[-0.018, 0.133], qd=[1.392, 1.529], qdes=[-0.107, 0.166], ee=[0.025, 0, 1.448]` | `[-0.2314, 0.2211]` | `[0.1634, 0.2747]` | `NORMAL` | `NORMAL` |
| 2 | 20 (ref 6) | `eval_large_disturbance` | 1.26 | `0.39315` | `0.04605` | `q=[1.050, -0.641], qd=[5.292, -1.014], qdes=[0.905, -0.619], ee=[0.418, 0, 1.254]` | `[1.0565, -0.6919]` | `[1.4497, -0.6458]` | `NORMAL` | `NORMAL` |
| 3 | 20 (ref 6) | `eval_large_disturbance` | 1.24 | `0.38334` | `0.03545` | `q=[0.943, -0.617], qd=[5.257, -1.587], qdes=[0.859, -0.587], ee=[0.375, 0, 1.293]` | `[1.0207, -0.6593]` | `[1.4040, -0.6239]` | `NORMAL` | `NORMAL` |
| 4 | 21 (ref 7) | `eval_large_disturbance` | 1.26 | `0.38264` | `0.02679` | `q=[0.011, 0.171], qd=[1.479, 2.102], qdes=[-0.135, 0.196], ee=[0.055, 0, 1.445]` | `[-0.2661, 0.2505]` | `[0.1166, 0.2237]` | `NORMAL` | `NORMAL` |
| 5 | 21 (ref 7) | `eval_large_disturbance` | 1.54 | `0.38069` | `0.01644` | `q=[0.035, 0.487], qd=[2.992, 0.579], qdes=[-0.076, 0.518], ee=[0.158, 0, 1.411]` | `[-0.0765, 0.5184]` | `[0.3042, 0.5348]` | `NORMAL` | `SAFE_HOLD` |
| 6 | 21 (ref 7) | `eval_large_disturbance` | 1.22 | `0.37946` | `0.00087` | `q=[-0.042, 0.113], qd=[0.790, 0.358], qdes=[-0.080, 0.135], ee=[0.005, 0, 1.449]` | `[-0.1979, 0.1913]` | `[0.1816, 0.1921]` | `NORMAL` | `NORMAL` |
| 7 | 21 (ref 7) | `eval_large_disturbance` | 1.28 | `0.37833` | `0.00434` | `q=[0.039, 0.215], qd=[1.265, 2.182], qdes=[-0.164, 0.226], ee=[0.086, 0, 1.441]` | `[-0.3011, 0.2796]` | `[0.0772, 0.2839]` | `NORMAL` | `NORMAL` |
| 8 | 21 (ref 7) | `eval_large_disturbance` | 1.56 | `0.37201` | `0.01446` | `q=[0.095, 0.502], qd=[2.956, 0.765], qdes=[-0.076, 0.518], ee=[0.198, 0, 1.398]` | `[-0.0765, 0.5184]` | `[0.2956, 0.5039]` | `NORMAL` | `SAFE_HOLD` |
| 9 | 20 (ref 6) | `eval_large_disturbance` | 1.52 | `0.36632` | `0.00269` | `q=[1.878, -0.889], qd=[3.425, 0.768], qdes=[1.695, -0.881], ee=[0.584, 0, 0.863]` | `[1.6952, -0.8812]` | `[2.0615, -0.8838]` | `CRITICAL` | `SAFE_HOLD` |
| 10 | 21 (ref 7) | `eval_large_disturbance` | 1.58 | `0.36429` | `0.01468` | `q=[0.151, 0.516], qd=[2.678, 0.668], qdes=[-0.076, 0.518], ee=[0.235, 0, 1.383]` | `[-0.0765, 0.5184]` | `[0.2878, 0.5330]` | `NORMAL` | `SAFE_HOLD` |
| 11 | 21 (ref 7) | `eval_large_disturbance` | 1.30 | `0.36203` | `0.02554` | `q=[0.060, 0.257], qd=[0.877, 2.038], qdes=[-0.194, 0.256], ee=[0.112, 0, 1.435]` | `[-0.3359, 0.3085]` | `[0.0261, 0.3341]` | `NORMAL` | `NORMAL` |
| 12 | 20 (ref 6) | `eval_large_disturbance` | 1.28 | `0.36194` | `0.02931` | `q=[1.153, -0.660], qd=[5.000, -0.915], qdes=[0.949, -0.651], ee=[0.458, 0, 1.211]` | `[1.0899, -0.7226]` | `[1.4518, -0.6933]` | `NORMAL` | `NORMAL` |
| 13 | 21 (ref 7) | `eval_large_disturbance` | 1.60 | `0.34736` | `0.01211` | `q=[0.200, 0.527], qd=[2.278, 0.477], qdes=[-0.076, 0.518], ee=[0.266, 0, 1.368]` | `[-0.0765, 0.5184]` | `[0.2709, 0.5305]` | `NORMAL` | `SAFE_HOLD` |
| 14 | 20 (ref 6) | `eval_large_disturbance` | 1.30 | `0.34724` | `0.03297` | `q=[1.248, -0.679], qd=[4.534, -1.034], qdes=[0.992, -0.682], ee=[0.491, 0, 1.168]` | `[1.1211, -0.7518]` | `[1.4683, -0.7188]` | `NORMAL` | `NORMAL` |
| 15 | 20 (ref 6) | `eval_large_disturbance` | 1.32 | `0.34146` | `0.02493` | `q=[1.333, -0.702], qd=[4.084, -1.239], qdes=[1.032, -0.712], ee=[0.515, 0, 1.128]` | `[1.1502, -0.7799]` | `[1.4916, -0.7550]` | `NORMAL` | `NORMAL` |
| 16 | 20 (ref 6) | `eval_large_disturbance` | 1.50 | `0.33960` | `0.00339` | `q=[1.809, -0.902], qd=[3.493, 0.414], qdes=[1.695, -0.881], ee=[0.575, 0, 0.907]` | `[1.6952, -0.8812]` | `[2.0348, -0.8845]` | `CRITICAL` | `SAFE_HOLD` |
| 17 | 20 (ref 6) | `eval_large_disturbance` | 1.54 | `0.33538` | `0.00437` | `q=[1.943, -0.874], qd=[3.055, 0.686], qdes=[1.695, -0.881], ee=[0.589, 0, 0.821]` | `[1.6952, -0.8812]` | `[2.0306, -0.8768]` | `CRITICAL` | `SAFE_HOLD` |
| 18 | 21 (ref 7) | `eval_large_disturbance` | 1.52 | `0.33379` | `0.03292` | `q=[-0.023, 0.481], qd=[2.629, -0.174], qdes=[-0.076, 0.518], ee=[0.122, 0, 1.420]` | `[-0.0765, 0.5184]` | `[0.2573, 0.5513]` | `CRITICAL` | `SAFE_HOLD` |
| 19 | 20 (ref 6) | `eval_large_disturbance` | 1.34 | `0.33368` | `0.02130` | `q=[1.410, -0.728], qd=[3.645, -1.349], qdes=[1.071, -0.741], ee=[0.533, 0, 1.092]` | `[1.1771, -0.8069]` | `[1.5108, -0.7856]` | `NORMAL` | `NORMAL` |
| 20 | 21 (ref 7) | `eval_large_disturbance` | 1.32 | `0.33321` | `0.02789` | `q=[0.073, 0.295], qd=[0.415, 1.831], qdes=[-0.224, 0.286], ee=[0.132, 0, 1.429]` | `[-0.3703, 0.3374]` | `[-0.0371, 0.3653]` | `NORMAL` | `NORMAL` |

*Root cause of Top 20 overall:* (a) Between `t = 1.22 s` and `1.34 s`, the `+48 Nm` external disturbance accelerates the shoulder rapidly (`qd0` reaches `+5.29 rad/s`, `4.91 sigma` out-of-distribution relative to training), causing the MLP to extrapolate `+0.33..0.39 rad` beyond the teacher setpoint; (b) During `t = 1.50–1.60 s`, `RecoveryManager` freezes `teacher_action` at `hold_targets`, whereas the nominal BC model has no visibility into supervisor `SAFE_HOLD` state.

### 1.2 Top 10 Largest Nominal Errors & Investigation of the `0.17963 rad` Peak

Inspecting the top nominal frames across all **18 zero-disturbance episodes (`3,928` frames)**:

| Nom Rank | Ep (`frame`) | Category | Time (s) | Sh Err (rad) | El Err (rad) | True `qd_des` `[sh, el]` (rad/s) | Window Condition |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **9 (`k=0`)** | **`varied_trajectory`** | **`0.00`** | **`0.17963`** | `0.00922` | `[-1.996, +0.282]` | **4x left-padded `[s_0, s_0, s_0, s_0]`** |
| 2 | 2 (`k=0`) | `multi_start` | `0.00` | `0.13371` | `0.01588` | `[0.000, 0.000]` | 4x left-padded, unblended offset `0.232 rad` |
| 3 | 0 (`k=0`) | `normal` | `0.00` | `0.12792` | `0.07050` | `[+1.649, +2.246]` | 4x left-padded `[s_0, s_0, s_0, s_0]` |
| 4 | 1 (`k=0`) | `multi_start` | `0.00` | `0.12740` | `0.00284` | `[0.000, 0.000]` | 4x left-padded, unblended offset `0.214 rad` |
| 5 | 3 (`k=0`) | `multi_start` | `0.00` | `0.05703` | `0.12732` | `[0.000, 0.000]` | 4x left-padded, unblended offset `0.246 rad` |
| 6 | 3 (`k=1`) | `multi_start` | `0.02` | `0.02348` | `0.12311` | `[-0.072, -0.058]` | 3x left-padded, initial snap velocity `-4.31 rad/s` |
| 7 | 2 (`k=2`) | `multi_start` | `0.04` | `0.11637` | `0.02269` | `[-0.183, -0.165]` | 2x left-padded `[s_0, s_0, s_1, s_2]` |
| 8 | 8 (`k=0`) | `varied_trajectory` | `0.00` | `0.03854` | `0.10946` | `[-0.530, -2.569]` | 4x left-padded `[s_0, s_0, s_0, s_0]` |
| 9 | 5 (`k=1`) | `multi_start` | `0.02` | `0.00416` | `0.09607` | `[-0.101, -0.120]` | 3x left-padded, initial snap velocity `+3.14 rad/s` |
| 10 | 3 (`k=2`) | `multi_start` | `0.04` | `0.04883` | `0.09552` | `[-0.144, -0.116]` | 2x left-padded `[s_0, s_0, s_1, s_2]` |

*(Even ranks 11–20 in nominal runs all sit at `k <= 4`, `t <= 0.08 s`!)*

**Why the `0.17963 rad` peak happens at Episode 9, `t = 0.00`:**
1. At `t = 0.00 s` in Episode 9 (`varied_trajectory`), `q = q_des = [0.1248, 0.3704]`, actual velocity `qd = [0.0, 0.0]`, and true desired trajectory velocity is **`qd_des = [-1.9963 rad/s, +0.2822 rad/s]`**.
2. `SineWaveController.apply()` adds velocity feedforward `((10.2271 + 0.600) / 120.0) * (-1.9963) = -0.18012 rad` on shoulder (`teacher_action[0] = -0.06628 rad`).
3. Because left-edge replication fills the 4-frame buffer with `[s_0, s_0, s_0, s_0]`, consecutive `q_des` entries inside the window show zero change (`d(q_des)/dt = 0`). The BC policy predicts `0.11335 rad` (nearly `q_des = 0.1248 rad`), producing the exact observed shoulder residual of **`0.17963 rad`** (~`10.3°`).
4. Once `t >= 0.06 s` (unpadded 4-frame window `k >= 3`), the shoulder max error across all `3,874` interior nominal frames drops almost in half to **`0.09523 rad`** (`P99 = 0.04265 rad`).

---

## 2. Error Distribution Breakdown (MAE, RMSE, P95, P99, Max)

### 2.1 By Episode Category (`4,932` total frames across `22` episodes)

| Category (Eps / Frames) | Overall MAE | Overall RMSE | P95 | P99 | Max | Shoulder (MAE / RMSE / P95 / Max) | Elbow (MAE / RMSE / P95 / Max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`normal`** (1 / 251) | `0.00787` | `0.01135` | `0.01956` | `0.02995` | `0.12792` | `0.01011 / 0.01410 / 0.02094 / 0.12792` | `0.00563 / 0.00769 / 0.01130 / 0.07050` |
| **`multi_start`** (5 / 1,005) | `0.01118` | `0.01754` | `0.03695` | `0.06355` | `0.13371` | `0.01608 / 0.02200 / 0.03942 / 0.13371` | `0.00629 / 0.01147 / 0.01593 / 0.12732` |
| **`varied_trajectory`** (4 / 804) | `0.00806` | `0.01207` | `0.02122` | `0.03635` | `0.17963` | `0.01034 / 0.01491 / 0.03000 / 0.17963` | `0.00579 / 0.00830 / 0.01433 / 0.10946` |
| **`corrective_movement`** (4 / 964) | `0.00934` | `0.01290` | `0.02949` | `0.03907` | `0.04493` | `0.01323 / 0.01700 / 0.03566 / 0.04493` | `0.00545 / 0.00664 / 0.01294 / 0.02182` |
| **`eval_generalization`** (4 / 904) | `0.01185` | `0.01719` | `0.03880` | `0.04558` | `0.05316` | `0.01894 / 0.02362 / 0.04340 / 0.05316` | `0.00476 / 0.00579 / 0.01110 / 0.01861` |
| **Nominal Combined (18 / 3,928)** | **`0.01003`** | **`0.01502`** | **`0.03451`** | **`0.04377`** | **`0.17963`** | `0.01448 / 0.01953 / 0.03839 / 0.17963` | `0.00559 / 0.00837 / 0.01321 / 0.12732` |
| **`eval_small_disturbance`** (2 / 452) | `0.01961` | `0.03736` | `0.09427` | `0.13847` | `0.22888` | `0.03220 / 0.05181 / 0.10619 / 0.22888` | `0.00702 / 0.01034 / 0.02267 / 0.04977` |
| **`eval_large_disturbance`** (2 / 552) | `0.03393` | `0.08177` | `0.21166` | `0.36150` | `0.39475` | `0.06023 / 0.11510 / 0.30149 / 0.39475` | `0.00762 / 0.01110 / 0.02173 / 0.06655` |
| **Disturbance Combined (4 / 1,004)** | **`0.02748`** | **`0.06561`** | **`0.17015`** | **`0.32604`** | **`0.39475`** | `0.04761 / 0.09216 / 0.22802 / 0.39475` | `0.00735 / 0.01077 / 0.02264 / 0.06655` |

### 2.2 By Window Warmup Phase, Initial Pose Offset, and Trajectory Parameters (Nominal Scenarios)

| Slice | Frames | MAE (rad) | RMSE (rad) | P95 (rad) | P99 (rad) | Max (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Window: First frame (`t = 0.00 s`, 4x padded)** | 18 | `0.04515` | `0.06547` | `0.12937` | `0.16356` | `0.17963` |
| **Window: Early padded (`t = 0.02, 0.04 s`)** | 36 | `0.02675` | `0.03877` | `0.09177` | `0.11832` | `0.12311` |
| **Window: Interior (`t >= 0.06 s`, full 4-frame)** | **3,874** | **`0.00972`** | **`0.01396`** | **`0.03384`** | **`0.04265`** | **`0.09523`** |
| **Init offset `<= 0.02 rad` (on-target)** | 1,055 | `0.00802` | `0.01190` | `0.02066` | `0.03552` | `0.17963` |
| **Init offset `0.02–0.30 rad` (unblended snap)** | 1,457 | `0.01061` | `0.01653` | `0.03652` | `0.04958` | `0.13371` |
| **Init offset `> 0.30 rad` (cosine blended)** | 1,416 | `0.01094` | `0.01547` | `0.03629` | `0.04343` | `0.05316` |
| **Trajectory freq `<= 0.423 Hz` / `> 0.423 Hz`** | 2,014 / 1,914 | `0.01189 / 0.00808` | `0.01708 / 0.01250` | `0.03771 / 0.02232` | `0.04493 / 0.03728` | `0.13371 / 0.17963` |
| **Trajectory amp `<= 0.588 rad` / `> 0.588 rad`** | 2,165 / 1,763 | `0.00914 / 0.01114` | `0.01402 / 0.01617` | `0.03223 / 0.03632` | `0.04373 / 0.04377` | `0.17963 / 0.13371` |
| **Desired velocity `<= 1.060 rad/s` / `> 1.060 rad/s`** | 1,964 / 1,964 | `0.01057 / 0.00950` | `0.01631 / 0.01361` | `0.03709 / 0.03107` | `0.04618 / 0.04142` | `0.13371 / 0.17963` |

### 2.3 By Joint Supervisor State Pair (`4,932` total frames)

| Supervisor State `(Divergence / Recovery)` | Frames | MAE (rad) | RMSE (rad) | P95 (rad) | P99 (rad) | Max (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NORMAL / NORMAL`** | 4,698 | `0.01077` | `0.02204` | `0.03479` | `0.04973` | `0.39475` |
| **`NORMAL / VALIDATING`** | 38 | `0.01224` | `0.02228` | `0.04454` | `0.04532` | `0.04670` |
| **`WARNING / NORMAL`** | 96 | `0.05963` | `0.08333` | `0.10831` | `0.28196` | `0.30663` |
| **`WARNING / SAFE_HOLD`** | 18 | `0.09109` | `0.13498` | `0.26788` | `0.28317` | `0.29112` |
| **`NORMAL / SAFE_HOLD`** | 15 | `0.09206` | `0.16648` | `0.36854` | `0.37817` | `0.38069` |
| **`CRITICAL / SAFE_HOLD`** | 67 | `0.10718` | `0.14949` | `0.27087` | `0.33820` | `0.36632` |

---

## 3. Input Feature Distribution & OOD Analysis

Comparing the **`7,874` training frames** (`35` train episodes from `traces/`) against live shadow inputs:

| Feature (Units) | Train Range `[min, max]` | Train Mean ± Std | Nominal Shadow `[min, max]` | Nom Max `|z|` | Nom OOB % (`|z|>3` count) | Disturbance Shadow `[min, max]` | Dist Max `|z|` | Dist OOB % (`|z|>3` count) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shoulder_pos` (rad)** | `[-1.760, 1.959]` | `+0.108 ± 0.798` | `[-1.815, 1.333]` | `2.41` | `0.36%` (`0`) | `[-1.013, 2.170]` | `2.58` | `3.59%` (`0`) |
| **`elbow_pos` (rad)** | `[-1.953, 1.953]` | `+0.089 ± 0.910` | `[-2.000, 0.898]` | `2.30` | `0.33%` (`0`) | `[-1.113, 0.937]` | `1.32` | `0.00%` (`0`) |
| **`shoulder_vel` (rad/s)** | `[-2.931, 2.936]` | `-0.039 ± 1.086` | `[-2.271, 2.736]` | `2.55` | `0.00%` (`0`) | `[-3.001, 5.292]` | **`4.91`** | `1.79%` (**`9`**) |
| **`elbow_vel` (rad/s)** | `[-4.113, 4.114]` | `+0.013 ± 1.486` | `[-4.313, 3.140]` | `2.91` | `0.03%` (`0`) | `[-2.719, 2.395]` | `1.84` | `0.00%` (`0`) |
| **`desired_shoulder` (rad)** | `[-1.732, 1.950]` | `+0.108 ± 0.794` | `[-1.815, 1.321]` | `2.42` | `0.43%` (`0`) | `[-1.001, 1.755]` | `2.07` | `0.00%` (`0`) |
| **`desired_elbow` (rad)** | `[-1.950, 1.950]` | `+0.089 ± 0.909` | `[-2.000, 0.896]` | `2.30` | `0.33%` (`0`) | `[-1.119, 0.933]` | `1.33` | `0.00%` (`0`) |
| **`ee_x` (m)** | `[-0.650, 0.649]` | `+0.035 ± 0.385` | `[-0.649, 0.640]` | `1.78` | `0.00%` (`0`) | `[-0.587, 0.636]` | `1.62` | `0.00%` (`0`) |
| **`ee_y` (m)** | `[0.000, 0.000]` | `0.000 ± 1.000` | `[0.000, 0.000]` | `0.00` | `0.00%` (`0`) | `[0.000, 0.000]` | `0.00` | `0.00%` (`0`) |
| **`ee_z` (m)** | `[0.379, 1.450]` | `+1.183 ± 0.228` | `[0.639, 1.450]` | `2.38` | `0.00%` (`0`) | `[0.679, 1.450]` | `2.21` | `0.00%` (`0`) |

**Distribution Conclusions:**
1. **Nominal Scenarios are Well Within Distribution:** Zero nominal frames exceed `|z| > 3.0`, and `< 0.44%` slightly exceed exact training min/max near workspace bounds (`-2.0 rad`).
2. **Episode-Boundary Handling Verified:** `reset_episode()` clears `deque(maxlen=4)` cleanly between episodes, preventing cross-episode state leakage; `0` interior spikes come from episode transitions.
3. **First-Frame & Desired-Velocity Pattern:** `t = 0.00` left-edge padding is the sole reason nominal max error reaches `0.17963 rad`, whereas blended start (`corrective_movement`) and `eval_generalization` (with `blend_duration_s = 0.8 s`, where `qd_des(0) = 0`) keep max nominal error at **`0.04493 rad`** and **`0.05316 rad`**, respectively.
4. **Disturbance Velocity OOD:** `48 Nm` external torque pushes `shoulder_vel` to `4.91 sigma` (`+5.29 rad/s`, `9` frames `> 3 sigma`), explaining high open-loop action divergence during impacts before `SAFE_HOLD` stabilizes the arm.

---

## 4. Command Validation (`4,932` Live Predictions)

| Validation Criterion | Observed Result | Status |
| :--- | :--- | :---: |
| **Finiteness (`NaN` / `Inf`)** | `0` non-finite predictions across all `4,932` steps (`9,864` scalar commands) | **PASS** |
| **Shoulder ctrl bounds (`[-2.25, +2.25]` rad)** | Observed `[-1.77424, +2.06153]` rad (`0` violations) | **PASS** |
| **Elbow ctrl bounds (`[-2.25, +2.25]` rad)** | Observed `[-1.98527, +0.92197]` rad (`0` violations) | **PASS** |
| **Actuator Units Consistency** | Matches MuJoCo position-servo `ctrl` units (**radians**, `ctrllimited=True`) | **PASS** |
| **Normalization Consistency** | `load_shadow_weights_and_stats()` enforces `allclose(..., atol=1e-6)` between `bc_checkpoint.pt` and `normalization_stats.json`; NumPy shadow output matches PyTorch `TemporalBCMLP` within `< 1e-6` | **PASS** |

---

## 5. Required Safeguards for Future Simulation-Only Closed-Loop Experiment

Before allowing the BC policy to drive `data.ctrl` in a supervised simulation-only test, all of the following runtime gates **must** be wired cleanly around the policy wrapper without altering `RecoveryManager`, `DivergenceMonitor`, or `SineWaveController`:

1. **Supervisor Mode Gate (`NORMAL` Only):** Allow BC control **only** when `DivergenceMonitor.state == NORMAL` **and** `RecoveryManager.state == NORMAL` (and `is_observation_fresh == True`). Any `WARNING`/`CRITICAL` or recovery state blocks BC output. *(Recommended startup refinement: hold on `SineWaveController` or blended warm-up during the first 3 padded frames `t < 0.06 s` to bypass the `0.180 rad` left-padding spike, then switch smoothly or evaluate both warm-started and cold-started closed-loop runs.)*
2. **Unchanged `RecoveryManager` Authority:** `RecoveryManager` retains absolute authority over `SAFE_HOLD`, bounded hold commands, stability checks, and `NORMAL` transitions; BC never touches recovery logic or thresholds.
3. **Invalid Observation / OOD Fallback:** Check finite observation values (`np.all(np.isfinite(state))`) and freshness (`is_observation_fresh`). Trigger immediate automatic fallback to `SineWaveController` if an observation is stale, out-of-order, non-finite, or exceeds safe normalized Z-score limits (e.g., `|z| > 4.0`).
4. **Inference Latency Budget Guard:** Measure `perf_counter` latency per `50 Hz` step; if inference exceeds a strict budget (e.g., `> 5.0 ms` out of `20.0 ms`, well above observed `0.042 ms` mean / `2.25 ms` max), immediately fall back to `SineWaveController` for that step (and latch fallback on repeated overruns).
5. **Explicit Output Command Bounding & Rate Limiting:** Verify finiteness and clamp predicted `ctrl` strictly inside `[-JOINT_LIMIT_RAD, +JOINT_LIMIT_RAD]` (`[-2.25, +2.25]` rad) plus a per-step slew limit relative to previous `ctrl` before writing `data.actuator(...).ctrl[0]`.
6. **Continuous `DivergenceMonitor` Active:** Run `DivergenceMonitor` at `50 Hz` comparing actual joint positions against the desired reference trajectory (`SineWaveController.commanded_positions(t)`), never against the policy's own actions, so policy drift triggers `WARNING`/`CRITICAL`/`SAFE_HOLD` normally.
7. **Full Telemetry Recording:** Log simulation timestamps, `observation_state`, active control source (`"bc_policy"`, `"teacher_fallback"`, `"recovery_safe_hold"`), predicted BC action, teacher reference action, applied `ctrl`, latency, divergence state, and recovery state.
8. **Hot Fallback to Original Controller:** `SineWaveController` continues running step-synchronized reference calculation (`target_at(t)`) at every step so instantaneous fallback causes zero controller jump.

---

## 6. Final Decision: **READY (Conditionally Ready for Supervised Simulation-Only Closed-Loop Experiment)**

- **Ready for:** A **supervised, simulation-only closed-loop MuJoCo experiment** governed by `DivergenceMonitor`, unmodified `RecoveryManager`, and the 8 runtime safeguards in Section 5.
  - **Evidence:** Interior `50 Hz` tracking prediction error across `3,874` nominal frames is `MAE = 0.00972 rad` (`0.56°`), `RMSE = 0.01396 rad`, `P99 = 0.04265 rad`, `Max = 0.09523 rad` (below `0.120 rad` `WARNING`), `0` non-finite or out-of-limit commands in `4,932` predictions, and `0.042 ms` mean inference latency (`0.21%` of the `20 ms` step budget).
- **Not Ready for:** Unsupervised control or disturbance recovery without `RecoveryManager` and fallback guards, due to first-frame padding spikes (`up to 0.17963 rad` on unblended high-initial-velocity trajectories), velocity OOD (`4.91 sigma` under `48 Nm` impacts), and `SAFE_HOLD` divergence (`0.10202 rad` MAE).

---

## 7. Automated Test Suite Results

*(Executed cleanly across both environments; zero model weights, traces, or simulation behaviors were altered.)*
- **`.venv` (`.\.venv\Scripts\pytest.exe -v`, Python `3.11.9`, `mujoco 4.2.0`):** **`57 passed, 5 skipped in 7.36s`** (`0` failed). All simulation, supervision, recovery, reliability, trace recorder, dataset audit, demo runner, schema guard, and MuJoCo shadow non-interference tests passed; `5` `lerobot`/`torch`-dependent tests skipped cleanly via `pytest.importorskip`.
- **`.venv-lerobot` (`.\.venv-lerobot\Scripts\pytest.exe -v tests\test_lerobot_converter.py tests\test_bc_model.py tests\test_shadow_mode.py`, Python `3.12.16`, `lerobot 0.7.1`, `torch 2.15.0+cpu`):** **`15 passed, 4 skipped in 12.64s`** (`0` failed). All converter, BC training/evaluation, and cross-framework `< 1e-6` parity checks passed; `4` `mujoco`-dependent shadow tests skipped (already verified in `.venv`).
