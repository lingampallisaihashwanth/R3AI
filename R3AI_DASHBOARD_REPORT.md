# R3AI Milestone 12A — Live Monitoring Dashboard Report

**Status:** COMPLETE — Real-time, strictly read-only `10 Hz` dark control-room dashboard verified alongside the MuJoCo interactive viewer and frozen `BC v3-C` (`artifacts/bc_v3/v3_c/`).

---

## 1. Architecture & Non-Interference Design

Implemented in [r3ai/live_dashboard.py](file:///C:/Users/linga/Documents/R3AI/R3AI/r3ai/live_dashboard.py) using only Python standard-library primitives (`threading.RLock`, `collections.deque`, `http.server.ThreadingHTTPServer`, `json`, `webbrowser`) — zero external package installations and zero OpenGL/Tkinter thread conflicts with MuJoCo's GLFW viewer window.

- **Decoupled Physics & UI Cadence**:
  - `500 Hz` MuJoCo stepping runs untouched.
  - On `50 Hz` monitor ticks (`_publish_dashboard_sample` in [simulation.py](file:///C:/Users/linga/Documents/R3AI/R3AI/r3ai/simulation.py)), only immutable float/string scalar snapshots and incremental events (`ENABLE`, `DISABLE`, `WARNING`, `CRITICAL`, `OOD`, `SLEW`, `SAFE_HOLD`, `RECOVERY_COMPLETE`) are copied under lock into `TelemetryStore`.
  - Rolling joint MAE and RMSE accumulate over a sliding `100`-sample (`2.0 s`) window; time-series chart ring buffers append at `10 Hz` (`0.10 s` cadence, bounded to `600` points), and the browser dashboard polls `GET /api/telemetry` at `10 Hz` (`100 ms`).
- **Strictly Read-Only Boundary**:
  - `TelemetryStore` and `LiveDashboardServer` hold zero references to `mujoco.MjModel`, `mujoco.MjData`, `SupervisedBCV3Controller`, `RecoveryManager`, or `DivergenceMonitor`. They cannot modify actuator commands (`data.ctrl`), joint states, predictions, divergence thresholds, or recovery state.
- **Clean Lifecycle & Shutdown**:
  - `LiveDashboardServer.start()` binds `127.0.0.1:<port>` (default `8765`, auto-falling back to OS ephemeral port `0` if busy) in a daemon thread; `run_simulation()`'s `finally:` block marks `COMPLETED (<reason>)` and stops/joins the HTTP thread cleanly on exit or early viewer close.

---

## 2. Implemented Control-Room Panels & Live Charts

Dark control-room HTML5/CSS3/Canvas UI served at `/` (`build_dashboard_html()`):
1. **AI Policy Panel**: `BC v3-C` model name, policy status badge (`ACTIVE`, `WARMUP`, `FALLBACK`, `OVERRIDDEN`, `DISABLED`), warmup progress (`COMPLETE (4/4, >= 0.06s)`), active control duration (`s`), inference latency (`ms`), and current controller authority.
2. **Robot State Panel**: shoulder & elbow actual position (`rad`), desired position (`rad`), and angular velocity (`rad/s`).
3. **Tracking Panel**: actual vs desired joint pairs, per-joint & max tracking errors (`rad`), and live end-effector `(x, y, z)` coordinates (`m`).
4. **Supervisor Panel**: `DivergenceMonitor` state, `RecoveryManager` state, current active safety gate, current fallback reason, and last timestamped transition.
5. **Performance Panel**: latest latency, mean latency, P95 latency (`ms`), rolling joint MAE/RMSE (`rad`), and post-warmup BC uptime (`%`).
6. **Safety Event Panel**: scrollable chronological feed of `ENABLE`, `DISABLE`, `WARNING`, `CRITICAL`, `OOD`, `SLEW`, `SAFE_HOLD`, and `RECOVERY_COMPLETE` events.
7. **Live Updating `10 Hz` Charts (`5` canvases)**:
   - Shoulder actual vs desired position (`rad`)
   - Elbow actual vs desired position (`rad`)
   - Joint tracking error (`rad`, with `0.12 rad` WARNING & `0.32 rad` CRITICAL guide lines)
   - Inference latency (`ms`, with `5.0 ms` threshold guide line)
   - Policy / controller authority timeline (`2 = BC v3-C`, `1 = Reference / Warmup / Fallback`, `0 = RecoveryManager`)

---

## 3. CLI Usage & Help Verification

Run alongside the interactive MuJoCo viewer with frozen BC v3-C:
```powershell
.\.venv\Scripts\python.exe main.py --bc-v3-control --dashboard --duration 60
```
Additional flags (`--help`): `--dashboard-port` (default `8765`), `--no-dashboard-browser` (headless/automated checks). Kept disabled by default so baseline `main.py` runs unchanged.

---

## 4. Verification Results (`tests/test_live_dashboard.py`)

Verified in [tests/test_live_dashboard.py](file:///C:/Users/linga/Documents/R3AI/R3AI/tests/test_live_dashboard.py):
- **Flag Defaults & Help**: `enable_dashboard` defaults to `False`; `--dashboard` and `--dashboard-port` documented cleanly in `main.py --help`.
- **Missing Telemetry & Baseline Mode**: pre-telemetry `TelemetryStore` returns valid `200` / JSON with `None` fields and empty series (no `NaN`s); `--dashboard` without BC displays `policy_status="DISABLED"`. Also explicitly verifies `OOD` and `SLEW` event classification.
- **Dashboard Data Accuracy & Live HTTP Updates**: concurrent HTTP polling at `20 Hz` during live `BC v3-C` execution observes monotonically advancing `sim_time`, exact agreement with `StateMonitor` (`< 1e-6`) & `SupervisedBCV3Controller`, `10 Hz` chart cadence, and `is_running == False` after `stop()`.
- **Simulation Non-Interference & Safety Under Disturbance**: matched disturbed `BC v3-C` runs (`3.6 s`, `+50 Nm`) with and without an active `--dashboard` server produce **bit-for-bit identical** joint positions, velocities, end-effector coordinates, `DivergenceMonitor` states, `RecoveryManager` transitions (`1 SAFE_HOLD`, `1` completion), and actuator control histories while logging `ENABLE`, `DISABLE`, `WARNING`, `CRITICAL`, `SAFE_HOLD`, and `RECOVERY_COMPLETE`.
- **Interactive MuJoCo Viewer + Dashboard**: `main.py --bc-v3-control --dashboard --no-dashboard-browser --dashboard-port 0 --duration 0.5` exits cleanly (`0`), prints `[DASHBOARD] Live R3AI Control Room (10 Hz): http://127.0.0.1:<port>/`, enables `BC v3-C`, and leaves `artifacts/bc_v3/v3_c/` SHA-256 hashes unchanged.
