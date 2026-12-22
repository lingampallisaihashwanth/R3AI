"""Milestone 12A: Strictly read-only 10 Hz Live Monitoring Dashboard for R3AI."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time
from typing import Any
import webbrowser


@dataclass(frozen=True)
class DashboardEvent:
    """Immutable timestamped safety/policy event shown in the Safety Event Panel."""

    sim_time: float
    wall_timestamp: str
    category: str  # ENABLE | DISABLE | WARNING | CRITICAL | OOD | SLEW | SAFE_HOLD | RECOVERY_COMPLETE | FALLBACK
    severity: str  # info | warn | critical | ok
    source: str
    message: str


def _classify_bc_event_category(event_type: str, reason: str) -> tuple[str, str]:
    if event_type == "ENABLE":
        return "ENABLE", "ok"
    if event_type == "DISABLE":
        return "DISABLE", "warn"
    if reason == "INPUT_OOD_RANGE":
        return "OOD", "warn"
    if reason == "SLEW_LIMIT_EXCEEDED":
        return "SLEW", "warn"
    if "SAFE_HOLD" in reason or "RECOVERY" in reason:
        return "SAFE_HOLD", "critical"
    return "FALLBACK", "warn"


def _compute_current_safety_gate(
    *,
    policy_enabled_flag: bool,
    warmup_complete: bool,
    divergence_state: str,
    recovery_state: str,
    fallback_reason: str | None,
    is_observation_fresh: bool,
) -> str:
    if recovery_state != "NORMAL":
        return f"RECOVERY_PRIORITY ({recovery_state})"
    if not is_observation_fresh:
        return "FRESHNESS_GATE (STALE_OBSERVATION)"
    if divergence_state != "NORMAL":
        return f"DIVERGENCE_GATE ({divergence_state})"
    if fallback_reason:
        return f"FALLBACK_LATCHED ({fallback_reason})"
    if policy_enabled_flag and not warmup_complete:
        return "WARMUP_GATE (< 0.06s)"
    if policy_enabled_flag:
        return "ALL GATES CLEAR"
    return "POLICY_DISABLED"


def _compute_authority_code(active_writer: str, recovery_state: str) -> int:
    """Numeric code for authority timeline chart: 2=BC, 1=Reference/Warmup, 0=Recovery."""
    if active_writer == "recovery_manager" or recovery_state != "NORMAL":
        return 0
    if active_writer == "bc_policy":
        return 2
    return 1


def _authority_label(active_writer: str, recovery_state: str, warmup_complete: bool, fallback_reason: str | None) -> str:
    if active_writer == "recovery_manager" or recovery_state != "NORMAL":
        return f"RecoveryManager ({recovery_state})"
    if active_writer == "bc_policy":
        return "BC v3-C Policy"
    if fallback_reason:
        return "SineWaveController (Fallback)"
    if not warmup_complete:
        return "SineWaveController (Warmup)"
    return "SineWaveController (Nominal)"


class TelemetryStore:
    """Thread-safe, strictly read-only telemetry store separating physics from ~10 Hz UI reads."""

    def __init__(
        self,
        *,
        model_name: str = "BC v3-C (Residual-Anchor 11-D MLP)",
        policy_enabled_mode: bool = False,
        checkpoint_path: str | None = None,
        rolling_window_samples: int = 100,
        chart_history_len: int = 600,
        max_events: int = 200,
        chart_publish_hz: float = 10.0,
    ) -> None:
        self._lock = threading.RLock()
        self._model_name = model_name
        self._policy_enabled_mode = bool(policy_enabled_mode)
        self._checkpoint_path = checkpoint_path or "None (Baseline Controller)"
        self._chart_min_dt = 1.0 / max(1.0, float(chart_publish_hz))
        self._last_chart_sim_time: float | None = None
        self._last_state_sim_time: float = 0.0

        self._rolling_abs_sq: deque[tuple[float, float]] = deque(maxlen=max(1, int(rolling_window_samples)))
        self._chart_points: deque[dict[str, Any]] = deque(maxlen=max(10, int(chart_history_len)))
        self._events: deque[DashboardEvent] = deque(maxlen=max(10, int(max_events)))

        self._latest_snapshot: dict[str, Any] = self._build_empty_snapshot()
        self._status_flag: str = "INITIALIZING"
        self._last_transition: str = "None (steady NORMAL)"
        self._update_count: int = 0

    def _build_empty_snapshot(self) -> dict[str, Any]:
        return {
            "telemetry_available": False,
            "simulation_status": "INITIALIZING",
            "sim_time": 0.0,
            "update_count": 0,
            "ai_policy": {
                "model_name": self._model_name if self._policy_enabled_mode else "Baseline ReferenceOnly",
                "checkpoint_path": self._checkpoint_path,
                "policy_enabled_mode": self._policy_enabled_mode,
                "policy_status": "WARMUP" if self._policy_enabled_mode else "DISABLED",
                "warmup_status": "PENDING (0/4 frames, 0.00/0.06s)" if self._policy_enabled_mode else "N/A",
                "warmup_complete": False,
                "active_control_duration_s": 0.0,
                "inference_latency_ms": None,
                "current_controller_authority": "Waiting for telemetry",
            },
            "robot_state": {
                "shoulder_actual_rad": None,
                "shoulder_desired_rad": None,
                "shoulder_velocity_rad_s": None,
                "elbow_actual_rad": None,
                "elbow_desired_rad": None,
                "elbow_velocity_rad_s": None,
            },
            "tracking": {
                "shoulder_error_rad": None,
                "elbow_error_rad": None,
                "max_abs_error_rad": None,
                "end_effector_x_m": None,
                "end_effector_y_m": None,
                "end_effector_z_m": None,
            },
            "supervisor": {
                "divergence_state": "UNKNOWN",
                "recovery_state": "UNKNOWN",
                "is_observation_fresh": True,
                "current_safety_gate": "WAITING_FOR_TELEMETRY",
                "current_fallback_reason": None,
                "last_supervisor_transition": "None",
            },
            "performance": {
                "latest_latency_ms": None,
                "mean_latency_ms": None,
                "p95_latency_ms": None,
                "rolling_joint_mae_rad": None,
                "rolling_joint_rmse_rad": None,
                "bc_uptime_pct": 0.0,
                "bc_steps": 0,
                "teacher_steps": 0,
                "recovery_steps": 0,
            },
            "events": [],
            "charts": {
                "sim_time": [],
                "shoulder_actual": [],
                "shoulder_desired": [],
                "elbow_actual": [],
                "elbow_desired": [],
                "shoulder_error": [],
                "elbow_error": [],
                "latency_ms": [],
                "authority_code": [],
            },
        }

    def publish_sample(
        self,
        *,
        sim_time: float,
        joint_positions: Sequence[float],
        desired_positions: Sequence[float],
        joint_velocities: Sequence[float],
        end_effector_pos: Sequence[float],
        divergence_state: str,
        recovery_state: str,
        is_observation_fresh: bool,
        active_writer: str,
        warmup_complete: bool,
        distinct_frames_observed: int,
        warmup_frames_required: int,
        warmup_duration_s: float,
        bc_steps: int,
        teacher_steps: int,
        recovery_steps: int,
        latest_latency_ms: float | None,
        mean_latency_ms: float | None,
        p95_latency_ms: float | None,
        fallback_reason: str | None,
        new_bc_events: Sequence[tuple[float, str, str, str, str]] = (),
        new_div_events: Sequence[tuple[float, str, str, str, str]] = (),
        new_rec_events: Sequence[tuple[float, str, str, str, str]] = (),
    ) -> None:
        """Store an immutable snapshot copy from 50 Hz telemetry and throttle chart appends to ~10 Hz."""
        sim_t = float(sim_time)
        q_sh, q_el = float(joint_positions[0]), float(joint_positions[1])
        qd_sh, qd_el = float(joint_velocities[0]), float(joint_velocities[1])
        qdes_sh, qdes_el = float(desired_positions[0]), float(desired_positions[1])
        ee_x, ee_y, ee_z = float(end_effector_pos[0]), float(end_effector_pos[1]), float(end_effector_pos[2])

        err_sh = abs(q_sh - qdes_sh)
        err_el = abs(q_el - qdes_el)
        max_err = max(err_sh, err_el)
        sample_mae = 0.5 * (err_sh + err_el)
        sample_mse = 0.5 * (err_sh * err_sh + err_el * err_el)

        with self._lock:
            self._update_count += 1
            self._status_flag = "RUNNING"
            self._last_state_sim_time = sim_t
            self._rolling_abs_sq.append((sample_mae, sample_mse))

            n_roll = len(self._rolling_abs_sq)
            roll_mae = float(sum(x[0] for x in self._rolling_abs_sq) / n_roll)
            roll_rmse = float(math.sqrt(sum(x[1] for x in self._rolling_abs_sq) / n_roll))

            for et, wts, ev_type, reason, msg in new_bc_events:
                cat, sev = _classify_bc_event_category(ev_type, reason)
                self._events.append(
                    DashboardEvent(
                        sim_time=float(et),
                        wall_timestamp=str(wts),
                        category=cat,
                        severity=sev,
                        source="BCController",
                        message=str(msg),
                    )
                )

            for et, wts, prev_st, new_st, msg in new_div_events:
                cat = "CRITICAL" if new_st == "CRITICAL" else ("WARNING" if new_st == "WARNING" else "DIV_NORMAL")
                sev = "critical" if new_st == "CRITICAL" else ("warn" if new_st == "WARNING" else "ok")
                self._last_transition = f"t={et:6.2f}s Divergence: {prev_st} -> {new_st}"
                self._events.append(
                    DashboardEvent(
                        sim_time=float(et),
                        wall_timestamp=str(wts),
                        category=cat,
                        severity=sev,
                        source="DivergenceMonitor",
                        message=str(msg),
                    )
                )

            for et, wts, prev_st, new_st, msg in new_rec_events:
                if new_st in ("SAFE_HOLD", "FAULT_LATCHED"):
                    cat, sev = new_st, "critical"
                elif new_st == "NORMAL" and prev_st != "NORMAL":
                    cat, sev = "RECOVERY_COMPLETE", "ok"
                else:
                    cat, sev = "RECOVERY_STATE", "warn"
                self._last_transition = f"t={et:6.2f}s Recovery: {prev_st} -> {new_st}"
                self._events.append(
                    DashboardEvent(
                        sim_time=float(et),
                        wall_timestamp=str(wts),
                        category=cat,
                        severity=sev,
                        source="RecoveryManager",
                        message=str(msg),
                    )
                )

            # Determine AI Policy status & uptime.
            if not self._policy_enabled_mode:
                p_status = "DISABLED"
                w_status = "N/A (Baseline)"
            elif recovery_state != "NORMAL":
                p_status = "OVERRIDDEN"
                w_status = "COMPLETE" if warmup_complete else f"WARMING ({distinct_frames_observed}/{warmup_frames_required})"
            elif fallback_reason is not None and active_writer != "bc_policy":
                p_status = "FALLBACK"
                w_status = "COMPLETE" if warmup_complete else f"INTERRUPTED"
            elif active_writer == "bc_policy":
                p_status = "ACTIVE"
                w_status = f"COMPLETE ({warmup_frames_required}/{warmup_frames_required}, >= {warmup_duration_s:.2f}s)"
            elif not warmup_complete:
                p_status = "WARMUP"
                w_status = f"WARMING ({distinct_frames_observed}/{warmup_frames_required}, {min(sim_t, warmup_duration_s):.2f}/{warmup_duration_s:.2f}s)"
            else:
                p_status = "STANDBY"
                w_status = "COMPLETE"

            total_steps = max(1, int(bc_steps) + int(teacher_steps) + int(recovery_steps))
            post_warmup_steps = max(1, total_steps - 30) if self._policy_enabled_mode else total_steps
            uptime_pct = float(min(100.0, 100.0 * int(bc_steps) / post_warmup_steps)) if self._policy_enabled_mode else 0.0
            active_dur_s = float(bc_steps) * 0.002

            # Append to chart ring buffer at ~10 Hz (0.10s cadence), always accepting t=0 or forced transitions.
            should_append_chart = (
                self._last_chart_sim_time is None
                or (sim_t - self._last_chart_sim_time) >= (self._chart_min_dt - 1e-6)
                or sim_t < self._last_chart_sim_time
            )
            if should_append_chart:
                self._last_chart_sim_time = sim_t
                self._chart_points.append(
                    {
                        "sim_time": round(sim_t, 3),
                        "shoulder_actual": round(q_sh, 5),
                        "shoulder_desired": round(qdes_sh, 5),
                        "elbow_actual": round(q_el, 5),
                        "elbow_desired": round(qdes_el, 5),
                        "shoulder_error": round(err_sh, 5),
                        "elbow_error": round(err_el, 5),
                        "latency_ms": round(float(latest_latency_ms), 4) if latest_latency_ms is not None else 0.0,
                        "authority_code": _compute_authority_code(active_writer, recovery_state),
                    }
                )

            safety_gate = _compute_current_safety_gate(
                policy_enabled_flag=self._policy_enabled_mode,
                warmup_complete=warmup_complete,
                divergence_state=divergence_state,
                recovery_state=recovery_state,
                fallback_reason=fallback_reason,
                is_observation_fresh=is_observation_fresh,
            )

            self._latest_snapshot = {
                "telemetry_available": True,
                "simulation_status": self._status_flag,
                "sim_time": sim_t,
                "update_count": self._update_count,
                "ai_policy": {
                    "model_name": self._model_name if self._policy_enabled_mode else "Baseline ReferenceController",
                    "checkpoint_path": self._checkpoint_path,
                    "policy_enabled_mode": self._policy_enabled_mode,
                    "policy_status": p_status,
                    "warmup_status": w_status,
                    "warmup_complete": bool(warmup_complete),
                    "active_control_duration_s": active_dur_s,
                    "inference_latency_ms": float(latest_latency_ms) if latest_latency_ms is not None else None,
                    "current_controller_authority": _authority_label(
                        active_writer, recovery_state, warmup_complete, fallback_reason
                    ),
                },
                "robot_state": {
                    "shoulder_actual_rad": q_sh,
                    "shoulder_desired_rad": qdes_sh,
                    "shoulder_velocity_rad_s": qd_sh,
                    "elbow_actual_rad": q_el,
                    "elbow_desired_rad": qdes_el,
                    "elbow_velocity_rad_s": qd_el,
                },
                "tracking": {
                    "shoulder_error_rad": err_sh,
                    "elbow_error_rad": err_el,
                    "max_abs_error_rad": max_err,
                    "end_effector_x_m": ee_x,
                    "end_effector_y_m": ee_y,
                    "end_effector_z_m": ee_z,
                },
                "supervisor": {
                    "divergence_state": str(divergence_state),
                    "recovery_state": str(recovery_state),
                    "is_observation_fresh": bool(is_observation_fresh),
                    "current_safety_gate": safety_gate,
                    "current_fallback_reason": fallback_reason,
                    "last_supervisor_transition": self._last_transition,
                },
                "performance": {
                    "latest_latency_ms": float(latest_latency_ms) if latest_latency_ms is not None else None,
                    "mean_latency_ms": float(mean_latency_ms) if mean_latency_ms is not None else None,
                    "p95_latency_ms": float(p95_latency_ms) if p95_latency_ms is not None else None,
                    "rolling_joint_mae_rad": roll_mae,
                    "rolling_joint_rmse_rad": roll_rmse,
                    "bc_uptime_pct": uptime_pct,
                    "bc_steps": int(bc_steps),
                    "teacher_steps": int(teacher_steps),
                    "recovery_steps": int(recovery_steps),
                },
                "events": [asdict(ev) for ev in list(self._events)[-60:]][::-1],
                "charts": {
                    "sim_time": [p["sim_time"] for p in self._chart_points],
                    "shoulder_actual": [p["shoulder_actual"] for p in self._chart_points],
                    "shoulder_desired": [p["shoulder_desired"] for p in self._chart_points],
                    "elbow_actual": [p["elbow_actual"] for p in self._chart_points],
                    "elbow_desired": [p["elbow_desired"] for p in self._chart_points],
                    "shoulder_error": [p["shoulder_error"] for p in self._chart_points],
                    "elbow_error": [p["elbow_error"] for p in self._chart_points],
                    "latency_ms": [p["latency_ms"] for p in self._chart_points],
                    "authority_code": [p["authority_code"] for p in self._chart_points],
                },
            }

    def mark_finished(self, reason: str = "completed") -> None:
        with self._lock:
            self._status_flag = f"COMPLETED ({reason})"
            self._latest_snapshot["simulation_status"] = self._status_flag

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe JSON-serializable deep snapshot copy."""
        with self._lock:
            return json.loads(json.dumps(self._latest_snapshot))


def build_dashboard_html() -> str:
    """Return modern dark AI-robotics control-room HTML/CSS/Canvas dashboard page."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>R3AI Control Room — BC v3-C Live Telemetry</title>
<style>
  :root {
    --bg: #080d18;
    --panel: #101727;
    --panel-alt: #141d31;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --indigo: #a78bfa;
    --emerald: #10b981;
    --amber: #f59e0b;
    --crimson: #ef4444;
    --slate: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 14px 18px;
    background: radial-gradient(circle at top right, #111c33 0%, var(--bg) 58%);
    color: var(--text);
    font-family: "Segoe UI", Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13px;
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 16px; margin-bottom: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 10px var(--emerald); }
  .title { font-size: 15px; font-weight: 700; letter-spacing: 0.4px; }
  .subtitle { color: var(--muted); font-size: 12px; }
  .top-right { display: flex; align-items: center; gap: 14px; font-variant-numeric: tabular-nums; }
  .mono { font-family: "Cascadia Mono", Consolas, "Courier New", monospace; font-variant-numeric: tabular-nums; }
  .pill {
    display: inline-block; padding: 3px 9px; border-radius: 999px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase;
    border: 1px solid transparent;
  }
  .pill-ok { background: rgba(16,185,129,0.16); color: #34d399; border-color: rgba(16,185,129,0.4); }
  .pill-warn { background: rgba(245,158,11,0.16); color: #fbbf24; border-color: rgba(245,158,11,0.4); }
  .pill-crit { background: rgba(239,68,68,0.18); color: #f87171; border-color: rgba(239,68,68,0.45); }
  .pill-info { background: rgba(56,189,248,0.14); color: #7dd3fc; border-color: rgba(56,189,248,0.35); }
  .pill-muted { background: rgba(100,116,139,0.18); color: #cbd5e1; border-color: rgba(100,116,139,0.35); }
  .grid-panels {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }
  .card h2 {
    margin: 0 0 10px 0; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.9px; color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .kv-grid { display: grid; grid-template-columns: 1fr auto; row-gap: 6px; column-gap: 12px; align-items: center; }
  .k { color: var(--muted); }
  .v { font-weight: 600; text-align: right; }
  .event-list {
    max-height: 175px; overflow-y: auto; background: var(--panel-alt);
    border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
  }
  .ev-row {
    display: grid; grid-template-columns: 62px 92px 1fr; gap: 8px;
    padding: 4px 2px; border-bottom: 1px solid rgba(30,41,59,0.65); font-size: 12px; align-items: center;
  }
  .ev-row:last-child { border-bottom: none; }
  .grid-charts {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px;
  }
  .chart-wide { grid-column: 1 / -1; }
  canvas { width: 100%; height: 185px; display: block; border-radius: 6px; background: #0a101d; border: 1px solid #182235; }
  .legend { display: flex; gap: 12px; font-size: 11px; color: var(--muted); font-weight: 500; text-transform: none; letter-spacing: 0; }
  @media (max-width: 1120px) {
    .grid-panels { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 760px) {
    .grid-panels, .grid-charts { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <div id="conn-dot" class="dot"></div>
      <div>
        <div class="title">R3AI SUPERVISED ROBOTICS CONTROL ROOM</div>
        <div class="subtitle" id="sub-title">Model: artifacts/bc_v3/v3_c | Refresh: 10 Hz read-only</div>
      </div>
    </div>
    <div class="top-right">
      <div>Sim Time: <span id="hdr-sim-time" class="mono">0.00 s</span></div>
      <span id="hdr-sim-status" class="pill pill-muted">INITIALIZING</span>
    </div>
  </div>

  <div class="grid-panels">
    <div class="card">
      <h2><span>1. AI Policy Panel</span><span id="p-status-pill" class="pill pill-muted">DISABLED</span></h2>
      <div class="kv-grid">
        <span class="k">Model Name</span><span class="v mono" id="p-model">—</span>
        <span class="k">Policy Status</span><span class="v mono" id="p-status">—</span>
        <span class="k">Warmup Status</span><span class="v mono" id="p-warmup">—</span>
        <span class="k">Active Control Duration</span><span class="v mono" id="p-active-dur">—</span>
        <span class="k">Inference Latency</span><span class="v mono" id="p-lat">—</span>
        <span class="k">Controller Authority</span><span class="v mono" id="p-auth">—</span>
      </div>
    </div>

    <div class="card">
      <h2><span>2. Robot State Panel</span><span class="pill pill-info">50 Hz Read-Only</span></h2>
      <div class="kv-grid">
        <span class="k">Shoulder Actual</span><span class="v mono" id="r-sh-act">—</span>
        <span class="k">Shoulder Desired</span><span class="v mono" id="r-sh-des">—</span>
        <span class="k">Shoulder Velocity</span><span class="v mono" id="r-sh-vel">—</span>
        <span class="k">Elbow Actual</span><span class="v mono" id="r-el-act">—</span>
        <span class="k">Elbow Desired</span><span class="v mono" id="r-el-des">—</span>
        <span class="k">Elbow Velocity</span><span class="v mono" id="r-el-vel">—</span>
      </div>
    </div>

    <div class="card">
      <h2><span>3. Tracking Panel</span><span class="pill pill-info">Joint + EE</span></h2>
      <div class="kv-grid">
        <span class="k">Shoulder (Act / Des)</span><span class="v mono" id="t-sh-pair">—</span>
        <span class="k">Elbow (Act / Des)</span><span class="v mono" id="t-el-pair">—</span>
        <span class="k">Shoulder Tracking Error</span><span class="v mono" id="t-sh-err">—</span>
        <span class="k">Elbow Tracking Error</span><span class="v mono" id="t-el-err">—</span>
        <span class="k">Max Joint Error</span><span class="v mono" id="t-max-err">—</span>
        <span class="k">End-Effector (x, y, z)</span><span class="v mono" id="t-ee">—</span>
      </div>
    </div>

    <div class="card">
      <h2><span>4. Supervisor Panel</span><span id="s-gate-pill" class="pill pill-muted">WAITING</span></h2>
      <div class="kv-grid">
        <span class="k">DivergenceMonitor</span><span class="v mono" id="s-div">—</span>
        <span class="k">RecoveryManager</span><span class="v mono" id="s-rec">—</span>
        <span class="k">Current Safety Gate</span><span class="v mono" id="s-gate">—</span>
        <span class="k">Current Fallback Reason</span><span class="v mono" id="s-fb">—</span>
        <span class="k">Last Transition</span><span class="v mono" id="s-trans">—</span>
      </div>
    </div>

    <div class="card">
      <h2><span>5. Performance Panel</span><span class="pill pill-info">Rolling Metrics</span></h2>
      <div class="kv-grid">
        <span class="k">Latest Inference Latency</span><span class="v mono" id="m-lat-cur">—</span>
        <span class="k">Mean Latency</span><span class="v mono" id="m-lat-mean">—</span>
        <span class="k">P95 Latency</span><span class="v mono" id="m-lat-p95">—</span>
        <span class="k">Rolling Joint MAE</span><span class="v mono" id="m-mae">—</span>
        <span class="k">Rolling Joint RMSE</span><span class="v mono" id="m-rmse">—</span>
        <span class="k">BC Uptime</span><span class="v mono" id="m-uptime">—</span>
      </div>
    </div>

    <div class="card">
      <h2><span>6. Safety Event Panel</span><span class="mono" id="ev-count">0 events</span></h2>
      <div id="ev-list" class="event-list">
        <div class="k" style="padding:10px;">Waiting for live simulation telemetry...</div>
      </div>
    </div>
  </div>

  <div class="grid-charts">
    <div class="card">
      <h2>
        <span>Shoulder Actual vs Desired (rad)</span>
        <span class="legend"><span style="color:var(--cyan)">— Actual</span><span style="color:var(--muted)">-- Desired</span></span>
      </h2>
      <canvas id="c-shoulder"></canvas>
    </div>
    <div class="card">
      <h2>
        <span>Elbow Actual vs Desired (rad)</span>
        <span class="legend"><span style="color:var(--indigo)">— Actual</span><span style="color:var(--muted)">-- Desired</span></span>
      </h2>
      <canvas id="c-elbow"></canvas>
    </div>
    <div class="card">
      <h2>
        <span>Joint Tracking Error (rad)</span>
        <span class="legend"><span style="color:var(--cyan)">— Shoulder</span><span style="color:var(--indigo)">— Elbow</span><span style="color:var(--amber)">-- 0.12 WARN</span></span>
      </h2>
      <canvas id="c-error"></canvas>
    </div>
    <div class="card">
      <h2>
        <span>Inference Latency (ms)</span>
        <span class="legend"><span style="color:var(--emerald)">— Latency</span><span style="color:var(--crimson)">-- 5.0 ms Limit</span></span>
      </h2>
      <canvas id="c-latency"></canvas>
    </div>
    <div class="card chart-wide">
      <h2>
        <span>Policy / Controller Authority Timeline</span>
        <span class="legend">
          <span style="color:var(--emerald)">■ BC v3-C (2)</span>
          <span style="color:var(--cyan)">■ Reference / Warmup / Fallback (1)</span>
          <span style="color:var(--crimson)">■ RecoveryManager (0)</span>
        </span>
      </h2>
      <canvas id="c-authority" style="height:125px;"></canvas>
    </div>
  </div>

<script>
const fmtNum = (v, d = 4, u = "") => (v === null || v === undefined || !Number.isFinite(v)) ? "—" : (v.toFixed(d) + (u ? " " + u : ""));
const pillClassForStatus = (st) => {
  if (!st) return "pill-muted";
  if (st === "ACTIVE" || st === "NORMAL" || st.startsWith("ALL GATES")) return "pill-ok";
  if (st === "WARMUP" || st === "WARNING" || st === "VALIDATING" || st === "FALLBACK") return "pill-warn";
  if (st === "CRITICAL" || st === "SAFE_HOLD" || st === "FAULT_LATCHED" || st === "OVERRIDDEN") return "pill-crit";
  return "pill-muted";
};

function drawSeriesChart(canvasId, ts, seriesList, yMinFixed, yMaxFixed, thresholds = []) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const wCss = canvas.clientWidth || 520;
  const hCss = canvas.clientHeight || 180;
  if (canvas.width !== Math.round(wCss * dpr) || canvas.height !== Math.round(hCss * dpr)) {
    canvas.width = Math.round(wCss * dpr);
    canvas.height = Math.round(hCss * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, wCss, hCss);

  const padL = 46, padR = 12, padT = 10, padB = 22;
  const pw = Math.max(10, wCss - padL - padR);
  const ph = Math.max(10, hCss - padT - padB);

  let yMin = yMinFixed, yMax = yMaxFixed;
  if (yMin === null || yMax === null) {
    let lo = Infinity, hi = -Infinity;
    for (const s of seriesList) {
      for (const v of s.data) { if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    }
    for (const th of thresholds) { lo = Math.min(lo, th.val); hi = Math.max(hi, th.val); }
    if (!Number.isFinite(lo)) { lo = -1; hi = 1; }
    const span = Math.max(1e-3, hi - lo);
    yMin = yMinFixed !== null ? yMinFixed : lo - 0.1 * span;
    yMax = yMaxFixed !== null ? yMaxFixed : hi + 0.1 * span;
  }

  ctx.strokeStyle = "#1a2538";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "10px Consolas, monospace";
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * ph;
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pw, gy); ctx.stroke();
    const val = yMax - (i / 4) * (yMax - yMin);
    ctx.fillText(val.toFixed(2), 4, gy + 3);
  }

  if (!ts || ts.length < 2) {
    ctx.fillStyle = "#64748b";
    ctx.fillText("Waiting for telemetry points...", padL + 12, padT + ph / 2);
    ctx.restore();
    return;
  }

  const t0 = ts[0], t1 = Math.max(t0 + 0.1, ts[ts.length - 1]);
  const mapX = (t) => padL + ((t - t0) / (t1 - t0)) * pw;
  const mapY = (y) => padT + (1.0 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  ctx.fillText(t0.toFixed(1) + "s", padL, hCss - 6);
  ctx.fillText(t1.toFixed(1) + "s", padL + pw - 32, hCss - 6);

  for (const th of thresholds) {
    if (th.val >= yMin && th.val <= yMax) {
      const yy = mapY(th.val);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = th.color;
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
      ctx.restore();
    }
  }

  for (const s of seriesList) {
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.8;
    if (s.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ts.length; i++) {
      const v = s.data[i];
      if (!Number.isFinite(v)) continue;
      const x = mapX(ts[i]);
      const y = mapY(v);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else { if (s.stepped) { ctx.lineTo(x, mapY(s.data[i - 1])); } ctx.lineTo(x, y); }
    }
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();
}

function renderSnapshot(snap) {
  document.getElementById("hdr-sim-time").textContent = fmtNum(snap.sim_time, 2, "s");
  const hdrPill = document.getElementById("hdr-sim-status");
  hdrPill.textContent = snap.simulation_status || "UNKNOWN";
  hdrPill.className = "pill " + (String(snap.simulation_status || "").startsWith("RUNNING") ? "pill-ok" : "pill-info");

  const ai = snap.ai_policy || {};
  document.getElementById("p-model").textContent = ai.model_name || "—";
  document.getElementById("p-status").textContent = ai.policy_status || "—";
  const pPill = document.getElementById("p-status-pill");
  pPill.textContent = ai.policy_status || "—";
  pPill.className = "pill " + pillClassForStatus(ai.policy_status);
  document.getElementById("p-warmup").textContent = ai.warmup_status || "—";
  document.getElementById("p-active-dur").textContent = fmtNum(ai.active_control_duration_s, 2, "s");
  document.getElementById("p-lat").textContent = fmtNum(ai.inference_latency_ms, 4, "ms");
  document.getElementById("p-auth").textContent = ai.current_controller_authority || "—";

  const rs = snap.robot_state || {};
  document.getElementById("r-sh-act").textContent = fmtNum(rs.shoulder_actual_rad, 4, "rad");
  document.getElementById("r-sh-des").textContent = fmtNum(rs.shoulder_desired_rad, 4, "rad");
  document.getElementById("r-sh-vel").textContent = fmtNum(rs.shoulder_velocity_rad_s, 3, "rad/s");
  document.getElementById("r-el-act").textContent = fmtNum(rs.elbow_actual_rad, 4, "rad");
  document.getElementById("r-el-des").textContent = fmtNum(rs.elbow_desired_rad, 4, "rad");
  document.getElementById("r-el-vel").textContent = fmtNum(rs.elbow_velocity_rad_s, 3, "rad/s");

  const tr = snap.tracking || {};
  document.getElementById("t-sh-pair").textContent = `${fmtNum(rs.shoulder_actual_rad, 3)} / ${fmtNum(rs.shoulder_desired_rad, 3)} rad`;
  document.getElementById("t-el-pair").textContent = `${fmtNum(rs.elbow_actual_rad, 3)} / ${fmtNum(rs.elbow_desired_rad, 3)} rad`;
  document.getElementById("t-sh-err").textContent = fmtNum(tr.shoulder_error_rad, 5, "rad");
  document.getElementById("t-el-err").textContent = fmtNum(tr.elbow_error_rad, 5, "rad");
  document.getElementById("t-max-err").textContent = fmtNum(tr.max_abs_error_rad, 5, "rad");
  document.getElementById("t-ee").textContent =
    (tr.end_effector_x_m !== null && tr.end_effector_x_m !== undefined)
      ? `(${tr.end_effector_x_m.toFixed(3)}, ${tr.end_effector_y_m.toFixed(3)}, ${tr.end_effector_z_m.toFixed(3)}) m`
      : "—";

  const sup = snap.supervisor || {};
  document.getElementById("s-div").textContent = sup.divergence_state || "—";
  document.getElementById("s-rec").textContent = sup.recovery_state || "—";
  document.getElementById("s-gate").textContent = sup.current_safety_gate || "—";
  document.getElementById("s-fb").textContent = sup.current_fallback_reason || "NONE";
  document.getElementById("s-trans").textContent = sup.last_supervisor_transition || "None";
  const gPill = document.getElementById("s-gate-pill");
  gPill.textContent = sup.recovery_state !== "NORMAL" ? sup.recovery_state : (sup.divergence_state || "—");
  gPill.className = "pill " + pillClassForStatus(sup.recovery_state !== "NORMAL" ? sup.recovery_state : sup.divergence_state);

  const pf = snap.performance || {};
  document.getElementById("m-lat-cur").textContent = fmtNum(pf.latest_latency_ms, 4, "ms");
  document.getElementById("m-lat-mean").textContent = fmtNum(pf.mean_latency_ms, 4, "ms");
  document.getElementById("m-lat-p95").textContent = fmtNum(pf.p95_latency_ms, 4, "ms");
  document.getElementById("m-mae").textContent = fmtNum(pf.rolling_joint_mae_rad, 5, "rad");
  document.getElementById("m-rmse").textContent = fmtNum(pf.rolling_joint_rmse_rad, 5, "rad");
  document.getElementById("m-uptime").textContent = fmtNum(pf.bc_uptime_pct, 2, "%");

  const evs = snap.events || [];
  document.getElementById("ev-count").textContent = `${evs.length} events`;
  const evBox = document.getElementById("ev-list");
  if (!evs.length) {
    evBox.innerHTML = '<div class="k" style="padding:8px;">No safety or fallback events recorded.</div>';
  } else {
    evBox.innerHTML = evs.map(e => {
      const cls = e.severity === "critical" ? "pill-crit" : (e.severity === "warn" ? "pill-warn" : (e.severity === "ok" ? "pill-ok" : "pill-info"));
      return `<div class="ev-row"><span class="mono">t=${Number(e.sim_time).toFixed(2)}s</span><span class="pill ${cls}">${e.category}</span><span class="mono">${e.message}</span></div>`;
    }).join("");
  }

  const ch = snap.charts || {};
  const ts = ch.sim_time || [];
  drawSeriesChart("c-shoulder", ts, [
    { data: ch.shoulder_desired || [], color: "#94a3b8", dashed: true, width: 1.5 },
    { data: ch.shoulder_actual || [], color: "#38bdf8", dashed: false, width: 2.0 },
  ], null, null);
  drawSeriesChart("c-elbow", ts, [
    { data: ch.elbow_desired || [], color: "#94a3b8", dashed: true, width: 1.5 },
    { data: ch.elbow_actual || [], color: "#a78bfa", dashed: false, width: 2.0 },
  ], null, null);
  drawSeriesChart("c-error", ts, [
    { data: ch.shoulder_error || [], color: "#38bdf8", width: 1.8 },
    { data: ch.elbow_error || [], color: "#a78bfa", width: 1.8 },
  ], 0.0, null, [{ val: 0.12, color: "#f59e0b" }, { val: 0.32, color: "#ef4444" }]);
  drawSeriesChart("c-latency", ts, [
    { data: ch.latency_ms || [], color: "#10b981", width: 1.8 },
  ], 0.0, null, [{ val: 5.0, color: "#ef4444" }]);
  drawSeriesChart("c-authority", ts, [
    { data: ch.authority_code || [], color: "#10b981", width: 2.2, stepped: true },
  ], -0.2, 2.2);
}

async function pollTelemetry() {
  try {
    const resp = await fetch("/api/telemetry", { cache: "no-store" });
    if (resp.ok) {
      const snap = await resp.json();
      renderSnapshot(snap);
      document.getElementById("conn-dot").style.background = "#10b981";
    }
  } catch (err) {
    document.getElementById("conn-dot").style.background = "#f59e0b";
  }
}

setInterval(pollTelemetry, 100);
pollTelemetry();
</script>
</body>
</html>
"""


class _DashboardHTTPHandler(BaseHTTPRequestHandler):
    """Serves the dark dashboard page and /api/telemetry read-only JSON snapshots."""

    def __init__(self, *args: Any, store: TelemetryStore, **kwargs: Any) -> None:
        self._store = store
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
        del format, args

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            body = build_dashboard_html().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/telemetry":
            payload = json.dumps(self._store.snapshot()).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()


class LiveDashboardServer:
    """Dedicated background-thread web server for read-only 10 Hz live telemetry visualization."""

    def __init__(
        self,
        store: TelemetryStore,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        open_browser: bool = True,
    ) -> None:
        self.store = store
        self.host = host
        self.requested_port = int(port)
        self.open_browser = bool(open_browser)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    @property
    def url(self) -> str:
        if self.port is None:
            raise RuntimeError("LiveDashboardServer has not been started.")
        return f"http://{self.host}:{self.port}/"

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def start(self) -> str:
        handler_cls = partial(_DashboardHTTPHandler, store=self.store)
        try:
            httpd = ThreadingHTTPServer((self.host, self.requested_port), handler_cls)
        except OSError:
            httpd = ThreadingHTTPServer((self.host, 0), handler_cls)
        httpd.daemon_threads = True
        self._server = httpd
        self.port = int(httpd.server_address[1])
        self._thread = threading.Thread(
            target=httpd.serve_forever,
            name="r3ai-live-dashboard",
            daemon=True,
        )
        self._thread.start()
        if self.open_browser:
            webbrowser.open(self.url, new=1)
        return self.url

    def stop(self, timeout_s: float = 2.0) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
