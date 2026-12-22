"""Milestone 12A tests: live dashboard accuracy, 10 Hz updates, missing telemetry, shutdown & non-interference."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

mujoco = pytest.importorskip("mujoco")

from main import parse_args
from r3ai.bc_v3_qualification import build_v3_c_freeze_manifest
from r3ai.bc_v3_runtime import BCV3ControlConfig, SupervisedBCV3Controller
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.live_dashboard import LiveDashboardServer, TelemetryStore, build_dashboard_html
from r3ai.monitor import StateMonitor
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_flag_disabled_by_default_and_documented(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SimulationConfig()
    assert cfg.enable_dashboard is False

    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()
    assert args.dashboard is False

    help_res = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "--dashboard" in help_res.stdout
    assert "--dashboard-port" in help_res.stdout


def test_missing_telemetry_handling_and_baseline_mode() -> None:
    # Fresh TelemetryStore before any simulation sample must serialize safely with no NaNs.
    empty_store = TelemetryStore(policy_enabled_mode=True)
    snap = empty_store.snapshot()
    assert snap["telemetry_available"] is False
    assert snap["simulation_status"] == "INITIALIZING"
    assert snap["robot_state"]["shoulder_actual_rad"] is None
    assert snap["supervisor"]["current_safety_gate"] == "WAITING_FOR_TELEMETRY"
    assert snap["events"] == []
    assert snap["charts"]["sim_time"] == []

    # Baseline simulation without BC must still populate live store cleanly with policy_status=DISABLED.
    base_store = TelemetryStore(policy_enabled_mode=False)
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=0.6,
            realtime=False,
            verbose=False,
        ),
        dashboard_store=base_store,
    )
    snap_done = base_store.snapshot()
    assert snap_done["telemetry_available"] is True
    assert snap_done["simulation_status"] == "COMPLETED (completed)"
    assert snap_done["ai_policy"]["policy_status"] == "DISABLED"
    assert snap_done["performance"]["latest_latency_ms"] is None
    assert len(snap_done["charts"]["sim_time"]) >= 6

    # Verify OOD and Slew-limit fallback event categorization in Safety Event Panel.
    ev_store = TelemetryStore(policy_enabled_mode=True)
    ev_store.publish_sample(
        sim_time=0.10,
        joint_positions=(0.35, -0.70),
        desired_positions=(0.35, -0.70),
        joint_velocities=(0.0, 0.0),
        end_effector_pos=(0.0, 0.0, 1.4),
        divergence_state="NORMAL",
        recovery_state="NORMAL",
        is_observation_fresh=True,
        active_writer="sine_wave_controller",
        warmup_complete=True,
        distinct_frames_observed=5,
        warmup_frames_required=4,
        warmup_duration_s=0.06,
        bc_steps=10,
        teacher_steps=40,
        recovery_steps=0,
        latest_latency_ms=0.03,
        mean_latency_ms=0.03,
        p95_latency_ms=0.04,
        fallback_reason="SLEW_LIMIT_EXCEEDED",
        new_bc_events=(
            (0.08, "2026-01-01T00:00:00", "FALLBACK", "INPUT_OOD_RANGE", "OOD"),
            (0.10, "2026-01-01T00:00:01", "FALLBACK", "SLEW_LIMIT_EXCEEDED", "SLEW"),
        ),
    )
    ev_snap = ev_store.snapshot()
    assert {e["category"] for e in ev_snap["events"]} == {"OOD", "SLEW"}


def test_dashboard_accuracy_live_http_updates_and_clean_shutdown() -> None:
    store = TelemetryStore(policy_enabled_mode=True, checkpoint_path="artifacts/bc_v3/v3_c/checkpoint.pt")
    server = LiveDashboardServer(store, port=0, open_browser=False)
    url = server.start()
    try:
        assert server.is_running is True
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
        assert "1. AI Policy Panel" in html
        assert "2. Robot State Panel" in html
        assert "3. Tracking Panel" in html
        assert "4. Supervisor Panel" in html
        assert "5. Performance Panel" in html
        assert "6. Safety Event Panel" in html
        for cid in ("c-shoulder", "c-elbow", "c-error", "c-latency", "c-authority"):
            assert cid in html

        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig())

        polled_times: list[float] = []
        stop_poll = threading.Event()

        def _poll_loop() -> None:
            while not stop_poll.is_set():
                try:
                    with urllib.request.urlopen(url + "api/telemetry", timeout=2) as r:
                        data = json.loads(r.read().decode("utf-8"))
                        if data.get("telemetry_available"):
                            polled_times.append(float(data["sim_time"]))
                except Exception:
                    pass
                time.sleep(0.05)

        poller = threading.Thread(target=_poll_loop, daemon=True)
        poller.start()
        try:
            run_simulation(
                SimulationConfig(
                    show_viewer=False,
                    duration_s=1.5,
                    realtime=True,
                    verbose=False,
                    enable_bc_v3_control=True,
                ),
                monitor=mon,
                divergence_monitor=div_mon,
                recovery_manager=rec_mon,
                bc_controller=bc_ctrl,
                dashboard_store=store,
            )
        finally:
            stop_poll.set()
            poller.join(timeout=2.0)

        assert len(polled_times) >= 5
        assert max(polled_times) > min(polled_times)

        with urllib.request.urlopen(url + "api/telemetry", timeout=5) as r:
            final_snap = json.loads(r.read().decode("utf-8"))
    finally:
        server.stop()

    assert server.is_running is False
    # Exact match against real StateMonitor & BC controller histories.
    last_state = mon.get_history()[-1]
    assert final_snap["sim_time"] == pytest.approx(last_state.sim_time, abs=1e-6)
    assert final_snap["robot_state"]["shoulder_actual_rad"] == pytest.approx(last_state.joint_positions["shoulder"], abs=1e-6)
    assert final_snap["robot_state"]["elbow_actual_rad"] == pytest.approx(last_state.joint_positions["elbow"], abs=1e-6)
    assert final_snap["robot_state"]["shoulder_velocity_rad_s"] == pytest.approx(last_state.joint_velocities["shoulder"], abs=1e-6)
    assert final_snap["ai_policy"]["policy_status"] == "ACTIVE"
    assert final_snap["ai_policy"]["warmup_complete"] is True
    assert final_snap["performance"]["bc_steps"] == bc_ctrl.summary().bc_enabled_steps
    assert final_snap["performance"]["rolling_joint_mae_rad"] is not None
    assert math.isfinite(final_snap["performance"]["rolling_joint_rmse_rad"])

    # ~10 Hz chart buffer density (~0.10 s cadence over 1.5 s => ~16 points).
    chart_ts = final_snap["charts"]["sim_time"]
    assert 13 <= len(chart_ts) <= 20
    assert any(ev["category"] == "ENABLE" for ev in final_snap["events"])


def test_dashboard_non_interference_and_safety_event_logging() -> None:
    # Run identical simulation with & without active HTTP-polled dashboard: physics must be bit-identical.
    def _run_matched(use_dash: bool) -> tuple[StateMonitor, DivergenceMonitor, RecoveryManager, SupervisedBCV3Controller, TelemetryStore | None]:
        mon = StateMonitor()
        div_mon = DivergenceMonitor(DivergenceConfig())
        rec_mon = RecoveryManager(RecoveryConfig())
        bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig())
        store = TelemetryStore(policy_enabled_mode=True) if use_dash else None
        run_simulation(
            SimulationConfig(
                show_viewer=False,
                duration_s=3.6,
                realtime=False,
                verbose=False,
                disturbance=DisturbanceConfig(joint_name="shoulder", start_time_s=0.6, duration_s=0.6, torque_nm=50.0),
                enable_bc_v3_control=True,
                enable_dashboard=use_dash,
                dashboard_port=0,
                dashboard_open_browser=False,
            ),
            controller=SineWaveController(),
            monitor=mon,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            bc_controller=bc_ctrl,
            dashboard_store=store,
        )
        return mon, div_mon, rec_mon, bc_ctrl, store

    m_off, d_off, r_off, bc_off, _ = _run_matched(False)
    m_on, d_on, r_on, bc_on, store_on = _run_matched(True)

    assert len(m_off.get_history()) == len(m_on.get_history())
    for sa, sb in zip(m_off.get_history(), m_on.get_history()):
        assert sa.sim_time == sb.sim_time
        assert sa.joint_positions == sb.joint_positions
        assert sa.joint_velocities == sb.joint_velocities
        assert sa.end_effector_pos == sb.end_effector_pos

    assert [r.state for r in d_off.get_history()] == [r.state for r in d_on.get_history()]
    assert [r.state for r in r_off.get_history()] == [r.state for r in r_on.get_history()]
    assert [r.applied_action for r in bc_off.get_records()] == [r.applied_action for r in bc_on.get_records()]

    assert store_on is not None
    snap = store_on.snapshot()
    ev_cats = {e["category"] for e in snap["events"]}
    assert {"ENABLE", "DISABLE", "WARNING", "CRITICAL", "SAFE_HOLD", "RECOVERY_COMPLETE"}.issubset(ev_cats)
    assert r_on.summary().safe_hold_entries == 1
    assert r_on.summary().recovery_completions == 1


def test_dashboard_cli_interactive_viewer_and_shutdown() -> None:
    pre = build_v3_c_freeze_manifest(PROJECT_ROOT / "artifacts/bc_v3/v3_c")
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--bc-v3-control",
            "--dashboard",
            "--no-dashboard-browser",
            "--dashboard-port",
            "0",
            "--duration",
            "0.5",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    post = build_v3_c_freeze_manifest(PROJECT_ROOT / "artifacts/bc_v3/v3_c")
    assert post["hashes_sha256"] == pre["hashes_sha256"]

    assert res.returncode == 0, res.stderr
    assert "[DASHBOARD] Live R3AI Control Room (10 Hz):" in res.stdout
    assert "Simulation finished" in res.stdout
    assert "bc_steps=" in res.stdout
    assert "bc_steps=0" not in res.stdout
