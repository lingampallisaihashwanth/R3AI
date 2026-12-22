"""End-to-end tests for the Milestone 1 simulation runner."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from r3ai.simulation import SimulationConfig, run_simulation


def test_headless_simulation_moves_arm_under_physics() -> None:
    monitor = run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=2.0,
            monitor_hz=50.0,
            realtime=False,
            verbose=False,
        )
    )

    summary = monitor.summary()
    assert summary.sample_count >= 90
    assert summary.latest_time >= 2.0
    assert summary.status == "OK"
    assert summary.alert_count == 0

    shoulder_span = summary.max_positions["shoulder"] - summary.min_positions["shoulder"]
    elbow_span = summary.max_positions["elbow"] - summary.min_positions["elbow"]
    assert shoulder_span > 0.3
    assert elbow_span > 0.3
    assert summary.peak_speeds["shoulder"] > 0.2
    assert summary.peak_speeds["elbow"] > 0.2

    history = monitor.get_history()
    assert history[0].end_effector_pos != history[-1].end_effector_pos


def test_viewer_window_launches_and_closes_cleanly() -> None:
    project_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, str(project_root / "main.py"), "--duration", "0.5"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Simulation finished" in result.stdout
    assert "status=OK" in result.stdout
