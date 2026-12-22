"""Tests for live --bc-v3-control CLI integration, interactive viewer, and baseline invariance."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

mujoco = pytest.importorskip("mujoco")

from main import parse_args
from r3ai.bc_v3_qualification import build_v3_c_freeze_manifest
from r3ai.bc_v3_runtime import (
    DEFAULT_V3_C_CHECKPOINT_PATH,
    DEFAULT_V3_C_NORM_STATS_PATH,
    V3_STATE_DIM,
    V3_WINDOW_SIZE,
    BCV3ControlConfig,
    SupervisedBCV3Controller,
)
from r3ai.controller import SineWaveController
from r3ai.monitor import StateMonitor
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_bc_v3_control_disabled_by_default_and_simulation_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_default = SimulationConfig()
    assert cfg_default.enable_bc_v3_control is False
    assert cfg_default.bc_v3_control_config is None

    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()
    assert args.bc_v3_control is False
    assert args.bc_control is False

    with pytest.raises(ValueError, match="Cannot enable both"):
        SimulationConfig(enable_bc_control=True, enable_bc_v3_control=True)

    monkeypatch.setattr(sys, "argv", ["main.py", "--bc-control", "--bc-v3-control"])
    with pytest.raises(SystemExit):
        parse_args()

    # Exact bit-for-bit baseline invariance without --bc-v3-control.
    mon_a = StateMonitor()
    div_a = DivergenceMonitor(DivergenceConfig())
    rec_a = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(show_viewer=False, duration_s=1.0, realtime=False, verbose=False),
        controller=SineWaveController(),
        monitor=mon_a,
        divergence_monitor=div_a,
        recovery_manager=rec_a,
    )

    mon_b = StateMonitor()
    div_b = DivergenceMonitor(DivergenceConfig())
    rec_b = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=1.0,
            realtime=False,
            verbose=False,
            enable_bc_v3_control=False,
        ),
        controller=SineWaveController(),
        monitor=mon_b,
        divergence_monitor=div_b,
        recovery_manager=rec_b,
    )

    ha, hb = mon_a.get_history(), mon_b.get_history()
    assert len(ha) == len(hb)
    for sa, sb in zip(ha, hb):
        assert sa.sim_time == sb.sim_time
        assert sa.joint_positions == sb.joint_positions
        assert sa.joint_velocities == sb.joint_velocities
        assert sa.end_effector_pos == sb.end_effector_pos


def test_main_help_documents_bc_v3_control() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--bc-v3-control" in result.stdout
    assert "--bc-v3-checkpoint" in result.stdout
    assert "--bc-v3-norm-stats" in result.stdout
    assert "disabled by default" in result.stdout
    assert "0.06s" in result.stdout


def test_bc_v3_config_defaults_and_safety_thresholds_preserved() -> None:
    cfg = BCV3ControlConfig()
    assert Path(cfg.checkpoint_path) == DEFAULT_V3_C_CHECKPOINT_PATH
    assert Path(cfg.norm_stats_path) == DEFAULT_V3_C_NORM_STATS_PATH  # type: ignore[arg-type]
    assert cfg.window_size == V3_WINDOW_SIZE == 4
    assert SupervisedBCV3Controller.state_dim == V3_STATE_DIM == 11
    assert cfg.warmup_duration_s == 0.06
    assert cfg.warmup_frames == 4
    assert cfg.max_slew_rad == 0.25
    assert cfg.max_input_abs_z == 4.0
    assert cfg.default_ctrl_limit_rad == JOINT_LIMIT_RAD == 2.25
    assert cfg.max_inference_latency_ms == 5.0


def test_live_bc_v3_control_warmup_and_disturbance_recovery_cli() -> None:
    bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig())
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=1.2,
            realtime=False,
            verbose=False,
            enable_bc_v3_control=True,
        ),
        bc_controller=bc_ctrl,
    )
    recs = bc_ctrl.get_records()
    assert recs[0].active_writer == "sine_wave_controller"
    assert recs[0].warmup_complete is False
    assert len(recs[0].observation_state) == 11
    enabled_rows = [r for r in recs if r.active_writer == "bc_policy"]
    assert enabled_rows[0].sim_time == pytest.approx(0.06, abs=1e-6)
    summary = bc_ctrl.summary()
    assert summary.teacher_steps == 30
    assert summary.bc_enabled_steps >= 570
    assert summary.fallback_count == 0

    # Full CLI disturbance test proves RecoveryManager retains SAFE_HOLD authority & completes cleanly.
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--bc-v3-control",
            "--headless",
            "--fast",
            "--duration",
            "4.5",
            "--disturbance",
            "--disturbance-preset",
            "large",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "[BC_CONTROL]" in res.stdout
    assert "BCV3 ENABLE [SUPERVISED_WARMUP_COMPLETE]" in res.stdout
    assert "SAFE_HOLD" in res.stdout
    assert "safe_hold_entries=1" in res.stdout
    assert "completions=1" in res.stdout
    assert "Recovery summary | state=NORMAL" in res.stdout


def test_live_bc_v3_control_interactive_viewer_launches_and_exits_cleanly() -> None:
    pre = build_v3_c_freeze_manifest(PROJECT_ROOT / "artifacts/bc_v3/v3_c")
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--bc-v3-control",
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
    assert "Simulation finished" in res.stdout
    assert "[BC_CONTROL]" in res.stdout
    assert "BCV3 ENABLE [SUPERVISED_WARMUP_COMPLETE]" in res.stdout
    assert "BC control summary | bc_steps=" in res.stdout
    assert "bc_steps=0" not in res.stdout
    assert "fallbacks=0" in res.stdout
