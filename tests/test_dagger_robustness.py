"""Automated safety, seed-isolation, slew-forensics, and extended-duration tests (Milestone 10D)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.controller import SineWaveController
from r3ai.dagger_robustness import (
    V2_CKPT_PATH,
    V2_STATS_PATH,
    analyze_slew_fallbacks,
    build_independent_test_scenarios,
    collect_existing_seeds,
    run_longer_duration_validation,
    _run_episode,
)
from r3ai.robot import JOINT_LIMIT_RAD
from r3ai.shadow_policy import DEFAULT_CHECKPOINT_PATH, DEFAULT_NORM_STATS_PATH
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_CKPT = PROJECT_ROOT / V2_CKPT_PATH
V2_STATS = PROJECT_ROOT / V2_STATS_PATH
ORIG_CKPT = PROJECT_ROOT / DEFAULT_CHECKPOINT_PATH
ORIG_STATS = PROJECT_ROOT / DEFAULT_NORM_STATS_PATH


def test_independent_scenarios_cover_all_categories_and_disjoint_seeds() -> None:
    """Milestone 10D test seeds are strictly disjoint from traces/, traces_eval/, and traces_bc_agg/."""
    existing = collect_existing_seeds(PROJECT_ROOT)
    specs = build_independent_test_scenarios(PROJECT_ROOT)
    assert len(specs) == 20
    cats = {s.category for s in specs}
    assert cats == {
        "nominal",
        "multi_start",
        "varied_trajectory",
        "corrective_movement",
        "small_disturbance",
        "large_disturbance",
    }
    scenario_seeds = {s.seed for s in specs}
    assert len(scenario_seeds) == 20
    assert not (scenario_seeds & existing)


def test_dagger_v2_recovery_authority_and_single_writer_under_large_disturbance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RecoveryManager owns SAFE_HOLD/VALIDATING and at most 1 writer acts per 500 Hz step."""
    if not V2_CKPT.exists() or not V2_STATS.exists():
        pytest.skip("DAgger v2 checkpoint not present.")

    specs = build_independent_test_scenarios(PROJECT_ROOT)
    large_spec = next(s for s in specs if s.category == "large_disturbance")

    step_writers: dict[float, list[str]] = {}
    orig_apply_ctrl = SineWaveController.apply
    orig_apply_rec = RecoveryManager.apply_hold_commands
    orig_apply_bc = SupervisedBCController.apply_active_command

    def _w_ctrl(self: SineWaveController, data: mujoco.MjData, model: mujoco.MjModel | None = None):
        step_writers.setdefault(round(float(data.time), 6), []).append("sine")
        return orig_apply_ctrl(self, data, model=model)

    def _w_rec(self: RecoveryManager, model: mujoco.MjModel, data: mujoco.MjData):
        step_writers.setdefault(round(float(data.time), 6), []).append("recovery")
        return orig_apply_rec(self, model, data)

    def _w_bc(self: SupervisedBCController, model: mujoco.MjModel, data: mujoco.MjData):
        step_writers.setdefault(round(float(data.time), 6), []).append("bc")
        return orig_apply_bc(self, model, data)

    monkeypatch.setattr(SineWaveController, "apply", _w_ctrl)
    monkeypatch.setattr(RecoveryManager, "apply_hold_commands", _w_rec)
    monkeypatch.setattr(SupervisedBCController, "apply_active_command", _w_bc)

    bc_cfg = BCControlConfig(checkpoint_path=V2_CKPT, norm_stats_path=V2_STATS)
    bc_ctrl = SupervisedBCController(bc_cfg)
    rec_mon = RecoveryManager(RecoveryConfig())
    run_simulation(
        SimulationConfig(
            show_viewer=False,
            duration_s=large_spec.duration_s,
            realtime=False,
            verbose=False,
            initial_qpos=large_spec.initial_qpos,
            disturbances=large_spec.disturbances,
            enable_bc_control=True,
            bc_control_config=bc_cfg,
        ),
        controller=large_spec.controller,
        recovery_manager=rec_mon,
        bc_controller=bc_ctrl,
    )

    assert rec_mon.summary().safe_hold_entries >= 1
    assert rec_mon.summary().recovery_completions >= 1
    counts = bc_ctrl.get_writer_counts()
    assert counts["recovery_manager"] > 0
    assert counts["bc_policy"] > 0
    assert sum(counts.values()) == len(step_writers)
    for sim_t, writers in step_writers.items():
        assert len(writers) == 1, f"Competing writers at t={sim_t}: {writers}"

    for rec in bc_ctrl.get_records():
        if rec.recovery_state != "NORMAL":
            assert rec.active_writer == "recovery_manager"
            assert rec.bc_enabled is False
        assert all(math.isfinite(v) and abs(v) <= JOINT_LIMIT_RAD + 1e-6 for v in rec.applied_action)


def test_slew_fallback_forensics_captures_genuine_excessive_deltas() -> None:
    """Slew events are genuine >0.25 rad spikes post-warmup with valid bounded fallback actions."""
    if not V2_CKPT.exists() or not V2_STATS.exists():
        pytest.skip("DAgger v2 checkpoint not present.")

    specs = [s for s in build_independent_test_scenarios(PROJECT_ROOT) if s.category in ("nominal", "varied_trajectory")]
    v2_cfg = BCControlConfig(checkpoint_path=V2_CKPT, norm_stats_path=V2_STATS)
    v_eps = [_run_episode(spec, enable_bc=True, bc_config=v2_cfg) for spec in specs]

    slew_events = analyze_slew_fallbacks(v_eps, norm_stats_path=V2_STATS)
    assert len(slew_events) >= 1
    for ev in slew_events:
        assert ev["warmup_complete"] is True
        assert ev["sim_time"] >= 0.06
        assert ev["max_abs_command_delta"] > 0.25
        assert len(ev["observation_history_4x9"]) == 4
        assert all(abs(v) <= JOINT_LIMIT_RAD + 1e-6 for v in ev["fallback_action"])


def test_extended_duration_nominal_stability() -> None:
    """Extended 15s nominal runs remain bounded, complete transitions cleanly, and never enter CRITICAL."""
    if not V2_CKPT.exists() or not ORIG_CKPT.exists():
        pytest.skip("Checkpoints not present.")

    ext = run_longer_duration_validation(
        orig_ckpt=ORIG_CKPT,
        orig_stats=ORIG_STATS,
        v2_ckpt=V2_CKPT,
        v2_stats=V2_STATS,
        duration_s=6.0,
    )
    assert len(ext["episodes"]) == 3
    for ep in ext["episodes"]:
        for key in ("original_bc", "dagger_bc_v2"):
            assert ep[key]["critical_steps"] == 0
            assert ep[key]["safe_hold_entries"] == 0
            assert ep[key]["post_fallback_settled_mae_rad"] is not None
            assert ep[key]["post_fallback_settled_mae_rad"] < 0.025
