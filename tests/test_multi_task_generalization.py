"""Milestone 11A tests: reference interface, 5 trajectory families, 11-D shadow & safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from r3ai.bc_v3_qualification import V3_C_DIR, build_v3_c_freeze_manifest
from r3ai.bc_v3_runtime import BCV3ControlConfig, SupervisedBCV3Controller
from r3ai.controller import BaseReferenceTrajectoryController, EpisodeStartState, SineWaveController
from r3ai.monitor import StateMonitor
from r3ai.multi_task_generalization import (
    DEFAULT_MULTI_TASK_JSON,
    ShadowV3Runner,
    build_multi_task_safety_probes,
    build_multi_task_scenarios,
    collect_11a_forbidden_seeds,
    evaluate_closed_loop_multi_task_arm,
    evaluate_stress_edge_probes,
    verify_reference_consistency,
)
from r3ai.reference_trajectories import (
    TRAJECTORY_FAMILY_NAMES,
    CoordinatedJointController,
    HoldPositionController,
    PiecewiseSmoothController,
    PointToPointSmoothController,
)
from r3ai.simulation import SimulationConfig, run_simulation
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager


def test_common_reference_interface_and_sine_wave_preserved() -> None:
    sw = SineWaveController()
    assert isinstance(sw, BaseReferenceTrajectoryController)
    assert sw.reference_task_id == "sinusoidal_tracking"
    assert isinstance(sw.episode_start_state, EpisodeStartState)
    assert sw.desired_joint_positions(0.5) == (sw.target_at(0.5).shoulder_rad, sw.target_at(0.5).elbow_rad)
    assert sw.desired_joint_velocities(0.5) == (
        sw.target_velocity_at(0.5).shoulder_rad,
        sw.target_velocity_at(0.5).elbow_rad,
    )

    controllers = [
        sw,
        PointToPointSmoothController((-0.4, -0.5), (0.6, -1.0)),
        HoldPositionController((0.25, -0.75)),
        PiecewiseSmoothController(((0.0, -0.5), (0.5, -0.9), (-0.3, -0.4)), move_durations_s=(1.0, 1.0)),
        CoordinatedJointController(elbow_freq_multiplier=2),
    ]
    seen_ids = set()
    for c in controllers:
        seen_ids.add(c.reference_task_id)
        st = c.episode_start_state
        assert len(st.joint_positions) == 2
        assert len(st.joint_velocities) == 2
        assert len(c.desired_joint_positions(1.0)) == 2
        assert len(c.desired_joint_velocities(1.0)) == 2
    assert seen_ids == set(TRAJECTORY_FAMILY_NAMES)


def test_multi_task_scenarios_disjoint_smooth_and_derivative_consistent() -> None:
    specs = build_multi_task_scenarios(Path("."))
    assert len(specs) == 25
    by_fam: dict[str, int] = {}
    for s in specs:
        by_fam[s.family] = by_fam.get(s.family, 0) + 1
    assert set(by_fam.keys()) == set(TRAJECTORY_FAMILY_NAMES)
    assert all(cnt == 5 for cnt in by_fam.values())

    forbidden = collect_11a_forbidden_seeds(Path("."))
    seeds = [s.seed for s in specs]
    assert len(set(seeds)) == 25
    assert not (set(seeds) & forbidden)

    consistency = verify_reference_consistency(specs)
    assert consistency["all_verified"] is True


def test_11d_shadow_runner_non_interference_on_non_sinusoidal_task() -> None:
    ctrl_a = PointToPointSmoothController((-0.6, -0.3), (0.7, -1.0), start_delay_s=0.2, move_duration_s=1.8)
    ctrl_b = ctrl_a.clone()
    q0 = ctrl_a.episode_start_state.joint_positions

    mon_base = StateMonitor()
    run_simulation(
        SimulationConfig(show_viewer=False, duration_s=2.5, realtime=False, verbose=False, initial_qpos=q0),
        controller=ctrl_a,
        monitor=mon_base,
    )
    mon_sh = StateMonitor()
    sh = ShadowV3Runner(V3_C_DIR / "checkpoint.pt", V3_C_DIR / "normalization_stats.json")
    run_simulation(
        SimulationConfig(show_viewer=False, duration_s=2.5, realtime=False, verbose=False, initial_qpos=q0),
        controller=ctrl_b,
        monitor=mon_sh,
        shadow_evaluator=sh,
    )

    h_base = mon_base.get_history()
    h_sh = mon_sh.get_history()
    assert len(h_base) == len(h_sh)
    for sb, ss in zip(h_base, h_sh):
        assert sb.joint_positions == ss.joint_positions
        assert sb.joint_velocities == ss.joint_velocities

    recs = sh.get_records()
    assert len(recs) in (125, 126)
    for r in recs:
        assert len(r.observation_state) == 11
        qd_ref = ctrl_a.desired_joint_velocities(r.sim_time)
        assert abs(r.observation_state[9] - qd_ref[0]) < 1e-6
        assert abs(r.observation_state[10] - qd_ref[1]) < 1e-6


def test_non_sinusoidal_safety_probes_and_stress_edge_integrity() -> None:
    probes = build_multi_task_safety_probes(Path("."))
    res = evaluate_closed_loop_multi_task_arm(
        probes,
        arm_name="BC_v3_C_safety_probes",
        bc_obj_factory=lambda: SupervisedBCV3Controller(
            BCV3ControlConfig(checkpoint_path=V3_C_DIR / "checkpoint.pt", norm_stats_path=V3_C_DIR / "normalization_stats.json")
        ),
    )
    assert res["safety_checks"]["unsafe_recovery_writes"] == 0
    assert res["safety_checks"]["invalid_ctrl_detected"] is False
    assert res["safety_checks"]["slew_violations_applied"] == 0
    assert res["safety_checks"]["single_writer_step_mismatch_episodes"] == 0
    assert res["overall_full_episode"]["recovery_completions"] == 2

    stress = {p["probe"]: p for p in evaluate_stress_edge_probes(v3_c_dir=V3_C_DIR, project_root=Path("."))}
    assert any(fb["reason"] == "INPUT_OOD_RANGE" for fb in stress["fast_ptp_0.45s"]["fallbacks"])
    assert stress["unblended_step_hold"]["bc_steps"] == 0
    assert stress["blended_offset_hold_0.5s"]["bc_steps"] > 1000
    assert stress["blended_offset_hold_0.5s"]["fallbacks"] == []

    if DEFAULT_MULTI_TASK_JSON.exists():
        saved = json.loads(DEFAULT_MULTI_TASK_JSON.read_text(encoding="utf-8"))
        manifest = build_v3_c_freeze_manifest(V3_C_DIR)
        assert saved["post_run_hash_verified"] is True
        assert saved["frozen_v3_c_hashes"] == manifest["hashes_sha256"]
        assert saved["shadow_generalization"]["shadow_gate_passed"] is True
