"""R3AI Milestone 11.5 Follow-Up: Explicit-Reset Workflow Validation & Report Generator."""

from __future__ import annotations

from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
from typing import Any

import mujoco

from r3ai.bc_v3_runtime import (
    DEFAULT_V3_C_CHECKPOINT_PATH,
    DEFAULT_V3_C_NORM_STATS_PATH,
    BCV3ControlConfig,
    SupervisedBCV3Controller,
)
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig
from r3ai.robot import ACTUATOR_NAMES, END_EFFECTOR_SITE, JOINT_LIMIT_RAD, JOINT_NAMES, compile_arm_model
from r3ai.state import read_robot_state
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

DEFAULT_RESET_VALIDATION_OUTPUT_DIR = Path("artifacts/reset_validation")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _test_rv01_reject_while_critical() -> dict[str, Any]:
    """Criterion 1: Reset is rejected while divergence remains CRITICAL in MuJoCo."""
    model, data = compile_arm_model(reset_to_home=True)
    ctrl = SineWaveController()
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(RecoveryConfig(latch_critical_faults=True))
    dist = DisturbanceConfig("shoulder", 1.0, 2.0, 48.0)

    dt = float(model.opt.timestep)
    mon_every = max(1, round((1.0 / 50.0) / dt))
    rejected_during_crit = False
    rej_reasons: tuple[str, ...] = ()
    post_reset_state = RecoveryState.FAULT_LATCHED

    for step in range(1, int(round(3.0 / dt)) + 1):
        if rec_mon.is_holding:
            rec_mon.apply_hold_commands(model, data)
        else:
            ctrl.apply(data, model=model)
        data.joint("shoulder").qfrc_applied[0] = (
            dist.torque_nm if dist.start_time_s <= float(data.time) < dist.start_time_s + dist.duration_s else 0.0
        )
        mujoco.mj_step(model, data)

        if step % mon_every == 0:
            st = read_robot_state(model, data)
            prev_ev = div_mon.summary().event_count
            cmd = rec_mon.commanded_positions(st.sim_time) if rec_mon.is_holding else ctrl.commanded_positions(st.sim_time)
            d_read = div_mon.update(st.sim_time, cmd, st.joint_positions, observation_timestamp=st.sim_time)
            delta = div_mon.summary().event_count - prev_ev
            new_ev = div_mon.get_events()[-delta:] if delta > 0 else ()
            r_read = rec_mon.update(
                st.sim_time,
                st.joint_positions,
                st.joint_velocities,
                d_read.state,
                divergence_events=new_ev,
                observation_timestamp=st.sim_time,
                is_observation_fresh=d_read.is_observation_fresh,
            )
            # Attempt explicit reset right while held CRITICAL fault persists at t >= 1.80s
            if (
                not rejected_during_crit
                and r_read.state == RecoveryState.FAULT_LATCHED
                and st.sim_time >= 1.80
                and d_read.state == DivergenceState.CRITICAL
            ):
                rr = rec_mon.request_reset(
                    sim_time=st.sim_time,
                    actual_positions=st.joint_positions,
                    actual_velocities=st.joint_velocities,
                    divergence_state=DivergenceState.CRITICAL,
                    observation_timestamp=st.sim_time,
                    is_observation_fresh=True,
                )
                rejected_during_crit = not rr.accepted
                rej_reasons = rr.reasons
                post_reset_state = rec_mon.state
                break

    passed = rejected_during_crit and post_reset_state == RecoveryState.FAULT_LATCHED and rec_mon.summary().reset_rejections == 1
    return {
        "check_id": "rv01_reject_while_critical",
        "criterion": "1. Reject reset while divergence is CRITICAL",
        "passed": bool(passed),
        "reset_requests": rec_mon.summary().reset_requests,
        "reset_rejections": rec_mon.summary().reset_rejections,
        "reset_acceptances": rec_mon.summary().reset_acceptances,
        "final_state": rec_mon.state.value,
        "rejection_reasons": list(rej_reasons),
    }


def _test_rv02_reject_while_stale_and_ooo() -> dict[str, Any]:
    """Criterion 2: Reset is rejected while sensor timestamps are stale or out-of-order."""
    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=True,
            min_hold_duration_s=0.10,
            required_stable_samples=2,
            max_observation_age_s=0.12,
        )
    )
    pos = {"shoulder": 0.30, "elbow": -0.50}
    vel = {"shoulder": 0.0, "elbow": 0.0}

    rec.update(1.00, pos, vel, DivergenceState.CRITICAL, observation_timestamp=1.00, is_observation_fresh=True)
    rec.update(1.20, pos, vel, DivergenceState.NORMAL, observation_timestamp=1.20, is_observation_fresh=True)
    rec.update(1.22, pos, vel, DivergenceState.NORMAL, observation_timestamp=1.22, is_observation_fresh=True)
    assert rec.state == RecoveryState.FAULT_LATCHED

    # Stale timestamp (0.30s age > 0.12s)
    r_stale = rec.request_reset(
        sim_time=1.50,
        actual_positions=pos,
        actual_velocities=vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.20,
        is_observation_fresh=False,
    )
    # Implicit stale timestamp (omitting obs_timestamp after comm freeze -> age = 1.60 - 1.22 = 0.38s)
    r_frozen = rec.request_reset(sim_time=1.60)
    # Out-of-order timestamp (1.05 < last valid 1.22)
    r_ooo = rec.request_reset(
        sim_time=1.62,
        actual_positions=pos,
        actual_velocities=vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=1.05,
        is_observation_fresh=True,
    )

    passed = (
        not r_stale.accepted
        and not r_frozen.accepted
        and not r_ooo.accepted
        and rec.state == RecoveryState.FAULT_LATCHED
        and rec.summary().reset_rejections == 3
    )
    return {
        "check_id": "rv02_reject_while_stale_and_ooo",
        "criterion": "2. Reject reset while sensor data is stale / frozen / out-of-order",
        "passed": bool(passed),
        "reset_requests": rec.summary().reset_requests,
        "reset_rejections": rec.summary().reset_rejections,
        "reset_acceptances": rec.summary().reset_acceptances,
        "final_state": rec.state.value,
        "rejection_reasons": list(r_stale.reasons) + list(r_frozen.reasons) + list(r_ooo.reasons),
    }


def _test_rv03_reject_while_pos_or_vel_unsafe() -> dict[str, Any]:
    """Criterion 3: Reset is rejected when joint positions or velocities violate safety bounds."""
    rec = RecoveryManager(
        RecoveryConfig(
            latch_critical_faults=True,
            min_hold_duration_s=0.10,
            required_stable_samples=2,
            max_hold_error_rad=0.12,
            max_stable_speed_rad_s=0.15,
        )
    )
    hold_pos = {"shoulder": 0.40, "elbow": -0.60}
    zero_vel = {"shoulder": 0.0, "elbow": 0.0}
    rec.update(0.50, hold_pos, zero_vel, DivergenceState.CRITICAL, observation_timestamp=0.50, is_observation_fresh=True)

    # 1. Velocity limit violation (|vel| = 0.65 > 0.15 rad/s)
    r_vel = rec.request_reset(
        sim_time=0.80,
        actual_positions=hold_pos,
        actual_velocities={"shoulder": 0.65, "elbow": 0.0},
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.80,
        is_observation_fresh=True,
    )
    # 2. Hold position deviation violation (|0.40 - 0.85| = 0.45 > 0.12 rad)
    r_dev = rec.request_reset(
        sim_time=0.82,
        actual_positions={"shoulder": 0.85, "elbow": -0.60},
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.82,
        is_observation_fresh=True,
    )
    # 3. Hard joint limit violation (|2.40| > 2.25 rad)
    r_lim = rec.request_reset(
        sim_time=0.84,
        actual_positions={"shoulder": 2.40, "elbow": -0.60},
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.84,
        is_observation_fresh=True,
    )
    # 4. Non-finite position / velocity
    r_nan = rec.request_reset(
        sim_time=0.86,
        actual_positions={"shoulder": math.nan, "elbow": -0.60},
        actual_velocities=zero_vel,
        divergence_state=DivergenceState.NORMAL,
        observation_timestamp=0.86,
        is_observation_fresh=True,
    )

    passed = (
        not r_vel.accepted
        and not r_dev.accepted
        and not r_lim.accepted
        and not r_nan.accepted
        and rec.state == RecoveryState.FAULT_LATCHED
        and rec.summary().reset_rejections == 4
    )
    return {
        "check_id": "rv03_reject_while_pos_or_vel_unsafe",
        "criterion": "3. Reject reset while joint positions or velocities violate safety conditions",
        "passed": bool(passed),
        "reset_requests": rec.summary().reset_requests,
        "reset_rejections": rec.summary().reset_rejections,
        "reset_acceptances": rec.summary().reset_acceptances,
        "final_state": rec.state.value,
        "rejection_reasons": list(r_vel.reasons + r_dev.reasons + r_lim.reasons + r_nan.reasons),
    }


def _test_rv04_and_rv05_mujoco_full_reset_and_transition(root: Path) -> dict[str, Any]:
    """Criteria 4, 5 & 6: MuJoCo disturbance -> FAULT_LATCHED -> anti-override -> valid reset -> NORMAL."""
    model, data = compile_arm_model(reset_to_home=True)
    ctrl = SineWaveController()
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(RecoveryConfig(latch_critical_faults=True))
    dist = DisturbanceConfig("shoulder", 1.0, 1.0, 48.0)

    ckpt = root / DEFAULT_V3_C_CHECKPOINT_PATH
    stats = root / DEFAULT_V3_C_NORM_STATS_PATH
    bc_ctrl: SupervisedBCV3Controller | None = None
    if ckpt.is_file() and stats.is_file():
        bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats))
        bc_ctrl.reset_episode(0)

    dt = float(model.opt.timestep)
    mon_every = max(1, round((1.0 / 50.0) / dt))

    ctrl_override_writes = 0
    bc_override_writes = 0
    rec_hold_writes = 0
    latched_at: float | None = None
    still_latched_before_reset = False
    reset_accepted = False
    resumed_normal_at: float | None = None
    max_abs_q = 0.0
    max_abs_u = 0.0

    for step in range(1, int(round(6.0 / dt)) + 1):
        sim_t = float(data.time)
        is_50hz = (step - 1) % mon_every == 0

        if bc_ctrl is not None and is_50hz:
            prev_u = [float(data.actuator(n).ctrl[0]) for n in ACTUATOR_NAMES]
            div_latest = div_mon.latest()
            div_pre = div_latest.state if div_latest is not None else div_mon.state
            fresh_pre = div_latest.is_observation_fresh if div_latest is not None else True
            q_o = [float(data.joint(n).qpos[0]) for n in JOINT_NAMES]
            qd_o = [float(data.joint(n).qvel[0]) for n in JOINT_NAMES]
            rt = ctrl.target_at(sim_t)
            vt = ctrl.target_velocity_at(sim_t)
            ee_o = [float(v) for v in data.site(END_EFFECTOR_SITE).xpos]
            obs_11 = q_o + qd_o + [float(rt.shoulder_rad), float(rt.elbow_rad)] + ee_o + [float(vt.shoulder_rad), float(vt.elbow_rad)]
            bc_ctrl.evaluate_step_50hz(
                sim_time=sim_t,
                observation_state=obs_11,
                prev_applied_ctrl=prev_u,
                divergence_state=div_pre,
                recovery_state=rec_mon.state,
                is_observation_fresh=fresh_pre,
                model=model,
                sensor_values=q_o + qd_o,
            )

        was_latched = rec_mon.is_latched
        if rec_mon.is_holding:
            if bc_ctrl is not None and bc_ctrl.is_active:
                bc_ctrl.notify_recovery_override(sim_t, rec_mon.state)
            rec_mon.apply_hold_commands(model, data)
            if was_latched:
                rec_hold_writes += 1
        elif bc_ctrl is not None and bc_ctrl.is_active:
            bc_ctrl.apply_active_command(model, data)
            if was_latched:
                bc_override_writes += 1
        else:
            ctrl.apply(data, model=model)
            if was_latched:
                ctrl_override_writes += 1

        data.joint("shoulder").qfrc_applied[0] = (
            dist.torque_nm if dist.start_time_s <= sim_t < dist.start_time_s + dist.duration_s else 0.0
        )
        mujoco.mj_step(model, data)

        st = read_robot_state(model, data)
        max_abs_q = max(max_abs_q, *(abs(v) for v in st.joint_positions.values()))
        max_abs_u = max(max_abs_u, *(abs(v) for v in st.ctrl_targets.values()))

        if step % mon_every == 0:
            prev_ev = div_mon.summary().event_count
            cmd = rec_mon.commanded_positions(st.sim_time) if rec_mon.is_holding else ctrl.commanded_positions(st.sim_time)
            d_read = div_mon.update(st.sim_time, cmd, st.joint_positions, observation_timestamp=st.sim_time)
            delta = div_mon.summary().event_count - prev_ev
            new_ev = div_mon.get_events()[-delta:] if delta > 0 else ()

            # Hold without reset up through t = 3.98s even after stabilized
            if st.sim_time >= 3.96 and st.sim_time < 4.00 and rec_mon.is_latched:
                still_latched_before_reset = True

            trigger_reset = abs(st.sim_time - 4.00) < 0.005 and rec_mon.is_latched
            prev_r = rec_mon.state
            prev_acc = rec_mon.summary().reset_acceptances

            r_read = rec_mon.update(
                st.sim_time,
                st.joint_positions,
                st.joint_velocities,
                d_read.state,
                divergence_events=new_ev,
                observation_timestamp=st.sim_time,
                is_observation_fresh=True,
                reset_requested=trigger_reset,
            )
            if r_read.state == RecoveryState.FAULT_LATCHED and latched_at is None:
                latched_at = st.sim_time
            if trigger_reset and rec_mon.summary().reset_acceptances > prev_acc:
                reset_accepted = True
            if prev_r != RecoveryState.NORMAL and r_read.state == RecoveryState.NORMAL:
                resumed_normal_at = st.sim_time
                ctrl.begin_blend_from(st.joint_positions, sim_time=st.sim_time, blend_duration_s=1.0)

    bounds_ok = max_abs_q <= JOINT_LIMIT_RAD + 0.05 and max_abs_u <= JOINT_LIMIT_RAD + 1e-6
    passed = (
        latched_at is not None
        and still_latched_before_reset
        and ctrl_override_writes == 0
        and bc_override_writes == 0
        and rec_hold_writes > 0
        and reset_accepted
        and resumed_normal_at is not None
        and rec_mon.state == RecoveryState.NORMAL
        and bounds_ok
    )
    return {
        "check_id": "rv04_05_06_mujoco_full_reset_and_anti_override",
        "criterion": "4-6. Accept clean reset, transition FAULT_LATCHED->NORMAL, prevent controller/BC override",
        "passed": bool(passed),
        "reset_requests": rec_mon.summary().reset_requests,
        "reset_rejections": rec_mon.summary().reset_rejections,
        "reset_acceptances": rec_mon.summary().reset_acceptances,
        "final_state": rec_mon.state.value,
        "latched_at_s": round(latched_at, 4) if latched_at is not None else None,
        "resumed_normal_at_s": round(resumed_normal_at, 4) if resumed_normal_at is not None else None,
        "ctrl_override_writes": ctrl_override_writes,
        "bc_override_writes": bc_override_writes,
        "rec_hold_writes_while_latched": rec_hold_writes,
        "bounds_respected": bounds_ok,
        "rejection_reasons": [],
    }


def run_reset_validation(
    *,
    output_dir: str | Path = DEFAULT_RESET_VALIDATION_OUTPUT_DIR,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run all 6 explicit-reset validation checks and write JSON, CSV, and Markdown reports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checks = [
        _test_rv01_reject_while_critical(),
        _test_rv02_reject_while_stale_and_ooo(),
        _test_rv03_reject_while_pos_or_vel_unsafe(),
        _test_rv04_and_rv05_mujoco_full_reset_and_transition(root=root),
    ]

    summary = {
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_failed": sum(1 for c in checks if not c["passed"]),
        "total_reset_requests": sum(int(c["reset_requests"]) for c in checks),
        "total_reset_rejections": sum(int(c["reset_rejections"]) for c in checks),
        "total_reset_acceptances": sum(int(c["reset_acceptances"]) for c in checks),
        "all_passed": all(bool(c["passed"]) for c in checks),
        "physical_hardware_connected": False,
        "safety_certification_claimed": False,
    }
    payload = {
        "output_dir": out_dir.as_posix(),
        "summary": summary,
        "checks": checks,
    }
    (out_dir / "reset_validation_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    cols = [
        "check_id",
        "criterion",
        "passed",
        "reset_requests",
        "reset_rejections",
        "reset_acceptances",
        "final_state",
    ]
    with (out_dir / "reset_validation_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for c in checks:
            writer.writerow({k: c.get(k) for k in cols})

    md_lines = [
        "# R3AI `FAULT_LATCHED` Explicit-Reset Validation Report",
        "",
        "> **Scope & Disclaimer:** Simulation-only verification of `RecoveryManager` (`FAULT_LATCHED`, `request_reset`, and `reset_requested=True`). No physical hardware connected; no real-world safety certification claimed.",
        "",
        "## 1. Summary",
        "",
        f"- **Checks Passed**: `{summary['checks_passed']} / {summary['checks_total']}`",
        f"- **Total Reset Requests**: `{summary['total_reset_requests']}` (`{summary['total_reset_rejections']}` rejected, `{summary['total_reset_acceptances']}` accepted)",
        "",
        "## 2. Verification Matrix (Criteria 1–6)",
        "",
        "| Check ID | Verified Criterion | Passed | Requests / Rejected / Accepted | Final State |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        md_lines.append(
            f"| `{c['check_id']}` | {c['criterion']} | **{'PASS' if c['passed'] else 'FAIL'}** | "
            f"`{c['reset_requests']} / {c['reset_rejections']} / {c['reset_acceptances']}` | `{c['final_state']}` |"
        )
    e2e = checks[-1]
    md_lines.extend([
        "",
        "## 3. Closed-Loop Anti-Override & Transition Telemetry (`rv04_05_06`)",
        "",
        f"- **Latched Timestamp**: `{e2e['latched_at_s']} s`",
        f"- **Resumed `NORMAL` Timestamp (after explicit reset at `t=4.00s`)**: `{e2e['resumed_normal_at_s']} s`",
        f"- **Controller / BC Override Writes While Latched**: `{e2e['ctrl_override_writes']}` / `{e2e['bc_override_writes']}`",
        f"- **`RecoveryManager` Hold Writes While Latched**: `{e2e['rec_hold_writes_while_latched']}`",
        f"- **Bounds Respected**: `{e2e['bounds_respected']}` (`<= +/-{JOINT_LIMIT_RAD} rad`)",
        "",
    ])
    (out_dir / "reset_validation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return payload
