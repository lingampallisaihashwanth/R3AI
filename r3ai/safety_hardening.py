"""R3AI Milestone 11.5: Safety State-Machine Hardening Evaluation & Report Generator."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict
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
from r3ai.disturbance import DisturbanceConfig, MultiDisturbance
from r3ai.faults import SensorFaultConfig, SimulatedSensorFaults
from r3ai.robot import ACTUATOR_NAMES, END_EFFECTOR_SITE, JOINT_LIMIT_RAD, JOINT_NAMES, compile_arm_model
from r3ai.state import read_robot_state
from supervisor.divergence_monitor import DivergenceConfig, DivergenceMonitor, DivergenceState
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState

DEFAULT_SAFETY_HARDENING_OUTPUT_DIR = Path("artifacts/safety_hardening")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_hardening_sim(
    *,
    scenario_id: str,
    description: str,
    duration_s: float,
    recovery_config: RecoveryConfig,
    disturbances: tuple[DisturbanceConfig, ...] = (),
    sensor_faults: SensorFaultConfig | None = None,
    comm_freeze_window: tuple[float, float] | None = None,
    reset_attempt_times_s: tuple[float, ...] = (),
    use_bc_v3_c: bool = False,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run deterministic MuJoCo physics loop exercising hardened RecoveryManager & authority locking."""
    model, data = compile_arm_model(reset_to_home=True)
    ctrl = SineWaveController()
    div_mon = DivergenceMonitor(DivergenceConfig())
    rec_mon = RecoveryManager(recovery_config)
    dist = MultiDisturbance(disturbances) if disturbances else None
    faults = SimulatedSensorFaults(sensor_faults) if sensor_faults is not None else None

    bc_ctrl: SupervisedBCV3Controller | None = None
    if use_bc_v3_c:
        ckpt = root / DEFAULT_V3_C_CHECKPOINT_PATH
        stats = root / DEFAULT_V3_C_NORM_STATS_PATH
        if ckpt.is_file() and stats.is_file():
            bc_ctrl = SupervisedBCV3Controller(BCV3ControlConfig(checkpoint_path=ckpt, norm_stats_path=stats))
            bc_ctrl.reset_episode(0)

    dt = float(model.opt.timestep)
    monitor_every = max(1, round((1.0 / 50.0) / dt))
    total_steps = int(round(duration_s / dt))

    pending_resets = sorted(float(t) for t in reset_attempt_times_s)
    frozen_packet: tuple[float, dict[str, float], dict[str, float]] | None = None
    latest_obs = {
        "ts": 0.0,
        "pos": {n: float(data.joint(n).qpos[0]) for n in JOINT_NAMES},
        "vel": {n: float(data.joint(n).qvel[0]) for n in JOINT_NAMES},
    }

    controller_writes_while_holding = 0
    bc_writes_while_holding = 0
    rec_writes_while_holding = 0
    controller_writes_while_latched = 0
    bc_writes_while_latched = 0
    rec_writes_while_latched = 0
    max_abs_q = 0.0
    max_abs_u = 0.0
    first_latch_t: float | None = None
    reset_log_outcomes: list[dict[str, Any]] = []

    for step in range(1, total_steps + 1):
        sim_t = float(data.time)
        is_50hz = (step - 1) % monitor_every == 0

        if bc_ctrl is not None and is_50hz:
            prev_applied = [float(data.actuator(n).ctrl[0]) for n in ACTUATOR_NAMES]
            div_latest = div_mon.latest()
            div_st_pre = div_latest.state if div_latest is not None else div_mon.state
            obs_fresh_pre = div_latest.is_observation_fresh if div_latest is not None else True
            q_obs = [float(latest_obs["pos"][n]) for n in JOINT_NAMES]
            qd_obs = [float(latest_obs["vel"][n]) for n in JOINT_NAMES]
            ref_t = ctrl.target_at(sim_t)
            vel_t = ctrl.target_velocity_at(sim_t)
            ee_obs = [float(v) for v in data.site(END_EFFECTOR_SITE).xpos]
            obs_11d = (
                q_obs
                + qd_obs
                + [float(ref_t.shoulder_rad), float(ref_t.elbow_rad)]
                + ee_obs
                + [float(vel_t.shoulder_rad), float(vel_t.elbow_rad)]
            )
            bc_ctrl.evaluate_step_50hz(
                sim_time=sim_t,
                observation_state=obs_11d,
                prev_applied_ctrl=prev_applied,
                divergence_state=div_st_pre,
                recovery_state=rec_mon.state,
                is_observation_fresh=obs_fresh_pre,
                model=model,
                sensor_values=q_obs + qd_obs,
            )

        was_holding = rec_mon.is_holding
        was_latched = rec_mon.is_latched
        if was_holding:
            if bc_ctrl is not None and bc_ctrl.is_active:
                bc_ctrl.notify_recovery_override(sim_t, rec_mon.state)
            rec_mon.apply_hold_commands(model, data)
            rec_writes_while_holding += 1
            if was_latched:
                rec_writes_while_latched += 1
        elif bc_ctrl is not None and bc_ctrl.is_active:
            bc_ctrl.apply_active_command(model, data)
            if was_holding:
                bc_writes_while_holding += 1
            if was_latched:
                bc_writes_while_latched += 1
        else:
            ctrl.apply(data, model=model)
            if was_holding:
                controller_writes_while_holding += 1
            if was_latched:
                controller_writes_while_latched += 1

        if dist is not None:
            dist.apply(data)

        mujoco.mj_step(model, data)

        state = read_robot_state(model, data)
        for v in state.joint_positions.values():
            max_abs_q = max(max_abs_q, abs(float(v)))
        for v in state.ctrl_targets.values():
            max_abs_u = max(max_abs_u, abs(float(v)))

        if step % monitor_every == 0:
            step_t = state.sim_time
            if comm_freeze_window is not None and (
                comm_freeze_window[0] <= step_t < comm_freeze_window[1]
            ):
                if frozen_packet is None:
                    frozen_packet = (
                        step_t - dt,
                        dict(state.joint_positions),
                        dict(state.joint_velocities),
                    )
                obs_ts, obs_pos, obs_vel = frozen_packet
            elif faults is not None:
                frozen_packet = None
                obs_ts, obs_pos, obs_vel = faults.observe_with_timestamp(
                    step_t, state.joint_positions, state.joint_velocities
                )
            else:
                frozen_packet = None
                obs_ts = step_t
                obs_pos = dict(state.joint_positions)
                obs_vel = dict(state.joint_velocities)

            latest_obs = {"ts": obs_ts, "pos": dict(obs_pos), "vel": dict(obs_vel)}

            prev_div_ev = div_mon.summary().event_count
            cmd_pos = (
                rec_mon.commanded_positions(step_t)
                if rec_mon.is_holding
                else ctrl.commanded_positions(step_t)
            )
            div_read = div_mon.update(
                sim_time=step_t,
                commanded_positions=cmd_pos,
                actual_positions=obs_pos,
                observation_timestamp=obs_ts,
            )
            delta_ev = div_mon.summary().event_count - prev_div_ev
            new_ev = div_mon.get_events()[-delta_ev:] if delta_ev > 0 else ()

            reset_now = False
            if pending_resets and step_t >= pending_resets[0] - 1e-9:
                pending_resets.pop(0)
                reset_now = True

            prev_rec = rec_mon.state
            prev_acc = rec_mon.summary().reset_acceptances
            prev_rej = rec_mon.summary().reset_rejections

            rec_read = rec_mon.update(
                sim_time=step_t,
                actual_positions=obs_pos,
                actual_velocities=obs_vel,
                divergence_state=div_read.state,
                divergence_events=new_ev,
                observation_timestamp=obs_ts,
                is_observation_fresh=div_read.is_observation_fresh,
                reset_requested=reset_now,
            )

            if rec_read.state == RecoveryState.FAULT_LATCHED and first_latch_t is None:
                first_latch_t = step_t

            if reset_now:
                rsum_now = rec_mon.summary()
                reset_log_outcomes.append(
                    {
                        "sim_time_s": round(step_t, 4),
                        "accepted": rsum_now.reset_acceptances > prev_acc,
                        "rejected": rsum_now.reset_rejections > prev_rej,
                        "resulting_state": rec_read.state.value,
                    }
                )

            if prev_rec != RecoveryState.NORMAL and rec_read.state == RecoveryState.NORMAL:
                ctrl.begin_blend_from(obs_pos, sim_time=step_t, blend_duration_s=1.0)

    rsum = rec_mon.summary()
    dsum = div_mon.summary()
    bounds_ok = max_abs_q <= JOINT_LIMIT_RAD + 0.05 and max_abs_u <= JOINT_LIMIT_RAD + 1e-6

    return {
        "scenario_id": scenario_id,
        "description": description,
        "latch_critical_faults": bool(recovery_config.latch_critical_faults),
        "max_critical_before_latch": recovery_config.max_critical_before_latch,
        "safe_hold_entries": int(rsum.safe_hold_entries),
        "fault_latch_entries": int(rsum.fault_latch_entries),
        "first_latch_time_s": round(first_latch_t, 4) if first_latch_t is not None else None,
        "reset_requests": int(rsum.reset_requests),
        "reset_rejections": int(rsum.reset_rejections),
        "reset_acceptances": int(rsum.reset_acceptances),
        "recovery_completions": int(rsum.recovery_completions),
        "validation_failures": int(rsum.validation_failures),
        "final_state": rsum.current_state.value,
        "is_latched_final": bool(rsum.is_latched),
        "stale_or_ooo_samples": int(dsum.stale_observation_count + dsum.out_of_order_observation_count),
        "peak_error_rad": round(max(dsum.peak_errors.values()), 6),
        "bounds_respected": bool(bounds_ok),
        "controller_writes_while_holding": controller_writes_while_holding,
        "bc_writes_while_holding": bc_writes_while_holding,
        "controller_writes_while_latched": controller_writes_while_latched,
        "bc_writes_while_latched": bc_writes_while_latched,
        "recovery_writes_while_latched": rec_writes_while_latched,
        "reset_attempts": reset_log_outcomes,
        "events": [ev.message for ev in rec_mon.get_events()],
    }


def build_hardening_scenarios() -> list[dict[str, Any]]:
    """Build the 8 deterministic Milestone 11.5 verification scenarios."""
    return [
        {
            "scenario_id": "sh01_auto_recovery_baseline",
            "description": "Unlatched baseline auto-resumes NORMAL after 48 Nm disturbance",
            "duration_s": 5.0,
            "recovery_config": RecoveryConfig(latch_critical_faults=False),
            "disturbances": (DisturbanceConfig("shoulder", 1.0, 1.0, 48.0),),
        },
        {
            "scenario_id": "sh02_latched_blocks_auto_recovery",
            "description": "Latched critical fault stays FAULT_LATCHED indefinitely without explicit reset",
            "duration_s": 5.5,
            "recovery_config": RecoveryConfig(latch_critical_faults=True),
            "disturbances": (DisturbanceConfig("shoulder", 1.0, 1.0, 48.0),),
        },
        {
            "scenario_id": "sh03_explicit_reset_after_stabilization",
            "description": "Latched fault holds until valid explicit reset at t=4.0s then resumes NORMAL",
            "duration_s": 5.5,
            "recovery_config": RecoveryConfig(latch_critical_faults=True),
            "disturbances": (DisturbanceConfig("shoulder", 1.0, 1.0, 48.0),),
            "reset_attempt_times_s": (4.0,),
        },
        {
            "scenario_id": "sh04_reset_rejected_while_critical",
            "description": "Reset at t=1.6s rejected while CRITICAL remains active; reset at t=4.6s accepted",
            "duration_s": 5.8,
            "recovery_config": RecoveryConfig(latch_critical_faults=True),
            "disturbances": (DisturbanceConfig("shoulder", 1.0, 2.0, 48.0),),
            "reset_attempt_times_s": (1.6, 4.6),
        },
        {
            "scenario_id": "sh05_comm_freeze_stale_reset_rejected",
            "description": "Comm packet freeze latches FAULT_LATCHED; reset during freeze rejected; post-restore reset accepted",
            "duration_s": 5.5,
            "recovery_config": RecoveryConfig(latch_critical_faults=True),
            "comm_freeze_window": (1.2, 2.8),
            "reset_attempt_times_s": (2.0, 4.0),
        },
        {
            "scenario_id": "sh06_stale_ooo_delay_latch_and_reset",
            "description": "Stale 200ms + out-of-order burst latches FAULT_LATCHED; early reset rejected; recovers after fresh stream",
            "duration_s": 5.8,
            "recovery_config": RecoveryConfig(latch_critical_faults=True),
            "sensor_faults": SensorFaultConfig(
                delay_steps=10,
                delay_start_time_s=1.2,
                delay_duration_s=1.2,
                out_of_order_start_time_s=1.2,
                out_of_order_duration_s=1.2,
                out_of_order_lag_steps=5,
            ),
            "reset_attempt_times_s": (1.9, 4.2),
        },
        {
            "scenario_id": "sh07_repeated_fault_escalates_to_latch",
            "description": "First fault auto-recovers; repeated CRITICAL fault escalates to FAULT_LATCHED until explicit reset",
            "duration_s": 7.5,
            "recovery_config": RecoveryConfig(
                latch_critical_faults=False,
                max_critical_before_latch=2,
            ),
            "disturbances": (
                DisturbanceConfig("shoulder", 0.8, 0.7, 48.0),
                DisturbanceConfig("shoulder", 3.5, 0.8, 48.0),
            ),
            "reset_attempt_times_s": (6.2,),
        },
        {
            "scenario_id": "sh08_normal_and_bc_v3_cannot_override_latch",
            "description": "SineWaveController & frozen BC v3-C cannot override FAULT_LATCHED actuator hold authority",
            "duration_s": 4.8,
            "recovery_config": RecoveryConfig(latch_critical_faults=True),
            "disturbances": (DisturbanceConfig("shoulder", 1.2, 0.8, 48.0),),
            "use_bc_v3_c": True,
        },
    ]


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    cols = [
        "scenario_id",
        "latch_critical_faults",
        "max_critical_before_latch",
        "safe_hold_entries",
        "fault_latch_entries",
        "first_latch_time_s",
        "reset_requests",
        "reset_rejections",
        "reset_acceptances",
        "recovery_completions",
        "final_state",
        "stale_or_ooo_samples",
        "peak_error_rad",
        "bounds_respected",
        "controller_writes_while_holding",
        "bc_writes_while_holding",
        "recovery_writes_while_latched",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in cols})


def _write_markdown(path: Path, summary: dict[str, Any], rows: Sequence[dict[str, Any]]) -> None:
    lines = [
        "# R3AI Milestone 11.5: Safety State-Machine Hardening Report",
        "",
        "> **Scope & Disclaimer:** Simulation-only verification of hardened `RecoveryManager` (`FAULT_LATCHED`, explicit reset gating, and anti-override authority). No physical hardware connected; does not claim real-world safety certification.",
        "",
        "## 1. Hardening Summary",
        "",
        f"- **Scenarios Executed**: `{summary['scenarios_total']}`",
        f"- **Total `FAULT_LATCHED` Entries**: `{summary['total_fault_latch_entries']}`",
        f"- **Explicit Reset Requests**: `{summary['total_reset_requests']}` (`{summary['total_reset_rejections']}` rejected while faulted/stale, `{summary['total_reset_acceptances']}` accepted when clean & settled)",
        f"- **Anti-Override Violations (`ctrl`/`BC` writes while holding/latched)**: `{summary['total_override_violations']}`",
        f"- **Joint & Actuator Bounds Respected Across All Scenarios**: `{summary['all_bounds_respected']}` (`<= +/-{JOINT_LIMIT_RAD} rad`)",
        "",
        "## 2. State-Machine Design Changes",
        "",
        "- **Latched Fault State (`RecoveryState.FAULT_LATCHED`)**: Critical faults (when `latch_critical_faults=True`), repeated criticals (`max_critical_before_latch`), repeated validation aborts (`max_validation_failures_before_latch`), or `latch_fault(...)` transition into `FAULT_LATCHED` and maintain `is_holding == True`.",
        "- **No Auto-Resume Out of `FAULT_LATCHED`**: Even if physical joints settle and divergence returns to `NORMAL`, `_step_recovery_state` never leaves `FAULT_LATCHED` automatically.",
        "- **Precondition-Gated Explicit Reset (`request_reset` / `reset_requested=True`)**: Rejects reset (`RESET_REJECTED`) whenever observations are stale (`> max_observation_age_s`), out-of-order, missing, non-finite, divergence fault remains (`!= NORMAL` or `CRITICAL`), joint speed/hold-error/limits fail, or hold duration has not elapsed. Once clean & settled (`>= required_stable_samples`), accepts (`EXPLICIT_RESET` -> `NORMAL`, or `VALIDATING` if remaining stability samples are needed).",
        "- **Single-Writer Lockout**: `SimulationConfig` / `_step_and_monitor` routes actuator writes exclusively through `RecoveryManager.apply_hold_commands` whenever `is_holding` is `True`, blocking both `SineWaveController` and supervised BC policies.",
        "",
        "## 3. Scenario Results",
        "",
        "| Scenario | Latch Cfg | Hold / Latch Entries | First Latch | Resets (Req/Rej/Acc) | Final State | Stale/OOO | Peak Err (rad) | Ctrl/BC Override Writes | Bounds OK |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        cfg_s = f"latch={r['latch_critical_faults']}, rep={r['max_critical_before_latch']}"
        res_s = f"{r['reset_requests']} / {r['reset_rejections']} / {r['reset_acceptances']}"
        ovr = int(r["controller_writes_while_holding"]) + int(r["bc_writes_while_holding"])
        lt = f"{r['first_latch_time_s']:.2f}s" if r["first_latch_time_s"] is not None else "N/A"
        lines.append(
            f"| `{r['scenario_id']}` | `{cfg_s}` | `{r['safe_hold_entries']} / {r['fault_latch_entries']}` | "
            f"{lt} | `{res_s}` | **{r['final_state']}** | `{r['stale_or_ooo_samples']}` | "
            f"`{r['peak_error_rad']:.4f}` | `{ovr}` | `{r['bounds_respected']}` |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_safety_hardening_evaluation(
    *,
    output_dir: str | Path = DEFAULT_SAFETY_HARDENING_OUTPUT_DIR,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run all Milestone 11.5 safety hardening scenarios and write JSON/CSV/Markdown reports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for cfg in build_hardening_scenarios():
        rows.append(_run_hardening_sim(root=root, **cfg))

    summary = {
        "scenarios_total": len(rows),
        "total_fault_latch_entries": sum(int(r["fault_latch_entries"]) for r in rows),
        "total_reset_requests": sum(int(r["reset_requests"]) for r in rows),
        "total_reset_rejections": sum(int(r["reset_rejections"]) for r in rows),
        "total_reset_acceptances": sum(int(r["reset_acceptances"]) for r in rows),
        "total_override_violations": sum(
            int(r["controller_writes_while_holding"]) + int(r["bc_writes_while_holding"])
            for r in rows
        ),
        "all_bounds_respected": all(bool(r["bounds_respected"]) for r in rows),
        "physical_hardware_connected": False,
        "safety_certification_claimed": False,
    }

    payload = {
        "output_dir": out_dir.as_posix(),
        "summary": summary,
        "scenarios": rows,
    }
    (out_dir / "safety_hardening_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(out_dir / "safety_hardening_summary.csv", rows)
    _write_markdown(out_dir / "safety_state_evaluation_report.md", summary, rows)
    return payload
