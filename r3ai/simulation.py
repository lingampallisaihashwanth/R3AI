"""Simulation runner for the two-joint robotic arm (viewer window and headless)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time

import mujoco
import mujoco.viewer

from r3ai.bc_controller import BCControlConfig, SupervisedBCController
from r3ai.bc_v3_runtime import BCV3ControlConfig, SupervisedBCV3Controller
from r3ai.controller import SineWaveController
from r3ai.disturbance import DisturbanceConfig, MultiDisturbance
from r3ai.faults import SensorFaultConfig, SimulatedSensorFaults
from r3ai.live_dashboard import LiveDashboardServer, TelemetryStore
from r3ai.monitor import StateMonitor
from r3ai.robot import ACTUATOR_NAMES, END_EFFECTOR_SITE, JOINT_NAMES, compile_arm_model
from r3ai.shadow_policy import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_NORM_STATS_PATH,
    ShadowPolicyRunner,
    summarize_shadow_records,
)
from r3ai.state import read_robot_state
from r3ai.trace_recorder import TraceRecorder, classify_episode_category
from supervisor.divergence_monitor import (
    DeviationEvent,
    DivergenceConfig,
    DivergenceMonitor,
    DivergenceState,
)
from supervisor.recovery_manager import RecoveryConfig, RecoveryManager, RecoveryState


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for simulation execution, monitoring, and recovery."""

    show_viewer: bool = True
    duration_s: float | None = None
    monitor_hz: float = 50.0
    print_hz: float = 5.0
    render_hz: float = 60.0
    realtime: bool = True
    verbose: bool = True
    enable_divergence_monitor: bool = True
    divergence_config: DivergenceConfig | None = None
    enable_recovery_manager: bool = True
    recovery_config: RecoveryConfig | None = None
    disturbance: DisturbanceConfig | None = None
    disturbances: tuple[DisturbanceConfig, ...] = ()
    sensor_faults: SensorFaultConfig | None = None
    enable_trace_recording: bool = False
    trace_dir: str | Path = "traces"
    recording_hz: float = 50.0
    task_description: str = "track sinusoidal joint trajectory"
    episode_index: int | None = None
    initial_qpos: tuple[float, float] | None = None
    corrective_blend_duration_s: float = 0.0
    seed: int | None = None
    episode_category: str = "nominal"
    enable_shadow_eval: bool = False
    shadow_checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH
    shadow_norm_stats_path: str | Path | None = DEFAULT_NORM_STATS_PATH
    enable_bc_control: bool = False
    bc_control_config: BCControlConfig | None = None
    enable_bc_v3_control: bool = False
    bc_v3_control_config: BCV3ControlConfig | None = None
    enable_dashboard: bool = False
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765
    dashboard_open_browser: bool = True

    def __post_init__(self) -> None:
        if self.enable_bc_control and self.enable_bc_v3_control:
            raise ValueError("Cannot enable both enable_bc_control and enable_bc_v3_control.")


class _ReferenceTargetAdapter:
    """Read-only desired position provider used while BC writes actuator controls."""

    def __init__(self, controller: SineWaveController) -> None:
        self._controller = controller

    def commanded_positions(self, sim_time: float | None = None) -> dict[str, float]:
        target = self._controller.target_at(0.0 if sim_time is None else float(sim_time))
        return {
            "shoulder": target.shoulder_rad,
            "elbow": target.elbow_rad,
        }


def _configure_camera(viewer: mujoco.viewer.Handle) -> None:
    """Frame the two-joint robotic arm cleanly in the simulation window."""
    viewer.cam.lookat[:] = [0.0, 0.0, 0.85]
    viewer.cam.distance = 2.1
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -12.0


def _wait_for_viewer_shutdown(timeout_s: float = 2.0) -> None:
    """Wait for MuJoCo viewer background thread teardown before process exit."""
    for thread in threading.enumerate():
        if thread is threading.current_thread() or not thread.is_alive():
            continue
        target = getattr(thread, "_target", None)
        if getattr(target, "__name__", "") == "_launch_internal":
            thread.join(timeout=timeout_s)


def _capture_pre_step_snapshot(
    data: mujoco.MjData,
    controller: SineWaveController,
    divergence_monitor: DivergenceMonitor | None,
    recovery_manager: RecoveryManager | None,
    *,
    use_reference_target: bool = False,
) -> tuple[float, list[float], list[float], list[float], list[float], list[float], str, str, bool]:
    """Capture immutable s(t) and applied_action a(t) immediately before mj_step()."""
    sim_t_pre = float(data.time)
    if recovery_manager is not None and recovery_manager.is_holding:
        active_source: object = recovery_manager
    elif use_reference_target:
        active_source = _ReferenceTargetAdapter(controller)
    else:
        active_source = controller
    desired_map = active_source.commanded_positions(sim_t_pre)
    latest_div = divergence_monitor.latest() if divergence_monitor is not None else None
    div_state_str = (
        latest_div.state.value
        if latest_div is not None
        else (divergence_monitor.state.value if divergence_monitor is not None else "DISABLED")
    )
    rec_state_str = recovery_manager.state.value if recovery_manager is not None else "DISABLED"
    obs_fresh = latest_div.is_observation_fresh if latest_div is not None else True

    q_vals = [float(data.joint(name).qpos[0]) for name in JOINT_NAMES]
    qd_vals = [float(data.joint(name).qvel[0]) for name in JOINT_NAMES]
    qdes_vals = [float(desired_map[name]) for name in JOINT_NAMES]
    ee_vals = [float(v) for v in data.site(END_EFFECTOR_SITE).xpos]
    applied_vals = [float(data.actuator(name).ctrl[0]) for name in ACTUATOR_NAMES]
    return (
        sim_t_pre,
        q_vals,
        qd_vals,
        qdes_vals,
        ee_vals,
        applied_vals,
        div_state_str,
        rec_state_str,
        obs_fresh,
    )


def _publish_dashboard_sample(
    store: TelemetryStore,
    *,
    state: Any,
    controller: SineWaveController,
    divergence_monitor: DivergenceMonitor | None,
    recovery_manager: RecoveryManager | None,
    bc_controller: SupervisedBCController | SupervisedBCV3Controller | None,
    active_writer: str,
    div_reading: Any,
    rec_reading: Any,
    cursors: list[int],
) -> None:
    """Copy immutable 50 Hz telemetry fields into the read-only TelemetryStore."""
    q_vals = [float(state.joint_positions[n]) for n in JOINT_NAMES]
    qd_vals = [float(state.joint_velocities[n]) for n in JOINT_NAMES]
    ee_vals = [float(v) for v in state.end_effector_pos]

    if recovery_manager is not None and recovery_manager.is_holding:
        des_map = recovery_manager.commanded_positions(state.sim_time)
    elif div_reading is not None:
        des_map = div_reading.commanded_positions
    else:
        des_map = controller.commanded_positions(state.sim_time)
    des_vals = [float(des_map[n]) for n in JOINT_NAMES]

    div_st = div_reading.state.value if div_reading is not None else "DISABLED"
    obs_fresh = bool(div_reading.is_observation_fresh) if div_reading is not None else True
    rec_st = (
        rec_reading.state.value
        if rec_reading is not None
        else (recovery_manager.state.value if recovery_manager is not None else "DISABLED")
    )

    new_bc: list[tuple[float, str, str, str, str]] = []
    new_div: list[tuple[float, str, str, str, str]] = []
    new_rec: list[tuple[float, str, str, str, str]] = []

    if bc_controller is not None:
        all_bc_ev = bc_controller.get_events()
        for ev in all_bc_ev[cursors[0] :]:
            new_bc.append((ev.sim_time, ev.wall_timestamp, ev.event_type, ev.reason, ev.message))
        cursors[0] = len(all_bc_ev)

        bc_sum = bc_controller.summary()
        bc_recs = bc_controller.get_records()
        latest_rec = bc_recs[-1] if bc_recs else None
        latest_lat = latest_rec.inference_latency_ms if latest_rec is not None else None
        if latest_lat is None and bc_sum.latency_mean_ms > 0.0:
            latest_lat = bc_sum.latency_mean_ms
        mean_lat = bc_sum.latency_mean_ms if bc_sum.latency_mean_ms > 0.0 else None
        p95_lat = bc_sum.latency_p95_ms if bc_sum.latency_p95_ms > 0.0 else None
        warmup_done = bool(bc_controller.is_warmup_complete(state.sim_time))
        distinct_obs = len(bc_recs)
        warmup_req = int(bc_controller.config.warmup_frames)
        warmup_dur = float(bc_controller.config.warmup_duration_s)
        bc_steps = int(bc_sum.bc_enabled_steps)
        teacher_steps = int(bc_sum.teacher_steps)
        rec_steps = int(bc_sum.recovery_steps)
        fb_events = [ev.reason for ev in all_bc_ev if ev.event_type == "FALLBACK"]
        fb_reason = fb_events[-1] if fb_events else None
    else:
        latest_lat = mean_lat = p95_lat = None
        warmup_done = False
        distinct_obs = warmup_req = 0
        warmup_dur = 0.0
        bc_steps = rec_steps = 0
        teacher_steps = 1
        fb_reason = None

    if divergence_monitor is not None:
        all_div_ev = divergence_monitor.get_events()
        for ev in all_div_ev[cursors[1] :]:
            new_div.append((ev.sim_time, ev.wall_timestamp, ev.previous_state.value, ev.state.value, ev.message))
        cursors[1] = len(all_div_ev)

    if recovery_manager is not None:
        all_rec_ev = recovery_manager.get_events()
        for ev in all_rec_ev[cursors[2] :]:
            new_rec.append((ev.sim_time, ev.wall_timestamp, ev.previous_state.value, ev.state.value, ev.message))
        cursors[2] = len(all_rec_ev)

    writer_effective = (
        "recovery_manager"
        if (recovery_manager is not None and recovery_manager.is_holding)
        else active_writer
    )
    store.publish_sample(
        sim_time=state.sim_time,
        joint_positions=q_vals,
        desired_positions=des_vals,
        joint_velocities=qd_vals,
        end_effector_pos=ee_vals,
        divergence_state=div_st,
        recovery_state=rec_st,
        is_observation_fresh=obs_fresh,
        active_writer=writer_effective,
        warmup_complete=warmup_done,
        distinct_frames_observed=distinct_obs,
        warmup_frames_required=warmup_req,
        warmup_duration_s=warmup_dur,
        bc_steps=bc_steps,
        teacher_steps=teacher_steps,
        recovery_steps=rec_steps,
        latest_latency_ms=latest_lat,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        fallback_reason=fb_reason,
        new_bc_events=new_bc,
        new_div_events=new_div,
        new_rec_events=new_rec,
    )


def _step_and_monitor(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: SineWaveController,
    monitor: StateMonitor,
    divergence_monitor: DivergenceMonitor | None,
    recovery_manager: RecoveryManager | None,
    disturbance: MultiDisturbance | None,
    sensor_faults: SimulatedSensorFaults | None,
    trace_recorder: TraceRecorder | None,
    step_index: int,
    monitor_every_steps: int,
    record_every_steps: int,
    print_every_steps: int,
    verbose: bool,
    shadow_evaluator: ShadowPolicyRunner | None = None,
    bc_controller: SupervisedBCController | None = None,
    latest_sensor_obs: dict[str, dict[str, float]] | None = None,
    dagger_collector: object | None = None,
    dashboard_store: TelemetryStore | None = None,
    dashboard_cursors: list[int] | None = None,
) -> None:
    """Apply active control (and optional disturbance), record pre-step trace/shadow, and step."""
    is_50hz_tick = (step_index - 1) % monitor_every_steps == 0
    bc_pred_50hz: list[float] | None = None
    bc_lat_50hz: float | None = None
    bc_fallback_50hz: str | None = None
    obs_9d_50hz: list[float] | None = None
    div_state_pre = DivergenceState.NORMAL
    rec_state_pre = RecoveryState.NORMAL
    obs_fresh_pre = True

    if bc_controller is not None:
        sim_t_pre = float(data.time)
        latest_div = divergence_monitor.latest() if divergence_monitor is not None else None
        div_state_pre = (
            latest_div.state
            if latest_div is not None
            else (
                divergence_monitor.state
                if divergence_monitor is not None
                else DivergenceState.NORMAL
            )
        )
        obs_fresh_pre = latest_div.is_observation_fresh if latest_div is not None else True
        rec_state_pre = (
            recovery_manager.state if recovery_manager is not None else RecoveryState.NORMAL
        )

        if is_50hz_tick:
            prev_applied = [float(data.actuator(name).ctrl[0]) for name in ACTUATOR_NAMES]
            if latest_sensor_obs is not None:
                obs_q_map = latest_sensor_obs["pos"]
                obs_qd_map = latest_sensor_obs["vel"]
                q_vals_obs = [float(obs_q_map[name]) for name in JOINT_NAMES]
                qd_vals_obs = [float(obs_qd_map[name]) for name in JOINT_NAMES]
                sensor_vals = q_vals_obs + qd_vals_obs
            else:
                q_vals_obs = [float(data.joint(name).qpos[0]) for name in JOINT_NAMES]
                qd_vals_obs = [float(data.joint(name).qvel[0]) for name in JOINT_NAMES]
                sensor_vals = None
            ref_target = controller.target_at(sim_t_pre)
            qdes_vals_obs = [float(ref_target.shoulder_rad), float(ref_target.elbow_rad)]
            ee_vals_obs = [float(v) for v in data.site(END_EFFECTOR_SITE).xpos]
            obs_50hz = q_vals_obs + qd_vals_obs + qdes_vals_obs + ee_vals_obs
            if getattr(bc_controller, "state_dim", 9) == 11:
                vel_target = controller.target_velocity_at(sim_t_pre)
                obs_50hz = obs_50hz + [
                    float(vel_target.shoulder_rad),
                    float(vel_target.elbow_rad),
                ]
            obs_9d_50hz = obs_50hz

            prev_bc_events = len(bc_controller.get_events())
            _, pred_arr, bc_lat_50hz, bc_fallback_50hz = bc_controller.evaluate_step_50hz(
                sim_time=sim_t_pre,
                observation_state=obs_50hz,
                prev_applied_ctrl=prev_applied,
                divergence_state=div_state_pre,
                recovery_state=rec_state_pre,
                is_observation_fresh=obs_fresh_pre,
                model=model,
                sensor_values=sensor_vals,
            )
            if pred_arr is not None:
                bc_pred_50hz = [float(v) for v in pred_arr]
            if verbose:
                new_bc_events = bc_controller.get_events()[prev_bc_events:]
                for bc_ev in new_bc_events:
                    print(f"[BC_CONTROL] {bc_ev.message}")

    # Enforce strict single-writer actuator authority per physics step:
    # RecoveryManager > SupervisedBCController > SineWaveController.
    if recovery_manager is not None and recovery_manager.is_holding:
        active_writer = "recovery_manager"
        if bc_controller is not None and bc_controller.is_active:
            bc_controller.notify_recovery_override(float(data.time), recovery_manager.state)
        recovery_manager.apply_hold_commands(model, data)
    elif bc_controller is not None and bc_controller.is_active:
        active_writer = "bc_policy"
        bc_controller.apply_active_command(model, data)
    else:
        active_writer = "sine_wave_controller"
        controller.apply(data, model=model)

    if bc_controller is not None:
        applied_after_write = [float(data.actuator(name).ctrl[0]) for name in ACTUATOR_NAMES]
        bc_controller.record_step_telemetry(
            active_writer=active_writer,
            sim_time=float(data.time),
            warmup_complete=bc_controller.is_warmup_complete(float(data.time)),
            divergence_state=div_state_pre.value,
            recovery_state=rec_state_pre.value,
            is_observation_fresh=obs_fresh_pre,
            observation_state=obs_9d_50hz or [],
            reference_action=(
                applied_after_write if active_writer == "sine_wave_controller" else None
            ),
            predicted_bc_action=bc_pred_50hz,
            applied_action=applied_after_write,
            inference_latency_ms=bc_lat_50hz,
            fallback_reason=bc_fallback_50hz,
            record_50hz_row=is_50hz_tick,
        )

    if dagger_collector is not None and is_50hz_tick:
        dagger_collector.observe_pre_step_50hz(  # type: ignore[attr-defined]
            model=model,
            data=data,
            controller=controller,
            bc_controller=bc_controller,
            active_writer=active_writer,
            divergence_state=div_state_pre.value,
            recovery_state=rec_state_pre.value,
            is_observation_fresh=obs_fresh_pre,
        )

    if disturbance is not None:
        disturbance.apply(data)

    # Capture s(t) and actual applied actuator control a(t) immediately before mj_step().
    need_trace = trace_recorder is not None and (step_index - 1) % record_every_steps == 0
    need_shadow = shadow_evaluator is not None and is_50hz_tick
    if need_trace or need_shadow:
        (
            sim_t_pre,
            q_vals,
            qd_vals,
            qdes_vals,
            ee_vals,
            applied_vals,
            div_state_str,
            rec_state_str,
            obs_fresh,
        ) = _capture_pre_step_snapshot(
            data,
            controller,
            divergence_monitor,
            recovery_manager,
            use_reference_target=(active_writer == "bc_policy"),
        )
        if need_trace and trace_recorder is not None:
            trace_recorder.record_frame(
                sim_time=sim_t_pre,
                joint_positions=q_vals,
                joint_velocities=qd_vals,
                desired_joint_positions=qdes_vals,
                end_effector_pos=ee_vals,
                applied_action=applied_vals,
                divergence_state=div_state_str,
                recovery_state=rec_state_str,
                is_observation_fresh=obs_fresh,
            )
        if need_shadow and shadow_evaluator is not None:
            # Pass only immutable float copies; shadow mode cannot touch model/data/supervisors.
            shadow_obs = q_vals + qd_vals + qdes_vals + ee_vals
            if getattr(shadow_evaluator, "state_dim", 9) == 11:
                vel_t_pre = controller.target_velocity_at(sim_t_pre)
                shadow_obs = shadow_obs + [
                    float(vel_t_pre.shoulder_rad),
                    float(vel_t_pre.elbow_rad),
                ]
            shadow_evaluator.observe_and_predict(
                sim_time=sim_t_pre,
                observation_state=shadow_obs,
                teacher_action=applied_vals,
                divergence_state=div_state_str,
                recovery_state=rec_state_str,
            )

    mujoco.mj_step(model, data)

    if step_index % monitor_every_steps == 0:
        state = read_robot_state(model, data)
        alerts = monitor.record(state)

        if sensor_faults is not None:
            obs_ts, obs_pos, obs_vel = sensor_faults.observe_with_timestamp(
                state.sim_time,
                state.joint_positions,
                state.joint_velocities,
            )
        else:
            obs_ts = state.sim_time
            obs_pos = state.joint_positions
            obs_vel = state.joint_velocities

        if latest_sensor_obs is not None:
            latest_sensor_obs["pos"] = obs_pos
            latest_sensor_obs["vel"] = obs_vel

        div_text = ""
        rec_text = ""
        div_reading = None
        rec_reading = None
        new_div_events: list[DeviationEvent] = []

        if divergence_monitor is not None:
            prev_div_events = divergence_monitor.summary().event_count
            if recovery_manager is not None and recovery_manager.is_holding:
                active_source: object = recovery_manager
            elif active_writer == "bc_policy":
                active_source = _ReferenceTargetAdapter(controller)
            else:
                active_source = controller
            if sensor_faults is not None:
                div_reading = divergence_monitor.update(
                    sim_time=state.sim_time,
                    commanded_positions=active_source.commanded_positions(state.sim_time),
                    actual_positions=obs_pos,
                    observation_timestamp=obs_ts,
                )
            else:
                div_reading = divergence_monitor.evaluate_step(
                    active_source,
                    model,
                    data,
                    observation_timestamp=obs_ts,
                )
            div_text = f" | {divergence_monitor.format_reading(div_reading)}"
            delta_div = divergence_monitor.summary().event_count - prev_div_events
            if delta_div > 0:
                new_div_events = divergence_monitor.get_events()[-delta_div:]
                if verbose:
                    for event in new_div_events:
                        print(f"[DIVERGENCE] {event.message}")

        if recovery_manager is not None and div_reading is not None:
            prev_rec_state = recovery_manager.state
            prev_rec_events = recovery_manager.summary().event_count
            rec_reading = recovery_manager.update(
                sim_time=state.sim_time,
                actual_positions=obs_pos,
                actual_velocities=obs_vel,
                divergence_state=div_reading.state,
                divergence_events=new_div_events,
                observation_timestamp=obs_ts,
                is_observation_fresh=div_reading.is_observation_fresh,
            )
            rec_text = f" | {recovery_manager.format_reading(rec_reading)}"

            if prev_rec_state != RecoveryState.NORMAL and recovery_manager.state == RecoveryState.NORMAL:
                controller.begin_blend_from(
                    obs_pos,
                    sim_time=state.sim_time,
                    blend_duration_s=1.0,
                )

            if bc_controller is not None and recovery_manager.is_holding and bc_controller.is_active:
                prev_bc_events = len(bc_controller.get_events())
                bc_controller.notify_recovery_override(state.sim_time, recovery_manager.state)
                if verbose:
                    for bc_ev in bc_controller.get_events()[prev_bc_events:]:
                        print(f"[BC_CONTROL] {bc_ev.message}")

            delta_rec = recovery_manager.summary().event_count - prev_rec_events
            if verbose and delta_rec > 0:
                for event in recovery_manager.get_events()[-delta_rec:]:
                    print(f"[RECOVERY] {event.message}")

        if dashboard_store is not None and dashboard_cursors is not None:
            _publish_dashboard_sample(
                dashboard_store,
                state=state,
                controller=controller,
                divergence_monitor=divergence_monitor,
                recovery_manager=recovery_manager,
                bc_controller=bc_controller,
                active_writer=active_writer,
                div_reading=div_reading,
                rec_reading=rec_reading,
                cursors=dashboard_cursors,
            )

        if verbose:
            for alert in alerts:
                print(f"[ALERT t={alert.sim_time:6.2f}s] {alert.code}: {alert.message}")
            if step_index % print_every_steps == 0:
                print(f"{monitor.format_state(state)}{div_text}{rec_text}")


def run_simulation(
    config: SimulationConfig | None = None,
    controller: SineWaveController | None = None,
    monitor: StateMonitor | None = None,
    divergence_monitor: DivergenceMonitor | None = None,
    recovery_manager: RecoveryManager | None = None,
    trace_recorder: TraceRecorder | None = None,
    shadow_evaluator: ShadowPolicyRunner | None = None,
    bc_controller: SupervisedBCController | None = None,
    dagger_collector: object | None = None,
    dashboard_store: TelemetryStore | None = None,
) -> StateMonitor:
    """Run the MuJoCo physics simulation with optional interactive viewer window."""
    cfg = config or SimulationConfig()
    ctrl = controller or SineWaveController()
    mon = monitor or StateMonitor()

    rec_mon: RecoveryManager | None = None
    if cfg.enable_recovery_manager or recovery_manager is not None:
        rec_mon = recovery_manager or RecoveryManager(cfg.recovery_config)

    div_mon: DivergenceMonitor | None = None
    if cfg.enable_divergence_monitor or divergence_monitor is not None or rec_mon is not None:
        div_mon = divergence_monitor or DivergenceMonitor(cfg.divergence_config)

    recorder: TraceRecorder | None = None
    if trace_recorder is not None or cfg.enable_trace_recording:
        recorder = trace_recorder or TraceRecorder(
            output_dir=cfg.trace_dir,
            recording_hz=cfg.recording_hz,
        )

    shadow_runner: ShadowPolicyRunner | None = None
    if shadow_evaluator is not None or cfg.enable_shadow_eval:
        shadow_runner = shadow_evaluator or ShadowPolicyRunner(
            checkpoint_path=cfg.shadow_checkpoint_path,
            norm_stats_path=cfg.shadow_norm_stats_path,
        )
        shadow_runner.reset_episode(
            episode_index=0 if cfg.episode_index is None else cfg.episode_index,
            scenario_category=cfg.episode_category,
        )

    bc_ctrl: SupervisedBCController | SupervisedBCV3Controller | None = None
    if bc_controller is not None:
        bc_ctrl = bc_controller
    elif cfg.enable_bc_v3_control:
        bc_ctrl = SupervisedBCV3Controller(cfg.bc_v3_control_config or BCV3ControlConfig())
    elif cfg.enable_bc_control:
        bc_ctrl = SupervisedBCController(cfg.bc_control_config)
    if bc_ctrl is not None:
        bc_ctrl.reset_episode(episode_index=0 if cfg.episode_index is None else cfg.episode_index)

    all_disturbances: list[DisturbanceConfig] = []
    if cfg.disturbance is not None:
        all_disturbances.append(cfg.disturbance)
    all_disturbances.extend(cfg.disturbances)
    dist = MultiDisturbance(all_disturbances) if all_disturbances else None
    faults = SimulatedSensorFaults(cfg.sensor_faults) if cfg.sensor_faults is not None else None

    if not cfg.show_viewer and cfg.duration_s is None:
        duration_s: float | None = 5.0
    else:
        duration_s = cfg.duration_s

    model, data = compile_arm_model(reset_to_home=True, initial_qpos=cfg.initial_qpos)
    dt = float(model.opt.timestep)
    physics_hz = 1.0 / dt

    if cfg.corrective_blend_duration_s > 0.0:
        init_map = {
            name: float(data.joint(name).qpos[0])
            for name in JOINT_NAMES
        }
        ctrl.begin_blend_from(
            init_map,
            sim_time=0.0,
            blend_duration_s=cfg.corrective_blend_duration_s,
        )
    monitor_every_steps = max(1, round((1.0 / cfg.monitor_hz) / dt))
    record_every_steps = (
        max(1, round(physics_hz / recorder.recording_hz))
        if recorder is not None
        else 1
    )
    print_every_steps = max(monitor_every_steps, round((1.0 / cfg.print_hz) / dt))
    steps_per_frame = max(1, round((1.0 / cfg.render_hz) / dt))

    # Record initial state at t=0 after mj_forward.
    initial_state = read_robot_state(model, data)
    mon.record(initial_state)
    if faults is not None:
        obs_ts0, obs_pos0, obs_vel0 = faults.observe_with_timestamp(
            initial_state.sim_time,
            initial_state.joint_positions,
            initial_state.joint_velocities,
        )
    else:
        obs_ts0 = initial_state.sim_time
        obs_pos0 = initial_state.joint_positions
        obs_vel0 = initial_state.joint_velocities

    latest_sensor_obs: dict[str, dict[str, float]] = {
        "pos": dict(obs_pos0),
        "vel": dict(obs_vel0),
    }

    initial_div_text = ""
    initial_rec_text = ""
    initial_div = None
    initial_rec = None
    if div_mon is not None:
        if faults is not None:
            initial_div = div_mon.update(
                sim_time=initial_state.sim_time,
                commanded_positions=ctrl.commanded_positions(initial_state.sim_time),
                actual_positions=obs_pos0,
                observation_timestamp=obs_ts0,
            )
        else:
            initial_div = div_mon.evaluate_step(ctrl, model, data, observation_timestamp=obs_ts0)
        initial_div_text = f" | {div_mon.format_reading(initial_div)}"
        if rec_mon is not None:
            initial_rec = rec_mon.update(
                sim_time=initial_state.sim_time,
                actual_positions=obs_pos0,
                actual_velocities=obs_vel0,
                divergence_state=initial_div.state,
                observation_timestamp=obs_ts0,
                is_observation_fresh=initial_div.is_observation_fresh,
            )
            initial_rec_text = f" | {rec_mon.format_reading(initial_rec)}"

    if cfg.verbose:
        print("R3AI simulation started.")
        if dist is not None:
            for dc in dist.configs:
                print(
                    f"Simulated disturbance enabled: joint={dc.joint_name}, "
                    f"start={dc.start_time_s:.2f}s, duration={dc.duration_s:.2f}s, "
                    f"torque={dc.torque_nm:+.1f} Nm"
                )
        print(f"{mon.format_state(initial_state)}{initial_div_text}{initial_rec_text}")

    dash_store: TelemetryStore | None = dashboard_store
    dash_server: LiveDashboardServer | None = None
    dash_cursors: list[int] | None = None
    if cfg.enable_dashboard or dash_store is not None:
        if dash_store is None:
            policy_mode = bc_ctrl is not None
            v3_ckpt = None
            model_label = "Baseline ReferenceOnly"
            if isinstance(bc_ctrl, SupervisedBCV3Controller):
                model_label = "BC v3-C (Residual-Anchor 11-D MLP)"
                v3_ckpt = str(bc_ctrl.config.checkpoint_path)
            elif bc_ctrl is not None:
                model_label = "BC 9-D Supervised MLP"
                v3_ckpt = str(bc_ctrl.config.checkpoint_path)
            dash_store = TelemetryStore(
                model_name=model_label,
                policy_enabled_mode=policy_mode,
                checkpoint_path=v3_ckpt,
                chart_publish_hz=10.0,
            )
        dash_cursors = [0, 0, 0]
        _publish_dashboard_sample(
            dash_store,
            state=initial_state,
            controller=ctrl,
            divergence_monitor=div_mon,
            recovery_manager=rec_mon,
            bc_controller=bc_ctrl,
            active_writer="sine_wave_controller",
            div_reading=initial_div,
            rec_reading=initial_rec,
            cursors=dash_cursors,
        )
        if cfg.enable_dashboard:
            dash_server = LiveDashboardServer(
                dash_store,
                host=cfg.dashboard_host,
                port=cfg.dashboard_port,
                open_browser=cfg.dashboard_open_browser,
            )
            dash_url = dash_server.start()
            if cfg.verbose:
                print(f"[DASHBOARD] Live R3AI Control Room (10 Hz): {dash_url}")

    if recorder is not None:
        controller_cfg = {
            "type": type(ctrl).__name__,
            "shoulder_center": ctrl.shoulder_center,
            "shoulder_amplitude": ctrl.shoulder_amplitude,
            "shoulder_freq_hz": ctrl.shoulder_freq_hz,
            "shoulder_phase_rad": ctrl.shoulder_phase_rad,
            "elbow_center": ctrl.elbow_center,
            "elbow_amplitude": ctrl.elbow_amplitude,
            "elbow_freq_hz": ctrl.elbow_freq_hz,
            "elbow_phase_rad": ctrl.elbow_phase_rad,
            "enable_feedforward": ctrl.enable_feedforward,
            "corrective_blend_duration_s": cfg.corrective_blend_duration_s,
        }
        trajectory_params = {
            "shoulder_center": ctrl.shoulder_center,
            "shoulder_amplitude": ctrl.shoulder_amplitude,
            "shoulder_freq_hz": ctrl.shoulder_freq_hz,
            "shoulder_phase_rad": ctrl.shoulder_phase_rad,
            "elbow_center": ctrl.elbow_center,
            "elbow_amplitude": ctrl.elbow_amplitude,
            "elbow_freq_hz": ctrl.elbow_freq_hz,
            "elbow_phase_rad": ctrl.elbow_phase_rad,
            "blend_duration_s": cfg.corrective_blend_duration_s,
            "planned_duration_s": duration_s,
        }
        disturbance_cfg = [asdict(dc) for dc in dist.configs] if dist is not None else []
        resolved_category = classify_episode_category(disturbance_cfg, cfg.episode_category)
        recorder.start_episode(
            task_description=cfg.task_description,
            physics_frequency_hz=physics_hz,
            initial_joint_positions=[float(data.joint(name).qpos[0]) for name in JOINT_NAMES],
            controller_config=controller_cfg,
            disturbance_config=disturbance_cfg,
            episode_index=cfg.episode_index,
            seed=cfg.seed,
            episode_category=resolved_category,
            trajectory_parameters=trajectory_params,
        )

    step_index = 0
    termination_reason = "completed"
    episode_complete = True

    try:
        if not cfg.show_viewer:
            wall_start = time.perf_counter()
            while duration_s is None or data.time < duration_s:
                step_index += 1
                _step_and_monitor(
                    model=model,
                    data=data,
                    controller=ctrl,
                    monitor=mon,
                    divergence_monitor=div_mon,
                    recovery_manager=rec_mon,
                    disturbance=dist,
                    sensor_faults=faults,
                    trace_recorder=recorder,
                    step_index=step_index,
                    monitor_every_steps=monitor_every_steps,
                    record_every_steps=record_every_steps,
                    print_every_steps=print_every_steps,
                    verbose=cfg.verbose,
                    shadow_evaluator=shadow_runner,
                    bc_controller=bc_ctrl,
                    latest_sensor_obs=latest_sensor_obs,
                    dagger_collector=dagger_collector,
                    dashboard_store=dash_store,
                    dashboard_cursors=dash_cursors,
                )
                if cfg.realtime and step_index % steps_per_frame == 0:
                    behind = float(data.time) - (time.perf_counter() - wall_start)
                    if behind > 0.002:
                        time.sleep(behind)
        else:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                _configure_camera(viewer)
                wall_start = time.perf_counter()

                while viewer.is_running():
                    if duration_s is not None and data.time >= duration_s:
                        break

                    for _ in range(steps_per_frame):
                        if duration_s is not None and data.time >= duration_s:
                            break
                        step_index += 1
                        _step_and_monitor(
                            model=model,
                            data=data,
                            controller=ctrl,
                            monitor=mon,
                            divergence_monitor=div_mon,
                            recovery_manager=rec_mon,
                            disturbance=dist,
                            sensor_faults=faults,
                            trace_recorder=recorder,
                            step_index=step_index,
                            monitor_every_steps=monitor_every_steps,
                            record_every_steps=record_every_steps,
                            print_every_steps=print_every_steps,
                            verbose=cfg.verbose,
                            shadow_evaluator=shadow_runner,
                            bc_controller=bc_ctrl,
                            latest_sensor_obs=latest_sensor_obs,
                            dagger_collector=dagger_collector,
                            dashboard_store=dash_store,
                            dashboard_cursors=dash_cursors,
                        )

                    viewer.sync()

                    if cfg.realtime:
                        behind = float(data.time) - (time.perf_counter() - wall_start)
                        if behind > 0.002:
                            time.sleep(behind)

                if duration_s is not None and data.time < duration_s:
                    termination_reason = "viewer_closed_early"
                    episode_complete = False
                elif duration_s is None:
                    termination_reason = "viewer_closed"

            _wait_for_viewer_shutdown()
    except KeyboardInterrupt:
        termination_reason = "interrupted"
        episode_complete = False
        raise
    except Exception as exc:
        termination_reason = f"error:{type(exc).__name__}"
        episode_complete = False
        raise
    finally:
        if dash_store is not None:
            dash_store.mark_finished(termination_reason)
        if dash_server is not None:
            dash_server.stop()
        if recorder is not None and recorder.is_recording:
            final_meta = recorder.finalize_episode(
                termination_reason=termination_reason,
                complete=episode_complete,
            )
            if cfg.verbose and final_meta is not None:
                print(
                    "Trace episode saved | "
                    f"file={recorder.output_dir / final_meta.trace_file} | "
                    f"frames={final_meta.num_frames} | "
                    f"complete={final_meta.complete} | "
                    f"reason={final_meta.episode_termination_reason}"
                )

    if cfg.verbose:
        summary = mon.summary()
        print(
            "Simulation finished | "
            f"samples={summary.sample_count} | "
            f"sim_time={summary.latest_time:.2f}s | "
            f"alerts={summary.alert_count} | "
            f"status={summary.status}"
        )
        if div_mon is not None:
            div_summary = div_mon.summary()
            print(
                "Divergence summary | "
                f"state={div_summary.current_state.value} | "
                f"events={div_summary.event_count} | "
                f"peak_shoulder={div_summary.peak_errors.get('shoulder', 0.0):.3f} rad | "
                f"peak_elbow={div_summary.peak_errors.get('elbow', 0.0):.3f} rad | "
                f"rms=({div_summary.rms_errors.get('shoulder', 0.0):.4f}, "
                f"{div_summary.rms_errors.get('elbow', 0.0):.4f}) rad | "
                f"stale={div_summary.stale_observation_count} | "
                f"ooo={div_summary.out_of_order_observation_count}"
            )
        if rec_mon is not None:
            rec_summary = rec_mon.summary()
            print(
                "Recovery summary | "
                f"state={rec_summary.current_state.value} | "
                f"safe_hold_entries={rec_summary.safe_hold_entries} | "
                f"completions={rec_summary.recovery_completions} | "
                f"validation_failures={rec_summary.validation_failures} | "
                f"events={rec_summary.event_count}"
            )
        if shadow_runner is not None:
            sh_summary = summarize_shadow_records(shadow_runner.get_records())
            if sh_summary["num_frames"] > 0:
                print(
                    "Shadow eval summary | "
                    f"frames={sh_summary['num_frames']} | "
                    f"mae={sh_summary['mae_rad']:.5f} rad | "
                    f"rmse={sh_summary['rmse_rad']:.5f} rad | "
                    f"max_err={sh_summary['max_abs_error_rad']:.5f} rad | "
                    f"lat_mean={sh_summary['latency_mean_ms']:.4f} ms"
                )
        if bc_ctrl is not None:
            bc_summary = bc_ctrl.summary()
            print(
                "BC control summary | "
                f"bc_steps={bc_summary.bc_enabled_steps} | "
                f"teacher_steps={bc_summary.teacher_steps} | "
                f"recovery_steps={bc_summary.recovery_steps} | "
                f"fallbacks={bc_summary.fallback_count} | "
                f"saturations={bc_summary.saturation_count} | "
                f"lat_mean={bc_summary.latency_mean_ms:.4f} ms"
            )

    return mon
