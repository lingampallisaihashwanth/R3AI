"""R3AI: MuJoCo simulation foundation for a two-joint robotic arm."""

from r3ai.shadow_policy import (
    ShadowNormalizationStats,
    ShadowPolicyRunner,
    ShadowStepRecord,
    load_shadow_weights_and_stats,
    summarize_shadow_records,
)
from r3ai.trace_recorder import (
    TraceEpisodeMetadata,
    TraceFrame,
    TraceRecorder,
    load_trace_frames,
    load_trace_metadata,
)

__all__ = [
    "ShadowNormalizationStats",
    "ShadowPolicyRunner",
    "ShadowStepRecord",
    "TraceEpisodeMetadata",
    "TraceFrame",
    "TraceRecorder",
    "load_shadow_weights_and_stats",
    "load_trace_frames",
    "load_trace_metadata",
    "summarize_shadow_records",
]

# Simulation submodules depend on `mujoco`, which is omitted in the isolated
# `.venv-lerobot` dataset-conversion environment. Keep pure-data submodules
# importable when `mujoco` is absent while exposing full exports when installed.
try:
    from r3ai.bc_controller import (
        BCControlConfig,
        BCControlEvent,
        BCControlStepRecord,
        BCControlSummary,
        SupervisedBCController,
    )
    from r3ai.controller import SineWaveController, TrajectoryTarget
    from r3ai.dataset_audit import DatasetAuditReport, EpisodeAuditResult, audit_episode, audit_traces_dir
    from r3ai.disturbance import DisturbanceConfig, MultiDisturbance, SimulatedDisturbance
    from r3ai.faults import SensorFaultConfig, SimulatedSensorFaults
    from r3ai.monitor import MonitorAlert, MonitorSummary, StateMonitor
    from r3ai.robot import ACTUATOR_NAMES, END_EFFECTOR_SITE, JOINT_NAMES, build_arm_spec, compile_arm_model
    from r3ai.simulation import SimulationConfig, run_simulation
    from r3ai.state import RobotState, read_robot_state
except ModuleNotFoundError as _exc:  # pragma: no cover - exercised in .venv-lerobot
    if _exc.name != "mujoco":
        raise
else:
    __all__.extend(
        [
            "ACTUATOR_NAMES",
            "BCControlConfig",
            "BCControlEvent",
            "BCControlStepRecord",
            "BCControlSummary",
            "DatasetAuditReport",
            "DisturbanceConfig",
            "END_EFFECTOR_SITE",
            "EpisodeAuditResult",
            "JOINT_NAMES",
            "MonitorAlert",
            "MonitorSummary",
            "MultiDisturbance",
            "RobotState",
            "SensorFaultConfig",
            "SimulatedDisturbance",
            "SimulatedSensorFaults",
            "SimulationConfig",
            "SineWaveController",
            "StateMonitor",
            "SupervisedBCController",
            "TrajectoryTarget",
            "audit_episode",
            "audit_traces_dir",
            "build_arm_spec",
            "compile_arm_model",
            "read_robot_state",
            "run_simulation",
        ]
    )
