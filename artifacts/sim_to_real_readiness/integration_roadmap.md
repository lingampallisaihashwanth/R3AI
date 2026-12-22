# R3AI Physical Integration & ROS 2 Staging Roadmap

> Simulation-proven supervisor logic MUST pass each phase gate before advancing. Never skip hardware safety interlocks.

## Phase 0 — Software Architecture Decoupling (Simulation Only)
- **Goal**: Remove direct `mujoco.MjModel`/`MjData` dependencies from control, telemetry, and supervisor wrappers.
- **Deliverables**:
  - Define `ArmHardwareTransport` protocol (`read_state() -> StateSnapshot`, `write_command(cmd)`, `engage_safe_stop()`).
  - Implement `MuJoCoTransport` adapter reproducing existing 500 Hz / 50 Hz behavior bit-for-bit.
  - Replace `mj_inverse`/`qfrc_bias` dependency in `SineWaveController` with a standalone RNEA/Pinocchio analytical gravity+Coriolis option.
  - Add `FAULT_ESTOP` terminal/manual-reset latch state in `RecoveryManager` (configurable operator re-arm required on hardware).
- **Exit Gate**: 100% of existing R3AI pytest suites pass identically via `MuJoCoTransport`.

## Phase 1 — ROS 2 (`ros2_control`) & Deterministic Loop Scaffolding
- **Goal**: Integrate R3AI controller and supervisor with standard ROS 2 interfaces and RT timing monitors.
- **Deliverables**:
  - `r3ai_description` URDF/xacro matching MuJoCo link lengths (`0.35 m`, `0.30 m`), inertia, and asymmetric physical joint limits.
  - `ros2_control` `SystemInterface` publishing `sensor_msgs/JointState` + diagnostic freshness stamps (`CLOCK_MONOTONIC`).
  - C++ or dedicated RT thread executing `500 Hz` inner position/torque loop with cycle-overrun monitoring (`< 0.25 ms` jitter budget).
- **Exit Gate**: Closed-loop Gazebo/MuJoCo `ros2_control` HIL run maintains `>= 99.9%` deadline adherence and catches simulated topic stalls < 150 ms.

## Phase 2 — Hardware Safety & Watchdog Bench Validation (Unloaded Motors)
- **Goal**: Prove physical safety barriers independent of Python/ML software.
- **Deliverables**:
  - Dual-channel physical E-Stop / STO button cutting motor bus power in `< 10 ms`.
  - Actuator firmware heartbeat watchdog (`< 25 ms` timeout -> zero-torque / brake hold) independent of host PC.
  - Verified joint velocity caps, drive current/`I^2*t` limits, and calibrated physical hard stops.
- **Exit Gate**: Forced host `SIGKILL`, CAN/Ethernet unplug, and E-Stop depression cleanly stop unloaded motors without limit overrun.

## Phase 3 — Read-Only Shadow Mode on Physical Robot
- **Goal**: Validate sensor quality, inverse dynamics, DivergenceMonitor false-alarm rate, and frozen BC v3-C predictions on live physical joint streams while OEM controller moves robot under conservative speed caps (`<= 1.5 rad/s`).
- **Exit Gate**: Zero uncommanded writes, clock skew `< 2 ms`, and shadow prediction error/latency documented across >= 20 real trajectories.

## Phase 4 — Supervised Physical Execution (Nominal Teacher First, Then Gated BC)
- **Goal**: Enable real actuation strictly with hardware STO + manual reset + DivergenceMonitor + RecoveryManager active.
- **Exit Gate**: Successful benign disturbance hold-and-latch tests on physical arm before permitting gated BC closed-loop trials.
