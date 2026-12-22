"""Two-joint robotic arm definition built with MuJoCo MjSpec."""

from __future__ import annotations

import mujoco

JOINT_NAMES: tuple[str, str] = ("shoulder", "elbow")
ACTUATOR_NAMES: tuple[str, str] = ("shoulder_servo", "elbow_servo")
END_EFFECTOR_SITE: str = "end_effector"

SHOULDER_HEIGHT_M: float = 0.80
UPPER_ARM_LENGTH_M: float = 0.35
FOREARM_LENGTH_M: float = 0.30
JOINT_LIMIT_RAD: float = 2.25


def build_arm_spec() -> mujoco.MjSpec:
    """Create an MjSpec for a 2-DOF vertical planar robotic arm."""
    spec = mujoco.MjSpec()
    spec.modelname = "r3ai_two_joint_arm"
    spec.compiler.degree = False

    # Physics & solver defaults suited for smooth articulated control.
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.default.geom.solref = [0.005, 1.0]
    spec.default.joint.solref_limit = [0.004, 1.0]

    # Scene lighting and ground plane.
    spec.worldbody.add_light(
        name="key_light",
        pos=[1.5, -2.0, 3.0],
        dir=[-0.4, 0.6, -0.8],
        diffuse=[0.85, 0.85, 0.85],
        specular=[0.25, 0.25, 0.25],
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.5, 2.5, 0.05],
        rgba=[0.18, 0.20, 0.23, 1.0],
        contype=1,
        conaffinity=1,
    )

    # Fixed pedestal base so the arm clears the floor across its full reach.
    base = spec.worldbody.add_body(name="arm_base", pos=[0.0, 0.0, 0.0])
    base.add_geom(
        name="pedestal_foot",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.14, 0.025],
        pos=[0.0, 0.0, 0.025],
        rgba=[0.28, 0.30, 0.34, 1.0],
        contype=2,
        conaffinity=1,
    )
    base.add_geom(
        name="pedestal_column",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.055, SHOULDER_HEIGHT_M / 2.0],
        pos=[0.0, 0.0, SHOULDER_HEIGHT_M / 2.0],
        rgba=[0.35, 0.38, 0.42, 1.0],
        contype=2,
        conaffinity=1,
    )

    # Link 1: shoulder hinge + upper arm.
    upper_arm = base.add_body(name="upper_arm", pos=[0.0, 0.0, SHOULDER_HEIGHT_M])
    upper_arm.add_joint(
        name="shoulder",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        range=[-JOINT_LIMIT_RAD, JOINT_LIMIT_RAD],
        damping=0.6,
        armature=0.02,
        frictionloss=0.05,
    )
    upper_arm.add_geom(
        name="shoulder_hub",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.05, 0.045],
        euler=[1.57079632679, 0.0, 0.0],
        rgba=[0.85, 0.45, 0.15, 1.0],
        density=1200.0,
        contype=2,
        conaffinity=1,
    )
    upper_arm.add_geom(
        name="upper_arm_link",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, UPPER_ARM_LENGTH_M],
        size=[0.034],
        rgba=[0.22, 0.56, 0.88, 1.0],
        density=1000.0,
        contype=2,
        conaffinity=1,
    )

    # Link 2: elbow hinge + forearm + end-effector site.
    forearm = upper_arm.add_body(name="forearm", pos=[0.0, 0.0, UPPER_ARM_LENGTH_M])
    forearm.add_joint(
        name="elbow",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        range=[-JOINT_LIMIT_RAD, JOINT_LIMIT_RAD],
        damping=0.35,
        armature=0.01,
        frictionloss=0.03,
    )
    forearm.add_geom(
        name="elbow_hub",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.04, 0.04],
        euler=[1.57079632679, 0.0, 0.0],
        rgba=[0.85, 0.45, 0.15, 1.0],
        density=1200.0,
        contype=2,
        conaffinity=1,
    )
    forearm.add_geom(
        name="forearm_link",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, FOREARM_LENGTH_M],
        size=[0.026],
        rgba=[0.28, 0.72, 0.65, 1.0],
        density=1000.0,
        contype=2,
        conaffinity=1,
    )
    forearm.add_geom(
        name="end_effector_marker",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, FOREARM_LENGTH_M],
        size=[0.032],
        rgba=[0.95, 0.80, 0.20, 1.0],
        density=0.0,
        mass=0.0,
        contype=0,
        conaffinity=0,
    )
    forearm.add_site(
        name=END_EFFECTOR_SITE,
        pos=[0.0, 0.0, FOREARM_LENGTH_M],
        size=[0.025],
        rgba=[1.0, 0.2, 0.2, 0.6],
    )

    # Position servos for physics-driven joint tracking.
    shoulder_servo = spec.add_actuator(
        name="shoulder_servo",
        target="shoulder",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    shoulder_servo.set_to_position(kp=120.0, dampratio=1.0)
    shoulder_servo.forcelimited = True
    shoulder_servo.forcerange = [-60.0, 60.0]
    shoulder_servo.ctrllimited = True
    shoulder_servo.ctrlrange = [-JOINT_LIMIT_RAD, JOINT_LIMIT_RAD]

    elbow_servo = spec.add_actuator(
        name="elbow_servo",
        target="elbow",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    elbow_servo.set_to_position(kp=80.0, dampratio=1.0)
    elbow_servo.forcelimited = True
    elbow_servo.forcerange = [-40.0, 40.0]
    elbow_servo.ctrllimited = True
    elbow_servo.ctrlrange = [-JOINT_LIMIT_RAD, JOINT_LIMIT_RAD]

    # Home pose so the arm starts slightly bent instead of straight vertical.
    spec.add_key(
        name="home",
        qpos=[0.35, -0.70],
        qvel=[0.0, 0.0],
        ctrl=[0.35, -0.70],
    )

    return spec


def compile_arm_model(
    reset_to_home: bool = True,
    initial_qpos: tuple[float, float] | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the two-joint robotic arm MjSpec into (MjModel, MjData)."""
    spec = build_arm_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    if initial_qpos is not None:
        if len(initial_qpos) != 2:
            raise ValueError(f"initial_qpos must have 2 values, got {len(initial_qpos)}")
        q_sh, q_el = float(initial_qpos[0]), float(initial_qpos[1])
        if abs(q_sh) > JOINT_LIMIT_RAD or abs(q_el) > JOINT_LIMIT_RAD:
            raise ValueError(
                f"initial_qpos {(q_sh, q_el)} exceeds joint limits +/-{JOINT_LIMIT_RAD}"
            )
        data.joint("shoulder").qpos[0] = q_sh
        data.joint("elbow").qpos[0] = q_el
        data.qvel[:] = 0.0
        data.actuator("shoulder_servo").ctrl[0] = q_sh
        data.actuator("elbow_servo").ctrl[0] = q_el
    elif reset_to_home:
        key_id = model.key("home").id
        mujoco.mj_resetDataKeyframe(model, data, key_id)

    mujoco.mj_forward(model, data)
    return model, data
