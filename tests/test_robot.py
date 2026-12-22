"""Tests for the MuJoCo two-joint robotic arm model."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from r3ai.robot import (
    ACTUATOR_NAMES,
    END_EFFECTOR_SITE,
    FOREARM_LENGTH_M,
    JOINT_NAMES,
    SHOULDER_HEIGHT_M,
    UPPER_ARM_LENGTH_M,
    compile_arm_model,
)


def test_arm_model_compiles_with_expected_elements() -> None:
    model, data = compile_arm_model(reset_to_home=True)

    assert model.nq == 2
    assert model.nv == 2
    assert model.nu == 2

    for joint_name in JOINT_NAMES:
        _ = model.joint(joint_name)
        _ = data.joint(joint_name)

    for actuator_name in ACTUATOR_NAMES:
        _ = model.actuator(actuator_name)
        _ = data.actuator(actuator_name)

    ee_pos = data.site(END_EFFECTOR_SITE).xpos
    assert ee_pos.shape == (3,)
    assert np.all(np.isfinite(ee_pos))

    assert math.isclose(float(data.joint("shoulder").qpos[0]), 0.35, rel_tol=1e-6)
    assert math.isclose(float(data.joint("elbow").qpos[0]), -0.70, rel_tol=1e-6)


def test_end_effector_height_clears_floor_over_workspace() -> None:
    model, data = compile_arm_model(reset_to_home=False)
    min_expected_z = SHOULDER_HEIGHT_M - UPPER_ARM_LENGTH_M - FOREARM_LENGTH_M

    for q1 in (-2.0, -1.0, 0.0, 1.0, 2.0):
        for q2 in (-2.0, -1.0, 0.0, 1.0, 2.0):
            data.joint("shoulder").qpos[0] = q1
            data.joint("elbow").qpos[0] = q2
            mujoco.mj_kinematics(model, data)
            ee_z = float(data.site(END_EFFECTOR_SITE).xpos[2])
            assert ee_z >= min_expected_z - 1e-6
            assert ee_z > 0.10
