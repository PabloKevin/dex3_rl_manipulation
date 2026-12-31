"""MuJoCo scene for the full-harvest validation bench (2026-12-24).

G1 29-dof + Dex3 hands (unitree_ros g1_29dof_with_hand_rev_1_0.xml, the robot of our Isaac USD) on a floor, with the
Isaac bench's joint gains as position actuators + joint damping (= Isaac's implicit PD with a zero velocity target),
rotor armature 0.01 (Unitree's walker cfg), physics 200 Hz (implicitfast).

Gains (Isaac, play_harvest_robot.py with --loco unitree): legs / waist = Unitree's walker gains (envs/mdp/unitree_loco.py
GAINS), right arm 100 / 10, left arm 40 / 1, hands 1 / 0.05 (effort 2 N m).
"""
from __future__ import annotations

import os
import re

import mujoco
import numpy as np

G1_XML = "/home/pablo_kevin/unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml"

#: (regex, kp, kd, effort limit)
GAINS = [
    (r".*_hip_yaw_joint", 150.0, 5.0, 88.0), (r".*_hip_roll_joint", 150.0, 5.0, 139.0),
    (r".*_hip_pitch_joint", 200.0, 5.0, 88.0), (r".*_knee_joint", 200.0, 5.0, 139.0),
    (r".*_ankle_pitch_joint", 20.0, 2.0, 35.0), (r".*_ankle_roll_joint", 20.0, 2.0, 35.0),
    (r"waist_yaw_joint", 200.0, 5.0, 88.0), (r"waist_roll_joint", 200.0, 5.0, 35.0), (r"waist_pitch_joint", 200.0, 5.0, 35.0),
    (r"right_(shoulder|elbow|wrist).*", 100.0, 10.0, 87.0), (r"left_(shoulder|elbow|wrist).*", 40.0, 1.0, 87.0),
    (r".*_hand_.*", 1.0, 0.05, 2.0),
]
#: Unitree's walker standing pose (envs/mdp/unitree_loco.py configure_robot); everything else 0
STAND = {"left_hip_pitch_joint": -0.20, "right_hip_pitch_joint": -0.20, "left_knee_joint": 0.42, "right_knee_joint": 0.42,
         "left_ankle_pitch_joint": -0.23, "right_ankle_pitch_joint": -0.23, "right_elbow_joint": 0.5,
         "right_hand_thumb_1_joint": 0.6}
ROOT_Z = 0.80
DT = 0.005


def gains_for(name):
    for rx, kp, kd, eff in GAINS:
        if re.fullmatch(rx, name):
            return kp, kd, eff
    raise KeyError(name)


def robot_spec(xml: str = G1_XML) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(xml)
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # grasping: elliptic friction cones + impedance ratio > 1 (MuJoCo's recommendation against slip in grasps)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = float(os.environ.get("MJ_IMPRATIO", 10.0))
    spec.option.noslip_iterations = int(os.environ.get("MJ_NOSLIP", 0))
    if os.environ.get("MJ_TOL"):                                    # (2026-12-30 slip test) stricter Newton solve
        spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
        spec.option.tolerance = float(os.environ["MJ_TOL"])
        spec.option.iterations = 300
    for a in list(spec.actuators):
        spec.delete(a)
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        kp, kd, eff = gains_for(j.name)
        j.damping = [kd, 0.0, 0.0]
        j.armature = 0.01
        a = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp
        a.biasprm[1] = -kp
        a.forcelimited = True
        a.forcerange = [-eff, eff]
    return spec


def add_world(spec: mujoco.MjSpec):
    w = spec.worldbody
    w.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    fl = next((g for g in spec.geoms if g.name == "floor"), None)    # the robot xml brings its own floor
    if fl is None:
        fl = w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    fl.friction = [1.0, 0.005, 0.0001]
    return spec


def build(xml: str = G1_XML):
    spec = add_world(robot_spec(xml))
    m = spec.compile()
    return spec, m


def reset_stand(m: mujoco.MjModel, d: mujoco.MjData):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = ROOT_Z
    d.qpos[3:7] = [1, 0, 0, 0]
    for n, v in STAND.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    ctrl_hold(m, d)
    mujoco.mj_forward(m, d)


def ctrl_hold(m, d):
    """every actuator's target = its joint's current position"""
    for i in range(m.nu):
        d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
