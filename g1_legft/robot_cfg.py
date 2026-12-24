"""Robot for the leg fine-tune = the harvest bench's robot with the HAU leg policy (play_harvest_robot.py --loco .npz):
the same G1 + Dex3 USD, free base, 4 position iterations, the .npz kp / kd on legs + waist (envs/mdp/leg_policy_loco.py),
arm armature 0.01. The bench's locked-waist actuator is dropped: on the robot the HAU runtime holds waist roll /
pitch with the .npz gains, and so does the fine-tune.
"""
from __future__ import annotations

from envs.apple_grasp_env_cfg import G1_DEX3_CFG, RIGHT_ARM_JOINTS  # noqa: F401
from envs.mdp import leg_policy_loco as LEGP

from g1_legft import hau

LEFT_ARM_JOINTS = [j.replace("right_", "left_") for j in RIGHT_ARM_JOINTS]
FEET_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link"]
RIGHT_HAND_BODY = "right_wrist_yaw_link"        # the importer merges the palm into it (as in g1_squat)


def make_robot_cfg(npz: str = hau.DEFAULT_NPZ, solver_iters: int = 4):
    cfg = G1_DEX3_CFG.copy()
    cfg.spawn = cfg.spawn.copy()
    cfg.spawn.articulation_props = cfg.spawn.articulation_props.copy()
    cfg.init_state = cfg.init_state.copy()
    cfg.actuators = dict(cfg.actuators)
    LEGP.configure_robot(cfg, npz, solver_iters=solver_iters)
    cfg.actuators.pop("waist_locked", None)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    return cfg
