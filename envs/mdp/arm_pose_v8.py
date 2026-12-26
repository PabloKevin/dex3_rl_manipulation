"""AppleArmPose-v8 terms: the v6.5 reach on a FREE base held by the fine-tuned HAU leg policy (g1_legft v1_1499).

What the robot knows, and nothing more (user, 2026-12-24: no data the real robot would not have):
  * the goal is seen BEFORE the move (head camera) and remembered in the torso frame of that moment; afterwards
    the robot knows its rotation (IMU) but NOT its translation (the HAU runtime has no odometry). So the goal the
    policy sees = the true goal + the torso's translation since the goal was set ("belief goal"): if the body drifts
    3 cm, the remembered goal drifts with it. Rewards and success still use the TRUE goal.
  * new inputs: the pelvis IMU (projected gravity 3, angular velocity 3), as the HAU policy itself uses.
The legs: LegPolicyLoco (envs/mdp/leg_policy_loco.py) with the fine-tuned .npz, stepped at 50 Hz by an interval event,
twist 0 (stand); the episode ends if the robot falls.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply_inverse

from . import arm_pose as ap
from . import leg_policy_loco as LEGP

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

LEG_NPZ = "g1_legft/logs/rsl_rl/g1_legft/2026-12-24_05-36-50_v1/npz/legft_1499.npz"


class _Belief:
    def __init__(self, env):
        N, d = env.num_envs, env.device
        self.p0 = torch.zeros(N, 3, device=d)          # torso position when the current goal was set
        self.last = torch.full((N, 3), 1e9, device=d)  # the goal p0 belongs to


def belief(env) -> _Belief:
    if not hasattr(env, "_v8_belief"):
        env._v8_belief = _Belief(env)
    return env._v8_belief


def _loco(env, npz=LEG_NPZ):
    if not hasattr(env, "_v8_loco"):
        env._v8_loco = LEGP.LegPolicyLoco(env.scene["robot"], npz, env.num_envs, env.device, dt=env.step_dt)
    return env._v8_loco


# -- events --------------------------------------------------------------------------------------------------------
def reset_legs(env: ManagerBasedRLEnv, env_ids, npz: str = LEG_NPZ) -> None:
    """mode=reset (after the root / joint resets): fresh leg-policy history, legs + left arm targets at q0."""
    L = _loco(env, npz)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    L.reset(ids)
    robot = env.scene["robot"]
    robot.set_joint_position_target(L.q0[:12].expand(len(ids), -1), joint_ids=L.leg_ids, env_ids=ids)
    robot.set_joint_position_target(L.left_arm_q0.expand(len(ids), -1), joint_ids=L.left_arm_ids, env_ids=ids)
    B = belief(env)
    B.last[ids] = 1e9


def step_legs(env: ManagerBasedRLEnv, env_ids, npz: str = LEG_NPZ) -> None:
    """mode=interval (every step): one leg-policy step (stand), left arm held at q0."""
    L = _loco(env, npz)
    L.cmd.zero_()
    L.step()
    env.scene["robot"].set_joint_position_target(L.left_arm_q0.expand(env.num_envs, -1), joint_ids=L.left_arm_ids)


def update_belief(env: ManagerBasedRLEnv, env_ids, settle_s: float = 1.0) -> None:
    """mode=interval, after advance_goals: when a goal changes, remember the torso position of that moment. During
    the first settle_s of an episode (the body settling after the spawn) the goal keeps being re-seen: on the robot
    the camera sees the fruit once the robot stands."""
    P, B = ap.pose_state(env), belief(env)
    tp, _ = ap._torso(env)
    new = ((P.target - B.last).abs().amax(dim=-1) > 1e-6) | (env.episode_length_buf.float() * env.step_dt < settle_s)
    B.p0 = torch.where(new.unsqueeze(-1), tp, B.p0)
    B.last = torch.where(new.unsqueeze(-1), P.target, B.last)


# -- observations ----------------------------------------------------------------------------------------------------
def _belief_target(env, pocket_local):
    tgt, nrm, fin, pocket = ap._live_target(env, pocket_local)
    P, B = ap.pose_state(env), belief(env)
    tp, _ = ap._torso(env)
    shift = torch.where(P.pending.unsqueeze(-1), torch.zeros_like(tp), tp - B.p0)
    return tgt + shift, pocket


def obs_goal_delta_belief(env: ManagerBasedRLEnv, pocket_local) -> torch.Tensor:
    """[N, 3] (remembered goal - pocket), torso frame."""
    tgt, pocket = _belief_target(env, pocket_local)
    _, tq = ap._torso(env)
    return quat_apply_inverse(tq, tgt - pocket)


def obs_goal_position_belief(env: ManagerBasedRLEnv, pocket_local) -> torch.Tensor:
    """[N, 3] remembered goal - right shoulder, torso frame."""
    tgt, _ = _belief_target(env, pocket_local)
    _, tq = ap._torso(env)
    sh = env.scene["robot"].data.body_pos_w[:, ap._bid(env, ap.SHOULDER)]
    return quat_apply_inverse(tq, tgt - sh)


def obs_imu(env: ManagerBasedRLEnv) -> torch.Tensor:
    """[N, 6] pelvis IMU: projected gravity, angular velocity (body frame, rad/s)."""
    d = env.scene["robot"].data
    return torch.cat([d.projected_gravity_b, d.root_ang_vel_b], dim=-1)


# -- termination / metrics ---------------------------------------------------------------------------------------------
def fell(env: ManagerBasedRLEnv, min_z: float = 0.55) -> torch.Tensor:
    return env.scene["robot"].data.root_pos_w[:, 2] < min_z


def base_metrics(env: ManagerBasedRLEnv, env_ids) -> dict:
    """curriculum slot (logs only): torso drift since the goal was set (cm), pelvis tilt (deg)."""
    B = belief(env)
    tp, _ = ap._torso(env)
    g = env.scene["robot"].data.projected_gravity_b
    tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
    return {"drift_cm": float(100 * (tp - B.p0).norm(dim=-1).clamp(max=1.0).mean()), "tilt_deg": float(tilt.mean())}


# -- v8u: the same task with Unitree's whole-body walker as the legs (user, 2026-12-24) ---------------------------------
UNITREE_PT = "envs/assets/unitree_wholebody_loco.pt"


def _uloco(env, path=UNITREE_PT):
    if not hasattr(env, "_v8u_loco"):
        from . import unitree_loco as UL
        env._v8u_loco = UL.UnitreeLoco(env.scene["robot"], path, env.num_envs, env.device)
        names = list(env.scene["robot"].joint_names)
        env._v8u_left = [names.index(n) for n in UL.ARMS[:7]]
    return env._v8u_loco


def reset_legs_unitree(env: ManagerBasedRLEnv, env_ids, path: str = UNITREE_PT) -> None:
    """mode=reset: fresh walker history (stand command), legs at Unitree's default, the idle left arm straight down
    (as the bench: the walker steps with it so)."""
    L = _uloco(env, path)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    L.reset(ids)
    L.cmd[ids, :3] = 0.0
    robot = env.scene["robot"]
    robot.set_joint_position_target(L.q0_leg.expand(len(ids), -1), joint_ids=L.leg_ids, env_ids=ids)
    robot.set_joint_position_target(torch.zeros(len(ids), 7, device=env.device), joint_ids=env._v8u_left, env_ids=ids)
    belief(env).last[ids] = 1e9


def step_legs_unitree(env: ManagerBasedRLEnv, env_ids, path: str = UNITREE_PT) -> None:
    """mode=interval (every step): one walker step at the stand command, from the current joint targets (the arm
    policy's right arm, the waist event's yaw, the left arm at 0) -- as the bench calls LOCO.step."""
    L = _uloco(env, path)
    robot = env.scene["robot"]
    robot.set_joint_position_target(torch.zeros(env.num_envs, 7, device=env.device), joint_ids=env._v8u_left)
    L.step(robot.data.joint_pos_target)
