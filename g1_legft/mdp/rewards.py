"""Rewards, critic observations and terminations of the leg fine-tune."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from g1_legft import hau
from .hau_terms import hau_reference_action

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _tw(env, name="twist"):
    return env.command_manager.get_term(name)


# -- task: follow the (ramped) twist; when standing, stay where you stopped ------------------------------------
def track_lin_vel_xy_yaw_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "twist") -> torch.Tensor:
    r: Articulation = env.scene["robot"]
    v = quat_apply_inverse(yaw_quat(r.data.root_quat_w), r.data.root_lin_vel_w)[:, :2]
    err = torch.sum(torch.square(_tw(env, command_name).twist[:, :2] - v), dim=1)
    return torch.exp(-err / std ** 2)


def track_ang_vel_z_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "twist") -> torch.Tensor:
    r: Articulation = env.scene["robot"]
    err = torch.square(_tw(env, command_name).twist[:, 2] - r.data.root_ang_vel_w[:, 2])
    return torch.exp(-err / std ** 2)


def hold_position_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "twist") -> torch.Tensor:
    tw = _tw(env, command_name)
    e, _ = tw.hold_error()
    return tw.standing.float() * torch.exp(-torch.sum(e * e, dim=1) / std ** 2)


def hold_yaw_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "twist") -> torch.Tensor:
    tw = _tw(env, command_name)
    _, ey = tw.hold_error()
    return tw.standing.float() * torch.exp(-torch.square(ey) / std ** 2)


def hold_drift_l1(env: ManagerBasedRLEnv, yaw_weight: float = 0.3, cap: float = 0.5, command_name: str = "twist") -> torch.Tensor:
    """|xy error| (m) + yaw_weight |yaw error| (rad), capped: a gradient beyond the exp kernels."""
    tw = _tw(env, command_name)
    e, ey = tw.hold_error()
    return (e.norm(dim=1) + yaw_weight * ey.abs()).clamp(max=cap)


def standing_feet_air(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 5.0,
                      command_name: str = "twist") -> torch.Tensor:
    """Feet off the ground while standing is commanded (a recovery step is allowed, it just costs)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2].abs().max(dim=1)[0]
    return _tw(env, command_name).standing.float() * torch.sum((fz < threshold).float(), dim=1)


# -- keep the body quiet (what moves the hand in the world) -------------------------------------------------------
def torso_ang_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    r: Articulation = env.scene[asset_cfg.name]
    w = r.data.body_ang_vel_w[:, asset_cfg.body_ids[0]]
    return torch.sum(torch.square(w), dim=1)


def torso_lin_vel_l2_standing(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "twist") -> torch.Tensor:
    r: Articulation = env.scene[asset_cfg.name]
    v = r.data.body_lin_vel_w[:, asset_cfg.body_ids[0]]
    return _tw(env, command_name).standing.float() * torch.sum(torch.square(v), dim=1)


def stay_close_to_hau(env: ManagerBasedRLEnv, npz: str = hau.DEFAULT_NPZ) -> torch.Tensor:
    """|a - a_HAU(obs)|^2 over the 12 leg outputs: obs = the observation the current action was computed from."""
    obs = getattr(env, "_legft_last_obs", None)
    if obs is None:
        return torch.zeros(env.num_envs, device=env.device)
    a = env.action_manager.action[:, :12]
    with torch.no_grad():
        ref = hau_reference_action(env, obs, npz)[:, :12]
    return torch.sum(torch.square(a - ref), dim=1)


def effort_near_limit(env: ManagerBasedRLEnv, ratio: float = 0.8, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    r: Articulation = env.scene[asset_cfg.name]
    tau = r.data.computed_torque[:, asset_cfg.joint_ids].abs()
    lim = r.data.joint_effort_limits[:, asset_cfg.joint_ids]
    return torch.sum(torch.relu(tau / lim - ratio), dim=1)


# -- critic-only observations -------------------------------------------------------------------------------------
def hold_error_obs(env: ManagerBasedRLEnv, command_name: str = "twist") -> torch.Tensor:
    tw = _tw(env, command_name)
    e, ey = tw.hold_error()
    return torch.cat([e * 5.0, ey.unsqueeze(-1), tw.standing.float().unsqueeze(-1)], dim=-1)


def disturbance_obs(env: ManagerBasedRLEnv, command_name: str = "harvest") -> torch.Tensor:
    return env.command_manager.get_term(command_name).command


def feet_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] / 100.0


# -- terminations ---------------------------------------------------------------------------------------------------
def body_tilt_exceeds(env: ManagerBasedRLEnv, max_tilt: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    r: Articulation = env.scene[asset_cfg.name]
    g = quat_apply_inverse(r.data.body_link_quat_w[:, asset_cfg.body_ids[0]], r.data.GRAVITY_VEC_W)
    return torch.acos((-g[:, 2]).clamp(-1.0, 1.0)) > max_tilt
