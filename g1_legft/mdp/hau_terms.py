"""HAU policy interface inside the Isaac Lab manager env: its 534-dim observation (6-frame history, term-major,
backfilled after a reset; raw, the actor folds the normalisation in) and its 13-dim action (12 leg targets
q0 + 0.25 a, clipped to the .npz limits; the waist-yaw output is ignored: the waist yaw is the harvest's command,
as with the runtime's set_waist). Same conventions as envs/mdp/leg_policy_loco.py (verified there against
g1_leg_bending/deploy/policy.py to 1e-5).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase, ObservationTermCfg
from isaaclab.utils import configclass

from g1_legft import hau

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _hau(env, npz):
    """One shared copy of the .npz constants per env (tensors on the env device)."""
    c = getattr(env, "_legft_hau", None)
    if c is None:
        P = hau.load(npz)
        robot = env.scene["robot"]
        names = [str(n) for n in P["joint_names"]]
        rn = list(robot.joint_names)
        f = lambda k: torch.tensor(np.asarray(P[k], np.float32), device=env.device)  # noqa: E731
        dims, H = hau.layout(P)
        c = dict(P=P, body_ids=[rn.index(n) for n in names], q0=f("q0"), scale=f("scale"), qmin=f("q_min"),
                 qmax=f("q_max"), dims=dims, H=H, mean=f("mean"), std=f("std"),
                 layers=[(f(f"w{i}"), f(f"b{i}")) for i in range(int(P["n_layers"]))])
        env._legft_hau = c
    return c


def hau_reference_action(env, obs: torch.Tensor, npz: str) -> torch.Tensor:
    """The ORIGINAL (frozen) HAU policy's action for an observation (behaviour-cloning anchor)."""
    c = _hau(env, npz)
    x = (obs - c["mean"]) / c["std"]
    for k, (w, b) in enumerate(c["layers"]):
        x = x @ w.T + b
        if k < len(c["layers"]) - 1:
            x = torch.nn.functional.elu(x)
    return x


class HauObservation(ManagerTermBase):
    """obs term: the HAU policy input. Optional uniform noise per frame term (gyro, gravity, q, dq)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.npz = cfg.params.get("npz", hau.DEFAULT_NPZ)
        c = _hau(env, self.npz)
        self.robot = env.scene["robot"]
        self.body_ids, self.q0, self.dims, self.H = c["body_ids"], c["q0"], c["dims"], c["H"]
        self.fd = sum(self.dims)
        self.hist = torch.zeros(env.num_envs, self.H, self.fd, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.last_obs = torch.zeros(env.num_envs, self.H * self.fd, device=env.device)
        self.n_act = self.dims[4]

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.fresh[env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, npz: str = hau.DEFAULT_NPZ, twist_command: str = "twist",
                 noise: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)) -> torch.Tensor:
        d = self.robot.data
        n = env.num_envs
        gyro, grav = d.root_ang_vel_b, d.projected_gravity_b
        q = d.joint_pos[:, self.body_ids] - self.q0
        dq = d.joint_vel[:, self.body_ids]
        if any(v > 0 for v in noise):
            u = lambda x, s: x + (torch.rand_like(x) * 2 - 1) * s  # noqa: E731
            gyro, grav, q, dq = u(gyro, noise[0]), u(grav, noise[1]), u(q, noise[2]), u(dq, noise[3])
        last = env.action_manager.action[:, : self.n_act]
        twist = env.command_manager.get_term(twist_command).twist
        parts = [gyro, grav, q, dq, last, twist, torch.zeros(n, 2, device=env.device)]
        if len(self.dims) > 7:
            parts.append(torch.zeros(n, self.dims[7], device=env.device))
        frame = torch.cat(parts, dim=-1)
        self.hist = torch.where(self.fresh.view(-1, 1, 1), frame.unsqueeze(1).expand(-1, self.H, -1),
                                torch.cat([self.hist[:, 1:], frame.unsqueeze(1)], dim=1))
        self.fresh[:] = False
        out, i = [], 0
        for dd in self.dims:                                    # term-major: [term x H frames]
            out.append(self.hist[:, :, i:i + dd].reshape(n, -1))
            i += dd
        self.last_obs = torch.cat(out, dim=-1)
        env._legft_last_obs = self.last_obs
        return self.last_obs


class HauLegAction(ActionTerm):
    """13 raw actions; writes q0 + scale * a (clipped) to the 12 leg joints. Waist yaw output unused."""

    cfg: HauLegActionCfg

    def __init__(self, cfg: HauLegActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        c = _hau(env, cfg.npz)
        self.leg_ids = c["body_ids"][:12]
        self.q0, self.scale = c["q0"][:12], c["scale"][:12]
        self.qmin, self.qmax = c["qmin"][:12], c["qmax"][:12]
        self._raw = torch.zeros(env.num_envs, 13, device=env.device)
        self._proc = self.q0.repeat(env.num_envs, 1)

    @property
    def action_dim(self) -> int:
        return 13

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._proc

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        self._proc = torch.maximum(torch.minimum(self.q0 + self.scale * actions[:, :12], self.qmax), self.qmin)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._proc, joint_ids=self.leg_ids)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.0


@configclass
class HauLegActionCfg(ActionTermCfg):
    class_type: type = HauLegAction
    asset_name: str = "robot"
    npz: str = hau.DEFAULT_NPZ
