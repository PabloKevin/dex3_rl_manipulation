"""Commands of the leg fine-tune.

TwistCommand
    What the harvest asks the legs: mostly STAND (twist 0: hold position and heading) and sometimes a short step
    (the walk planner's 15-50 cm steps). The requested twist is ramped and clipped as the HAU runtime does
    (CommandFilter: accel 2 / 2 / 4, limits 0.8 / 0.5 / 1.0); the policy sees the ramped twist. While standing, an
    anchor pose (xy, yaw) is kept: set when the ramped twist reaches 0, i.e. where the robot stopped.

HarvestDisturbanceCommand
    Everything else that moves while the legs balance (the policy controls none of it):
      * right arm + waist yaw: replay of a recorded harvest (bench traces: right-arm q_cmd, waist, state) at a random
        offset and speed, or random right-arm goals (min-jerk) inside the traces' joint box + random waist holds;
      * left arm at the HAU q0, waist roll / pitch at q0, Dex3 fingers at their default;
      * right hand wrench: the apple's weight while held, and the stem's pull during twist / detach, which ramps up
        and then DROPS TO ZERO at once (the stem breaks) -- in trace mode at the trace's own states, in random mode
        at random times.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat

from g1_legft import hau
from g1_legft import robot_cfg as rc

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# bench state ids (scripts/play_harvest_robot.py)
S_TWIST, S_DETACH, S_RETURN, S_RELEASE, S_ROLL, S_JTWIST, S_RTWIST, S_WALK = 5, 6, 7, 13, 19, 20, 22, 23
PULL_STATES = (S_TWIST, S_DETACH, S_ROLL, S_JTWIST, S_RTWIST)


def _ids(env_ids, n, dev):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(n, device=dev)
    return torch.as_tensor(env_ids, device=dev, dtype=torch.long)


def _u(lo_hi, n, dev):
    return torch.empty(n, device=dev).uniform_(*lo_hi)


def _yaw(robot):
    return euler_xyz_from_quat(robot.data.root_quat_w)[2]


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def _min_jerk(x):
    x = x.clamp(0.0, 1.0)
    return x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)


# ------------------------------------------------------------------------------------------------ twist
class TwistCommand(CommandTerm):
    cfg: TwistCommandCfg

    def __init__(self, cfg: TwistCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        self.req = torch.zeros(n, 3, device=dev)
        self.twist = torch.zeros(n, 3, device=dev)
        self.lim = torch.tensor(cfg.limits, device=dev)
        self.acc = torch.tensor(cfg.accel, device=dev) * env.step_dt
        self.standing = torch.ones(n, dtype=torch.bool, device=dev)
        self.anchor_xy = torch.zeros(n, 2, device=dev)
        self.anchor_yaw = torch.zeros(n, device=dev)
        self.stand_time = torch.zeros(n, device=dev)
        self._anchor_pending = torch.ones(n, dtype=torch.bool, device=dev)
        self.metrics["hold_err_cm"] = torch.zeros(n, device=dev)
        self.metrics["hold_yaw_deg"] = torch.zeros(n, device=dev)

    def __str__(self):
        return f"TwistCommand: stand prob {self.cfg.stand_prob}, step ranges {self.cfg.vx}, {self.cfg.vy}, {self.cfg.wz}"

    @property
    def command(self) -> torch.Tensor:
        return self.twist

    def hold_error(self):
        """(xy error in the anchor's yaw frame (N, 2), yaw error (N,)) while standing; zeros otherwise."""
        d = self.robot.data.root_pos_w[:, :2] - self.anchor_xy
        c, s = torch.cos(self.anchor_yaw), torch.sin(self.anchor_yaw)
        e = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=-1)
        ey = _wrap(_yaw(self.robot) - self.anchor_yaw)
        m = self.standing.float()
        return e * m.unsqueeze(-1), ey * m

    def _set_anchor(self, ids):
        self.anchor_xy[ids] = self.robot.data.root_pos_w[ids, :2]
        self.anchor_yaw[ids] = _yaw(self.robot)[ids]
        self.stand_time[ids] = 0.0

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = _ids(env_ids, self.num_envs, self.device)
        extras = super().reset(ids)
        self.req[ids] = 0.0
        self.twist[ids] = 0.0
        self.standing[ids] = True
        self.time_left[ids] = _u(self.cfg.stand_time, len(ids), self.device)
        self._anchor_pending[ids] = True           # the root is rewritten by the reset events after this: anchor next step
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        ids = _ids(env_ids, self.num_envs, self.device)
        n = len(ids)
        was_moving = (self.req[ids].abs().sum(-1) > 0)
        # after a step always stand; otherwise step with prob 1 - stand_prob
        step = (~was_moving) & (torch.rand(n, device=self.device) > self.cfg.stand_prob)
        r = torch.zeros(n, 3, device=self.device)
        kind = torch.randint(0, 3, (n,), device=self.device)        # 0 forward/back, 1 sideways, 2 turn
        r[:, 0] = torch.where(kind == 0, _u(self.cfg.vx, n, self.device), 0.0)
        r[:, 1] = torch.where(kind == 1, _u(self.cfg.vy, n, self.device), 0.0)
        r[:, 2] = torch.where(kind == 2, _u(self.cfg.wz, n, self.device), 0.0)
        mixed = torch.rand(n, device=self.device) < 0.2                # some heading correction while stepping
        r[:, 2] = torch.where(mixed & (kind != 2), _u((-0.3, 0.3), n, self.device), r[:, 2])
        r = r * step.unsqueeze(-1).float()
        self.req[ids] = r
        self.time_left[ids] = torch.where(step, _u(self.cfg.step_time, n, self.device), _u(self.cfg.stand_time, n, self.device))

    def _update_command(self):
        req = torch.maximum(torch.minimum(self.req, self.lim), -self.lim)
        self.twist = self.twist + (req - self.twist).clamp(-self.acc, self.acc)
        now_standing = (self.req.abs().sum(-1) == 0) & (self.twist.abs().sum(-1) < 1e-6)
        start = (now_standing & ~self.standing) | self._anchor_pending
        if start.any():
            self._set_anchor(start.nonzero().flatten())
        self._anchor_pending[:] = False
        self.standing = now_standing
        self.stand_time = torch.where(self.standing, self.stand_time + self._env.step_dt, torch.zeros_like(self.stand_time))

    def _update_metrics(self):
        e, ey = self.hold_error()
        steps = self._env.episode_length_buf.float().clamp(min=1.0)
        self.metrics["hold_err_cm"] += (100 * e.norm(dim=-1) - self.metrics["hold_err_cm"]) / steps
        self.metrics["hold_yaw_deg"] += (torch.rad2deg(ey.abs()) - self.metrics["hold_yaw_deg"]) / steps


@configclass
class TwistCommandCfg(CommandTermCfg):
    class_type: type = TwistCommand
    asset_name: str = "robot"
    stand_prob: float = 0.6
    stand_time: tuple[float, float] = (2.0, 8.0)
    step_time: tuple[float, float] = (0.6, 2.0)
    vx: tuple[float, float] = (-0.3, 0.5)
    vy: tuple[float, float] = (-0.4, 0.4)
    wz: tuple[float, float] = (-0.6, 0.6)
    limits: tuple[float, float, float] = (0.8, 0.5, 1.0)
    accel: tuple[float, float, float] = (2.0, 2.0, 4.0)
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)      # timers set by the term


# ------------------------------------------------------------------------------------------------ disturbance
class HarvestDisturbanceCommand(CommandTerm):
    cfg: HarvestDisturbanceCommandCfg

    def __init__(self, cfg: HarvestDisturbanceCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        P = hau.load(cfg.npz)
        q0 = torch.tensor(np.asarray(P["q0"], np.float32), device=dev)
        names = [str(x) for x in P["joint_names"]]
        rn = list(self.robot.joint_names)
        self.r_ids = [rn.index(j) for j in rc.RIGHT_ARM_JOINTS]
        self.l_ids = [rn.index(j) for j in rc.LEFT_ARM_JOINTS]
        self.w_ids = [rn.index(j) for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
        self.l_q0 = torch.stack([q0[names.index(j)] for j in rc.LEFT_ARM_JOINTS])
        self.w_q0 = torch.stack([q0[names.index(j)] for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")])
        self.hand_ids = [i for i, j in enumerate(rn) if "_hand_" in j]
        self.hand_default = self.robot.data.default_joint_pos[0, self.hand_ids].clone()
        self.hand_body = self.robot.find_bodies(rc.RIGHT_HAND_BODY)[0]

        L = np.load(cfg.library)
        self.lib_q = torch.tensor(L["q"], device=dev)                  # (T, 7) right arm, RIGHT_ARM_JOINTS order
        self.lib_w = torch.tensor(L["w"], device=dev)                  # (T,) waist yaw target
        self.lib_s = torch.tensor(L["state"].astype(np.int64), device=dev)
        self.lib_hold = torch.tensor(L["holding"].astype(bool), device=dev)
        self.lib_start = torch.tensor(L["starts"], device=dev, dtype=torch.long)
        self.lib_len = torch.tensor(L["lengths"], device=dev, dtype=torch.long)
        self.lib_dt = float(L["dt"])
        self.box_lo = torch.tensor(L["q_lo"], device=dev)
        self.box_hi = torch.tensor(L["q_hi"], device=dev)
        self.r_rest = torch.tensor(L["q_rest"], device=dev)

        self.mode_trace = torch.zeros(n, dtype=torch.bool, device=dev)
        self.tr = torch.zeros(n, dtype=torch.long, device=dev)          # trace id
        self.tt = torch.zeros(n, device=dev)                            # time inside the trace, s
        self.speed = torch.ones(n, device=dev)
        # random mode: arm / waist min-jerk segments
        self.a_start = self.r_rest.repeat(n, 1)
        self.a_goal = self.r_rest.repeat(n, 1)
        self.a_t = torch.ones(n, device=dev)
        self.a_T = torch.ones(n, device=dev)
        self.a_dwell = torch.zeros(n, device=dev)
        self.w_start = torch.zeros(n, device=dev)
        self.w_goal = torch.zeros(n, device=dev)
        self.w_t = torch.ones(n, device=dev)
        self.w_T = torch.ones(n, device=dev)
        self.w_dwell = torch.zeros(n, device=dev)
        # pull / load
        self.pull_dir = torch.zeros(n, 3, device=dev)                  # yaw frame of the robot at pull start
        self.pull_max = torch.zeros(n, device=dev)
        self.pull_ramp = torch.ones(n, device=dev)
        self.pull_t = torch.zeros(n, device=dev)
        self.pull_hold = torch.zeros(n, device=dev)                     # s at full force before the break
        self.pulling = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pull_cool = torch.zeros(n, device=dev)
        self.load = torch.zeros(n, device=dev)                         # N, downward
        self.apple_w = torch.zeros(n, device=dev)
        self.force = torch.zeros(n, 1, 3, device=dev)
        self._torque = torch.zeros(n, 1, 3, device=dev)
        self.arm_cmd = self.r_rest.repeat(n, 1)
        self.waist_cmd = torch.zeros(n, device=dev)
        self.metrics["pull_N"] = torch.zeros(n, device=dev)

    def __str__(self):
        return (f"HarvestDisturbanceCommand: {len(self.lib_len)} traces ({float(self.lib_len.sum()) * self.lib_dt / 60:.1f} min), "
                f"trace prob {self.cfg.trace_prob}, pull {self.cfg.pull_force} N")

    @property
    def command(self) -> torch.Tensor:
        """(N, 7 + 1 + 3): right-arm targets, waist yaw target, hand force (world) / 10 -- critic info."""
        return torch.cat([self.arm_cmd, self.waist_cmd.unsqueeze(-1), self.force[:, 0] / 10.0], dim=-1)

    def curriculum(self) -> float:
        return min(1.0, self._env.common_step_counter / max(self.cfg.curriculum_steps, 1))

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = _ids(env_ids, self.num_envs, self.device)
        extras = super().reset(ids)
        n, dev = len(ids), self.device
        self.mode_trace[ids] = torch.rand(n, device=dev) < self.cfg.trace_prob
        self.tr[ids] = torch.randint(0, len(self.lib_len), (n,), device=dev)
        span = (self.lib_len[self.tr[ids]].float() * self.lib_dt - self._env.max_episode_length_s).clamp(min=0.0)
        at_start = torch.rand(n, device=dev) < 0.3
        self.tt[ids] = torch.where(at_start, torch.zeros(n, device=dev), torch.rand(n, device=dev) * span)
        self.speed[ids] = _u(self.cfg.speed_range, n, dev)
        self.a_start[ids] = self.r_rest
        self.a_goal[ids] = self.r_rest
        self.a_t[ids] = 1.0
        self.a_T[ids] = 1.0
        self.a_dwell[ids] = _u((0.0, 1.5), n, dev)
        self.w_start[ids] = 0.0
        self.w_goal[ids] = 0.0
        self.w_t[ids] = 1.0
        self.w_T[ids] = 1.0
        self.w_dwell[ids] = _u((0.0, 2.0), n, dev)
        self.pulling[ids] = False
        self.pull_cool[ids] = _u((1.0, 4.0), n, dev)
        self.load[ids] = 0.0
        self.apple_w[ids] = _u(self.cfg.apple_mass, n, dev) * 9.81
        self.force[ids] = 0.0
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        pass

    # -- the pull: ramp to pull_max along pull_dir (robot yaw frame -> world), then break
    def _start_pull(self, ids):
        n, dev = len(ids), self.device
        el = _u((-0.6, 0.9), n, dev)                                  # stem direction: forward, from below to above
        az = _u((-0.8, 0.8), n, dev)
        yaw = _yaw(self.robot)[ids] + az
        self.pull_dir[ids] = torch.stack([torch.cos(el) * torch.cos(yaw), torch.cos(el) * torch.sin(yaw), torch.sin(el)], -1)
        self.pull_max[ids] = _u(self.cfg.pull_force, n, dev) * self.curriculum()
        self.pull_ramp[ids] = _u((0.3, 2.5), n, dev)
        # most stems break soon after the peak; some hold (a tough stem / a pull that does not break it)
        tough = torch.rand(n, device=dev) < self.cfg.tough_prob
        self.pull_hold[ids] = torch.where(tough, _u(self.cfg.tough_hold, n, dev), _u((0.0, 0.8), n, dev))
        self.pull_t[ids] = 0.0
        self.pulling[ids] = True

    def _update_command(self):
        dt, dev, n = self._env.step_dt, self.device, self.num_envs
        cur = self.curriculum()
        # ---- trace mode
        k = (self.tt / self.lib_dt).long().clamp(min=0)
        k = torch.minimum(k, self.lib_len[self.tr] - 1)
        g = self.lib_start[self.tr] + k
        tq, tw, ts, th = self.lib_q[g], self.lib_w[g], self.lib_s[g], self.lib_hold[g]
        self.tt = self.tt + dt * self.speed
        # ---- random mode: arm segments
        self.a_t += dt
        a_done = self.a_t >= self.a_T
        self.a_dwell = torch.where(a_done, self.a_dwell - dt, self.a_dwell)
        nxt = (~self.mode_trace) & a_done & (self.a_dwell <= 0)
        if nxt.any():
            ids = nxt.nonzero().flatten()
            m = len(ids)
            u = torch.rand(m, 7, device=dev)
            goal = self.box_lo + u * (self.box_hi - self.box_lo)
            amp = (0.3 + 0.7 * cur)
            goal = self.r_rest + amp * (goal - self.r_rest)
            home = torch.rand(m, device=dev) < 0.25
            goal = torch.where(home.unsqueeze(-1), self.r_rest.expand(m, -1), goal)
            self.a_start[ids] = self.arm_cmd[ids]
            self.a_goal[ids] = goal
            self.a_t[ids] = 0.0
            self.a_T[ids] = _u(self.cfg.move_time, m, dev)
            self.a_dwell[ids] = _u((0.0, 2.0), m, dev)
        ra = self.a_start + (self.a_goal - self.a_start) * _min_jerk(self.a_t / self.a_T.clamp(min=1e-3)).unsqueeze(-1)
        # random mode: waist holds
        self.w_t += dt
        w_done = self.w_t >= self.w_T
        self.w_dwell = torch.where(w_done, self.w_dwell - dt, self.w_dwell)
        nw = (~self.mode_trace) & w_done & (self.w_dwell <= 0)
        if nw.any():
            ids = nw.nonzero().flatten()
            m = len(ids)
            self.w_start[ids] = self.waist_cmd[ids]
            self.w_goal[ids] = torch.where(torch.rand(m, device=dev) < 0.25, torch.zeros(m, device=dev),
                                           _u(self.cfg.waist_range, m, dev) * (0.3 + 0.7 * cur))
            self.w_t[ids] = 0.0
            self.w_T[ids] = _u((0.6, 2.5), m, dev)
            self.w_dwell[ids] = _u((1.0, 6.0), m, dev)
        rw = self.w_start + (self.w_goal - self.w_start) * _min_jerk(self.w_t / self.w_T.clamp(min=1e-3))

        mt = self.mode_trace
        self.arm_cmd = torch.where(mt.unsqueeze(-1), tq, ra)
        self.waist_cmd = torch.where(mt, tw, rw)

        # ---- pull: trace mode = while in the trace's pull states; random mode = random events
        in_pull = torch.zeros(n, dtype=torch.bool, device=dev)
        for s in PULL_STATES:
            in_pull |= ts == s
        start_tr = mt & in_pull & ~self.pulling & (self.pull_cool <= 0)
        self.pull_cool -= dt
        start_rd = (~mt) & ~self.pulling & (self.pull_cool <= 0)
        st = start_tr | start_rd
        if st.any():
            self._start_pull(st.nonzero().flatten())
        self.pull_t = torch.where(self.pulling, self.pull_t + dt, self.pull_t)
        # break: trace left the pull states, or the ramp time + a hold ran out (random / long trace pulls)
        brk = self.pulling & ((mt & ~in_pull) | (self.pull_t >= self.pull_ramp + self.pull_hold))
        if brk.any():
            ids = brk.nonzero().flatten()
            self.pulling[ids] = False
            self.pull_cool[ids] = torch.where(mt[ids], torch.full((len(ids),), 3.0, device=dev), _u(self.cfg.pull_every, len(ids), dev))
            got = torch.rand(len(ids), device=dev) < 0.8                 # the stem broke with the apple in the hand
            self.load[ids] = torch.where(got, self.apple_w[ids], self.load[ids])
        f_pull = (self.pull_max * (self.pull_t / self.pull_ramp).clamp(max=1.0) * self.pulling.float()).unsqueeze(-1) * self.pull_dir
        # load: trace mode follows the trace's holding flag; random mode = after a broken pull, until a random drop
        self.load = torch.where(mt, th.float() * self.apple_w, self.load)
        drop = (~mt) & (self.load > 0) & (torch.rand(n, device=dev) < dt / 8.0)
        self.load = torch.where(drop, torch.zeros_like(self.load), self.load)
        f = f_pull.clone()
        f[:, 2] -= self.load
        self.force[:, 0] = f
        self.metrics["pull_N"] = torch.maximum(self.metrics["pull_N"], f_pull.norm(dim=-1))
        self._write()

    def _write(self):
        r = self.robot
        r.set_joint_position_target(self.arm_cmd, joint_ids=self.r_ids)
        r.set_joint_position_target(self.l_q0.expand(self.num_envs, -1), joint_ids=self.l_ids)
        w = self.w_q0.repeat(self.num_envs, 1)
        w[:, 0] = self.waist_cmd
        r.set_joint_position_target(w, joint_ids=self.w_ids)
        r.set_joint_position_target(self.hand_default.expand(self.num_envs, -1), joint_ids=self.hand_ids)
        r.permanent_wrench_composer.set_forces_and_torques(forces=self.force, torques=self._torque,
                                                           body_ids=self.hand_body, is_global=True)

    def _update_metrics(self):
        pass


@configclass
class HarvestDisturbanceCommandCfg(CommandTermCfg):
    class_type: type = HarvestDisturbanceCommand
    asset_name: str = "robot"
    npz: str = hau.DEFAULT_NPZ
    library: str = "g1_legft/assets/harvest_traces.npz"
    trace_prob: float = 0.6
    speed_range: tuple[float, float] = (0.8, 1.25)
    move_time: tuple[float, float] = (0.6, 2.0)
    waist_range: tuple[float, float] = (-0.8, 0.8)          # rad (+-45 deg: the waist reach policy's range)
    pull_force: tuple[float, float] = (5.0, 40.0)           # N (bench stems break at 15-25 N beyond the rest load)
    pull_every: tuple[float, float] = (3.0, 8.0)
    tough_prob: float = 0.35
    tough_hold: tuple[float, float] = (1.0, 7.0)            # s held at full force (MuJoCo gate: 20 N for 3-9 s)
    apple_mass: tuple[float, float] = (0.15, 0.35)          # kg
    curriculum_steps: int = 24 * 400
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
