"""The HAU G1 leg policy (/home/pablo_kevin/g1-leg-policy-, policy/v142_378550_rise_policy.npz, December 2026) as the
leg controller of our Isaac Lab scenes: a torch port of g1_leg_bending/deploy/policy.py (OrchardPolicy) with the
runtime's conventions (runtime.py), for --loco <the .npz>.

Policy (from the .npz and policy.py):
  frame (89) = gyro (pelvis, rad/s) 3 | projected gravity (pelvis) 3 | q - q0 (29, SDK motor order) |
               dq (29) | last raw action (13) | twist (vx, vy, wz) 3 | bend (drop m, lean rad) 2 | door gate 7 (zeros)
  history 6 frames, flattened TERM BY TERM (each term's 6 frames oldest -> newest), backfilled with the first frame
  after a reset; normalised (x - mean) / std; MLP 534-512-256-128-13, ELU.
  action (13): target = q0 + 0.25 a for motors 0..12 (12 legs + waist yaw), clipped to the .npz q_min / q_max.

Runtime conventions kept (runtime.py / CommandFilter):
  * the WAIST YAW output is overridden by the external waist (cmd.set_waist): here the harvest chain owns the waist
    yaw (aiming), so only the 12 leg targets are written; the network still sees its own last raw action.
  * waist roll at q0 (0); waist pitch = the free-waist rule's standing value (0 with no bend): the chain keeps 0.
  * twist ramped at (2, 2, 4) m/s^2, rad/s^2 and clipped to the trained ranges (0.8, 0.5, 1.0); bend held at 0
    (no squat / kneel in the harvest).
  * gains: the .npz kp / kd on the 12 legs and the 3 waist joints (the arms keep the bench's own gains).
"""
from __future__ import annotations

import numpy as np
import torch

TWIST_LIMITS = (0.8, 0.5, 1.0)
TWIST_ACCEL = (2.0, 2.0, 4.0)
#: rotor armature per G1 joint (mjlab g1 constants: 7520-14 0.0102, 7520-22 0.0251, 2x5020 0.0072, 5020 0.0036)
ARMATURE = {"hip_pitch": 0.0102, "hip_yaw": 0.0102, "hip_roll": 0.0251, "knee": 0.0251, "ankle_pitch": 0.0072,
            "ankle_roll": 0.0072, "waist_yaw": 0.0102, "waist_roll": 0.0072, "waist_pitch": 0.0072}
ROOT_Z = 0.80                 # 0.78 put the feet into the ground at q0 (a 2 m/s kick at spawn)


def load(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def configure_robot(robot_cfg, path, solver_iters=4):
    """Free base, the policy's leg / waist gains, its standing pose (q0) for legs, waist and the idle left arm."""
    from isaaclab.actuators import ImplicitActuatorCfg
    P = load(path)
    names = [str(n) for n in P["joint_names"]]
    kp, kd, q0 = P["kp"], P["kd"], P["q0"]
    ap = robot_cfg.spawn.articulation_props
    ap.fix_root_link = False
    ap.solver_velocity_iteration_count = max(1, ap.solver_velocity_iteration_count or 0)
    ap.solver_position_iteration_count = solver_iters
    acts = dict(robot_cfg.actuators)
    acts.pop("legs", None)
    for k in ("right_arm", "left_arm"):
        if k in acts:
            acts[k] = acts[k].replace(armature=0.01)
    for j, n in enumerate(names[:15]):                      # legs 0-11, waist 12-14
        short = n.replace("left_", "").replace("right_", "").replace("_joint", "")
        acts["legpol_" + n.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[n], stiffness=float(kp[j]), damping=float(kd[j]), effort_limit_sim=139.0 if "knee" in n or "hip_roll" in n
            else (35.0 if ("ankle" in n or n in ("waist_roll_joint", "waist_pitch_joint")) else 88.0),
            velocity_limit_sim=30.0, armature=ARMATURE.get(short, 0.01))
    robot_cfg.actuators = acts
    jp = {k: v for k, v in dict(robot_cfg.init_state.joint_pos).items()
          if not any(s in k for s in ("hip", "knee", "ankle")) and not (k.startswith("left_") and
                                                                       any(j in k for j in ("shoulder", "elbow", "wrist")))
          and not k.startswith("left_(")}
    for j, n in enumerate(names):
        if j < 12 or n.startswith("left_") or n in ("waist_roll_joint", "waist_pitch_joint"):
            jp[n] = float(q0[j])
    robot_cfg.init_state.joint_pos = jp
    p = robot_cfg.init_state.pos
    robot_cfg.init_state.pos = (p[0], p[1], ROOT_Z)
    return P


class LegPolicyLoco:
    """Same interface as unitree_loco.UnitreeLoco: .cmd [N, 4] (vx, vy, wz, unused), .reset(ids), .step(targets)."""

    def __init__(self, robot, path: str, num_envs: int, device, dt=0.02, mask=""):
        P = load(path)
        self.robot, self.N, self.dev, self.dt = robot, num_envs, device, dt
        names = [str(n) for n in P["joint_names"]]
        rn = list(robot.joint_names)
        self.body_ids = [rn.index(n) for n in names]                    # SDK motor order 0..28
        self.leg_ids = self.body_ids[:12]
        self.left_arm_ids = self.body_ids[15:22]
        f = lambda k: torch.tensor(np.asarray(P[k], np.float32), device=device)   # noqa: E731
        self.q0 = f("q0")
        self.scale = f("scale")
        self.mean, self.std = f("mean"), f("std")
        self.qmin, self.qmax = f("q_min")[:13], f("q_max")[:13]
        nl = int(P["n_layers"])
        self.layers = [(f(f"w{i}"), f(f"b{i}")) for i in range(nl)]
        self.n_act = int(self.layers[-1][0].shape[0])
        self.dims = [3, 3, 29, 29, self.n_act, 3, 2]
        fd = sum(self.dims)
        obs_dim = int(self.mean.shape[0])
        self.gate = 0
        if obs_dim % fd:
            for g in (9, 7):
                if obs_dim % (fd + g) == 0:
                    self.gate = g
                    break
        if self.gate:
            self.dims.append(self.gate)
        self.H = obs_dim // sum(self.dims)
        assert self.H * sum(self.dims) == obs_dim, (obs_dim, self.dims)
        self.cmd = torch.zeros(num_envs, 4, device=device)              # requested twist (vx, vy, wz)
        self.twist = torch.zeros(num_envs, 3, device=device)            # ramped, what the policy sees
        self.bend = torch.zeros(num_envs, 2, device=device)
        self.last = torch.zeros(num_envs, self.n_act, device=device)
        self.hist = torch.zeros(num_envs, self.H, sum(self.dims), device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.lim = torch.tensor(TWIST_LIMITS, device=device)
        self.acc = torch.tensor(TWIST_ACCEL, device=device) * dt
        self.left_arm_q0 = self.q0[15:22]
        # diagnostic (not the robot runtime): hide joints from the policy's observation, as if at q0 and still.
        # "a": the 14 arm joints, "w": the waist (12-14)
        self.mask = torch.zeros(29, dtype=torch.bool, device=device)
        if "a" in mask:
            self.mask[15:29] = True
        if "w" in mask:
            self.mask[12:15] = True

    def reset(self, ids):
        self.fresh[ids] = True
        self.last[ids] = 0.0
        self.twist[ids] = 0.0

    def mlp(self, x):
        x = (x - self.mean) / self.std
        for k, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if k < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x

    def step(self, body_targets: torch.Tensor = None):
        d = self.robot.data
        req = torch.maximum(torch.minimum(self.cmd[:, :3], self.lim), -self.lim)
        self.twist = self.twist + (req - self.twist).clamp(-self.acc, self.acc)
        q = d.joint_pos[:, self.body_ids] - self.q0
        dq = d.joint_vel[:, self.body_ids]
        if bool(self.mask.any()):
            q = torch.where(self.mask, torch.zeros_like(q), q)
            dq = torch.where(self.mask, torch.zeros_like(dq), dq)
        parts = [d.root_ang_vel_b, d.projected_gravity_b, q, dq, self.last, self.twist, self.bend]
        if self.gate:
            parts.append(torch.zeros(self.N, self.gate, device=self.dev))
        frame = torch.cat(parts, dim=-1)
        self.hist = torch.where(self.fresh.view(-1, 1, 1), frame.unsqueeze(1).expand(-1, self.H, -1),
                                torch.cat([self.hist[:, 1:], frame.unsqueeze(1)], dim=1))
        self.fresh[:] = False
        obs, i = [], 0
        for dd in self.dims:                                             # term-major: [term x H frames]
            obs.append(self.hist[:, :, i:i + dd].reshape(self.N, -1))
            i += dd
        with torch.no_grad():
            a = self.mlp(torch.cat(obs, dim=-1))
        self.last = a
        tgt = (self.q0[:self.n_act] + a * self.scale)
        tgt = torch.maximum(torch.minimum(tgt, self.qmax), self.qmin)
        self.robot.set_joint_position_target(tgt[:, :12], joint_ids=self.leg_ids)   # the waist yaw stays the chain's
        import os
        self._k = getattr(self, "_k", 0) + 1
        if os.environ.get("LEGPOL_DEBUG") and self._k <= 6:
            print(f"[legpol] k {self._k} START root z {float(d.root_pos_w[0, 2]):.3f} legs q "
                  f"{[round(v, 3) for v in d.joint_pos[0, self.leg_ids].tolist()]} root vel {[round(v, 2) for v in d.root_lin_vel_w[0].tolist()]} "
                  f"a {[round(v, 2) for v in a[0].tolist()]} obs-q {[round(v, 2) for v in q[0].tolist()]} gyro {[round(v, 2) for v in d.root_ang_vel_b[0].tolist()]}", flush=True)
        if os.environ.get("LEGPOL_DEBUG") and self._k % int(os.environ["LEGPOL_DEBUG"]) == 0:
            print(f"[legpol] k {self._k} root {[round(v, 3) for v in d.root_pos_w[0].tolist()]} grav "
                  f"{[round(v, 2) for v in d.projected_gravity_b[0].tolist()]} |a| {float(a[0].abs().max()):.2f} "
                  f"twist {[round(v, 2) for v in self.twist[0].tolist()]}", flush=True)
        return tgt
