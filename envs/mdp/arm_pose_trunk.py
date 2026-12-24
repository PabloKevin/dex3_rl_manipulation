# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""A virtual TRUNK next to every goal fruit, for the point-to-point arm policy
(AppleArmPose-v6.5 / v7, envs/apple_arm_pose_v7_env_cfg.py), on top of
arm_pose.py + arm_pose_fruit.py + arm_pose_visible.py.

Why (user, 2026-12-23): on the real robot the hand grasps or pushes the
trunk. In the lab tree (and the bench's --hang world) every apple hangs from
its peduncle straight off a thin staked trunk and rests against the bark, so
the trunk is RIGHT THERE, on some side of the fruit.

No physics (4096 envs stay fast), as the v6 virtual neighbours:
  - assign_trunk (mode="interval", every step, after the neighbours): for
    every goal drawn this step, a trunk = an infinite capsule (axis point at
    the goal's height + a lean <= LEAN_DEG; radius as the bench tree: the
    upper leader 1.5 cm or, with P_LOW, the lower trunk 3 cm, x 0.8-1.2)
    touching the goal fruit at a random bearing. Rejected (up to TRIES draws,
    else no trunk this goal): on the palm side (between the hand and the
    fruit), within ARM_CLEAR of the arm now, or where NO hand roll at the
    goal clears it (the hand is rigid in the palm frame: its pre-shape) -- so
    every trunk can be avoided at the goal itself. Neighbours inside it go.
  - penalty_trunk_push: per arm / hand sphere ((penetration + margin -
    deadband) / ref)^2, summed, capped -- computed from the CURRENT poses.
  - obs_trunk (v7 only): the trunk's bearing from the fruit, in the torso
    frame, as a real detector would give it (user decision 2026-12-23): +-
    NOISE_DEG uniform, a mirrored (wrong) side with P_FLIP, unknown with
    P_UNKNOWN (then zeros + flag 0); drawn ONCE per goal.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import torch
from isaaclab.utils.math import quat_apply_inverse

from . import arm_pose as ap
from . import arm_pose_fruit as apf
from . import arm_pose_visible as apv

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

R_TOP, R_LOW, P_LOW = 0.015, 0.03, 0.25
SCALE = (0.8, 1.2)
LEAN_DEG = 15.0
GAP = 0.0005
TRIES = 8
ROLLS = 12
ARM_CLEAR = 0.03
GOAL_CLEAR = 0.005
PALM_SIDE = -0.3          # bearing . horizontal approach below this = the trunk between the hand and the fruit
NOISE_DEG, P_FLIP, P_UNKNOWN = 25.0, 0.07, 0.25
HIT_DEPTH = 0.01


class _Trunk:
    def __init__(self, env: "ManagerBasedRLEnv"):
        N, d = env.num_envs, env.device
        self.on = torch.zeros(N, dtype=torch.bool, device=d)
        self.c = torch.zeros(N, 3, device=d)              # axis point (world) at the goal's height
        self.a = torch.zeros(N, 3, device=d)              # unit axis direction (up)
        self.a[:, 2] = 1.0
        self.r = torch.zeros(N, device=d)
        self.obs = torch.zeros(N, 3, device=d)            # (cos, sin) torso-frame bearing fruit -> trunk, known
        self.worst = torch.zeros(N, device=d)             # deepest penetration of the current goal
        self.n_goals = torch.zeros(N, device=d)
        self.n_on = torch.zeros(N, device=d)
        self.n_hit = torch.zeros(N, device=d)


def trunk_state(env: "ManagerBasedRLEnv") -> _Trunk:
    if not hasattr(env, "_arm_pose_trunk"):
        env._arm_pose_trunk = _Trunk(env)
    return env._arm_pose_trunk


def reset_trunk(env: "ManagerBasedRLEnv", env_ids) -> None:
    T = trunk_state(env)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    T.on[ids] = False
    T.obs[ids] = 0.0
    T.worst[ids] = 0.0
    for t in (T.n_goals, T.n_on, T.n_hit):
        t[ids] = 0.0


def _line_dist(p: torch.Tensor, c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """distance of points p [..., 3] from the lines through c [..., 3] along unit a [..., 3] (broadcast)."""
    d = p - c
    return (d - (d * a).sum(-1, keepdim=True) * a).norm(dim=-1)


def _hand_local(env: "ManagerBasedRLEnv"):
    """The hand spheres (incl. the wrist-yaw link) relative to the pocket in the (finger, normal, finger x normal)
    basis, and their radii -- rigid in the palm frame (the pre-shape)."""
    from envs.apple_arm_pose_env_cfg import POCKET
    from . import self_collision as scm

    if not hasattr(env, "_self_collision_spheres"):
        scm.self_collision_depth(env)
    arm = env._self_collision_spheres["arm"]
    names = env.scene["robot"].data.body_names
    hand_ids = {names.index(n) for n in names if n.startswith("right_hand_") or n == "right_wrist_yaw_link"}
    sel = torch.tensor([int(i) in hand_ids for i in arm["ids"].tolist()], device=env.device)
    c = scm._world_spheres(env, arm)[0][sel]
    pocket, normal, finger = ap.hand_frame(env, POCKET)
    f, n = finger[0], normal[0]
    x = torch.linalg.cross(f, n)
    d = c - pocket[0]
    return torch.stack([(d * f).sum(-1), (d * n).sum(-1), (d * x).sum(-1)], dim=-1), arm["r"][sel]


def assign_trunk(env: "ManagerBasedRLEnv", env_ids, p_none: float = 0.0) -> None:
    """mode="interval", every step, AFTER arm_pose_visible.assign_neighbours (module docstring)."""
    T = trunk_state(env)
    P = ap.pose_state(env)
    F = apf.fruit_state(env)
    dev = env.device
    new = ~P.pending & (P.t_goal == 0.0)
    if not bool(new.any()):
        return
    ids = new.nonzero(as_tuple=True)[0]
    n = len(ids)
    # the goal that just ended
    T.n_goals[ids] += T.on[ids].float()
    T.n_hit[ids] += (T.on[ids] & (T.worst[ids] > HIT_DEPTH)).float()
    T.worst[ids] = 0.0
    if not hasattr(T, "hand"):
        T.hand = _hand_local(env)
    hl, hr = T.hand                                                       # [H, 3], [H]
    g = P.target[ids]
    nrm = P.normal[ids] / P.normal[ids].norm(dim=-1, keepdim=True).clamp(min=1e-6)
    fin = P.finger[ids] - (P.finger[ids] * nrm).sum(-1, keepdim=True) * nrm
    fin = fin / fin.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    nh = nrm.clone()
    nh[:, 2] = 0.0
    nh = nh / nh.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    # candidate trunks [n, K]
    K = TRIES
    th = 2 * math.pi * torch.rand(n, K, device=dev)
    b = torch.stack([torch.cos(th), torch.sin(th), torch.zeros_like(th)], dim=-1)          # fruit -> trunk
    low = torch.rand(n, K, device=dev) < P_LOW
    sc = SCALE[0] + (SCALE[1] - SCALE[0]) * torch.rand(n, K, device=dev)
    r = torch.where(low, torch.full_like(sc, R_LOW), torch.full_like(sc, R_TOP)) * sc
    lean = torch.deg2rad(torch.tensor(LEAN_DEG, device=dev)) * torch.rand(n, K, device=dev)
    psi = 2 * math.pi * torch.rand(n, K, device=dev)
    a = torch.stack([torch.tan(lean) * torch.cos(psi), torch.tan(lean) * torch.sin(psi), torch.ones_like(psi)], -1)
    a = a / a.norm(dim=-1, keepdim=True)
    c = g.unsqueeze(1) + b * (F.r[ids].view(n, 1, 1) + r.unsqueeze(-1) + GAP)
    ok = (b * nh.unsqueeze(1)).sum(-1) >= PALM_SIDE
    # the arm now
    s_c, s_r = apv._arm_spheres(env)
    dn = _line_dist(s_c[ids].unsqueeze(1), c.unsqueeze(2), a.unsqueeze(2)) - s_r.view(1, 1, -1) - r.unsqueeze(-1)
    ok &= (dn > ARM_CLEAR).all(-1)
    # the hand at the goal: some roll clears it (fixed roll when the goal's finger direction counts)
    x0 = torch.linalg.cross(fin, nrm)
    rolls = torch.linspace(0.0, 2 * math.pi, ROLLS + 1, device=dev)[:-1]
    cr, sr = torch.cos(rolls), torch.sin(rolls)
    f_r = cr.view(1, -1, 1) * fin.unsqueeze(1) + sr.view(1, -1, 1) * x0.unsqueeze(1)       # [n, R, 3]
    f_r[:, 0] = fin                                                                          # roll 0 = the goal's
    x_r = torch.linalg.cross(f_r, nrm.unsqueeze(1).expand_as(f_r))
    hw = (g.view(n, 1, 1, 3) + hl[:, 0].view(1, 1, -1, 1) * f_r.unsqueeze(2)
          + hl[:, 1].view(1, 1, -1, 1) * nrm.view(n, 1, 1, 3) + hl[:, 2].view(1, 1, -1, 1) * x_r.unsqueeze(2))  # [n, R, H, 3]
    dh = _line_dist(hw.unsqueeze(1), c.view(n, K, 1, 1, 3), a.view(n, K, 1, 1, 3)) \
        - hr.view(1, 1, 1, -1) - r.view(n, K, 1, 1)                                         # [n, K, R, H]
    clear = (dh > GOAL_CLEAR).all(-1)                                                        # [n, K, R]
    fixed = P.finger_on[ids].view(n, 1)
    roll_ok = torch.where(fixed, clear[:, :, 0], clear.any(-1))
    ok &= roll_ok
    has = ok.any(-1) & (torch.rand(n, device=dev) >= p_none)
    k = torch.where(ok, torch.arange(K, device=dev).view(1, -1).expand(n, K), torch.full((n, K), K, device=dev)).amin(-1)
    k = k.clamp(max=K - 1)
    ar = torch.arange(n, device=dev)
    T.on[ids] = has
    T.c[ids] = c[ar, k]
    T.a[ids] = a[ar, k]
    T.r[ids] = torch.where(has, r[ar, k], torch.zeros_like(r[ar, k]))
    T.n_on[ids] += has.float()
    # neighbours inside the trunk go
    V = getattr(env, "_arm_pose_vis", None)
    if V is not None:
        dnb = _line_dist(V.nb[ids], T.c[ids].unsqueeze(1), T.a[ids].unsqueeze(1))
        inside = has.unsqueeze(-1) & (dnb < T.r[ids].unsqueeze(-1) + V.nr[ids] + 0.002)
        V.nr[ids] = torch.where(inside, torch.zeros_like(V.nr[ids]), V.nr[ids])
    # the detector's view of it (v7), once per goal
    detector_obs(env, ids, b[ar, k], has)


def detector_obs(env: "ManagerBasedRLEnv", ids: torch.Tensor, b_world: torch.Tensor, has: torch.Tensor,
                 noise_deg: float = NOISE_DEG, p_flip: float = P_FLIP, p_unknown: float = P_UNKNOWN) -> None:
    """T.obs[ids] = what a trunk detector reports: the bearing fruit -> trunk (b_world [n, 3], horizontal unit) in
    the torso frame +- noise_deg, mirrored about the camera's line of sight to the goal with p_flip, unknown (zeros,
    flag 0) with p_unknown or when there is no trunk (has False)."""
    T = trunk_state(env)
    P = ap.pose_state(env)
    dev = env.device
    n = len(ids)
    tp, tq = ap._torso(env)
    bt = quat_apply_inverse(tq[ids], b_world)
    ang = torch.atan2(bt[:, 1], bt[:, 0])
    ang = ang + math.radians(noise_deg) * (2 * torch.rand(n, device=dev) - 1)
    gt = quat_apply_inverse(tq[ids], P.target[ids] - tp[ids])
    los = torch.atan2(gt[:, 1], gt[:, 0])
    flip = torch.rand(n, device=dev) < p_flip
    ang = torch.where(flip, 2 * los - ang, ang)
    known = has & (torch.rand(n, device=dev) >= p_unknown)
    kf = known.float()
    T.obs[ids] = torch.stack([torch.cos(ang) * kf, torch.sin(ang) * kf, kf], dim=-1)


def trunk_penetration(env: "ManagerBasedRLEnv", margin: float = 0.0) -> torch.Tensor:
    """[N, S] how deep each arm / hand sphere is in the trunk (+ margin), >= 0."""
    T = trunk_state(env)
    s_c, s_r = apv._arm_spheres(env)
    d = _line_dist(s_c, T.c.unsqueeze(1), T.a.unsqueeze(1))
    pen = (s_r.view(1, -1) + T.r.unsqueeze(-1) + margin - d).clamp(min=0.0)
    live = T.on & ~ap.pose_state(env).pending
    return pen * live.float().unsqueeze(-1)


def penalty_trunk_push(env: "ManagerBasedRLEnv", margin: float = 0.005, deadband: float = 0.0, ref: float = 0.02,
                       cap: float = 4.0) -> torch.Tensor:
    """[N] sum over arm / hand spheres of ((penetration + margin - deadband) / ref)^2, capped (current poses)."""
    T = trunk_state(env)
    pen = trunk_penetration(env, margin)
    T.worst = torch.maximum(T.worst, (pen - margin).clamp(min=0.0).amax(-1))
    e = (pen - deadband).clamp(min=0.0)
    return ((e / ref) ** 2).sum(-1).clamp(max=cap)


def obs_trunk(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """[N, 3] (v7) the trunk's bearing from the goal fruit (torso frame, cos / sin) as a detector would report it,
    and whether it is known (0: zeros)."""
    return trunk_state(env).obs


def trunk_metrics(env: "ManagerBasedRLEnv", env_ids: Sequence[int], ema: float = 0.05) -> dict:
    """Curriculum slot (logs only): trunk_hit_share = share of goals with a trunk where an arm / hand sphere went >
    HIT_DEPTH into it; trunk_share = share of goals that got a trunk."""
    st = env.__dict__.setdefault("_arm_pose_trunk_metrics", {})
    if not hasattr(env, "_arm_pose_trunk") or env.common_step_counter < 1:
        return dict(st)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return dict(st)
    T = env._arm_pose_trunk
    P = ap.pose_state(env)
    vals = {}
    ng = T.n_goals[ids].sum()
    if float(ng) > 0:
        vals["trunk_hit_share"] = float(T.n_hit[ids].sum() / ng)
    tot = P.n_goals[ids].sum()
    if float(tot) > 0:
        vals["trunk_share"] = float(T.n_goals[ids].sum() / tot.clamp(min=1.0))
    for kk, mm in vals.items():
        st[kk] = mm if kk not in st else (1.0 - ema) * st[kk] + ema * mm
    return dict(st)


class TrunkViz:
    """PLAY: env 0's trunk as a brown cylinder."""

    def __init__(self, env: "ManagerBasedRLEnv"):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        self.m = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/arm_pose_trunk",
            markers={"t": sim_utils.CylinderCfg(radius=1.0, height=1.0, axis="Z",
                                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.27, 0.15)))}))
        self.env = env

    def update(self) -> None:
        T = self.env._arm_pose_trunk
        from .trunk_collider import _quat_z_to
        r = float(T.r[0]) if bool(T.on[0]) else 1e-4
        self.m.visualize(translations=T.c[0:1], orientations=_quat_z_to(T.a[0:1]),
                         scales=torch.tensor([[r, r, 1.6]], device=self.env.device))


def draw_trunk(env: "ManagerBasedRLEnv", env_ids) -> None:
    if not hasattr(env, "_arm_pose_trunk_viz"):
        env._arm_pose_trunk_viz = TrunkViz(env)
    env._arm_pose_trunk_viz.update()
