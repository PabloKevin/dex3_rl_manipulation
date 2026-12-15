# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""Camera-aware goals for the point-to-point arm policy (AppleArmPose-v6,
envs/apple_arm_pose_v6_env_cfg.py), on top of arm_pose.py + arm_pose_fruit.py.

Why (user, 2026-12-14): the robot only has the head camera. To use the camera
in closed loop during the reach, the arm must not hide the apple from it until
the hand is about to close on it. Partial occlusion that still lets the
detector find the apple is fine (it gives the arm more room); full occlusion
is not. And the hand must not touch the other apples on its way.

No rendering, no new policy input -- everything here feeds rewards / metrics:
  - VIRTUAL NEIGHBOURS: up to K apples (spheres, 32-48 mm) around each new
    goal, `gap` apart from the goal fruit, none in the approach corridor
    (the side the palm comes from, along the goal palm normal) and none
    already touching the arm; penalty_neighbour_push charges any arm / hand
    sphere inside one.
  - VISIBILITY: update_visibility casts rays from M points on the goal
    fruit's camera-facing half to the head camera (visible_reach.camera_pose_w,
    the calibrated D435i on torso_link) and tests them against the arm / hand
    sphere model (self_collision.py) and the neighbours. visible_frac = share
    of clear rays. penalty_hidden_goal charges max(0, (thr - frac) / thr) --
    zero while at least `thr` of the fruit is visible (a detector still finds
    it) -- only for goals the camera has in view (whole apple in the image)
    and only while the pocket is farther than `near` from the goal (inside
    that the cup must cover the fruit: the grasp's job).
The goal's torso-frame position (already an input) tells the policy whether
the goal is in the camera's view: the camera is fixed to the torso.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import torch

from . import arm_pose as ap
from . import arm_pose_fruit as apf
from . import self_collision as scm
from .visible_reach import camera_pose_w, sees_t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class _Vis:
    def __init__(self, env: "ManagerBasedRLEnv", k: int, m: int):
        N, d = env.num_envs, env.device
        self.nb = torch.zeros(N, k, 3, device=d)            # neighbour centres (world)
        self.nr = torch.zeros(N, k, device=d)               # neighbour radii (0 = none)
        self.frac = torch.ones(N, device=d)                 # visible share of the goal fruit
        self.in_view = torch.zeros(N, dtype=torch.bool, device=d)
        self.eligible = torch.zeros(N, dtype=torch.bool, device=d)   # penalty applies this step
        self.nb_excess = torch.zeros(N, device=d)           # this step's deepest neighbour penetration
        self.nb_worst = torch.zeros(N, device=d)            # of the current goal
        self.hemi = hemisphere_points(m, d)                # [M, 3]
        # per-episode counters (metrics)
        self.n_elig = torch.zeros(N, device=d)
        self.n_vis = torch.zeros(N, device=d)
        self.n_steps_view = torch.zeros(N, device=d)
        self.n_goals = torch.zeros(N, device=d)
        self.n_hit = torch.zeros(N, device=d)
        self.n_nb = torch.zeros(N, device=d)


def vis_state(env: "ManagerBasedRLEnv") -> _Vis:
    return env._arm_pose_vis


def reset_visibility(env: "ManagerBasedRLEnv", env_ids: torch.Tensor, k: int = 4, m: int = 12) -> None:
    """mode="reset": no neighbours until the first goal is drawn; counters to 0."""
    if not hasattr(env, "_arm_pose_vis"):
        env._arm_pose_vis = _Vis(env, k, m)
    V = env._arm_pose_vis
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    V.nr[ids] = 0.0
    V.frac[ids] = 1.0
    V.in_view[ids] = False
    V.eligible[ids] = False
    V.nb_worst[ids] = 0.0
    for t in (V.n_elig, V.n_vis, V.n_steps_view, V.n_goals, V.n_hit, V.n_nb):
        t[ids] = 0.0


def _arm_spheres(env: "ManagerBasedRLEnv") -> tuple[torch.Tensor, torch.Tensor]:
    """World centres [N, S, 3] and radii [S] of the right arm + Dex3 hand spheres."""
    if not hasattr(env, "_self_collision_spheres"):
        scm.self_collision_depth(env)
    arm = env._self_collision_spheres["arm"]
    return scm._world_spheres(env, arm), arm["r"]


def _hand_axial_radial(env: "ManagerBasedRLEnv") -> tuple[torch.Tensor, torch.Tensor]:
    """The Dex3 hand spheres (self_collision.HAND_SPHERES, + the wrist-yaw link's) of env 0 NOW, as (axial along the
    palm normal from the pocket, radial distance from that axis) and radii: the hand is rigid in the palm frame
    (held pre-shape), so this is where it is at any goal, whatever the roll about the normal."""
    from envs.apple_arm_pose_env_cfg import POCKET

    sets = env._self_collision_spheres if hasattr(env, "_self_collision_spheres") else None
    if sets is None:
        scm.self_collision_depth(env)
        sets = env._self_collision_spheres
    arm = sets["arm"]
    robot = env.scene["robot"]
    names = robot.data.body_names
    hand_ids = {names.index(n) for n in names if n.startswith("right_hand_") or n == "right_wrist_yaw_link"}
    sel = torch.tensor([int(i) in hand_ids for i in arm["ids"].tolist()], device=env.device)
    c = scm._world_spheres(env, arm)[0][sel]                              # [H, 3]
    pocket, normal, _ = ap.hand_frame(env, POCKET)
    d = c - pocket[0]
    ax = (d * normal[0]).sum(-1)
    rad = (d - ax.unsqueeze(-1) * normal[0]).norm(dim=-1)
    return torch.stack([ax, rad], dim=-1), arm["r"][sel]


def assign_neighbours(
    env: "ManagerBasedRLEnv",
    env_ids,
    k: int = 4,
    m: int = 12,
    prob: float = 0.6,
    radius_range: tuple[float, float] = (0.032, 0.048),
    gap_range: tuple[float, float] = (0.01, 0.08),
    corridor_radius: float = 0.09,
    arm_clear: float = 0.03,
    hit_depth: float = 0.01,
    goal_hand_clear: float = 0.01,
) -> None:
    """mode="interval" (every step, AFTER arm_pose_fruit.assign_fruit): for every goal drawn this step, each of k
    candidate neighbours exists with `prob`, at a random direction from the goal fruit, its surface gap_range
    from the fruit's. Dropped when it sits in the approach corridor (the palm side of the goal, within
    corridor_radius of the line along the goal palm normal), within arm_clear of an arm / hand sphere now, or
    within goal_hand_clear of where the HAND will be at the goal: the hand spheres (rigid in the palm frame: the
    hand holds its pre-shape) swept round the goal palm normal through every roll -- so every neighbour left can
    be avoided at the goal itself (first v6 run: neighbours 1-3 cm beside the fruit sat in the fingers' place,
    half the goals 'hit' one whatever the policy did)."""
    if not hasattr(env, "_arm_pose_vis"):
        env._arm_pose_vis = _Vis(env, k, m)
    V = env._arm_pose_vis
    P = ap.pose_state(env)
    F = apf.fruit_state(env)
    dev = env.device
    new = ~P.pending & (P.t_goal == 0.0)
    if not bool(new.any()):
        return
    ids = new.nonzero(as_tuple=True)[0]
    n = len(ids)
    # the goal that just ended
    had = (V.nr[ids] > 0.0).any(-1)
    V.n_goals[ids] += had.float()
    V.n_hit[ids] += (had & (V.nb_worst[ids] > hit_depth)).float()
    V.nb_worst[ids] = 0.0
    goal = P.target[ids]                                                   # [n, 3]
    nrm = P.normal[ids]
    nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    lo, hi = radius_range
    r_nb = lo + (hi - lo) * torch.rand(n, k, device=dev)
    g0, g1 = gap_range
    gap = g0 + (g1 - g0) * torch.rand(n, k, device=dev)
    dirs = torch.randn(n, k, 3, device=dev)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dist = F.r[ids].unsqueeze(-1) + r_nb + gap
    c = goal.unsqueeze(1) + dirs * dist.unsqueeze(-1)                     # [n, k, 3]
    rel = c - goal.unsqueeze(1)
    a = (rel * nrm.unsqueeze(1)).sum(-1)                                  # + = beyond the fruit, - = palm side
    lateral = (rel - a.unsqueeze(-1) * nrm.unsqueeze(1)).norm(dim=-1)
    in_corridor = (a < 0.0) & (lateral < corridor_radius)
    sc, sr = _arm_spheres(env)
    gapc = (c.unsqueeze(2) - sc[ids].unsqueeze(1)).norm(dim=-1) - sr.view(1, 1, -1) - r_nb.unsqueeze(-1)   # [n, k, S]
    near_arm = (gapc < arm_clear).any(-1)
    # the hand at the goal, any roll: each hand sphere as (axial, radial) about the palm normal through the pocket
    if not hasattr(V, "hand_ar"):
        V.hand_ar = _hand_axial_radial(env)                               # [H, 2] + radii [H]
    har, hr = V.hand_ar
    a_n = a.unsqueeze(-1)                                                 # [n, k, 1]
    rho_n = lateral.unsqueeze(-1)
    gap_hand = ((a_n - har[:, 0]) ** 2 + (rho_n - har[:, 1]) ** 2).sqrt() - hr - r_nb.unsqueeze(-1)   # [n, k, H]
    in_hand = (gap_hand < goal_hand_clear).any(-1)
    on = (torch.rand(n, k, device=dev) < prob) & ~in_corridor & ~near_arm & ~in_hand
    V.nb[ids] = c
    V.nr[ids] = torch.where(on, r_nb, torch.zeros_like(r_nb))
    V.n_nb[ids] += on.float().sum(-1)


def visible_fraction(centre: torch.Tensor, radius: torch.Tensor, cam_p: torch.Tensor, occ_c: torch.Tensor,
                     occ_r: torch.Tensor, hemi: torch.Tensor) -> torch.Tensor:
    """[N] share of rays from points on the camera-facing half of a sphere (centre [N, 3], radius [N]) to the
    camera (cam_p [N, 3]) that no occluder sphere (occ_c [N, O, 3], occ_r [N, O]; radius 0 = none) crosses.
    hemi [M, 3]: unit points on the hemisphere z >= 0 (z = towards the camera). Pure torch (unit-tested)."""
    a = cam_p - centre
    a = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    h = torch.zeros_like(a)
    h[:, 2] = 1.0
    alt = a[:, 2].abs() > 0.9
    h[alt] = torch.tensor([1.0, 0.0, 0.0], device=a.device, dtype=a.dtype)
    e1 = torch.linalg.cross(h, a)
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e2 = torch.linalg.cross(a, e1)
    rad = radius.view(-1, 1, 1)
    pts = centre.unsqueeze(1) + rad * (hemi[:, 0].view(1, -1, 1) * e1.unsqueeze(1)
                                       + hemi[:, 1].view(1, -1, 1) * e2.unsqueeze(1)
                                       + hemi[:, 2].view(1, -1, 1) * a.unsqueeze(1))      # [N, M, 3]
    v = cam_p.unsqueeze(1) - pts                                           # [N, M, 3] point -> camera
    L = v.norm(dim=-1).clamp(min=1e-6)
    u = v / L.unsqueeze(-1)
    w = occ_c.unsqueeze(1) - pts.unsqueeze(2)                              # [N, M, O, 3]
    s = (w * u.unsqueeze(2)).sum(-1)
    s = torch.minimum(s.clamp(min=0.0), L.unsqueeze(-1))
    closest = pts.unsqueeze(2) + s.unsqueeze(-1) * u.unsqueeze(2)
    dist = (occ_c.unsqueeze(1) - closest).norm(dim=-1)
    blocked = (dist < occ_r.unsqueeze(1)).any(-1)                          # [N, M]
    return (~blocked).float().mean(-1)


def hemisphere_points(m: int, device=None) -> torch.Tensor:
    """[m, 3] fibonacci points on the unit hemisphere z >= 0 (uniform in area)."""
    i = torch.arange(m, device=device, dtype=torch.float32)
    z = (i + 0.5) / m
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    rr = (1.0 - z * z).clamp(min=0.0).sqrt()
    return torch.stack([rr * torch.cos(phi), rr * torch.sin(phi), z], dim=-1)


def update_visibility(
    env: "ManagerBasedRLEnv",
    env_ids,
    camera: dict,
    pocket_local,
    thr: float = 0.5,
    near: float = 0.04,
    shrink: float = 0.95,
) -> None:
    """mode="interval" (every step, after assign_neighbours): the visible share of the goal fruit from the head
    camera, whether the camera has it in view, and whether the hidden-goal penalty applies (module docstring)."""
    V = env._arm_pose_vis
    P = ap.pose_state(env)
    F = apf.fruit_state(env)
    live = ~P.pending
    goal = P.target
    cam_p, cam_R = camera_pose_w(env, camera)
    V.in_view = sees_t(goal.unsqueeze(1), cam_p, cam_R, camera)[:, 0] & live
    sc, sr = _arm_spheres(env)
    occ_c = torch.cat([sc, V.nb], dim=1)                                   # [N, O, 3]
    occ_r = torch.cat([sr.unsqueeze(0).expand(sc.shape[0], -1), V.nr], dim=1)   # [N, O]
    V.frac = visible_fraction(goal, shrink * F.r, cam_p, occ_c, occ_r, V.hemi)
    pocket, _, _ = ap.hand_frame(env, pocket_local)
    far = (goal - pocket).norm(dim=-1) > near
    V.eligible = V.in_view & far
    V.n_steps_view += V.in_view.float()
    V.n_elig += V.eligible.float()
    V.n_vis += (V.eligible & (V.frac >= thr)).float()
    # neighbour penetration (for the metric; the penalty recomputes nothing)
    pen = (sr.view(1, -1, 1) + V.nr.unsqueeze(1) - (sc.unsqueeze(2) - V.nb.unsqueeze(1)).norm(dim=-1)).clamp(min=0.0)
    pen = pen * (V.nr.unsqueeze(1) > 0.0).float() * live.float().view(-1, 1, 1)
    V.nb_pen = pen                                                         # [N, S, K]
    V.nb_excess = pen.flatten(1).amax(-1)
    V.nb_worst = torch.maximum(V.nb_worst, V.nb_excess)


def penalty_hidden_goal(env: "ManagerBasedRLEnv", thr: float = 0.5) -> torch.Tensor:
    """[N] max(0, (thr - visible share) / thr) for an in-view goal while the pocket is not yet near it; 0 while a
    detector still finds the fruit (>= thr visible)."""
    V = getattr(env, "_arm_pose_vis", None)
    if V is None:
        return torch.zeros(env.num_envs, device=env.device)
    return ((thr - V.frac) / thr).clamp(0.0, 1.0) * V.eligible.float()


def penalty_neighbour_push(env: "ManagerBasedRLEnv", deadband: float = 0.005, ref: float = 0.02,
                           cap: float = 4.0) -> torch.Tensor:
    """[N] sum over arm / hand spheres and neighbours of ((penetration - deadband) / ref)^2, capped."""
    V = getattr(env, "_arm_pose_vis", None)
    if V is None or not hasattr(V, "nb_pen"):
        return torch.zeros(env.num_envs, device=env.device)
    e = (V.nb_pen - deadband).clamp(min=0.0)
    return ((e / ref) ** 2).sum(dim=(1, 2)).clamp(max=cap)


def obs_finger_on(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """[N, 1] the goal finger direction counts (the only flag left in v6)."""
    return ap.pose_state(env).finger_on.float().unsqueeze(-1)


def visibility_metrics(env: "ManagerBasedRLEnv", env_ids: Sequence[int], ema: float = 0.05) -> dict:
    """Curriculum slot (logs only), over the finished episodes: visible_share = share of the approach steps to
    in-view goals (pocket > near) with the fruit still detectable; in_view_share = share of live steps with the goal
    in view; neighbour_hit_share = share of goals with neighbours where an arm / hand sphere went > hit_depth into
    one; neighbours_per_goal."""
    st = env.__dict__.setdefault("_arm_pose_vis_metrics", {})
    if not hasattr(env, "_arm_pose_vis") or env.common_step_counter < 1:
        return dict(st)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return dict(st)
    V = env._arm_pose_vis
    vals = {}
    ne = V.n_elig[ids].sum()
    if float(ne) > 0:
        vals["visible_share"] = float(V.n_vis[ids].sum() / ne)
    ng = V.n_goals[ids].sum()
    if float(ng) > 0:
        vals["neighbour_hit_share"] = float(V.n_hit[ids].sum() / ng)
    if float(ng) > 0:
        vals["neighbours_per_goal"] = float(V.n_nb[ids].sum() / V.n_goals[ids].sum().clamp(min=1.0))
    steps = env.episode_length_buf[ids].float().sum().clamp(min=1.0)
    vals["in_view_share"] = float(V.n_steps_view[ids].sum() / steps)
    for kk, mm in vals.items():
        st[kk] = mm if kk not in st else (1.0 - ema) * st[kk] + ema * mm
    return dict(st)


class NeighbourViz:
    """PLAY: the neighbours of env 0 as red spheres, the goal fruit tinted by its visible share."""

    def __init__(self, env: "ManagerBasedRLEnv"):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        mat = lambda c: sim_utils.PreviewSurfaceCfg(diffuse_color=c)
        self.markers = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/arm_pose_neighbours",
            markers={
                "nb": sim_utils.SphereCfg(radius=1.0, visual_material=mat((0.8, 0.1, 0.1))),
                "seen": sim_utils.SphereCfg(radius=1.0, visual_material=mat((0.1, 0.8, 0.1))),
                "hidden": sim_utils.SphereCfg(radius=1.0, visual_material=mat((0.2, 0.2, 0.2))),
            }))
        self.env = env

    def update(self) -> None:
        V = self.env._arm_pose_vis
        F = apf.fruit_state(self.env)
        P = ap.pose_state(self.env)
        on = V.nr[0] > 0.0
        pos = [V.nb[0][on]]
        scale = [V.nr[0][on]]
        idx = [torch.zeros(int(on.sum()), dtype=torch.long, device=self.env.device)]
        if not bool(P.pending[0]):
            pos.append(P.target[0:1])
            scale.append(F.r[0:1])
            idx.append(torch.tensor([1 if float(V.frac[0]) >= 0.5 else 2], device=self.env.device))
        p = torch.cat(pos)
        if p.shape[0] == 0:
            p, scale, idx = torch.zeros(1, 3, device=self.env.device), [torch.zeros(1, device=self.env.device)], \
                [torch.zeros(1, dtype=torch.long, device=self.env.device)]
        s = torch.cat(scale).unsqueeze(-1).repeat(1, 3)
        self.markers.visualize(translations=p, scales=s, marker_indices=torch.cat(idx))


def draw_neighbours(env: "ManagerBasedRLEnv", env_ids) -> None:
    """mode="interval" event for the PLAY config."""
    if not hasattr(env, "_arm_pose_nb_viz"):
        env._arm_pose_nb_viz = NeighbourViz(env)
    env._arm_pose_nb_viz.update()
