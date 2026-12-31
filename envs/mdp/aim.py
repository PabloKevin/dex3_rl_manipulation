# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""Aim map: the WAIST yaw and the palm's approach direction for an apple, chosen before the reach.

User, 2026-11-13: "the waist is really important ... maybe another policy in the loop just controlling the
waist, so as to give a proper position previous to reaching" (the reaches that drove the waist themselves did
not converge). Choosing the waist yaw is ONE decision per apple, taken before the arm moves; what makes a yaw
good is whether the arm policy then reaches the fruit. So the waist "policy" is a value function learned from
the arm policy's own rollouts, and an arg-max over a handful of candidates:

    Q(apple relative to the shoulder in the torso frame, palm heading, palm tilt, waist yaw) -> P(the reach ends
    on the goal, settled, clear of the body, without sweeping the fruit)

scripts/build_aim_map.py rolls the frozen arm policy out on random goals (robot only, thousands of envs) and
fits Q (a small MLP). choose() turns the torso (candidate yaws) -- the apple's position in the torso frame is a
rotation about the waist axis, no kinematics solved -- keeps the yaws at which the head camera still sees the
apple whole, and returns the (yaw, heading, tilt) with the best Q, preferring the smallest waist move and the
plainest approach among near-equals. Nothing here needs the simulator: torch only (the robot stack can load it).
"""

from __future__ import annotations

import math

import torch


class AimMap:
    def __init__(self, data: dict, device="cpu"):
        self.device = torch.device(device)
        dims = data["dims"]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(torch.nn.ELU())
        self.net = torch.nn.Sequential(*layers).to(self.device)
        self.net.load_state_dict(data["state_dict"])
        self.net.eval()
        self.mean = torch.as_tensor(data["mean"], dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(data["std"], dtype=torch.float32, device=self.device)
        self.shoulder = torch.as_tensor(data["shoulder_torso"], dtype=torch.float32, device=self.device)
        cam = data["camera"]
        self.cam = cam
        self.cam_A = torch.as_tensor(cam["A"], dtype=torch.float32, device=self.device)
        self.cam_t = torch.as_tensor(cam["t"], dtype=torch.float32, device=self.device)
        self.yaw_range = data.get("yaw_range_deg", (-45.0, 15.0))
        self.meta = {k: v for k, v in data.items() if k not in ("state_dict",)}

    @property
    def trunk_aware(self) -> bool:
        """the map also takes the trunk's bearing (scripts/build_aim_map_trunk.py, 2026-12-23)"""
        return len(self.meta.get("features", [])) == 8

    @torch.no_grad()
    def q(self, rel: torch.Tensor, heading: torch.Tensor, tilt: torch.Tensor, yaw: torch.Tensor,
          beta: torch.Tensor | None = None) -> torch.Tensor:
        """[...] success probability. rel [..., 3] goal - right shoulder (torso frame), angles in rad. beta [...]
        (trunk-aware maps): the trunk's bearing from the apple relative to the horizontal waist-axis -> apple
        direction (rad, + = counter-clockwise seen from above); None = unknown: the mean over 8 bearings."""
        x = torch.cat([rel, heading.unsqueeze(-1), tilt.unsqueeze(-1), yaw.unsqueeze(-1)], dim=-1)
        if not self.trunk_aware:
            return torch.sigmoid(self.net((x - self.mean) / self.std)).squeeze(-1)
        if beta is None:
            out = 0.0
            for k in range(8):
                bk = torch.full_like(heading, 2 * math.pi * k / 8)
                out = out + self.q(rel, heading, tilt, yaw, bk) / 8
            return out
        xb = torch.cat([x, torch.cos(beta).unsqueeze(-1), torch.sin(beta).unsqueeze(-1)], dim=-1)
        return torch.sigmoid(self.net((xb - self.mean) / self.std)).squeeze(-1)

    def sees(self, p_torso: torch.Tensor) -> torch.Tensor:
        """[...] bool: the head camera sees an apple at p_torso [..., 3] (torso frame) whole."""
        c = self.cam
        pc = (p_torso - self.cam_t) @ self.cam_A
        x, y, z = pc[..., 0], pc[..., 1], pc[..., 2]
        zz = z.clamp(min=1e-6)
        u = c["cx"] + c["fx"] * x / zz
        v = c["cy"] - c["fy"] * y / zz
        rp = c["fx"] * c["radius"] / zz + c["margin_px"]
        lo, hi = c["z_range"]
        return (z >= lo) & (z <= hi) & (u - rp >= 0) & (u + rp <= c["width"]) & (v - rp >= 0) & (v + rp <= c["height"])

    @torch.no_grad()
    def choose(self, p_axis: torch.Tensor, yaw_now: torch.Tensor, turn_waist: bool = True,
               yaw_step_deg: float = 5.0, headings_deg=(-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0),
               tilts_deg=(-30.0, -15.0, 0.0, 15.0, 30.0), yaw_cost: float = 0.06, plain_cost: float = 0.04,
               need_view: bool = True, trunk_out: torch.Tensor | None = None, trunk_cost: float = 0.0,
               beta: torch.Tensor | None = None) -> dict:
        """p_axis [n, 3]: apple - torso origin in the PELVIS axes (x forward, z up; the waist axis is the
        vertical through the torso origin). yaw_now [n] rad. Returns dict of [n] tensors: yaw (rad), heading,
        tilt (rad), q (the chosen option's success probability), q_now (the best at the current yaw), and
        normal_torso [n, 3] (the palm normal in the torso frame once the waist is at yaw).
        Score = Q - yaw_cost x |turn| / 45 deg - plain_cost x (|heading| / 45 deg + |tilt| / 30 deg)
        [- trunk_cost x max(0, -n . trunk_out)]: trunk_out [n, 3] (pelvis axes, unit, horizontal) points from
        the trunk axis to the apple; n is the option's palm normal (the approach direction, hand -> apple): the
        fingertips wrap round the FAR side of the fruit, so an approach INTO the trunk closes them on the bark."""
        dev = self.device
        p_axis = p_axis.to(dev).float()
        yaw_now = yaw_now.to(dev).float()
        n = p_axis.shape[0]
        lo, hi = self.yaw_range
        ys = torch.deg2rad(torch.arange(lo, hi + 1e-6, yaw_step_deg, device=dev))
        hs = torch.deg2rad(torch.tensor(headings_deg, device=dev))
        ts = torch.deg2rad(torch.tensor(tilts_deg, device=dev))
        Y, H, T = len(ys), len(hs), len(ts)
        yaw = torch.cat([ys.view(1, Y).expand(n, Y), yaw_now.view(n, 1)], dim=1)          # [n, Y+1] (last: now)
        c, s = torch.cos(-yaw), torch.sin(-yaw)
        px = c * p_axis[:, :1] - s * p_axis[:, 1:2]
        py = s * p_axis[:, :1] + c * p_axis[:, 1:2]
        p_t = torch.stack([px, py, p_axis[:, 2:3].expand(n, Y + 1)], dim=-1)               # [n, Y+1, 3] torso frame
        rel = p_t - self.shoulder
        seen = self.sees(p_t) if need_view else torch.ones(n, Y + 1, dtype=torch.bool, device=dev)
        relg = rel.view(n, Y + 1, 1, 1, 3).expand(n, Y + 1, H, T, 3)
        hg = hs.view(1, 1, H, 1).expand(n, Y + 1, H, T)
        tg = ts.view(1, 1, 1, T).expand(n, Y + 1, H, T)
        yg = yaw.view(n, Y + 1, 1, 1).expand(n, Y + 1, H, T)
        bg = None if beta is None else beta.to(dev).float().view(n, 1, 1, 1).expand(n, Y + 1, H, T)
        q = self.q(relg, hg, tg, yg, bg)                                                    # [n, Y+1, H, T]
        turn = (yg - yaw_now.view(n, 1, 1, 1)).abs()
        score = q - yaw_cost * turn / math.radians(45.0) \
            - plain_cost * (hg.abs() / math.radians(45.0) + tg.abs() / math.radians(30.0))
        if trunk_out is not None and trunk_cost > 0.0:
            to = trunk_out.to(dev).float()
            tox = c * to[:, :1] - s * to[:, 1:2]                                  # [n, Y+1] torso frame
            toy = s * to[:, :1] + c * to[:, 1:2]
            ux, uy = p_t[..., 0], p_t[..., 1]
            un = torch.sqrt(ux ** 2 + uy ** 2).clamp(min=1e-6)
            ux, uy = (ux / un).view(n, Y + 1, 1, 1), (uy / un).view(n, Y + 1, 1, 1)
            hx = torch.cos(hg) * ux - torch.sin(hg) * uy                          # heading-rotated approach
            hy = torch.sin(hg) * ux + torch.cos(hg) * uy
            into = -(hx * tox.view(n, Y + 1, 1, 1) + hy * toy.view(n, Y + 1, 1, 1)) * torch.cos(tg)
            score = score - trunk_cost * into.clamp(min=0.0)
        ok = seen.view(n, Y + 1, 1, 1).expand_as(score).clone()
        ok[:, -1] = True                                         # staying is always allowed
        if not turn_waist:
            ok[:, :-1] = False
        score = torch.where(ok, score, torch.full_like(score, -1e9))
        flat = score.view(n, -1).argmax(dim=-1)
        iy = flat // (H * T)
        ih = (flat // T) % H
        it = flat % T
        ar = torch.arange(n, device=dev)
        yaw_c, h_c, t_c = yaw[ar, iy], hs[ih], ts[it]
        q_c = q[ar, iy, ih, it]
        q_now = q[:, -1].reshape(n, -1).amax(dim=-1)
        u = p_t[ar, iy].clone()
        u[:, 2] = 0.0
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ch, sh_ = torch.cos(h_c), torch.sin(h_c)
        hdir = torch.stack([ch * u[:, 0] - sh_ * u[:, 1], sh_ * u[:, 0] + ch * u[:, 1], torch.zeros_like(ch)], dim=-1)
        nrm = hdir * torch.cos(t_c).unsqueeze(-1)
        nrm[:, 2] = torch.sin(t_c)
        return {"yaw": yaw_c, "heading": h_c, "tilt": t_c, "q": q_c, "q_now": q_now, "normal_torso": nrm,
                "seen": seen[ar, iy], "dist": rel[ar, iy].norm(dim=-1)}


class TableAim:
    """The OCTOBER 2026 robot's choice (sim2real/toy_harvest.py AIM): sim2real/reach_map.npz looked up at every waist yaw
    of the scan, palm horizontal, the smallest |palm turn| / 15 deg + |waist turn| / 10 deg among the yaws where the camera
    sees the apple whole. Same choose() interface as AimMap; q = 1 reachable / 0 not (no learned score). 2026-12-30."""
    trunk_aware = False
    STEP_DEG, PALM_COST, WAIST_COST = 2.0, 15.0, 10.0

    def __init__(self, path, camera_map, device="cpu"):
        import numpy as np
        z = np.load(path)
        self.device = torch.device(device)
        self.reach, self.cell = z["reach"], float(z["cell"])
        self.lo = np.array([z["x_range"][0], z["y_range"][0], z["z_range"][0]], float)
        self.headings = np.asarray(z["headings_deg"], float)
        self.cam = camera_map                                  # only its camera, shoulder and yaw range are used
        self.shoulder, self.yaw_range = camera_map.shoulder, camera_map.yaw_range

    def _at(self, rel):
        import numpy as np
        i = np.floor((rel - self.lo) / self.cell).astype(int)
        if (i < 0).any() or (i >= np.array(self.reach.shape[:3])).any():
            return None
        hs = self.headings[self.reach[i[0], i[1], i[2]]]
        return None if len(hs) == 0 else float(min(hs, key=lambda h: (abs(h), h)))

    @torch.no_grad()
    def choose(self, p_axis, yaw_now, turn_waist=True, **_):
        import numpy as np
        out = {k: [] for k in ("yaw", "heading", "tilt", "q", "q_now", "normal_torso", "seen", "dist")}
        sh = self.shoulder.cpu().numpy()
        for p, w0 in zip(p_axis.cpu().numpy().astype(float), yaw_now.cpu().numpy().astype(float)):
            best = None
            ws = [w0] + (list(np.radians(np.arange(self.yaw_range[0], self.yaw_range[1] + 1e-6, self.STEP_DEG))) if turn_waist else [])
            for w in ws:
                c, s = math.cos(-w), math.sin(-w)
                pt = np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
                h = self._at(pt - sh)
                sees = bool(self.cam.sees(torch.tensor(pt, dtype=torch.float32, device=self.device)))
                if h is None or not sees:
                    continue
                cost = abs(h) / self.PALM_COST + abs(math.degrees(w - w0)) / self.WAIST_COST
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, w, h, pt)
            here = self._at(np.array([math.cos(-w0) * p[0] - math.sin(-w0) * p[1], math.sin(-w0) * p[0] + math.cos(-w0) * p[1], p[2]]) - sh)
            ok = best is not None
            if not ok:
                c, s = math.cos(-w0), math.sin(-w0)
                best = (0.0, w0, 0.0, np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]))
            _, w, h, pt = best
            u = pt[:2] / max(float(np.hypot(*pt[:2])), 1e-6)
            ch, s_ = math.cos(math.radians(h)), math.sin(math.radians(h))
            for k, v in dict(yaw=w, heading=math.radians(h), tilt=0.0, q=float(ok), q_now=float(here is not None), seen=ok,
                             normal_torso=[ch * u[0] - s_ * u[1], s_ * u[0] + ch * u[1], 0.0], dist=float(np.linalg.norm(pt - sh))).items():
                out[k].append(v)
        return {k: torch.tensor(np.array(v), dtype=torch.bool if k == "seen" else torch.float32, device=self.device) for k, v in out.items()}


def load(path: str, device="cpu") -> AimMap:
    if str(path).endswith(".npz"):                             # the October look-up table (+ the camera of the v6.5 map)
        return TableAim(path, load("envs/assets/aim_map_v65.pt", device), device)
    return AimMap(torch.load(path, map_location="cpu", weights_only=False), device)
