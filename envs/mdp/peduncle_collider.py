"""Collidable peduncles for the hanging-apple tree (user 2026-12-27).

The peduncle (harvest.PendulumStem: a rod from the pivot on the bark to the
fruit) used to be drawn only: the fingers passed through it. Here every
stem gets K short KINEMATIC capsules laid along the rod (pivot -> fruit),
re-placed from the stem's current pivot and fruit:

  * they collide with everything, but are kept clear of the two things they
    must not push: their own fruit (they stop GAP_FRUIT before its surface)
    and the trunk (they start where the rod is CLEAR from the bark: pivots
    sit on or in the bark, and apples hang against it); moved every physics
    substep as PhysX kinematic TARGETS (with a velocity: a teleport into a
    finger kicks it with a large impulse);
  * the stem BENDS (2026-12-27, a rigid one knocked grasps loose in the
    twist): each capsule yields along the robot's push, F / K_LAT, at most
    D_MAX, low-passed, and springs back when released;
  * the force the robot puts on them (contact sensor, filtered on the arm /
    hand links) goes into the PENDULUM: its part across the rod, scaled by
    the lever (capsule centre's distance from the pivot / rod length), is
    applied to the fruit -- a finger pressing the stem swings the apple; a
    press near the pivot barely moves it (the rod turns about the pivot).
    The part along the rod goes to the pivot (ignored: the trunk is stiff).

Colliders cannot be resized once PhysX runs, and peduncles are 1.9-4.5 cm
long: K = 3 fixed capsules of L_CAP each, spread evenly between the two
gaps (overlapping on short stems). A capsule whose stem is not attached
(broken, parked, released) is parked far below the env.

Opt-in: scripts/play_harvest_robot.py --ped_collide 1. Training envs are
unchanged.
"""

from __future__ import annotations

import torch

K = 3                   # capsules per stem
R = 0.0025              # m, radius (real peduncles ~2-3 mm thick; the drawn one is 4 mm)
H_CYL = 0.006           # m, cylinder part -> L_CAP = H_CYL + 2 R
L_CAP = H_CYL + 2 * R
GAP_FRUIT = 0.008       # m, capsule tip to the fruit surface (3 mm still touched the soft apple in the twist)
GAP_PIVOT = 0.0         # m, at least, pivot to the capsule tip (the bark clearance decides: pivots sit on / in the bark)
CLEAR = 0.003           # m, bark to the capsule axis at its tip (R + 0.5 mm: no penetration of the trunk)
PLACE_EVERY = 4         # physics substeps between bark-clearance searches (once per control step)
F_CAP = 5.0             # N, per capsule, into the fruit / the bend (contact spikes)
K_LAT = 300.0           # N/m, the stem's sideways give at a capsule (a press of 1 N bends it ~3 mm)
D_MAX = 0.015           # m, largest bend
ALPHA = 0.2             # per substep, the bend's low-pass toward F / K_LAT
K_APPLE = 60.0          # N/m, (2026-12-27) a FRUIT pressing a capsule bends the stem out of its way, softly
D_MAX_APPLE = 0.03      # m
PARK_Z = -6.0
import os as _os
DEBUG = bool(_os.environ.get("PED_DEBUG"))
MODE = _os.environ.get("PED_MODE", "")         # (diagnostics) "none": never moved; "park": written, kept parked
N_LINKS = 0             # robot links at the head of each sensor's filter list (add_to_scene)
NAME = "ped_{e}_{j}"
SENSOR = "ped_{e}_{j}_contact"
PRIM = "Ped_{e}_{j}"


def add_to_scene(scene_cfg, n_entities: int, links: tuple[str, ...]) -> None:
    """Before gym.make: K capsules (+ a contact sensor each, filtered on the robot links) per apple entity."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg

    from .apple_tree import apple_prim
    global N_LINKS
    N_LINKS = len(links)
    # robot links first (the forces that bend the stem / swing the fruit), then the apples (logged only: a capsule
    # must never touch a fruit)
    filt = ["{ENV_REGEX_NS}/Robot/" + n for n in links] + ["{ENV_REGEX_NS}/" + apple_prim(k) for k in range(n_entities)]
    for e in range(n_entities):
        for j in range(K):
            setattr(scene_cfg, NAME.format(e=e, j=j), RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + PRIM.format(e=e, j=j),
                spawn=sim_utils.CapsuleCfg(
                    radius=R, height=H_CYL, axis="Z", visible=False,
                    activate_contact_sensors=True,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0015, rest_offset=0.0),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.5),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.3 * j, PARK_Z - 0.3 * e)),
            ))
            setattr(scene_cfg, SENSOR.format(e=e, j=j), ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/" + PRIM.format(e=e, j=j), update_period=0.0, history_length=1,
                filter_prim_paths_expr=filt))


def _quat_z_to(u: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(u)
    z[:, 2] = 1.0
    axis = torch.cross(z, u, dim=-1)
    s = axis.norm(dim=-1, keepdim=True)
    ang = torch.atan2(s, u[:, 2:3])
    axis = torch.where(s > 1e-9, axis / s.clamp(min=1e-9), torch.tensor([1.0, 0.0, 0.0], device=u.device))
    return torch.cat([torch.cos(ang / 2), axis * torch.sin(ang / 2)], dim=-1)


class PeduncleColliders:
    def __init__(self, env, n_entities: int):
        self.env, self.n = env, n_entities
        N, dev = env.num_envs, env.device
        self.objs = [[env.scene[NAME.format(e=e, j=j)] for j in range(K)] for e in range(n_entities)]
        self.sens = [[env.scene[SENSOR.format(e=e, j=j)] for j in range(K)] for e in range(n_entities)]
        self.park = env.scene.env_origins.clone()
        self.park[:, 2] = PARK_Z
        self.lever = torch.zeros(n_entities, K, N, device=dev)       # capsule centre's distance from the pivot / rod
        self.u = torch.zeros(n_entities, N, 3, device=dev)
        self.on = torch.zeros(n_entities, N, dtype=torch.bool, device=dev)
        self.defl = torch.zeros(n_entities, K, N, 3, device=dev)     # the stem's bend at each capsule (world, m)
        self.s0 = torch.zeros(n_entities, N, device=dev)             # capsule span start (from the pivot), re-found
        self.peak_f = torch.zeros(N, device=dev)                     # largest robot force on a peduncle, this apple
        self.f_now = torch.zeros(N, device=dev)
        self.f_apple = torch.zeros(N, device=dev)                    # largest capsule <-> apple force, this apple (should be 0)
        self.k_sub = 0
        self.idx = torch.arange(N, device=dev, dtype=torch.int32)
        self.q_id = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(N, 4).contiguous()
        self.kin = True                                              # PhysX kinematic targets (else teleports)

    def _bark(self, pts: torch.Tensor) -> torch.Tensor:
        """[N, P] distance from world points [N, P, 3] to the swaying trunk's surface (both links, infinite axes:
        conservative near the kink)."""
        from isaaclab.utils.math import quat_apply
        from . import trunk_collider as TKC
        S = getattr(self.env, "_sway", None)
        if S is None:
            return torch.full(pts.shape[:2], 1.0, device=pts.device)
        art = self.env.scene[TKC.SWAY_NAME]
        out = None
        for k, r in ((S.i_low, TKC.SWAY_CFG["r_low"]), (S.i_top, TKC.SWAY_CFG["r_top"])):
            p, q = art.data.body_link_pos_w[:, k], art.data.body_link_quat_w[:, k]
            ax = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=p.device).expand_as(p))
            rel = pts - p.unsqueeze(1)
            t = (rel * ax.unsqueeze(1)).sum(-1, keepdim=True)
            d = (rel - t * ax.unsqueeze(1)).norm(dim=-1) - (r * S.scale).unsqueeze(-1)
            out = d if out is None else torch.minimum(out, d)
        return out

    def _put(self, obj, pose_wxyz: torch.Tensor) -> None:
        if self.kin:
            try:
                xyzw = torch.cat([pose_wxyz[:, :3], pose_wxyz[:, 4:7], pose_wxyz[:, 3:4]], dim=-1).contiguous()
                obj.root_physx_view.set_kinematic_targets(xyzw, indices=self.idx)
                return
            except Exception as ex:  # noqa: BLE001
                print(f"[peduncle] kinematic targets unavailable ({ex}): teleports instead", flush=True)
                self.kin = False
        obj.write_root_pose_to_sim(pose_wxyz)

    def step(self) -> None:
        """Every physics substep, before the wrenches go out: the robot's forces of the last substep bend the stem
        (each capsule yields along the push, K_LAT, at most D_MAX, low-passed) and go to the fruit through the
        pendulum lever; then every capsule onto its stem's current rod + its bend (kinematic targets: moved by
        PhysX with a velocity, no teleport into a finger)."""
        env = self.env
        T = getattr(env, "_tree", None)
        if T is None or MODE == "none":
            return
        if MODE == "park":                                 # (diagnostic) written every substep, never placed
            for e in range(self.n):
                for j in range(K):
                    self._put(self.objs[e][j], torch.cat([self.park + torch.tensor([0.3 * j, 0.3 * e, 0.0], device=env.device),
                                                          self.q_id], dim=-1))
            return
        self.f_now.zero_()
        dev = env.device
        find_start = (self.k_sub % PLACE_EVERY) == 0          # the bark search once per control step
        self.k_sub += 1
        for e in range(self.n):
            stem = T.target_stem if e == 0 else T.stems[e]
            obj = T.objs[e]
            on_prev = self.on[e]
            u_prev = self.u[e]
            F = torch.zeros(env.num_envs, 3, device=dev)
            for j in range(K):
                fm = self.sens[e][j].data.force_matrix_w[:, 0]                     # [N, filters, 3] ON the capsule
                fa = fm[:, N_LINKS:].sum(dim=1)
                self.f_apple = torch.maximum(self.f_apple, fa.norm(dim=-1) * on_prev)
                if DEBUG and bool(((fm[:, N_LINKS:].norm(dim=-1) > 0.5).any(dim=-1) & on_prev).any()):
                    hit = ((fm[:, N_LINKS:].norm(dim=-1) > 0.5).any(dim=-1) & on_prev).nonzero()[:, 0].tolist()
                    print(f"[peduncle dbg] substep {self.k_sub} stem {e} cap {j} envs {hit} apple cols "
                          f"{fm[hit[0], N_LINKS:].norm(dim=-1).cpu().numpy().round(2).tolist()}", flush=True)
                fa = fa - (fa * u_prev).sum(-1, keepdim=True) * u_prev
                fa = fa / K_APPLE
                fan = fa.norm(dim=-1, keepdim=True)
                fa = fa * (D_MAX_APPLE / fan.clamp(min=1e-9)).clamp(max=1.0)
                f = fm[:, :N_LINKS].sum(dim=1)
                fn = f.norm(dim=-1, keepdim=True)
                self.f_now = torch.maximum(self.f_now, fn[:, 0] * on_prev)
                f = f * (F_CAP / fn.clamp(min=1e-9)).clamp(max=1.0)
                f_perp = f - (f * u_prev).sum(-1, keepdim=True) * u_prev
                F += f_perp * self.lever[e, j].unsqueeze(-1)
                # the bend: toward F/K_LAT (|.| <= D_MAX); relaxes back when nothing presses
                tgt = f_perp / K_LAT
                tn = tgt.norm(dim=-1, keepdim=True)
                tgt = tgt * (D_MAX / tn.clamp(min=1e-9)).clamp(max=1.0) + fa
                self.defl[e, j] += ALPHA * (tgt - self.defl[e, j])
            F = F * on_prev.unsqueeze(-1).float()
            if bool((F.abs() > 0).any()):
                obj.instantaneous_wrench_composer.add_forces_and_torques(
                    forces=F.unsqueeze(1), torques=torch.zeros_like(F).unsqueeze(1), is_global=True)
            # place
            on = stem.active & ~stem.broken & stem.pend
            c = obj.data.root_pos_w
            P = stem.pivot
            r = c - P
            L = r.norm(dim=-1).clamp(min=1e-6)
            u = r / L.unsqueeze(-1)
            rad = stem.radius_env if hasattr(stem, "radius_env") else torch.full_like(L, stem.radius)
            s1 = L - rad - GAP_FRUIT
            if find_start:
                ss = torch.arange(0.0, 0.036, 0.002, device=dev) + GAP_PIVOT
                pts = P.unsqueeze(1) + u.unsqueeze(1) * ss.view(1, -1, 1)
                okb = self._bark(pts) >= CLEAR
                first = torch.where(okb.any(dim=1), okb.float().argmax(dim=1), torch.full_like(L, len(ss) - 1).long())
                self.s0[e] = ss[first]
            s0 = self.s0[e]
            on = on & ((s1 - s0) > 0.5 * L_CAP)
            a_ = s0 + L_CAP / 2
            b_ = torch.maximum(s1 - L_CAP / 2, a_)
            q = _quat_z_to(u)
            self.u[e] = u
            self.on[e] = on
            self.defl[e] *= on.view(1, -1, 1).float()
            for j in range(K):
                cj = a_ + (b_ - a_) * (j / (K - 1))
                self.lever[e, j] = (cj / L).clamp(0.0, 1.0)
                dj = self.defl[e, j]
                dj = dj - (dj * u).sum(-1, keepdim=True) * u
                p = P + u * cj.unsqueeze(-1) + dj
                p = torch.where(on.unsqueeze(-1), p, self.park + torch.tensor([0.3 * j, 0.3 * e, 0.0], device=dev))
                qq = torch.where(on.unsqueeze(-1), q, self.q_id)
                self._put(self.objs[e][j], torch.cat([p, qq], dim=-1))
        self.peak_f = torch.maximum(self.peak_f, self.f_now)


def install(env, n_entities: int) -> "PeduncleColliders":
    """After gym.make: run PeduncleColliders.step every physics substep (before the scene's writes)."""
    pc = PeduncleColliders(env, n_entities)
    orig = env.scene.write_data_to_sim

    def write_with_peduncles():
        pc.step()
        orig()

    env.scene.write_data_to_sim = write_with_peduncles
    env._peduncles = pc
    return pc
