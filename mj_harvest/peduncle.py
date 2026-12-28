"""Collidable peduncles in MuJoCo (2026-12-27), the same model as Isaac's envs/mdp/peduncle_collider.py:
K mocap capsules per stem laid along the rod (pivot -> fruit), the same gaps (3 mm before the fruit, from where the rod
is 3 mm clear of the bark), re-placed every step; the stem bends along the robot's push (K_LAT, D_MAX); the robot's contact force on them, across
the rod and scaled by the lever (capsule centre's distance from the pivot / rod length), goes to the fruit.

MuJoCo filters by bitmask, so the capsules (contype 2, conaffinity 0) touch ONLY the robot (its geoms get
conaffinity |= 2): never the fruit, the trunk or the basket."""

from __future__ import annotations

import math

import mujoco
import numpy as np

K, R, H_CYL = 3, 0.0025, 0.006
L_CAP = H_CYL + 2 * R
GAP_FRUIT, GAP_PIVOT, CLEAR, F_CAP = 0.008, 0.0, 0.003, 5.0
PLACE_EVERY = 4                                  # physics steps between bark-clearance searches (once per control step)
K_LAT, D_MAX, ALPHA = 300.0, 0.015, 0.2          # the stem's bend, as Isaac's
PARK = np.array([0.0, 0.0, -6.0])


def add_to_spec(spec: mujoco.MjSpec, n_apples: int) -> None:
    for k in range(n_apples):
        for j in range(K):
            b = spec.worldbody.add_body(name=f"ped{k}_{j}", mocap=True, pos=(PARK + [0.3 * j, 0.3 * k, 0.0]).tolist())
            g = b.add_geom(name=f"ped{k}_{j}_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[R, H_CYL / 2, 0])
            g.contype, g.conaffinity, g.group = 2, 0, 3
            g.friction = [0.5, 0.005, 0.0001]
            g.rgba = [0.35, 0.25, 0.1, 1.0]


def _quat_z_to(u):
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(z, u)
    s = np.linalg.norm(ax)
    ang = math.atan2(s, float(u[2]))
    ax = ax / s if s > 1e-9 else np.array([1.0, 0.0, 0.0])
    return np.concatenate([[math.cos(ang / 2)], ax * math.sin(ang / 2)])


class Peduncles:
    def __init__(self, m, d, n_apples: int, robot_root_body: int, trunk_geoms: list[tuple[int, float]]):
        self.m, self.d, self.n = m, d, n_apples
        self.mid = np.array([[m.body_mocapid[m.body(f"ped{k}_{j}").id] for j in range(K)] for k in range(n_apples)])
        self.gid = np.array([[m.geom(f"ped{k}_{j}_col").id for j in range(K)] for k in range(n_apples)])
        self.gk = {int(self.gid[k, j]): (k, j) for k in range(n_apples) for j in range(K)}
        rob = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == robot_root_body and m.geom_contype[g]]
        m.geom_conaffinity[rob] = m.geom_conaffinity[rob] | 2
        if hasattr(m, "body_conaffinity"):                  # the broadphase filters body pairs on these OR'ed masks
            rb = sorted({int(m.geom_bodyid[g]) for g in rob})
            m.body_conaffinity[rb] = m.body_conaffinity[rb] | 2
            pb = [int(m.geom_bodyid[g]) for g in self.gid.ravel()]
            m.body_contype[pb] = m.body_contype[pb] | 2
        self.trunk = trunk_geoms                     # (geom id, radius)
        self.lever = np.zeros((n_apples, K))
        self.u = np.zeros((n_apples, 3))
        self.on = np.zeros(n_apples, bool)
        self.peak_f = 0.0
        self.cf = np.zeros(6)
        self.k_sub = 0
        self.defl = np.zeros((n_apples, K, 3))
        self.s0 = np.zeros(n_apples)

    def _bark(self, p):
        out = 1.0
        for g, r in self.trunk:
            c, ax = self.d.geom_xpos[g], self.d.geom_xmat[g].reshape(3, 3)[:, 2]
            rel = p - c
            out = min(out, float(np.linalg.norm(rel - (rel @ ax) * ax)) - r)
        return out

    def forces(self):
        """the last step's robot forces on the capsules -> [n, 3] forces on the fruits (world); they also bend the
        stem (each capsule toward F / K_LAT, at most D_MAX, low-passed)"""
        d, m = self.d, self.m
        F = np.zeros((self.n, 3))
        self.fsum = np.zeros((self.n, K, 3))
        try:
            return self._forces(F)
        finally:
            tg = self.fsum / K_LAT
            tn = np.linalg.norm(tg, axis=-1, keepdims=True)
            tg = tg * np.minimum(1.0, D_MAX / np.maximum(tn, 1e-9))
            self.defl += ALPHA * (tg - self.defl)

    def _forces(self, F):
        d, m = self.d, self.m
        nc = d.ncon
        if nc == 0 or not self.on.any():
            return F
        g1, g2 = d.contact.geom1[:nc], d.contact.geom2[:nc]
        hit = np.nonzero(np.isin(g1, self.gid.ravel()) | np.isin(g2, self.gid.ravel()))[0]
        for c in hit:
            a, b = int(g1[c]), int(g2[c])
            cap, sign = (b, 1.0) if b in self.gk else (a, -1.0)
            k, j = self.gk[cap]
            if not self.on[k]:
                continue
            mujoco.mj_contactForce(m, d, int(c), self.cf)
            fr = d.contact.frame[c].reshape(3, 3)
            f = sign * (fr.T @ self.cf[:3])                       # ON the capsule (geom2 gets +, geom1 -)
            fn = float(np.linalg.norm(f))
            self.peak_f = max(self.peak_f, fn)
            if fn > F_CAP:
                f = f * (F_CAP / fn)
            u = self.u[k]
            fp = f - (f @ u) * u
            F[k] += fp * self.lever[k, j]
            self.fsum[k, j] += fp
        return F

    def place(self, stems, abody, rad):
        find_start = (self.k_sub % PLACE_EVERY) == 0
        self.k_sub += 1
        d = self.d
        for k, (s, b) in enumerate(zip(stems, abody)):
            on = s.on and not s.broken
            P = s.pivot
            c = d.xpos[b]
            r = c - P
            L = max(float(np.linalg.norm(r)), 1e-6)
            u = r / L
            s1 = L - rad - GAP_FRUIT
            if find_start:
                self.s0[k] = GAP_PIVOT + 0.034
                for ss in np.arange(0.0, 0.036, 0.002) + GAP_PIVOT:
                    if self._bark(P + u * ss) >= CLEAR:
                        self.s0[k] = ss
                        break
            s0 = self.s0[k]
            on = on and (s1 - s0) > 0.5 * L_CAP
            a_ = s0 + L_CAP / 2
            b_ = max(s1 - L_CAP / 2, a_)
            q = _quat_z_to(u)
            self.u[k], self.on[k] = u, on
            if not on:
                self.defl[k] = 0.0
            for j in range(K):
                cj = a_ + (b_ - a_) * j / (K - 1)
                self.lever[k, j] = min(max(cj / L, 0.0), 1.0)
                mi = self.mid[k, j]
                if on:
                    dj = self.defl[k, j] - (self.defl[k, j] @ u) * u
                    d.mocap_pos[mi] = P + u * cj + dj
                    d.mocap_quat[mi] = q
                else:
                    d.mocap_pos[mi] = PARK + [0.3 * j, 0.3 * k, 0.0]
                    d.mocap_quat[mi] = [1.0, 0.0, 0.0, 0.0]
