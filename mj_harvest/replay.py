#!/usr/bin/env python3
"""MuJoCo validation of the Isaac harvest bench by COMMAND REPLAY (2026-12-24).

Isaac (scripts/play_harvest_robot.py --mj_dump X.jsonl) writes, per tree, the scene (robot state, the staked swaying
trunk, every apple with its stem's sampled springs / break limits, the basket) and, per control step (50 Hz), every
joint target it sent + the walker's velocity command (X_seed<k>.npz). Here the same tree is built in MuJoCo and the
same commands are replayed:

  * arm / hand / waist / left arm: the recorded joint targets, open loop (Isaac's PD gains, read from the record);
  * legs: Unitree's walker runs CLOSED LOOP in MuJoCo (mj_harvest/loco_np.py) on the recorded velocity command;
  * stems: harvest.PendulumStem ported to numpy, applied every physics substep (200 Hz), the reaction into the trunk
    link at the pivot (trunk_collider.pre_apply);
  * trunk: two capsules on spring-damper hinges (ground: k_base, kink: k_kink), gravity compensated, as in Isaac.

Outcome per tree: deposited (the target apple's centre inside the basket at the end, basket.apple_in_basket), stem
break cause / time, robot fell, and how far MuJoCo drifted from Isaac (pelvis, apple).

  ~/miniconda3/envs/mjwarp_harvest/bin/python mj_harvest/replay.py DUMP.jsonl [--jobs 16] [--out results.csv]
"""
from __future__ import annotations

import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")             # one thread per tree process (16 processes in parallel)
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mujoco  # noqa: E402

import loco_np  # noqa: E402
import scene as SC  # noqa: E402

L_TOP = 1.6
WOOD = 600.0
LEGS = set(loco_np.LEGS)


# ---------------------------------------------------------------- quaternion helpers (w, x, y, z), single
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qrot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v


def qnorm(q):
    return q / max(np.linalg.norm(q), 1e-12)


def sway_inertia(r_low, r_top, H):
    m_lo = WOOD * math.pi * r_low ** 2 * H
    m_up = WOOD * math.pi * r_top ** 2 * L_TOP
    i_up = m_up * L_TOP ** 2 / 3.0
    i_all = m_lo * H ** 2 / 3.0 + i_up + m_up * (H ** 2 + H * L_TOP)
    return m_lo, m_up, i_all, i_up


# ---------------------------------------------------------------- the stem (harvest.PendulumStem), numpy
def _load_law():
    import importlib.util
    sp = importlib.util.spec_from_file_location("peduncle_law", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "envs", "mdp", "peduncle_law.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


PLAW = _load_law()


class Stem:
    def __init__(self, d: dict, mass: float, radius: float):
        g = lambda k, dflt=0.0: np.array(d[k], float) if k in d else dflt  # noqa: E731
        self.on = bool(d.get("active", False)) and not bool(d.get("broken", False)) and bool(d.get("pend", True))
        self.pivot0 = g("pivot0")
        self.pivot = g("pivot")
        self.l0, self.t_rest = float(d["l0"]), float(d["t_rest"])
        self.u0, self.stem_b, self.quat0 = g("u0"), g("stem_b"), g("quat0")
        for k in ("k_pull", "k_bend", "k_twist", "c_pull", "c_bend", "c_twist", "f_break", "m_bend_break", "m_twist_break"):
            setattr(self, k, float(d[k]))
        self.mass, self.radius = mass, radius
        # the measured law (envs/mdp/peduncle_law.py) when the dump carries it: --stem_law li2016
        self.s_ratio = float(d["s_ratio"]) if "s_ratio" in d else None
        self.theta_d = float(d.get("theta_d", 90.0))
        self.theta = self.peak_theta = self.theta_break = self.pull_break = 0.0
        self.broken, self.cause, self.t_break = False, 0, None
        self.peak_pull = self.peak_bend = self.peak_twist = 0.0
        self.f_applied = np.zeros(3)
        self.link = None            # "low" / "top"
        self.loc = None             # pivot in the link's rest frame

    def wrench(self, c, q, v, w, t):
        """force, torque ON THE FRUIT (world) at its centre; updates break state"""
        if not self.on or self.broken:
            self.f_applied[:] = 0.0
            return None
        r = c - self.pivot
        dist = max(np.linalg.norm(r), 1e-6)
        u = r / dist
        tension_s = self.k_pull * (dist - self.l0)
        tension = tension_s + self.c_pull * float(v @ u)
        f = -tension * u
        s = qrot(q, self.stem_b)
        tt = -u
        cr = np.cross(s, tt)
        sn = np.linalg.norm(cr)
        ang = math.atan2(sn, float(np.clip(s @ tt, -1, 1)))
        ax = cr / max(sn, 1e-9)
        w_rod = np.cross(r, v) / dist ** 2
        w_rel = w - w_rod
        w_tw = float(w_rel @ tt) * tt
        tau_bend = self.k_bend * ang * ax - self.c_bend * (w_rel - w_tw)
        cr0 = np.cross(self.u0, u)
        q_rod = qnorm(np.concatenate([[max(1.0 + float(self.u0 @ u), 1e-6)], cr0]))
        q_rel = qmul(qconj(q_rod), qmul(q, qconj(self.quat0)))
        if q_rel[0] < 0:
            q_rel = -q_rel
        t0 = -self.u0
        proj = float(q_rel[1:] @ t0)
        twist_angle = 2.0 * math.atan2(proj, q_rel[0])
        tau_twist = -(self.k_twist * twist_angle) * tt - self.c_twist * w_tw
        pull, bend, twist = abs(tension_s), self.k_bend * ang, abs(self.k_twist * twist_angle)
        self.peak_pull, self.peak_bend, self.peak_twist = max(self.peak_pull, pull), max(self.peak_bend, bend), max(self.peak_twist, twist)
        cause = 0
        self.theta = math.degrees(math.atan2(np.linalg.norm(cr0), float(self.u0 @ u)))
        self.peak_theta = max(self.peak_theta, self.theta)
        if self.s_ratio is not None:
            if self.theta > self.theta_d:
                cause = 2
            if tension_s > self.s_ratio * PLAW.fd(min(self.theta, PLAW.THETA_MAX)):
                cause = 1
        else:
            if twist > self.m_twist_break:
                cause = 3
            if bend > self.m_bend_break:
                cause = 2
            if tension_s > self.f_break:          # pull_over_rest False (the bench's stems)
                cause = 1
        if cause:
            self.theta_break, self.pull_break = self.theta, tension_s
            self.broken, self.cause, self.t_break = True, cause, t
            self.f_applied[:] = 0.0
            return None
        cap = 1.2 * self.f_break
        f = f * min(1.0, cap / max(np.linalg.norm(f), 1e-9))
        tau_bend = tau_bend * min(1.0, 1.2 * self.m_bend_break / max(np.linalg.norm(tau_bend), 1e-9))
        tau_twist = tau_twist * min(1.0, 1.2 * self.m_twist_break / max(np.linalg.norm(tau_twist), 1e-9))
        self.f_applied = f
        return f, tau_bend + tau_twist


# ---------------------------------------------------------------- scene
def build_model(sc: dict, rec_gains: dict):
    spec = SC.robot_spec()
    # Isaac's own PD gains / limits / armature per joint (from the record), over scene.py's table
    for j in spec.joints:
        if j.name in rec_gains:
            kp, kd, eff, arm = rec_gains[j.name]
            j.damping = [kd, 0.0, 0.0]
            if arm > 0:
                j.armature = arm
    for a in spec.actuators:
        if a.name in rec_gains:
            kp, kd, eff, arm = rec_gains[a.name]
            a.gainprm[0] = kp
            a.biasprm[1] = -kp
            if eff > 0:
                a.forcerange = [-eff, eff]
    SC.add_world(spec)
    w = spec.worldbody
    org = np.array(sc["origin"])
    # --- trunk (env-local frame = world - origin)
    sw = sc.get("sway")
    base = np.array(sc["trunk_base"] + [0.0])
    H = float(sw["H"]) if sw else float(sc["trunk_kink"])
    sc_r = float(sw["scale"]) if sw else 1.0
    r_low, r_top = float(sw["r_low"]) * sc_r, float(sw["r_top"]) * sc_r
    m_lo, m_up, i_all, i_up = sway_inertia(r_low, r_top, H)
    kb, kk = (sw["k"] if sw else (1e4, 1e4))
    zeta = float(sw["zeta"]) if sw else 0.3
    lean = np.array(sc["trunk_lean"])
    u = np.array([lean[0], lean[1], 1.0])
    u /= np.linalg.norm(u)
    a_k, b_k = math.atan2(-u[1], u[2]), math.asin(float(np.clip(u[0], -1, 1)))
    low = w.add_body(name="trunk_low", pos=base.tolist(), gravcomp=1.0)
    low.mass, low.ipos, low.inertia = m_lo, [0, 0, 0], [m_lo * H * H / 3.0, m_lo * H * H / 3.0, 1e-4]
    low.explicitinertial = True
    for nm, ax in (("j_bx", [1, 0, 0]), ("j_by", [0, 1, 0])):
        j = low.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax)
        j.stiffness = [float(kb), 0.0, 0.0]
        j.damping = [2 * zeta * math.sqrt(float(kb) * i_all), 0.0, 0.0]
    g = low.add_geom(name="trunk_low_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.0, 0, 0, H], size=[r_low, 0, 0])
    g.friction, g.rgba = [0.8, 0.005, 0.0001], [0.45, 0.32, 0.2, 1]
    top = low.add_body(name="trunk_top", pos=[0, 0, H], gravcomp=1.0)
    top.mass, top.ipos, top.inertia = m_up, [0, 0, 0], [i_up, i_up, 1e-4]
    top.explicitinertial = True
    for nm, ax, ref in (("j_kx", [1, 0, 0], a_k), ("j_ky", [0, 1, 0], b_k)):
        j = top.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax)
        j.stiffness = [float(kk), 0.0, 0.0]
        j.springref = ref
        j.damping = [2 * zeta * math.sqrt(float(kk) * i_up), 0.0, 0.0]
    g = top.add_geom(name="trunk_top_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, L_TOP], size=[r_top, 0, 0])
    g.friction, g.rgba = [0.8, 0.005, 0.0001], [0.45, 0.32, 0.2, 1]
    # --- apples (free bodies)
    rad = float(sc["apple_radius"])
    for k, a in enumerate(sc["apples"]):
        b = w.add_body(name=f"apple{k}", pos=(np.array(a["pos"]) - org).tolist(), quat=a["quat"])
        b.add_freejoint(name=f"apple{k}_free")
        gg = b.add_geom(name=f"apple{k}_col", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[rad, 0, 0],
                        mass=float(a.get("mass", 0.15)), rgba=[0.8, 0.1, 0.1, 1] if k == 0 else [0.9, 0.5, 0.1, 1])
        gg.friction = [1.0, 0.005, 0.0001]
        gg.condim = 4
    # --- basket (basket.py: table stand, floor disc, 14 slats + rim ring)
    B = sc["basket"]
    cx, cy = B["center_xy"]
    sx, sy, h = B["stand_size"]
    wood = [0.62, 0.45, 0.25, 1]
    if B["stand_style"] == "table":
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, B["table_top"] / 2], pos=[cx, cy, h - B["table_top"] / 2], rgba=wood)
        for ex, ey in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[B["leg_r"], (h - B["table_top"]) / 2, 0],
                       pos=[cx + ex * (sx / 2 - 0.03), cy + ey * (sy / 2 - 0.03), (h - B["table_top"]) / 2], rgba=wood)
    else:
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, h / 2], pos=[cx, cy, h / 2], rgba=[0.25, 0.25, 0.27, 1])
    outer = B["inner_r"] + B["slat_t"]
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[outer, B["floor_t"] / 2, 0], pos=[cx, cy, h + B["floor_t"] / 2], rgba=wood)
    r_mid = B["inner_r"] + B["slat_t"] / 2
    n = int(B["slat_n"])
    seg = 2 * r_mid * math.sin(math.pi / n) + 0.004
    for k in range(n):
        a = 2 * math.pi * k / n
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[B["slat_t"] / 2, B["slat_w"] / 2, B["depth"] / 2],
                   pos=[cx + r_mid * math.cos(a), cy + r_mid * math.sin(a), B["floor_z"] + B["depth"] / 2],
                   quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)], rgba=wood)
        bb = a + math.pi / n
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[B["slat_t"] / 2, seg / 2, B["ring_h"] / 2],
                   pos=[cx + r_mid * math.cos(bb) * math.cos(math.pi / n), cy + r_mid * math.sin(bb) * math.cos(math.pi / n),
                        B["rim_z"] - B["ring_h"] / 2], quat=[math.cos(bb / 2), 0, 0, math.sin(bb / 2)], rgba=wood)
    spec.add_exclude(bodyname1="world", bodyname2="trunk_low")
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    m = spec.compile()
    return spec, m, dict(H=H, a_k=a_k, b_k=b_k, base=base)


def apple_in_basket(p, rad, B):
    r = math.hypot(p[0] - B["center_xy"][0], p[1] - B["center_xy"][1])
    return r < B["inner_r"] and p[2] > B["floor_z"] and p[2] < B["rim_z"] + 0.5 * rad


# ---------------------------------------------------------------- one tree
def run_tree(row: dict, rec_path: str, video: str | None = None, verbose: bool = False, trace: str | None = None,
             closed: bool = True, walk_closed: bool = True, walk_v=(0.6, 0.5), walk_vmin: float = 0.3) -> dict:
    R = np.load(rec_path, allow_pickle=False)
    names_i = [str(x) for x in R["joint_names"]]
    gains = {n: (float(R["stiffness"][k]), float(R["damping"][k]), float(R["effort"][k]) if R["effort"].size > 1 else 0.0,
                 float(R["armature"][k]) if R["armature"].size > 1 else 0.0) for k, n in enumerate(names_i)}
    sc = row["scene"]
    env_i = int(row["env"])
    org = np.array(sc["origin"])
    spec, m, geo = build_model(sc, gains)
    d = mujoco.MjData(m)
    jn = [m.joint(i).name for i in range(m.njnt)]
    hinge = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and jn[i] in names_i]
    rob_names = [jn[i] for i in hinge]
    qadr = np.array([m.jnt_qposadr[i] for i in hinge])
    vadr = np.array([m.jnt_dofadr[i] for i in hinge])
    act_of = {m.joint(m.actuator_trnid[a, 0]).name: a for a in range(m.nu)}
    acts = np.array([act_of[n] for n in rob_names])
    i_of = np.array([names_i.index(n) for n in rob_names])           # Isaac column of each robot joint here
    leg_mask = np.array([n in LEGS for n in rob_names])
    # initial state: Isaac's robot at the scene dump
    mujoco.mj_resetData(m, d)
    rq = m.jnt_qposadr[m.joint("floating_base_joint").id]
    d.qpos[rq:rq + 3] = np.array(sc["root_pos"]) - org
    d.qpos[rq + 3:rq + 7] = sc["root_quat"]
    jp = np.array(sc["joint_pos"])
    d.qpos[qadr] = jp[i_of]
    for nm, val in (("j_kx", geo["a_k"]), ("j_ky", geo["b_k"])):
        d.qpos[m.jnt_qposadr[m.joint(nm).id]] = val
    d.ctrl[acts] = jp[i_of]
    mujoco.mj_forward(m, d)
    # stems
    rad = float(sc["apple_radius"])
    stems, abody = [], []
    low_id, top_id = m.body("trunk_low").id, m.body("trunk_top").id
    kink_w = geo["H"]
    for k, a in enumerate(sc["apples"]):
        s = Stem(a["stem"], float(a.get("mass", 0.15)), rad)
        s.pivot0 = s.pivot0 - org
        s.pivot = s.pivot - org
        s.link = top_id if s.pivot0[2] > kink_w else low_id
        p_l, q_l = d.xpos[s.link].copy(), d.xquat[s.link].copy()
        s.loc = qrot(qconj(q_l), s.pivot0 - p_l)
        stems.append(s)
        abody.append(m.body(f"apple{k}").id)
    afree = [m.jnt_dofadr[m.joint(f"apple{k}_free").id] for k in range(len(stems))]
    # the record: this env's rows from the scene-dump time on
    t_rec = R["t"]
    t0 = row["events"][0]["t"] if row["events"] else 0.0
    t_scene = min([e["t"] for e in row["events"]] + [t0])
    k0 = int(np.searchsorted(t_rec, t_scene - 1e-6))
    tgt = R["tgt"][:, env_i]
    cmd = R["cmd"][:, env_i]
    root_i = R["root"][:, env_i] - org
    apple_i = R["apple"][:, env_i] - org
    # Isaac's done time: the last event
    t_end = max([e["t"] for e in row["events"]] + [t_scene]) + 2.0
    k1 = min(len(t_rec), int(np.searchsorted(t_rec, t_end)) + 1)
    L = loco_np.UnitreeLocoNP(rob_names, 1)
    nsub = int(round(float(R["dt"]) / m.opt.timestep))
    # weaken events (the target's break limits once held)
    weak = [e for e in row["events"] if e["kind"] == "weaken"]
    fell, max_dp, max_da = False, 0.0, 0.0
    renderer = None
    frames = []
    if video:
        renderer = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.45, -0.15, 0.9]
        cam.distance, cam.azimuth, cam.elevation = 2.5, 41.5, -17     # the Isaac bench videos' view (eye -1.3 -1.7 1.6)
    prev = tgt[max(k0 - 1, 0)]
    # ---- closed-loop arm-pose policy legs (mode "closed"): the v6.5 policy on the same goals
    CL = closed and "arm_names" in R.files
    if CL:
        arm_names = [str(x) for x in R["arm_names"]]
        obs_names = [str(x) for x in R["obs_arm_names"]]
        arm_q_adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in arm_names])
        obs_q_adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in obs_names])
        obs_v_adr = np.array([m.jnt_dofadr[m.joint(n).id] for n in obs_names])
        arm_act = np.array([act_of[n] for n in arm_names])
        arm_isaac_col = np.array([names_i.index(n) for n in arm_names])
        arm_default, obs_default = R["arm_default"].astype(float), R["obs_arm_default"].astype(float)
        clip_lo, clip_hi = R["clip_lo"].astype(float), R["clip_hi"].astype(float)
        vmax, amax = float(R["vmax"]) * float(R["speed"]), float(R["amax"]) * float(R["speed"]) ** 2
        pocket_l = R["pocket"].astype(float)
        belief = bool(int(R["belief_goal"]))
        pol = loco_np.MLP(os.path.join(HERE, "assets/arm_v65.npz"))
        # the USD's right_hand_palm_link = right_wrist_yaw_link + (0.0415, -0.003, 0), same orientation (URDF fixed joint;
        # the MJCF merged it into the wrist)
        palm_b, torso_b, sh_b = m.body("right_wrist_yaw_link").id, m.body("torso_link").id, m.body("right_shoulder_pitch_link").id
        PALM_OFF = np.array([0.0415, -0.003, 0.0])
        q_cmd = tgt[k0][arm_isaac_col].astype(float).copy()
        lim_v = np.zeros(len(arm_names))
        prev_raw = np.zeros(len(arm_names))
        offset = np.zeros(len(arm_names))
        G = None                                                     # the live goal (MuJoCo world)
        ev_sorted = sorted(row["events"], key=lambda e: e["t"])
        ev_i = 0
        state = "start"
        POLICY_STATES = {"approach", "return", "deposit", "back", "roll"}
        n_policy_steps = 0
    # ---- the scripted SYNC close in MuJoCo (play_harvest_robot.py --close_mode sync, no regrasp / push-in)
    HC = CL and "hand_names" in R.files and str(R["close_mode"]) == "sync"
    if HC:
        hand_names = [str(x) for x in R["hand_names"]]
        h_act = np.array([act_of[n] for n in hand_names])
        h_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in hand_names])
        h_isaac_col = np.array([names_i.index(n) for n in hand_names])
        H_OPEN, H_DIR, H_GOAL = R["h_open"].astype(float), R["h_dir"].astype(float), R["h_goal"].astype(float)
        WJ = {n: hand_names.index(f"right_hand_{n}_joint") for n in ("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")}
        PP = {n: R["pocket_pose"][k] for k, n in enumerate(("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"))}
        pad_body = {n: m.body(f"right_hand_{n}_link").id for n in WJ}
        apple_geom = m.geom("apple0_col").id
        HOLD_STATES = {"grasp", "rtwist", "twist", "jtwist", "roll", "detach", "check", "to_home", "waist_dep", "to_dep", "deposit"}
        hp = dict(sync_s=float(R["sync_s"]), over=float(R["sync_over"]), pre=float(R["sync_preload"]), rn=float(R["sync_r_noise"]),
                  tipx=float(R["thumb_tip_extra"]), tip_r=float(R["thumb_tip_small_r"]), touch=float(R["wrap_touch_n"]),
                  stall=float(R["wrap_stall"]), lag=float(R["wrap_max_lag"]), speed=float(R["close_speed"]))
        h_cmd = None
        hold = False
        grasp_seen = 0
        rng = np.random.default_rng((int(row["seed"]), env_i, 99))
        cf6 = np.zeros(6)

    def pad_forces():
        f = {n: 0.0 for n in WJ}
        for c in range(d.ncon):
            con = d.contact[c]
            g1, g2 = con.geom1, con.geom2
            if g1 != apple_geom and g2 != apple_geom:
                continue
            other = m.geom_bodyid[g2 if g1 == apple_geom else g1]
            for n, b in pad_body.items():
                if other == b:
                    mujoco.mj_contactForce(m, d, c, cf6)
                    f[n] += abs(cf6[0])
        return f

    def frame(b):
        return d.xpos[b].copy(), d.xquat[b].copy()

    def yaw_of(q):
        return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    walk_ev = [dict(e) for e in row["events"] if e["kind"] == "walk"]
    WK = None
    wall = time.time()
    TR = dict(t=[], apple_mj=[], apple_is=[], q_mj=[], q_is=[], root_mj=[], root_is=[], palm_mj=[], contacts=[])
    q_is_all = R["q"][:, env_i]
    palm_id = m.body("right_wrist_yaw_link").id
    hand_bodies = {m.body(i).id for i in range(m.nbody) if m.body(i).name.startswith("right_hand")}
    for k in range(k0, k1):
        t = float(t_rec[k])
        for e in list(weak):
            if e["t"] <= t:
                stems[0].f_break, stems[0].m_bend_break = float(e["f_break"]), float(e["m_bend_break"])
                weak.remove(e)
        body_t = prev[i_of]
        q = d.qpos[qadr][None]
        dq = d.qvel[vadr][None]
        L.cmd[0, :3] = cmd[k]
        if CL and walk_closed:
            # Isaac's walk controller (S_WALK) closed loop on the MuJoCo base: the same goal (dx, dy) in the pelvis frame
            for e in walk_ev:
                if not e.get("_used") and e["t"] <= t + 1e-6:
                    e["_used"] = True
                    yaw0 = yaw_of(d.qpos[rq + 3:rq + 7])
                    c_, s_ = math.cos(yaw0), math.sin(yaw0)
                    WK = dict(goal=d.qpos[rq:rq + 2] + np.array([c_ * e["dx"] - s_ * e["dy"], s_ * e["dx"] + c_ * e["dy"]]),
                              v=np.zeros(2), t_in=None, done=False, t0=t)
            if state == "walk" and WK is not None and not WK["done"]:
                yaw = yaw_of(d.qpos[rq + 3:rq + 7])
                e_w = WK["goal"] - d.qpos[rq:rq + 2]
                e2 = np.array([math.cos(yaw) * e_w[0] + math.sin(yaw) * e_w[1], -math.sin(yaw) * e_w[0] + math.cos(yaw) * e_w[1]])
                en = float(np.linalg.norm(e2))
                vd = e2 * 1.5
                if np.linalg.norm(vd) < walk_vmin:
                    vd = e2 / max(en, 1e-6) * walk_vmin
                vd = np.clip(vd, -np.array(walk_v), np.array(walk_v))
                spd = float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.joint("floating_base_joint").id]:][:2]))
                if en <= 0.06:
                    vd = np.zeros(2)
                    WK["t_in"] = WK["t_in"] if WK["t_in"] is not None else t
                else:
                    WK["t_in"] = None
                acc = 1.0 * float(R["dt"])
                WK["v"] = WK["v"] + np.clip(vd - WK["v"], -acc, acc)
                if (WK["t_in"] is not None and t - WK["t_in"] > 0.5 and spd < 0.05) or t - WK["t0"] > 6.0:
                    WK["done"] = True
                    WK["v"] = np.zeros(2)
                L.cmd[0, :3] = [WK["v"][0], WK["v"][1], 0.0]
            else:
                L.cmd[0, :3] = 0.0
        lt = L.step(d.qpos[rq + 3:rq + 7][None], d.qvel[m.jnt_dofadr[m.joint("floating_base_joint").id] + 3:][None, :3],
                    q, dq, body_t[None])
        ctrl = tgt[k][i_of].copy()
        ctrl[leg_mask] = lt[0][[loco_np.LEGS.index(n) for n in np.array(rob_names)[leg_mask]]]
        d.ctrl[acts] = ctrl
        if CL:
            # Isaac's events up to now: state changes and goals
            while ev_i < len(ev_sorted) and ev_sorted[ev_i]["t"] <= t + 1e-6:
                e = ev_sorted[ev_i]
                ev_i += 1
                if e["kind"] == "state":
                    was_policy = state in POLICY_STATES
                    state = e["name"]
                    if state in POLICY_STATES and not was_policy:
                        lim_v[:] = 0.0
                    if was_policy and state not in POLICY_STATES:
                        offset = q_cmd - tgt[k][arm_isaac_col]           # keep the policy's correction in the script
                elif e["kind"] == "goal":
                    tp_m, tq_m = frame(torso_b)
                    nm = e["name"]
                    tgt_is, nrm, fin = np.array(e["target"]), np.array(e["normal"]), np.array(e["finger"])
                    if (nm.startswith("staging") and not nm.startswith("staging back")) or nm.startswith("apple"):
                        tg = (tgt_is - org) + (d.xpos[abody[0]] - (np.array(e["apple"]) - org))   # moves with the apple
                    elif nm.startswith("basket"):
                        tg = tgt_is - org
                    else:                                              # torso-relative (the way back)
                        tp_i, tq_i = np.array(e["torso_pos"]) - org, np.array(e["torso_quat"])
                        rel = qrot(qconj(tq_i), tgt_is - org - tp_i)
                        tg = tp_m + qrot(tq_m, rel)
                        nrm = qrot(tq_m, qrot(qconj(tq_i), nrm))
                        fin = qrot(tq_m, qrot(qconj(tq_i), fin))
                    G = dict(target=tg, normal=nrm, finger=fin, fon=float(bool(e["finger_on"])), p0=tp_m.copy())
            if state in POLICY_STATES and G is not None:
                n_policy_steps += 1
                pp, pq = frame(palm_b)
                pocket = pp + qrot(pq, PALM_OFF + pocket_l)
                tp_m, tq_m = frame(torso_b)
                shp = d.xpos[sh_b]
                gt = G["target"] + ((tp_m - G["p0"]) if belief else 0.0)
                o = np.concatenate([d.qpos[obs_q_adr] - obs_default, d.qvel[obs_v_adr],
                                    qrot(qconj(tq_m), gt - pocket), qrot(qconj(tq_m), gt - shp),
                                    qrot(qconj(pq), G["normal"]), qrot(qconj(pq), G["finger"]) * G["fon"], [G["fon"]], prev_raw])
                raw = pol(o[None])[0].astype(float)
                desired = np.clip(raw * 0.5 + arm_default, clip_lo, clip_hi)
                dtc = float(R["dt"])
                v = np.clip((desired - q_cmd) / dtc, -vmax, vmax)
                err = np.abs(desired - q_cmd)
                v_stop = -0.5 * amax * dtc + np.sqrt((0.5 * amax * dtc) ** 2 + 2.0 * amax * err)
                v = np.maximum(np.minimum(v, v_stop), -v_stop)
                v = np.clip(v, lim_v - amax * dtc, lim_v + amax * dtc)
                q_cmd = q_cmd + v * dtc
                lim_v = v
                prev_raw = raw
            else:
                q_cmd = tgt[k][arm_isaac_col] + offset
            d.ctrl[arm_act] = q_cmd
        if HC:
            if state == "grasp" and not hold:
                hold = True
                grasp_seen += 1
                h_cmd = tgt[k][h_isaac_col].astype(float).copy()          # the cup
                r_hat = rad + rng.uniform(-hp["rn"], hp["rn"])
                q1 = h_cmd.copy()
                x = (r_hat - 0.040) * 1000.0
                for n, (a2, a1, a0) in PP.items():
                    q1[WJ[n]] = a2 * x * x + a1 * x + a0 + hp["over"] * H_DIR[WJ[n]]
                tip_x = hp["tipx"] if (hp["tip_r"] <= 0 or r_hat < hp["tip_r"]) else 0.0
                q1[WJ["thumb_2"]] += tip_x * H_DIR[WJ["thumb_2"]]
                sync_q0, sync_q1 = h_cmd.copy(), q1
                sync_t, jd, qt = 0.0, {n: False for n in WJ}, {n: 0.0 for n in WJ}
            if hold and state not in HOLD_STATES:
                hold = False
            if hold:
                dtc = float(R["dt"])
                stp = hp["speed"] * dtc
                qh = d.qpos[h_qadr]
                pads = pad_forces()
                h_new = h_cmd.copy()
                sync_t += dtc
                s_ = min(sync_t / hp["sync_s"], 1.0)
                s_ = s_ * s_ * (3.0 - 2.0 * s_)
                in_traj = sync_t < hp["sync_s"]
                for n, kk in WJ.items():
                    if in_traj:
                        h_new[kk] = sync_q0[kk] + (sync_q1[kk] - sync_q0[kk]) * s_
                    else:
                        touch = pads[n] >= hp["touch"]
                        stall = (h_cmd[kk] - qh[kk]) * H_DIR[kk] > hp["stall"]
                        end = (h_cmd[kk] - H_GOAL[kk]) * H_DIR[kk] >= 0
                        if not jd[n] and (touch or stall or end):
                            jd[n], qt[n] = True, float(qh[kk])
                        if not jd[n]:
                            h_new[kk] = h_cmd[kk] + stp * H_DIR[kk]
                if all(jd.values()):                                   # every finger on: touch angle + preload
                    for n, kk in WJ.items():
                        tg = qt[n] + (hp["pre"] + (tip_x if n == "thumb_2" else 0.0)) * H_DIR[kk]
                        h_new[kk] = h_cmd[kk] + float(np.clip(tg - h_cmd[kk], -stp, stp))
                lo_q, hi_q = np.minimum(H_OPEN, H_GOAL + H_DIR * 1.4), np.maximum(H_OPEN, H_GOAL + H_DIR * 1.4)   # --squeeze 1.4
                h_new = np.minimum(np.maximum(h_new, lo_q), hi_q)
                for n, kk in WJ.items():                               # compliance cap from the encoders
                    cap = hp["lag"] + (tip_x if n == "thumb_2" else 0.0)
                    if (h_new[kk] - qh[kk]) * H_DIR[kk] > cap:
                        h_new[kk] = qh[kk] + H_DIR[kk] * cap
                h_cmd = h_new
                d.ctrl[h_act] = h_cmd
        prev = tgt[k]
        for _ in range(nsub):
            d.xfrc_applied[:] = 0.0
            for s, b, fa in zip(stems, abody, afree):
                if not s.on or s.broken:
                    continue
                p_n, q_n = d.xpos[s.link], d.xquat[s.link]
                s.pivot = p_n + qrot(q_n, s.loc)
                c, qq = d.xpos[b].copy(), d.xquat[b].copy()
                v = d.qvel[fa:fa + 3].copy()
                wl = d.qvel[fa + 3:fa + 6].copy()                    # body frame angular velocity
                wv = qrot(qq, wl)
                out = s.wrench(c, qq, v, wv, t)
                if out is None:
                    continue
                f, tau = out
                d.xfrc_applied[b, :3] += f
                d.xfrc_applied[b, 3:] += tau
                # reaction into the trunk link at the pivot
                d.xfrc_applied[s.link, :3] += -f
                d.xfrc_applied[s.link, 3:] += np.cross(s.pivot - d.xipos[s.link], -f)
            mujoco.mj_step(m, d)
        pz = d.qpos[rq + 2]
        if pz < 0.55:
            fell = True
        max_dp = max(max_dp, float(np.linalg.norm(d.qpos[rq:rq + 2] - root_i[k, :2])))
        max_da = max(max_da, float(np.linalg.norm(d.xpos[abody[0]] - apple_i[k])))
        if trace is not None:
            nc = sum(1 for c in range(d.ncon) if (m.geom_bodyid[d.contact[c].geom1] == abody[0] and m.geom_bodyid[d.contact[c].geom2] in hand_bodies)
                     or (m.geom_bodyid[d.contact[c].geom2] == abody[0] and m.geom_bodyid[d.contact[c].geom1] in hand_bodies))
            TR["t"].append(t); TR["apple_mj"].append(d.xpos[abody[0]].copy()); TR["apple_is"].append(apple_i[k])
            TR["q_mj"].append(d.qpos[qadr].copy()); TR["q_is"].append(q_is_all[k][i_of]); TR["root_mj"].append(d.qpos[rq:rq + 3].copy())
            TR["root_is"].append(root_i[k]); TR["palm_mj"].append(d.xpos[palm_id] + qrot(d.xquat[palm_id], np.array([0.0415, -0.003, 0.0]) + (pocket_l if CL else np.zeros(3)))); TR["contacts"].append(nc)
            TR.setdefault("state", []).append(state if CL else "")
        if renderer is not None and (k - k0) % 2 == 0:
            cam.lookat[:] = 0.9 * cam.lookat + 0.1 * (d.qpos[rq:rq + 3] + np.array([0.25, -0.15, 0.15]))
            renderer.update_scene(d, cam)
            scn = renderer.scene
            for s_, b_ in zip(stems, abody):                          # the peduncles (attached stems)
                if s_.on and not s_.broken and scn.ngeom < scn.maxgeom:
                    a_ = d.xpos[b_] + qrot(d.xquat[b_], s_.stem_b) * rad
                    g_ = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g_, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                                        np.array([0.35, 0.25, 0.1, 1.0], np.float32))
                    mujoco.mjv_connector(g_, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0025, a_, s_.pivot)
                    scn.ngeom += 1
            frames.append(renderer.render().copy())
        if fell:
            break
    pa = d.xpos[abody[0]].copy()
    inb = apple_in_basket(pa, rad, sc["basket"])
    res = dict(seed=row["seed"], env=env_i, isaac_deposited=int(row["deposited"]), isaac_outcome=row["outcome"][:60],
               mj_deposited=int(inb and stems[0].broken), mj_stem_broken=int(stems[0].broken), mj_break_cause=stems[0].cause,
               mj_break_t=stems[0].t_break, mj_peak_pull=round(stems[0].peak_pull, 2), mj_peak_twist=round(stems[0].peak_twist, 3),
               mj_fell=int(fell), mj_apple_end=np.round(pa, 3).tolist(), max_pelvis_dev_cm=round(100 * max_dp, 1),
               max_apple_dev_cm=round(100 * max_da, 1), steps=k1 - k0, wall_s=round(time.time() - wall, 1),
               neighbours_broken=int(sum(s.broken for s in stems[1:])), mode=("closed+hand" if HC else "closed") if CL else "open")
    if trace is not None:
        np.savez(trace, names=np.array(rob_names), **{k: np.array(v) for k, v in TR.items()})
    if video and frames:
        import imageio.v3 as iio  # noqa: F401
        iio.imwrite(video, np.stack(frames), fps=25)
    return res


def _job(a):
    row, rec, video, trace, closed = a
    try:
        return run_tree(row, rec, video, trace=trace, closed=closed)
    except Exception as ex:  # noqa: BLE001
        import traceback
        return dict(seed=row["seed"], env=row["env"], error=f"{ex!r}", tb=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", type=int, nargs=2, default=None, metavar=("SEED", "ENV"))
    ap.add_argument("--video", default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.dump)]
    if a.only:
        rows = [r for r in rows if r["seed"] == a.only[0] and r["env"] == a.only[1]]
    base = os.path.splitext(a.dump)[0]
    jobs = [(r, f"{base}_seed{r['seed']}.npz", a.video, (f"{base}_trace_s{r['seed']}e{r['env']}.npz" if a.trace else None), a.mode == "closed") for r in rows]
    if a.jobs > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            res = pool.map(_job, jobs)
    else:
        res = [_job(j) for j in jobs]
    ok = [r for r in res if "error" not in r]
    for r in res:
        if "error" in r:
            print("ERROR", r["seed"], r["env"], r["error"], r.get("tb", ""))
    if ok:
        n = len(ok)
        di = sum(r["isaac_deposited"] for r in ok)
        dm = sum(r["mj_deposited"] for r in ok)
        both = sum(r["isaac_deposited"] and r["mj_deposited"] for r in ok)
        print(f"{n} trees: Isaac deposited {di}, MuJoCo replay deposited {dm} (both {both}); MuJoCo falls "
              f"{sum(r['mj_fell'] for r in ok)}; stem broke {sum(r['mj_stem_broken'] for r in ok)}")
        out = a.out or base + "_mj.csv"
        with open(out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(ok[0].keys()))
            wr.writeheader()
            wr.writerows(ok)
        print("->", out)


if __name__ == "__main__":
    main()
