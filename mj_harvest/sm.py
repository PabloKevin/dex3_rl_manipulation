#!/usr/bin/env python3
"""INDEPENDENT MuJoCo run of the harvest system (2026-12-26): the full state machine runs IN MuJoCo.

Unlike replay.py (which follows Isaac's timeline of states), every transition here is decided from the MuJoCo state:
leg arrivals, the close, the twist, the pull, the held check, the drift / station keeping, the deposit and the
release. What comes from Isaac's dump (play_harvest_robot.py --mj_dump) is only what does not depend on physics:

  * the tree (trunk, sway springs, apples, stems with their sampled limits), the basket, the robot's start state;
  * the PLANNING decisions taken from the camera view at the tree's start: the aim (waist yaw + approach direction,
    as offsets from the perceived apple in the torso frame), the perceived-apple bias, the walk-in step (dx, dy),
    and whether the apple was skipped as out of reach.

Run in MuJoCo, closed loop: Unitree's walker (numpy), the v6.5 arm-pose policy legs (staging -> apple, back,
basket), the SYNC finger close (touch from MuJoCo contact forces), the ROBOT's twist plan (scripts/robot_moves_server.py,
the robot python), the pull along the arm's own MuJoCo approach path backwards, IMU heading hold, leg odometry, the
deposit waist on the odometry-believed basket, outside-camera station keeping with the arm tucked (bias 1.5 cm, noise
1 cm), the arm-close rule (no walker command while the arm is out), the leg brake, the carry speed x0.5, the
palm-down deposit + release, one retry on the tree. Not ported: the joint-angle fit / regrasp, the push-in, the
grip model.

  ~/miniconda3/envs/mjwarp_harvest/bin/python mj_harvest/sm.py DUMP.jsonl --jobs 8 --out results.csv
"""
from __future__ import annotations

import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import mujoco  # noqa: E402

import loco_np  # noqa: E402
from replay import LEGS, Stem, apple_in_basket, build_model, qconj, qmul, qrot  # noqa: E402
import peduncle as PEDM  # noqa: E402

HC = json.load(open(os.path.join(REPO, "sim2real", "harvest_config.json")))
HOME_Q = np.array(HC["home_q"], float)
READY_Q = np.array([-0.15, -0.15, -0.15, 0.5, 0.0, 0.0, 0.0])
VIA_Q = np.array(HC["home_ready_via"], float)
DEP_Q = np.array(HC["deposit_start_q"], float)
BASKET = HC["basket"]
CAM_A = np.array([[0.006540266461485991, 0.7488958507804779, 0.662655438065965],       # CAMERA_D435I (torso_link -> camera)
                  [-0.9999219788636268, -0.002154753281066041, 0.012304195371741364],
                  [-0.010642419840478354, 0.6626842096519896, -0.7488233284145578]])
CAM_T = np.array([0.045963094943757415, 0.032092549991621463, 0.42729155279866415])
OCCLUDERS = [('right_elbow_link', 0.045), ('right_wrist_roll_link', 0.04), ('right_wrist_yaw_link', 0.04), ('right_hand_palm_link', 0.045)]
FINGERTIPS = [('right_hand_index_1_link', (0.048, 0.0, 0.0)), ('right_hand_middle_1_link', (0.048, 0.0, 0.0)), ('right_hand_thumb_2_link', (0.0, 0.045, 0.0))]
STAGE_ADV_D, STAGE_ADV_DEG, STAGE_ADV_S = 0.05, 30.0, 2.4
WAYPOINT_TIMEOUT = 5.0
GRASP_MAX_ERR = 0.05
LEAVE = 0.06
WAIST_SPEED = math.radians(30.0)
PALM_OFF = np.array([0.0415, -0.003, 0.0])
UP = np.array([0.0, 0.0, 1.0])
DEX3 = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def move_time(q0, q1, vmax, t_min=0.5):
    D = float(np.abs(np.asarray(q1) - np.asarray(q0)).max())
    return max(t_min, 1.875 * D / vmax, math.sqrt(5.774 * D / 8.0))


def yaw_of(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def rotz(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


class RobotMoves:
    """the robot's own scripted-move code (twist plan, joint-path timing), as in the Isaac bench"""
    PY = os.path.expanduser("~/miniconda3/envs/g1_dex3_sim2real/bin/python")

    def __init__(self):
        self.p = subprocess.Popen([self.PY, os.path.join(REPO, "scripts", "robot_moves_server.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        hello = json.loads(self.p.stdout.readline())
        assert hello.get("ready"), hello
        self.dt = float(hello["dt"])

    def ask(self, **m):
        self.p.stdin.write(json.dumps(m) + "\n")
        out = json.loads(self.p.stdout.readline())
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def plan_from_dump(row):
    """the physics-free decisions Isaac took at the tree's start (see the module doc)"""
    ev = sorted(row["events"], key=lambda e: e["t"])
    P = dict(skip=True, w_aim=float(row["scene"].get("waist_yaw", 0.0)), walk=None)
    st_goal = next((e for e in ev if e["kind"] == "goal" and e["name"].startswith("staging") and not e["name"].startswith("staging back")), None)
    ap_goal = next((e for e in ev if e["kind"] == "goal" and e["name"].startswith("apple")), None)
    if st_goal is None:
        return P
    if ap_goal is None:                                     # Isaac's run ended before the apple goal (knocked off): it is aim itself
        ap_goal = dict(st_goal, target=st_goal["aim"])
    tq = np.array(st_goal["torso_quat"])
    aim = np.array(st_goal["aim"])
    P.update(skip=False,
             stage_off=qrot(qconj(tq), np.array(st_goal["target"]) - aim),
             apple_off=qrot(qconj(np.array(ap_goal["torso_quat"])), np.array(ap_goal["target"]) - np.array(ap_goal["aim"])),
             n_torso=qrot(qconj(tq), np.array(st_goal["normal"])),
             bias=aim - np.array(st_goal["apple"]),
             stage_adv=bool(st_goal["adv"]))
    P["w_aim"] = float(st_goal["waist"])                    # the aim map's waist yaw (set at the plan, logged in the goal)
    wk = [e for e in ev if e["kind"] == "walk" and e["t"] <= st_goal["t"] + 1e-6]
    if wk:
        P["walk"] = (float(wk[0]["dx"]), float(wk[0]["dy"]))
    wkn = [e for e in ev if e["kind"] == "weaken"]
    P["weaken"] = (float(wkn[0]["f_break"]), float(wkn[0]["m_bend_break"])) if wkn else None
    return P


SOIL_DROP = 0.01                                            # m, (video) soil strips under the grass strips
ORCH_EXPORT = os.path.join(REPO, "envs/EnvCommercialAppleTrees/out/isaac/orchard_export.npz")


def add_orchard(spec, sc, slot="end"):
    """the NOVA orchard as VISUAL scenery (no contacts), placed like play_harvest_robot.place_orchard: row 2 through
    the bench tree's trunk, the bench tree one spacing past the row's first tree ("end"), the terrain at the robot's
    feet at the floor's height"""
    z_ = np.load(ORCH_EXPORT)
    org = np.array(sc["origin"])
    tr = np.array(sc["trunk_base"], float)
    row_x = 0.00925
    gap_y = -0.5 if slot == "gap" else -2.15 - 1.1
    off = np.array([tr[0] - row_x, tr[1] - gap_y])
    rb = (np.array(sc["root_pos"])[:2] - org[:2]) - off
    o, res, H = z_["terrain_origin"], float(z_["terrain_res"]), z_["terrain_h"]
    ix = int(np.clip(round((rb[0] - o[0]) / res), 0, H.shape[0] - 1))
    iy = int(np.clip(round((rb[1] - o[1]) / res), 0, H.shape[1] - 1))
    zz = -float(H[ix, iy])
    body = spec.worldbody.add_body(name="orchard", pos=[float(off[0]), float(off[1]), zz])
    V, F = z_["vis_verts"], z_["vis_faces"]
    n_ok = 0
    for i in range(len(z_["vis_vadr"])):
        va, vn, fa, fn = int(z_["vis_vadr"][i]), int(z_["vis_vnum"][i]), int(z_["vis_fadr"][i]), int(z_["vis_fnum"][i])
        if vn < 4 or fn < 4:
            continue
        me = spec.add_mesh(name=f"orch_m{i}")
        vv = V[va:va + vn].astype(float).copy()
        if int(z_["vis_kind"][i]) == 4:
            vv[:, 2] -= SOIL_DROP                           # the soil strips lie exactly under the grass strips: z-fighting
        me.uservert = vv.reshape(-1).tolist()
        me.userface = F[fa:fa + fn].astype(int).reshape(-1).tolist()
        me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = body.add_geom(name=f"orch_g{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"orch_m{i}")
        g.contype, g.conaffinity, g.group = 0, 0, 1
        g.rgba = z_["vis_rgba"][i].astype(float).tolist()
        g.mass = 0.0
        n_ok += 1
    for tx in spec.textures:                                # the scene's own skybox (MuJoCo draws the first one): a day sky
        if tx.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tx.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
            tx.rgb1, tx.rgb2 = [0.62, 0.78, 0.95], [0.95, 0.97, 1.0]
    for gg in spec.geoms:                                   # the bench floor: not drawn (group 3; its material's
        if gg.type == mujoco.mjtGeom.mjGEOM_PLANE:          # reflection pass flickered even when transparent)
            gg.rgba = [0.0, 0.0, 0.0, 0.0]
            gg.group = 3
            gg.material = ""
    # softer light: the headlight (0.6 diffuse, 0.9 specular) + two directional lights saturated the grass to yellow
    spec.visual.headlight.diffuse = [0.30, 0.30, 0.30]
    spec.visual.headlight.ambient = [0.30, 0.30, 0.30]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    for k, lt in enumerate(spec.lights):
        lt.diffuse = [0.45, 0.45, 0.42] if k == 0 else [0.20, 0.20, 0.20]
        lt.specular = [0.1, 0.1, 0.1]
        lt.castshadow = k == 0
    spec.visual.quality.shadowsize = 8192
    return n_ok


def run_tree(row, rec_path, cfg, video=None, verbose=False):
    R = np.load(rec_path, allow_pickle=False)
    names_i = [str(x) for x in R["joint_names"]]
    gains = {n: (float(R["stiffness"][k]), float(R["damping"][k]), float(R["effort"][k]) if R["effort"].size > 1 else 0.0,
                 float(R["armature"][k]) if R["armature"].size > 1 else 0.0) for k, n in enumerate(names_i)}
    sc = row["scene"]
    env_i = int(row["env"])
    org = np.array(sc["origin"])
    spec, m, geo = build_model(sc, gains)
    PED = bool(getattr(cfg, "ped_collide", 0))
    if PED:
        PEDM.add_to_spec(spec, len(sc["apples"]))
    if getattr(cfg, "orchard", 0) and video:
        n_orch = add_orchard(spec, sc)
        if verbose:
            print(f"  orchard: {n_orch} visual meshes", flush=True)
    if cfg.fixed_base:      # a really fixed base (Isaac's fix_root_link): no floating joint. Writing the pelvis back after each step gave 0/240
        spec.delete(next(j for j in spec.joints if j.name == "floating_base_joint"))
        pel = next(b for b in spec.bodies if b.name == "pelvis")
        pel.pos, pel.quat = (np.array(sc["root_pos"]) - org).tolist(), list(sc["root_quat"])
    if PED or cfg.fixed_base or (getattr(cfg, "orchard", 0) and video):
        m = spec.compile()
    d = mujoco.MjData(m)
    jn = [m.joint(i).name for i in range(m.njnt)]
    hinge = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and jn[i] in names_i]
    rob = [jn[i] for i in hinge]
    qadr = np.array([m.jnt_qposadr[i] for i in hinge])
    vadr = np.array([m.jnt_dofadr[i] for i in hinge])
    act_of = {m.joint(m.actuator_trnid[a, 0]).name: a for a in range(m.nu)}
    acts = np.array([act_of[n] for n in rob])
    i_of = np.array([names_i.index(n) for n in rob])
    leg_mask = np.array([n in LEGS for n in rob])
    leg_pick = [loco_np.LEGS.index(n) for n in np.array(rob)[leg_mask]]
    mujoco.mj_resetData(m, d)
    root_q = np.concatenate([np.array(sc["root_pos"]) - org, sc["root_quat"]]).astype(float)      # pelvis pose and velocity: the state's
    root_v = np.zeros(6)                                                                          # own (views), constants if fixed
    if not cfg.fixed_base:
        rq = m.jnt_qposadr[m.joint("floating_base_joint").id]
        rv = m.jnt_dofadr[m.joint("floating_base_joint").id]
        d.qpos[rq:rq + 7] = root_q
        root_q, root_v = d.qpos[rq:rq + 7], d.qvel[rv:rv + 6]
    jp = np.array(sc["joint_pos"])
    d.qpos[qadr] = jp[i_of]
    for nm, val in (("j_kx", geo["a_k"]), ("j_ky", geo["b_k"])):
        d.qpos[m.jnt_qposadr[m.joint(nm).id]] = val
    tgt = jp[i_of].copy()                                   # every hinge's target (rob order)
    d.ctrl[acts] = tgt
    mujoco.mj_forward(m, d)
    # stems
    rad = float(sc["apple_radius"])
    stems, abody = [], []
    low_id, top_id = m.body("trunk_low").id, m.body("trunk_top").id
    for k, a in enumerate(sc["apples"]):
        s = Stem(a["stem"], float(a.get("mass", 0.15)), rad)
        s.pivot0 = s.pivot0 - org
        s.pivot = s.pivot - org
        s.link = top_id if s.pivot0[2] > geo["H"] else low_id
        s.loc = qrot(qconj(d.xquat[s.link].copy()), s.pivot0 - d.xpos[s.link].copy())
        stems.append(s)
        abody.append(m.body(f"apple{k}").id)
    afree = [m.jnt_dofadr[m.joint(f"apple{k}_free").id] for k in range(len(stems))]
    ped = None
    if PED:
        tg = [(m.geom(n_).id, float(m.geom_size[m.geom(n_).id][0])) for n_ in ("trunk_low_col", "trunk_top_col")]
        ped = PEDM.Peduncles(m, d, len(stems), int(m.body_rootid[m.body("pelvis").id]), tg)
    # arm / hand / waist
    arm_names = [str(x) for x in R["arm_names"]]
    obs_names = [str(x) for x in R["obs_arm_names"]]
    arm_r = np.array([rob.index(n) for n in arm_names])
    obs_q_adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in obs_names])
    obs_v_adr = np.array([m.jnt_dofadr[m.joint(n).id] for n in obs_names])
    arm_default, obs_default = R["arm_default"].astype(float), R["obs_arm_default"].astype(float)
    clip_lo, clip_hi = R["clip_lo"].astype(float), R["clip_hi"].astype(float)
    dt = float(R["dt"])
    VMAX, AMAX = float(R["vmax"]) * float(R["speed"]), float(R["amax"]) * float(R["speed"]) ** 2
    pocket_l = R["pocket"].astype(float)
    pol = loco_np.MLP(os.path.join(HERE, "assets/arm_v65.npz"))
    palm_b, torso_b, sh_b = m.body("right_wrist_yaw_link").id, m.body("torso_link").id, m.body("right_shoulder_pitch_link").id
    hand_names = [str(x) for x in R["hand_names"]]
    hand_r = np.array([rob.index(n) for n in hand_names])
    h_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in hand_names])
    H_OPEN, H_DIR, H_GOAL, H_CUP = R["h_open"].astype(float), R["h_dir"].astype(float), R["h_goal"].astype(float), R["h_cup"].astype(float)
    WJ = {n: hand_names.index(f"right_hand_{n}_joint") for n in ("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")}
    PP = {n: R["pocket_pose"][k] for k, n in enumerate(("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"))}
    pad_body = {n: m.body(f"right_hand_{n}_link").id for n in WJ}
    apple_geom = m.geom("apple0_col").id
    occl = [(m.body(n_).id, r_) for n_, r_ in OCCLUDERS if n_ != "right_hand_palm_link"]     # the palm is welded here
    tips = [(m.body(n_).id, np.array(o_)) for n_, o_ in FINGERTIPS]
    hp = dict(sync_s=float(R["sync_s"]), over=float(R["sync_over"]), pre=float(R["sync_preload"]), rn=float(R["sync_r_noise"]),
              tipx=float(R["thumb_tip_extra"]), tip_r=float(R["thumb_tip_small_r"]), touch=float(R["wrap_touch_n"]),
              stall=float(R["wrap_stall"]), lag=float(R["wrap_max_lag"]), speed=float(R["close_speed"]))
    wr = rob.index("waist_yaw_joint")
    foot_b = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
    B = np.array(sc["basket_local"], float)                 # the basket point (MuJoCo world = Isaac env-local)
    rng = np.random.default_rng((int(row["seed"]), env_i, 2026))
    L = loco_np.UnitreeLocoNP(rob, 1)
    nsub = int(round(dt / m.opt.timestep))
    PL = plan_from_dump(row)
    cf6 = np.zeros(6)

    # ---------------------------------------------------------------- sensing helpers
    def frame(b):
        return d.xpos[b].copy(), d.xquat[b].copy()

    def pocket_now():
        pp, pq = frame(palm_b)
        return pp + qrot(pq, PALM_OFF + pocket_l), qrot(pq, np.array([0.0, 1.0, 0.0])), pq

    def apple_pos():
        return d.xpos[abody[0]].copy()

    def fruit_to_pocket():
        return float(np.linalg.norm(apple_pos() - pocket_now()[0]))

    # ---- --robot_info: only what the robot has (camera sightings, encoders, IMU, leg odometry, pads)
    RI = bool(cfg.robot_info)

    def odo_err3():
        return np.append(root_xy() - C["odo_xy"], 0.0) if not cfg.fixed_base else np.zeros(3)

    def shift(p0, e0, odo):
        """how far a remembered point moved in the WORLD: with the torso, or with the odometry's error only"""
        return (odo_err3() - e0) if odo else frame(torso_b)[0] - p0

    def cam_sees(a):
        """the head camera sees this point: in the view, not behind the arm / hand (as the Isaac bench)"""
        tp, tq = frame(torso_b)
        cp = tp + qrot(tq, CAM_T)
        x, y, z = CAM_A.T @ qrot(qconj(tq), a - cp)
        if not 0.25 <= z <= 1.2:
            return False
        u, v, rp = 215.8 + 303.1 * x / z, 123.3 - 303.0 * y / z, 303.1 * 0.04 / z + 5.0
        if u - rp < 0 or u + rp > 424 or v - rp < 0 or v + rp > 240:
            return False
        pts = [(d.xpos[b], r) for b, r in occl] + [(d.xpos[palm_b] + qrot(d.xquat[palm_b], PALM_OFF), 0.045)] + [(d.xpos[b] + qrot(d.xquat[b], o), 0.015) for b, o in tips]
        dv = a - cp
        Ln = np.linalg.norm(dv)
        for p, r in pts:
            s_ = (p - cp) @ dv / Ln
            if 0 < s_ < Ln - 0.02 and np.linalg.norm(p - cp - s_ * dv / Ln) - r < 0.02:
                return False
        return True

    def take_sight(force=False):
        ok = stems[0].on and not stems[0].broken and cam_sees(apple_pos())
        if ok or force:
            C["sight"] = (apple_pos() + PL["bias"], frame(torso_b)[0], odo_err3())
        return ok

    def sight_now():
        a, p0, e0 = C["sight"]
        return a + shift(p0, e0, cfg.reach_odom)

    def held_update():
        qh = d.qpos[h_qadr]
        k = list(WJ.values())
        lag = float(np.clip((C["h_cmd"] - qh)[k] * H_DIR[k], 0.0, None).sum())
        trav = float(np.mean((qh[k] - H_OPEN[k]) / (H_GOAL[k] - H_OPEN[k])))
        C["lost_t"] = 0.0 if lag > (cfg.held_lag or hp["pre"]) and trav < cfg.held_travel else C.get("lost_t", 1e3) + dt

    def in_hand():
        return C.get("lost_t", 1e3) < 0.25 if RI else fruit_to_pocket() < LEAVE

    def r_est():
        if C.get("r_est") is None:
            C["r_est"] = rad + float(rng.uniform(-hp["rn"], hp["rn"]))
        return C["r_est"]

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

    def root_xy():
        return root_q[:2].copy()

    def base_yaw():
        return yaw_of(root_q[3:7])

    def arm_qd():
        return float(np.abs(d.qvel[vadr[arm_r]]).max())

    palm_v = [0.0]
    # ---------------------------------------------------------------- controller state
    C = dict(st="start", t=0.0, q_cmd=tgt[arm_r].copy(), lim_v=np.zeros(7), prev_raw=np.zeros(7), h_cmd=tgt[hand_r].copy(),
             w_cmd=float(tgt[wr]), w_move=None, chain=None, seg=0, legs=None, leg=0, t_leg=0.0, hold_t=0.0, G=None,
             path=[], tries=1, fail=None, fail_state=None, outcome="", deposited=False, tw=None, det=None,
             walk=None, h_closed=None, sync=None, odo_xy=root_xy(), odo_stance=0, odo_anchor=None, start_xy=root_xy(),
             start_yaw=base_yaw(), hold_xy=root_xy(), ext_bias=cfg.ext_noise[0] * rng.standard_normal(2), apple_goal=None,
             back=None, cv=[], fell=False, vcap_s=1.0, carry_ready=False, up_done=False, t_done=None, max_drift=0.0, seat_hold=None, info={})
    rel = d.xpos[foot_b] - root_q[:3]
    C["odo_stance"] = int(np.argmin(rel[:, 2]))
    C["odo_anchor"] = C["odo_xy"] + rel[C["odo_stance"], :2]

    def go(s):
        if verbose:
            print(f"  [{row['seed']}/{env_i} {sim_t:6.2f}] {C['st']} -> {s}", flush=True)
        C["st"], C["t"] = s, 0.0

    def note(msg):
        if verbose:
            print(f"  [{row['seed']}/{env_i} {sim_t:6.2f}] {msg}", flush=True)

    def start_chain(points, speed):
        pts = [C["q_cmd"].copy()] + [np.asarray(p, float) for p in points]
        C["chain"] = [(a, b, max(0.5, 1.875 * float(np.abs(b - a).max()) / speed, math.sqrt(5.77 * float(np.abs(b - a).max()) / 1.5)))
                      for a, b in zip(pts[:-1], pts[1:])]
        C["seg"], C["t_chain"] = 0, 0.0
        C["lim_v"][:] = 0.0

    def chain_step():
        if C["seg"] >= len(C["chain"]):
            return True
        a, b, Tm = C["chain"][C["seg"]]
        C["q_cmd"] = a + (b - a) * smooth(C["t_chain"] / Tm)
        if C["t_chain"] >= Tm:
            C["seg"] += 1
            C["t_chain"] = 0.0
            return C["seg"] >= len(C["chain"])
        return False

    def start_waist(target):
        w0 = C["w_cmd"]
        C["w_move"] = (w0, target, max(0.6, 1.875 * abs(target - w0) / WAIST_SPEED), 0.0)

    def waist_step():
        if C["w_move"] is None:
            return True
        w0, w1, Tm, tt = C["w_move"]
        tt += dt
        C["w_cmd"] = w0 + (w1 - w0) * smooth(tt / Tm)
        C["w_move"] = (w0, w1, Tm, tt)
        if tt >= Tm:
            C["w_move"] = None
            return True
        return False

    def set_goal(g):
        name, target, normal, finger, fon, via, adv = g
        tp, _ = frame(torso_b)
        C["G"] = dict(name=name, target=np.asarray(target, float), normal=np.asarray(normal, float), finger=np.asarray(finger, float),
                      fon=float(bool(fon)), via=via, adv=adv, p0=tp, e0=odo_err3(),
                      odo=bool(RI and (cfg.reach_odom or name == "basket")))
        C["t_leg"], C["hold_t"] = 0.0, 0.0

    def start_legs(goals):
        C["legs"], C["leg"] = goals, 0
        C["lim_v"][:] = 0.0
        set_goal(goals[0])

    def goal_errors():
        G = C["G"]
        pk, nrm, _ = pocket_now()
        tp, _ = frame(torso_b)
        gt = G["target"] + shift(G["p0"], G["e0"], G["odo"])      # the remembered goal moves with the body (belief_goal)
        dd = float(np.linalg.norm(gt - pk))
        ang = math.acos(float(np.clip(nrm @ G["normal"], -1, 1)))
        return dd, ang, gt

    def legs_step():
        G = C["G"]
        dd, ang, _ = goal_errors()
        pv = palm_v[0]
        ev = ""
        if G["adv"] and dd < STAGE_ADV_D and ang < math.radians(STAGE_ADV_DEG):
            ev = "passed"
        elif G["adv"] and C["t_leg"] >= STAGE_ADV_S:
            ev = "timer"
        else:
            ok = dd < 0.02 and ang < math.radians(15.0) and pv < 0.08
            C["hold_t"] = C["hold_t"] + dt if ok else 0.0
            if C["hold_t"] >= 0.2:
                ev = "reached"
            elif C["t_leg"] >= WAYPOINT_TIMEOUT * (cfg.carry_leg_timeout if cfg.carry_angle > 0 and G["name"] in ("basket", "carry")
                                                   else 1.0):
                ev = "timeout"
        if not ev:
            return None
        if C["leg"] + 1 < len(C["legs"]):
            C["leg"] += 1
            set_goal(C["legs"][C["leg"]])
            return None
        return ev

    def start_detach():
        """the arm's own MuJoCo approach path backwards: ONE smooth joint move to the first recorded pose pull_m away"""
        rec = C["path"]
        if len(rec) < 2:
            C["det"] = (C["q_cmd"].copy(), C["q_cmd"].copy(), 1.0)
            return
        qs = [r[0] for r in rec][::-1]
        ps = np.array([r[1] for r in rec][::-1])
        away = np.linalg.norm(ps - ps[0], axis=1)
        far = np.nonzero(away >= cfg.pull_m)[0]
        k = max(2, int(far[0]) + 1 if len(far) else len(qs))
        Lp = float(np.linalg.norm(ps[k - 1] - pocket_now()[0]))
        Tm = max(1.0, 1.875 * max(Lp, 0.02) / cfg.pull_speed, move_time(C["q_cmd"], qs[k - 1], 0.6))
        C["det"] = (C["q_cmd"].copy(), np.asarray(qs[k - 1], float).copy(), Tm)

    def policy_step(vscale):
        G = C["G"]
        pp, pq = frame(palm_b)
        pocket = pp + qrot(pq, PALM_OFF + pocket_l)
        tp, tq = frame(torso_b)
        shp = d.xpos[sh_b].copy()
        gt = G["target"] + shift(G["p0"], G["e0"], G["odo"])
        o = np.concatenate([d.qpos[obs_q_adr] - obs_default, d.qvel[obs_v_adr], qrot(qconj(tq), gt - pocket), qrot(qconj(tq), gt - shp),
                            qrot(qconj(pq), G["normal"]), qrot(qconj(pq), G["finger"]) * G["fon"], [G["fon"]], C["prev_raw"]])
        raw = pol(o[None])[0].astype(float)
        desired = np.clip(raw * 0.5 + arm_default, clip_lo, clip_hi)
        vmax, amax = VMAX * vscale, AMAX * math.sqrt(vscale)
        if cfg.carry_vcap > 0 and C["st"] in ("carry_up", "settle", "deposit"):     # palm speed cap (feedback)
            C["vcap_s"] = max(0.15, C["vcap_s"] * 0.85) if palm_v[0] > cfg.carry_vcap else min(1.0, C["vcap_s"] * 1.03)
            vmax = vmax * C["vcap_s"]
        else:
            C["vcap_s"] = 1.0
        q = C["q_cmd"]
        v = np.clip((desired - q) / dt, -vmax, vmax)
        err = np.abs(desired - q)
        v_stop = -0.5 * amax * dt + np.sqrt((0.5 * amax * dt) ** 2 + 2.0 * amax * err)
        v = np.maximum(np.minimum(v, v_stop), -v_stop)
        v = np.clip(v, C["lim_v"] - amax * dt, C["lim_v"] + amax * dt)
        C["q_cmd"] = q + v * dt
        C["lim_v"] = v
        C["prev_raw"] = raw
        C["t_leg"] += dt

    def brake():
        nv = np.sign(C["lim_v"]) * np.clip(np.abs(C["lim_v"]) - AMAX * dt, 0.0, None)
        C["q_cmd"] = np.clip(C["q_cmd"] + nv * dt, clip_lo, clip_hi)
        C["lim_v"] = nv

    def basket_seen():
        Bs = B.copy()
        Bs[:2] += root_xy() - C["odo_xy"]                # the believed basket (leg odometry)
        return Bs

    def dep_waist():
        lo_, hi_ = math.radians(BASKET["waist_range_deg"][0]), math.radians(BASKET["waist_range_deg"][1])
        nominal = min(max(PL["w_aim"], lo_), hi_)
        tp, _ = frame(torso_b)
        sh = d.xpos[sh_b].copy()
        Bs = basket_seen()
        w_now = float(d.qpos[qadr[wr]])

        def short_at(w):
            shc = tp + rotz(sh - tp, w - w_now)
            return max(0.0, float(np.linalg.norm(Bs - shc)) - BASKET["max_reach_m"])

        if short_at(nominal) <= cfg.dep_ok:
            return nominal, short_at(nominal)
        cands = [math.radians(x) for x in np.arange(cfg.dep_waist_range[0], cfg.dep_waist_range[1] + 0.1, 2.5)]
        ok = [w for w in cands if short_at(w) <= cfg.dep_ok]
        if ok:
            w = min(ok, key=lambda w: abs(w - nominal))
            return w, short_at(w)
        s_, w = min((short_at(w), w) for w in cands)
        return w, s_

    def basket_drop():
        tp, tq = frame(torso_b)
        sh = d.xpos[sh_b].copy()
        Bs = basket_seen()
        u = Bs - tp
        u[2] = 0.0
        dB = float(np.linalg.norm(u))
        u = u / max(dB, 1e-9)
        drop = Bs.copy()
        if float(np.linalg.norm(Bs - sh)) > BASKET["max_reach_m"]:
            lo, hi = 0.0, dB
            for _ in range(40):
                mm = 0.5 * (lo + hi)
                lo, hi = (lo, mm) if float(np.linalg.norm(Bs - mm * u - sh)) <= BASKET["max_reach_m"] else (mm, hi)
            drop = Bs - hi * u
        up = qrot(tq, UP)
        f = drop - sh
        f = f - (f @ up) * up
        f = f / max(np.linalg.norm(f), 1e-9)
        return drop, -up, f

    def carry_goal():
        """(pocket, palm normal, finger dir): cfg.carry_pose from the right shoulder in the torso frame, the palm
        turned cfg.carry_angle deg from palm-down toward the body's left (180 = up), the fingers forward"""
        _, tq = frame(torso_b)
        sh = d.xpos[sh_b].copy()
        up, lf, fw = qrot(tq, UP), qrot(tq, np.array([0.0, 1.0, 0.0])), qrot(tq, np.array([1.0, 0.0, 0.0]))
        th = math.radians(cfg.carry_angle)
        n_ = -math.cos(th) * up + math.sin(th) * lf
        return sh + qrot(tq, np.asarray(cfg.carry_pose, float)), n_ / np.linalg.norm(n_), fw

    def carry_track():
        pk_, n_, f_ = carry_goal()
        tp, _ = frame(torso_b)
        C["G"].update(target=pk_, normal=n_, finger=f_, p0=tp)

    def make_plan():
        tp, tq = frame(torso_b)
        if RI:
            take_sight()                                  # not covered by the arm at READY: a fresher one, else HOME's
            a = sight_now()
        else:
            a = apple_pos() + PL["bias"]
        nrm = qrot(tq, PL["n_torso"])
        stage = a + qrot(tq, PL["stage_off"])
        stage = stage - cfg.stage_extra * nrm                 # farther back: the first leg swings past the fruit
        _, _, pq = pocket_now()
        fin = qrot(pq, np.array([1.0, 0.0, 0.0]))
        C["apple_goal"] = a.copy()
        plan = [("staging", stage, nrm, fin, False, False, PL["stage_adv"]),
                ("apple", a + qrot(tq, PL["apple_off"]), nrm, fin, False, False, False)]
        C["back"] = [("staging back", stage, nrm, fin, False, False, True)]
        return plan

    def fail(why, then="back"):
        if C["fail"] is None:
            C["fail"], C["fail_state"] = why, C["st"]
        note(f"MISS: {why}")
        C["h_cmd"] = H_OPEN.copy()
        C["sync"] = None
        if then == "back" and IK:
            ik_start_return(cfg.move_speed)
            go("fail_back")
        elif then == "back" and C["back"] is not None:
            start_legs(C["back"])
            go("fail_back")
        else:
            start_chain([READY_Q], cfg.move_speed)
            go("fail_ready")

    def start_arc():
        """--pull_arc: the robot's planned, body-checked tilt (robot_moves_server: arc) -> False: no clear path"""
        rod = r_est() + cfg.arc_stem
        hq = d.qpos[h_qadr]
        RM = robot_moves()
        r = RM.ask(op="arc", q0=[float(v) for v in C["q_cmd"]], waist=[float(d.qpos[qadr[wr]]), 0.0, 0.0],
                   hand=[float(hq[hand_names.index(f"right_hand_{n}_joint")]) for n in DEX3],
                   up=[float(v) for v in qrot(qconj(frame(torso_b)[1]), UP)], rod=rod, beta=cfg.arc_beta,
                   time_s=max(1.0, 1.875 * rod * math.radians(cfg.pull_arc) / cfg.pull_speed),
                   degs=[cfg.pull_arc * f for f in (1.0, 0.8, 0.6)], yaws=[0.0, 30.0, -30.0, 60.0, -60.0])
        C["info"].update(arc_deg=r["deg"], arc_yaw=r["yaw"])
        if not r["ok"]:
            note(f"TILT not possible: {r['why']}")
            return False
        C["det"] = dict(traj=np.array(r["traj"]), dt=RM.dt)
        return True

    def arc_step(t):
        D = C["det"]
        k = int(t / D["dt"])
        C["q_cmd"] = D["traj"][min(k, len(D["traj"]) - 1)].copy()
        return k >= len(D["traj"]) + int(0.3 / D["dt"])

    # ---- --control ik: the ORIGINAL reach (g1_fruits_picker's plan, one joint path; no correction on the way)
    IK = cfg.control == "ik"

    def picker_frame(p):
        tp, tq = frame(torso_b)
        v = rotz(qrot(qconj(tq), p - tp), float(d.qpos[qadr[wr]]))
        return [float(v[0]), float(v[1]), float(v[2]) + 0.044 - 0.054]

    def ik_neighbours():
        return [picker_frame(d.xpos[b] + PL["bias"]) for k, b in enumerate(abody) if k and stems[k].on and cam_sees(d.xpos[b])]

    def ik_aim():
        res = robot_moves().ask(op="grasp_plan", target=picker_frame(sight_now()), neighbours=ik_neighbours(), radius=r_est(),
                                attempts=7, standoff=0.09)
        if not res["ok"]:
            C["fail"], C["fail_state"] = "skipped: no IK plan", "start"
            C["knocked"] = True                             # (no retry)
            go("done")
            return False
        C["ik"], C["ik_seen"], C["ik_re"] = res["cands"][0], picker_frame(sight_now()), False
        start_waist(float(C["ik"]["waist"]))
        return True

    def ik_refine():
        c = C["ik"]
        psi = float(c["waist"])
        if not take_sight():
            return None
        now, pred = rotz(np.array(picker_frame(sight_now())), -psi), rotz(np.array(C["ik_seen"]), -psi)
        mv = float(np.linalg.norm(now - pred))
        C["info"]["ik_moved_cm"] = round(100 * mv, 1)
        if mv > 0.05:
            return "the target moved"
        if abs(math.atan2(C["ik_seen"][1], C["ik_seen"][0])) + math.radians(2.0) < abs(math.atan2(now[1], now[0])):
            return None
        res = robot_moves().ask(op="grasp_refine", target=[float(v) for v in now], radius=r_est(), waist=psi, el=c["el"], az=c["az"],
                                neighbours=[[float(v) for v in rotz(np.array(p), -psi)] for p in ik_neighbours()], standoff=0.09)
        if not res["ok"]:
            return res["why"]
        C["ik"] = dict(c, **res["cand"])
        return None

    def ik_start_approach():
        qs = [np.array(q, float) for q in C["ik"]["wps"]]
        start_chain(qs[:1], cfg.move_speed)
        C["chain"] += [(a, b, move_time(a, b, cfg.ik_vmax, 0.25)) for a, b in zip(qs[:-1], qs[1:])]
        C["ik_back"], C["ik_done"] = qs[::-1] + [READY_Q.copy()], None
        C["apple_goal"] = sight_now()
        C["ik_ref"] = (frame(torso_b)[0], odo_err3())

    def ik_approach_step():
        if C["ik_done"] is None:
            if chain_step():
                C["ik_done"] = sim_t
            return None
        g = C["chain"][-1][1]
        e_ = g - d.qpos[qadr[arm_r]]
        C["q_cmd"] = g + np.clip(C["q_cmd"] - g + cfg.ik_gc_gain * e_, -0.2, 0.2)
        return "reached" if float(np.abs(e_).max()) < 0.02 or sim_t - C["ik_done"] >= 1.0 else None

    def ik_start_return(speed):
        rev = C.get("ik_back") or [READY_Q.copy()]
        k = min(range(len(rev)), key=lambda j: float(np.abs(rev[j] - C["q_cmd"]).max()))
        start_chain(rev[k + 1:] if k + 1 < len(rev) else rev[-1:], speed)

    def can_retry():
        s0 = stems[0]
        if C.get("knocked"):
            return False
        return (cfg.retry and C["tries"] < 2 and (take_sight() if RI else not s0.broken and s0.on) and (cfg.max_s - sim_t) >= cfg.retry_min_left_s
                and C["fail_state"] in ("approach", "pregrasp", "grasp", "rtwist", "fail_back"))

    def tucked():
        if C["st"] in ("start", "ready", "check", "fail_ready", "home", "done", "walk", "settle"):
            return True
        return C["st"] == "carry_up" and C["carry_ready"]

    # ---------------------------------------------------------------- main loop
    sim_t = 0.0
    renderer = None
    frames = []
    if video:
        renderer = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.45, -0.15, 0.9]
        cam.distance, cam.azimuth, cam.elevation = 2.5, 41.5, -17
    if RI and not PL["skip"]:
        take_sight(force=True)
        PL["apple_off"] = np.zeros(3)                       # the goal is the sighting itself (the dump's has the sway in it)
    if cfg.odom_noise > 0:
        if True:
            nz_rng = np.random.default_rng((int(row["seed"]), env_i, 4242))
            nz_sg = cfg.odom_noise / 100.0 / 1.548 * math.exp(0.7 * nz_rng.normal())
    nz = np.zeros((2, 2))
    if PL["skip"]:
        C["fail"], C["fail_state"] = "skipped (Isaac's plan: out of reach / no aim)", "start"
        go("done")
    wall = time.time()
    t_after = None
    while sim_t < cfg.max_s:
        st = C["st"]
        C["t"] += dt
        t = C["t"]
        # odometry (stance foot anchor)
        rel = d.xpos[foot_b] - root_q[:3]
        z = rel[:, 2]
        cand = int(np.argmin(z))
        if cand != C["odo_stance"] and (z[C["odo_stance"]] - z[cand]) > 0.01:
            C["odo_anchor"] = C["odo_anchor"] - rel[C["odo_stance"], :2] + rel[cand, :2]
            C["odo_stance"] = cand
        C["odo_xy"] = C["odo_anchor"] - rel[C["odo_stance"], :2]
        if st in ("ready", "approach") and C["sync"] is None and C["fail"] is None:
            for n_, v_ in (("thumb_1", cfg.reach_thumb), ("index_1", cfg.reach_fingers), ("middle_1", cfg.reach_fingers)):
                if v_ is not None:
                    C["h_cmd"][WJ[n_]] += float(np.clip(v_ - C["h_cmd"][WJ[n_]], -1.5 * dt, 1.5 * dt))
        if RI and cfg.odom_noise > 0:                       # as the Isaac bench's --odom_noise
            nz[0] += -nz[0] * dt / 2.0 + nz_rng.normal(size=2) * nz_sg * math.sqrt(dt)
            nz[1] += (nz[0] - nz[1]) * dt / 0.2
            C["odo_xy"] = C["odo_xy"] + nz[1]
        held_update()
        held = C["fail"] is None and in_hand()
        if stems[0].s_ratio is not None and stems[0].broken and st in ("start", "walk", "ready", "approach", "pregrasp") \
                and not C.get("knocked"):                    # off the tree before the close: a miss, no retry
            C["knocked"], C["fail"], C["fail_state"] = True, "knocked off the tree in the approach", st
            C["info"].update(knock_theta=round(stems[0].theta_break, 1), knock_N=round(stems[0].pull_break, 1))
            go("done")
            st = "done"
            t = 0.0
        # ---- the state machine
        if st == "start":
            if t >= 0.5:
                if IK:
                    if not ik_aim():
                        continue
                    start_chain([READY_Q], cfg.move_speed)
                    go("ready")
                elif PL["walk"] is not None:
                    yaw0 = base_yaw()
                    dx, dy = PL["walk"]
                    C["walk"] = dict(goal=(C["odo_xy"] if RI else root_xy()) + np.array([math.cos(yaw0) * dx - math.sin(yaw0) * dy, math.sin(yaw0) * dx + math.cos(yaw0) * dy]),
                                     v=np.zeros(2), t_in=None, t0=sim_t)
                    note(f"WALK {dx * 100:+.0f} / {dy * 100:+.0f} cm")
                    go("walk")
                else:
                    start_chain([READY_Q], cfg.move_speed)
                    start_waist(PL["w_aim"])
                    go("ready")
        elif st == "walk":
            W = C["walk"]
            if W is None or W.get("done"):
                C["hold_xy"] = root_xy()
                C["walk"] = None
                start_chain([READY_Q], cfg.move_speed)
                start_waist(PL["w_aim"])
                go("ready")
        elif st == "ready":
            done_c = chain_step()
            done_w = waist_step()
            if done_c and done_w and IK:
                why = ik_refine()
                C["path"] = []
                if why:
                    C["ik_back"] = None
                    fail(f"IK re-detect: {why}", then="ready")
                else:
                    ik_start_approach()
                    go("approach")
            elif done_c and done_w:
                start_legs(make_plan())
                C["path"] = []
                go("approach")
        elif st == "approach":
            if IK:
                ev = ik_approach_step()
            else:
                policy_step(1.0)
                ev = legs_step()
            C["path"].append((C["q_cmd"].copy(), pocket_now()[0]))
            if ev is not None and IK:
                err = float(np.linalg.norm(pocket_now()[0] - C["apple_goal"] - shift(*C["ik_ref"], cfg.reach_odom)))
                C["info"].setdefault("reach_err_belief_cm", round(err * 100, 2))
                C["info"].setdefault("reach_err_cm", round(float(np.linalg.norm(pocket_now()[0] - C["apple_goal"])) * 100, 2))
                C["h_cmd"] = H_CUP.copy()
                go("pregrasp")
            elif ev is not None:
                err = goal_errors()[0] if RI else float(np.linalg.norm(pocket_now()[0] - C["apple_goal"]))
                C["info"].setdefault("reach_err_belief_cm", round(err * 100, 2))
                C["info"].setdefault("reach_err_cm", round(float(np.linalg.norm(pocket_now()[0] - C["apple_goal"])) * 100, 2))
                if err > GRASP_MAX_ERR:
                    fail(f"the hand ended {err * 100:.1f} cm from the apple goal ({ev})")
                else:
                    C["h_cmd"] = H_CUP.copy()
                    go("pregrasp")
        elif st == "pregrasp":
            if t >= 1.0 and cfg.seat_in > 0 and C.get("seat_try") != C["tries"]:
                C["seat_try"], C["seat"] = C["tries"], 0.0
                go("seat")
            elif t >= 1.0:
                h0 = C["h_cmd"].copy()
                r_hat = r_est() if RI else rad + rng.uniform(-hp["rn"], hp["rn"])
                q1 = h0.copy()
                x = (r_hat - 0.040) * 1000.0
                for n, (a2, a1, a0) in PP.items():
                    q1[WJ[n]] = a2 * x * x + a1 * x + a0 + hp["over"] * H_DIR[WJ[n]]
                tip_x = hp["tipx"] if (hp["tip_r"] <= 0 or r_hat < hp["tip_r"]) else 0.0
                q1[WJ["thumb_2"]] += tip_x * H_DIR[WJ["thumb_2"]]
                C["sync"] = dict(q0=h0, q1=q1, t=0.0, jd={n: False for n in WJ}, qt={n: 0.0 for n in WJ}, tip_x=tip_x, conv=0.0)
                go("grasp")
        elif st == "seat":                                       # --seat_in: the palm advances until its pads read
            R_ = d.xmat[palm_b].reshape(3, 3)
            fp = 0.0
            for c in range(d.ncon):
                con = d.contact[c]
                if apple_geom in (con.geom1, con.geom2) and m.geom_bodyid[con.geom2 if con.geom1 == apple_geom else con.geom1] == palm_b:
                    mujoco.mj_contactForce(m, d, c, cf6)
                    fp += abs(cf6[0])
            if fp > 0.5 or C["seat"] >= cfg.seat_in:
                if C["seat_hold"] is None:
                    C["seat_hold"] = t
                    C["info"].update(seat_cm=round(C["seat"] * 100, 1), seat_read=int(fp > 0.5))
                if t - C["seat_hold"] >= 0.2:
                    C["seat_hold"] = None
                    go("pregrasp")
                    C["t"] = 1.0
            else:
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jp, jr, palm_b)
                J = np.vstack([jp[:, vadr[arm_r]], jr[:, vadr[arm_r]]])
                step_ = 0.05 * dt
                C["q_cmd"] = C["q_cmd"] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([R_[:, 1] * step_, np.zeros(3)]))
                C["seat"] += step_
        elif st == "grasp":
            S = C["sync"]
            if S is not None and all(S["jd"].values()) and S["conv"] >= 0.5 or t >= 4.0:
                pf = pad_forces()
                C["info"].update(close_s=round(t, 2), close_all=int(all(S["jd"].values())), close_pad_sum=round(sum(pf.values()), 1),
                                 close_off_cm=round(fruit_to_pocket() * 100, 1))
                note(f"close end {t:.2f}s: fingers on {S['jd']}, pads {dict((k, round(v, 1)) for k, v in pf.items())}, "
                     f"fruit-pocket {fruit_to_pocket() * 100:.1f} cm")
                if not in_hand():
                    fail("nothing between the fingers after the close")
                else:
                    if PL.get("weaken"):
                        stems[0].f_break, stems[0].m_bend_break = PL["weaken"]
                    if cfg.pull_straight:
                        start_detach()
                        go("detach")
                        continue
                    if cfg.pull_arc > 0:
                        if not start_arc():
                            start_detach()
                        go("detach")
                        continue
                    try:
                        RM = robot_moves()
                        hq = d.qpos[h_qadr]
                        hand_dx = [float(hq[hand_names.index(f"right_hand_{n}_joint")]) for n in DEX3]
                        r = RM.ask(op="twist", q0=[float(v) for v in C["q_cmd"]], waist=[float(d.qpos[qadr[wr]]), 0.0, 0.0], hand=hand_dx)
                    except Exception as e:                    # noqa: BLE001
                        r = dict(pts=None, why=f"server: {e}")
                    if r["pts"] is None:
                        note(f"TWIST skipped ({r['why']})")
                        start_detach()
                        go("detach")
                    else:
                        q0r = [float(v) for v in C["q_cmd"]]
                        sp = float(HC["twist"].get("speed_rad_s", 0.8))
                        out = RM.ask(op="traj", points=[q0r] + r["pts"], vmax=sp)["traj"]
                        back = RM.ask(op="traj", points=[r["pts"][-1]] + list(reversed(r["pts"][:-1])) + [q0r], vmax=sp)["traj"]
                        C["tw"] = dict(out=np.array(out), back=np.array(back), hold=float(HC["twist"].get("hold_s", 0.2)), dt=RM.dt,
                                       q0=C["q_cmd"].copy(), deg=r["deg"])
                        C["info"]["twist_deg"] = r["deg"]
                        note(f"TWIST {r['deg']:+.0f} deg")
                        go("rtwist")
        elif st == "rtwist":
            W = C["tw"]
            n_out, n_back = len(W["out"]), len(W["back"])
            T1 = n_out * W["dt"]
            T2 = T1 + W["hold"]
            if t < T1:
                C["q_cmd"] = W["out"][min(int(t / W["dt"]), n_out - 1)].copy()
            elif t < T2:
                C["q_cmd"] = W["out"][-1].copy()
            else:
                C["q_cmd"] = W["back"][min(int((t - T2) / W["dt"]), n_back - 1)].copy()
            if not RI and fruit_to_pocket() > LEAVE:
                fail("the apple slipped out during the twist")
            elif t >= T2 + n_back * W["dt"] + 0.1:
                C["q_cmd"] = W["q0"].copy()
                start_detach()
                go("detach")
        elif st == "detach":
            if isinstance(C["det"], dict):
                over = arc_step(t)
            else:
                q0, q1, Tm = C["det"]
                C["q_cmd"] = q0 + (q1 - q0) * smooth(t / Tm)
                over = t >= Tm
            if over:
                broke = stems[0].broken or RI                   # no peduncle sensor: held after the pull = picked
                if not broke and held:
                    fail("the stem held: the hand lets go")
                elif not held:
                    fail("the apple slipped out during the detach")
                else:
                    if IK:
                        ik_start_return(cfg.carry_speed)
                    else:
                        start_legs(C["back"])
                    go("return")
        elif st == "return":
            if not IK:
                policy_step(cfg.carry_vscale)
            if not held:
                fail("dropped on the way to the basket (return)", then="ready")
            elif (chain_step() or None if IK else legs_step()) is not None:
                go("check")
        elif st == "check":
            brake()
            settled = t >= 1.5 or (arm_qd() < 0.15 and float(np.abs(C["lim_v"]).max()) < 1e-6)
            if not held:
                fail("nothing in the hand after the pull", then="ready")
            elif t >= 0.5 and settled:
                e_ext = float(np.linalg.norm(C["hold_xy"] - root_xy() - C["ext_bias"]))
                if cfg.ext_hold > 0 and t < 6.0 and e_ext > cfg.ext_hold_db + 0.01:
                    pass                                        # station keeping first, the arm tucked
                else:
                    w_dep, short = dep_waist()
                    C["info"].update(dep_waist_deg=round(math.degrees(w_dep), 1), dep_short_cm=round(short * 100, 1),
                                     odo_err_cm=round(float(np.linalg.norm(root_xy() - C["odo_xy"])) * 100, 1))
                    start_waist(w_dep)
                    if cfg.carry_angle > 0:
                        pk_, n_, f_ = carry_goal()
                        start_legs([("carry", pk_, n_, f_, True, False, False)])
                        C["carry_ready"], C["up_done"] = False, False
                        go("carry_up")
                    else:
                        start_chain([READY_Q, VIA_Q, DEP_Q], cfg.carry_speed)
                        go("to_dep")
        elif st == "carry_up":
            done_w = waist_step()
            carry_track()
            policy_step(cfg.carry_vscale)
            ev = legs_step()
            if not held:
                fail("dropped on the way to the basket (carry_up)", then="ready")
            else:
                if ev is not None and not C["up_done"]:
                    C["up_done"], C["carry_ready"] = True, True
                    C["info"]["carry_up_nz"] = round(float(pocket_now()[1][2]), 2)
                if C["up_done"] and done_w:
                    go("settle")
        elif st == "settle":
            carry_track()
            policy_step(cfg.carry_vscale)
            legs_step()
            if not held:
                fail("dropped on the way to the basket (settle)", then="ready")
            elif t > 1.0:
                drop, n_, f_ = basket_drop()
                start_legs([("basket", drop, n_, f_, True, False, False)])
                C["carry_ready"] = False
                go("deposit")
        elif st == "to_dep":
            done_c = chain_step()
            done_w = waist_step()
            if not held:
                fail("dropped on the way to the basket (to_dep)", then="ready")
            elif done_c and done_w:
                drop, n_, f_ = basket_drop()
                start_legs([("basket", drop, n_, f_, True, False, False)])
                go("deposit")
        elif st == "deposit":
            policy_step(cfg.carry_vscale)
            ev = legs_step()
            dd, _, _ = goal_errors()
            if not held:
                fail("dropped on the way to the basket (deposit)", then="ready")
            elif ev is not None or (dd < 0.03 and C["t_leg"] > 0.5):
                C["info"]["dep_err_cm"] = round(dd * 100, 1)
                C["h_closed"] = C["h_cmd"].copy()
                C["sync"] = None
                go("release")
        elif st == "release":
            f = smooth(t / cfg.open_s)
            C["h_cmd"] = C["h_closed"] + (H_OPEN - C["h_closed"]) * f
            if t >= cfg.open_s + 2.0:
                pa = apple_pos()
                inb = apple_in_basket(pa, rad, sc["basket"])
                C["deposited"] = bool(inb and stems[0].broken)
                if not C["deposited"]:
                    C["fail"], C["fail_state"] = "released, but NOT in the basket", "release"
                C["info"]["land_cm"] = round(float(np.linalg.norm(pa[:2] - np.array(sc["basket"]["center_xy"]))) * 100, 1)
                note("IN THE BASKET" if C["deposited"] else "missed the basket")
                go("done")
        elif st == "fail_back":
            if not IK:
                policy_step(1.0)
            if (chain_step() or None if IK else legs_step()) is not None:
                start_chain([READY_Q], cfg.move_speed)
                go("fail_ready")
        elif st == "fail_ready":
            if chain_step():
                if RI and not C.get("home_look") and C["tries"] < 2 and not C.get("knocked"):
                    C["home_look"] = True                   # as Isaac's: HOME first, then the camera decides
                    start_chain([VIA_Q, HOME_Q], cfg.move_speed)
                    continue
                C["home_look"] = False
                if can_retry():
                    C["tries"] += 1
                    C["r_est"] = None
                    note(f"RETRY {C['tries']}")
                    C["fail"], C["fail_state"] = None, None
                    C["h_cmd"] = tgt[hand_r].copy()
                    if IK:
                        if ik_aim():
                            start_chain([READY_Q], cfg.move_speed)
                            go("ready")
                        continue
                    if RI:
                        start_chain([READY_Q], cfg.move_speed)
                        go("ready")
                        continue
                    start_legs(make_plan())
                    C["path"] = []
                    go("approach")
                else:
                    start_chain([HOME_Q], cfg.move_speed)
                    go("home")
        elif st == "home":
            if chain_step():
                go("done")
        elif st == "done":
            if t_after is None:
                t_after = sim_t
                C["t_done"] = round(sim_t, 2)
            if sim_t - t_after >= (2.0 if video else 0.0):
                break
        C["t_chain"] = C.get("t_chain", 0.0) + dt
        # ---- the SYNC close (play_harvest_robot.py --close_mode sync) while grasping and holding
        S = C["sync"]
        if S is not None:
            stp = hp["speed"] * dt
            qh = d.qpos[h_qadr]
            pads = pad_forces()
            h_cmd = C["h_cmd"]
            h_new = h_cmd.copy()
            S["t"] += dt
            s_ = min(S["t"] / hp["sync_s"], 1.0)
            s_ = s_ * s_ * (3.0 - 2.0 * s_)
            in_traj = S["t"] < hp["sync_s"]
            for n, kk in WJ.items():
                if in_traj:
                    h_new[kk] = S["q0"][kk] + (S["q1"][kk] - S["q0"][kk]) * s_
                else:
                    touch = pads[n] >= hp["touch"]
                    stall = (h_cmd[kk] - qh[kk]) * H_DIR[kk] > hp["stall"]
                    end = (h_cmd[kk] - H_GOAL[kk]) * H_DIR[kk] >= 0
                    if not S["jd"][n] and (touch or stall or end):
                        S["jd"][n], S["qt"][n] = True, float(qh[kk])
                    if not S["jd"][n]:
                        h_new[kk] = h_cmd[kk] + stp * H_DIR[kk]
            if all(S["jd"].values()):
                mv = 0.0
                if cfg.hold_follow > 0 and S["conv"] > 0.3:      # a finger that presses on nothing closes on (as Isaac's)
                    for b_, t_ in (("index_0", "index_1"), ("middle_0", "middle_1")):
                        if sum(max(0.0, (h_cmd[WJ[n]] - qh[WJ[n]]) * H_DIR[WJ[n]]) for n in (b_, t_)) < cfg.hold_follow * hp["pre"]:
                            for n in (b_, t_):
                                if (h_cmd[WJ[n]] - H_GOAL[WJ[n]]) * H_DIR[WJ[n]] < 0:
                                    S["qt"][n] += cfg.hold_follow_speed * dt * H_DIR[WJ[n]]
                for n, kk in WJ.items():
                    tg = S["qt"][n] + (hp["pre"] + (S["tip_x"] if n == "thumb_2" else 0.0)) * H_DIR[kk]
                    dlt = float(np.clip(tg - h_cmd[kk], -stp, stp))
                    h_new[kk] = h_cmd[kk] + dlt
                    mv = max(mv, abs(dlt))
                S["conv"] = S["conv"] + dt                 # every finger on: settle 0.5 s, then the close is done
            lo_q, hi_q = np.minimum(H_OPEN, H_GOAL + H_DIR * 1.4), np.maximum(H_OPEN, H_GOAL + H_DIR * 1.4)
            h_new = np.minimum(np.maximum(h_new, lo_q), hi_q)
            for n, kk in WJ.items():
                cap = hp["lag"] + (S["tip_x"] if n == "thumb_2" else 0.0)
                if (h_new[kk] - qh[kk]) * H_DIR[kk] > cap:
                    h_new[kk] = qh[kk] + H_DIR[kk] * cap
            C["h_cmd"] = h_new
        # ---- the walker: the walk controller, else heading hold + outside-camera station keeping (arm tucked only)
        cmd = np.zeros(3)
        if C["st"] == "walk" and C["walk"] is not None:
            W = C["walk"]
            yaw = base_yaw()
            e_w = W["goal"] - (C["odo_xy"] if RI else root_xy())
            e2 = np.array([math.cos(yaw) * e_w[0] + math.sin(yaw) * e_w[1], -math.sin(yaw) * e_w[0] + math.cos(yaw) * e_w[1]])
            en = float(np.linalg.norm(e2))
            vd = e2 * 1.5
            if np.linalg.norm(vd) < cfg.walk_vmin:
                vd = e2 / max(en, 1e-6) * cfg.walk_vmin
            vd = np.clip(vd, -np.array(cfg.walk_v), np.array(cfg.walk_v))
            spd = float(np.linalg.norm(root_v[:2]))
            if en <= 0.06:
                vd = np.zeros(2)
                W["t_in"] = W["t_in"] if W["t_in"] is not None else sim_t
            else:
                W["t_in"] = None
            W["v"] = W["v"] + np.clip(vd - W["v"], -dt, dt)
            if (W["t_in"] is not None and sim_t - W["t_in"] > 0.5 and spd < 0.05) or sim_t - W["t0"] > 6.0:
                W["done"] = True
                W["v"] = np.zeros(2)
            cmd[:2] = W["v"]
        elif tucked():
            yaw = base_yaw()
            e = math.atan2(math.sin(C["start_yaw"] - yaw), math.cos(C["start_yaw"] - yaw))
            if abs(e) > math.radians(cfg.hold_heading_db):
                cmd[2] = float(np.clip(cfg.hold_heading * e, -0.4, 0.4))
            if cfg.ext_hold > 0:
                est = root_xy() + C["ext_bias"] + cfg.ext_noise[1] * rng.standard_normal(2)
                e_ = C["hold_xy"] - est
                ex, ey = math.cos(yaw) * e_[0] + math.sin(yaw) * e_[1], -math.sin(yaw) * e_[0] + math.cos(yaw) * e_[1]
                v = np.array([ex, ey]) * cfg.ext_hold
                sp = float(np.linalg.norm(v))
                if sp < cfg.ext_hold_vmin:
                    v = v / max(sp, 1e-6) * cfg.ext_hold_vmin
                if float(np.linalg.norm(e_)) > cfg.ext_hold_db:
                    cmd[:2] = np.clip(v, -np.array([0.3, 0.25]), np.array([0.3, 0.25]))
        L.cmd[0, :3] = cmd
        # ---- targets
        tgt[arm_r] = C["q_cmd"]
        tgt[hand_r] = C["h_cmd"]
        tgt[wr] = C["w_cmd"]
        lt = L.step(root_q[3:7][None], root_v[3:6][None], d.qpos[qadr][None], d.qvel[vadr][None], tgt[None])
        if not cfg.fixed_base:
            tgt[leg_mask] = lt[0][leg_pick]
        d.ctrl[acts] = tgt
        p_before = pocket_now()[0]
        for _ in range(nsub):
            d.xfrc_applied[:] = 0.0
            for s, b, fa in zip(stems, abody, afree):
                if not s.on or s.broken:
                    continue
                p_n, q_n = d.xpos[s.link], d.xquat[s.link]
                s.pivot = p_n + qrot(q_n, s.loc)
                c, qq = d.xpos[b].copy(), d.xquat[b].copy()
                out = s.wrench(c, qq, d.qvel[fa:fa + 3].copy(), qrot(qq, d.qvel[fa + 3:fa + 6].copy()), sim_t)
                if out is None:
                    continue
                f, tau = out
                d.xfrc_applied[b, :3] += f
                d.xfrc_applied[b, 3:] += tau
                d.xfrc_applied[s.link, :3] += -f
                d.xfrc_applied[s.link, 3:] += np.cross(s.pivot - d.xipos[s.link], -f)
            if ped is not None:
                Fp = ped.forces()
                for k_, b_ in enumerate(abody):
                    d.xfrc_applied[b_, :3] += Fp[k_]
                ped.place(stems, abody, rad)
            mujoco.mj_step(m, d)
        sim_t += dt
        if os.environ.get("REACH_DBG") and C["st"] == "approach" and int(round(sim_t / dt)) % 10 == 0:
            pf_ = pad_forces()
            print(f"   rdbg {sim_t:5.2f} {C['G']['name']} tleg {C['t_leg']:.1f} err {goal_errors()[0] * 100:.1f} cm ang {math.degrees(goal_errors()[1]):.0f} v {palm_v[0]:.2f} f2p "
                  f"{fruit_to_pocket() * 100:.1f} theta {stems[0].theta:.0f} pads { {k: round(float(v), 1) for k, v in pf_.items() if v > 0} } fruit in palm "
                  f"{np.round(100 * qrot(qconj(pocket_now()[2]), apple_pos() - pocket_now()[0]), 1).tolist()} goal in palm "
                  f"{np.round(100 * qrot(qconj(pocket_now()[2]), goal_errors()[2] - pocket_now()[0]), 1).tolist()} hand {np.round(d.qpos[h_qadr], 1).tolist()} "
                  f"con {sorted({m.body(m.geom_bodyid[d.contact[c].geom1 + d.contact[c].geom2 - apple_geom]).name for c in range(d.ncon) if apple_geom in (d.contact[c].geom1, d.contact[c].geom2)})}", flush=True)
        if os.environ.get("ARC_DBG") and C["st"] in ("detach", "return") and int(round(sim_t / dt)) % 10 == 0:
            cb = sorted({(m.body(m.geom_bodyid[d.contact[c].geom1]).name, m.body(m.geom_bodyid[d.contact[c].geom2]).name) for c in range(d.ncon)
                         if not {"world"} & {m.body(m.geom_bodyid[d.contact[c].geom1]).name, m.body(m.geom_bodyid[d.contact[c].geom2]).name}})
            print(f"   dbg {sim_t:5.2f} {C['st']} lag {np.round(C['q_cmd'] - d.qpos[qadr[arm_r]], 2).tolist()} q {np.round(d.qpos[qadr[arm_r]], 2).tolist()} "
                  f"root {np.round(root_xy() - C['start_xy'], 3).tolist()} con {[c for c in cb if 'apple' not in c[0] + c[1]]}", flush=True)
        if verbose and int(round(sim_t / dt)) % 50 == 0:
            print(f"    t {sim_t:5.1f} {C['st']:10s} root {np.round(root_xy() - C['start_xy'], 3).tolist()} z {root_q[2]:.2f} "
                  f"yaw {math.degrees(base_yaw() - C['start_yaw']):+.0f} apple {np.round(apple_pos(), 2).tolist()} "
                  f"f2p {fruit_to_pocket() * 100:.0f}cm cmd {np.round(L.cmd[0, :3], 2).tolist()}", flush=True)
        palm_v[0] = float(np.linalg.norm(pocket_now()[0] - p_before)) / dt
        if C["st"] in ("return", "check", "to_dep", "deposit", "carry_up", "settle"):
            C["cv"].append(palm_v[0])
        C["max_drift"] = max(C["max_drift"], float(np.linalg.norm(root_xy() - C["start_xy"])))
        if root_q[2] < 0.55:
            C["fell"] = True
            C["fail"] = C["fail"] or "the robot fell"
            break
        if renderer is not None and int(round(sim_t / dt)) % 2 == 0:
            cam.lookat[:] = 0.9 * cam.lookat + 0.1 * (root_q[:3] + np.array([0.25, -0.15, 0.15]))
            renderer.update_scene(d, cam)
            scn = renderer.scene
            for s_, b_ in zip(stems, abody):
                if s_.on and not s_.broken and scn.ngeom < scn.maxgeom:
                    a_ = d.xpos[b_] + qrot(d.xquat[b_], s_.stem_b) * rad
                    g_ = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g_, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                                        np.array([0.35, 0.25, 0.1, 1.0], np.float32))
                    mujoco.mjv_connector(g_, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0025, a_, s_.pivot)
                    scn.ngeom += 1
            frames.append((renderer.render().copy(), C["st"], sim_t))
    if C["st"] != "done" and not C["deposited"] and C["fail"] is None:
        C["fail"], C["fail_state"] = f"timeout in {C['st']}", C["st"]
    res = dict(seed=row["seed"], env=env_i, isaac_deposited=int(row["deposited"]), isaac_outcome=str(row["outcome"])[:60],
               mj_deposited=int(C["deposited"]), mj_outcome="deposited" if C["deposited"] else (C["fail"] or "?"),
               mj_fail_state=C["fail_state"] or "", tries=C["tries"], fell=int(C["fell"]), t_done=C["t_done"],
               stem_broken=int(stems[0].broken), break_cause=stems[0].cause, max_drift_cm=round(C["max_drift"] * 100, 1),
               carry_v_p90=round(float(np.percentile(C["cv"], 90)), 3) if C["cv"] else "", wall_s=round(time.time() - wall, 1),
               ped_peak_f=round(ped.peak_f, 2) if ped is not None else "",
               **C["info"])
    if video and frames:
        write_video(video, frames, dict(res, _ext=cfg.ext_hold > 0, _ped=PED))
    return res


_RM = [None]


def robot_moves():
    if _RM[0] is None:
        _RM[0] = RobotMoves()
    return _RM[0]


STATE_LABEL = {"start": "start", "walk": "walk-in: Unitree walker (RL)", "ready": "arm to READY (scripted joint path)",
               "approach": "reach: v6.5 arm policy (RL), staging -> apple", "pregrasp": "cup the hand",
               "grasp": "SYNC finger close (tactile touch)", "rtwist": "twist: robot's scripted plan",
               "detach": "pull: approach path backwards", "return": "back: v6.5 arm policy (RL)",
               "check": "check the apple, station keeping (arm tucked)", "to_dep": "carry: scripted joint path + waist turn",
               "deposit": "deposit: v6.5 arm policy (RL), palm down", "release": "release: open the hand",
               "fail_back": "miss: back out (v6.5)", "fail_ready": "miss: arm to READY", "home": "arm HOME", "done": "done"}


def write_video(path, frames, res):
    import imageio.v3 as iio
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except Exception:
        font = small = ImageFont.load_default()
    out = []
    for img, st, t in frames:
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 1280, 112], fill=(0, 0, 0))
        dr.text((16, 8), f"MuJoCo (independent run)   t = {t:5.1f} s   {STATE_LABEL.get(st, st)}", fill=(255, 255, 255), font=font)
        dr.text((16, 46), "legs: Unitree walker (RL)  |  arm: v6.5 arm-pose policy (RL)  |  hand: SYNC close + tactile  |  "
                          "twist / pull / carry: scripted", fill=(200, 200, 200), font=small)
        dr.text((16, 76), "body: IMU heading hold, leg odometry" + (", outside-camera station keeping" if res.get("_ext") else "")
                + "  |  no walking with the arm out  |  decide: aim map (world model)"
                + ("  |  peduncles collide" if res.get("_ped") else ""), fill=(200, 200, 200), font=small)
        out.append(np.asarray(im))
    iio.imwrite(path, np.stack(out), fps=25)


class Cfg:
    pass


def _job(a):
    row, rec, cfg, video, verbose = a
    try:
        return run_tree(row, rec, cfg, video=video, verbose=verbose)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return dict(seed=row["seed"], env=row["env"], isaac_deposited=int(row["deposited"]), mj_deposited=0,
                    mj_outcome=f"ERROR {e}"[:80])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dump")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default=None)
    p.add_argument("--only", type=int, nargs=2, default=None, help="SEED ENV")
    p.add_argument("--video", default=None)
    p.add_argument("--orchard", type=int, default=1, help="(video) the NOVA orchard as visual scenery")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--max_s", type=float, default=110.0)
    p.add_argument("--retry", type=int, default=1)
    p.add_argument("--retry_min_left_s", type=float, default=30.0)
    p.add_argument("--move_speed", type=float, default=1.2)
    p.add_argument("--carry_speed", type=float, default=0.4)
    p.add_argument("--carry_vscale", type=float, default=0.5)
    p.add_argument("--open_s", type=float, default=0.8)
    p.add_argument("--pull_m", type=float, default=0.12)
    p.add_argument("--pull_speed", type=float, default=0.08)
    p.add_argument("--hold_heading", type=float, default=1.0)
    p.add_argument("--hold_heading_db", type=float, default=4.0)
    p.add_argument("--ext_hold", type=float, default=1.5)
    p.add_argument("--ext_hold_db", type=float, default=0.04)
    p.add_argument("--ext_hold_vmin", type=float, default=0.15)
    p.add_argument("--ext_noise", type=float, nargs=2, default=[0.015, 0.01])
    p.add_argument("--dep_ok", type=float, default=0.06)
    p.add_argument("--dep_waist_range", type=float, nargs=2, default=[-60.0, 15.0])
    p.add_argument("--walk_v", type=float, nargs=2, default=[0.6, 0.5])
    p.add_argument("--walk_vmin", type=float, default=0.3)
    p.add_argument("--carry_angle", type=float, default=0.0,
                   help="0: the scripted joint carry (READY -> VIA -> DEP); else (user 2026-12-27) the arm-pose policy carry "
                        "pose by the body, palm turned this many deg from palm-down toward the body's left, then the "
                        "deposit reach turns the palm down (as Isaac's --carry_up 1 --carry_mode close --carry_angle)")
    p.add_argument("--carry_pose", type=float, nargs=3, default=[0.25, 0.0, -0.25])
    p.add_argument("--carry_vcap", type=float, default=0.0)
    p.add_argument("--carry_leg_timeout", type=float, default=1.0)
    p.add_argument("--ped_collide", type=int, default=0, help="1: collidable peduncles (peduncle.py, as Isaac's)")
    p.add_argument("--robot_info", type=int, default=0, help="1: nothing the real robot lacks (as play_harvest_robot.py)")
    p.add_argument("--reach_odom", type=int, default=0)
    p.add_argument("--odom_noise", type=float, default=0.0, help="cm, as play_harvest_robot.py")
    p.add_argument("--held_lag", type=float, default=0.0, help="0: the dump's sync_preload")
    p.add_argument("--held_travel", type=float, default=0.85)
    p.add_argument("--pull_arc", type=float, default=0.0)
    p.add_argument("--arc_stem", type=float, default=0.023)
    p.add_argument("--arc_beta", type=float, default=30.0)
    p.add_argument("--control", choices=["hybrid", "ik"], default="hybrid", help="ik: the original reach, planned here from the same sighting")
    p.add_argument("--ik_vmax", type=float, default=0.5)
    p.add_argument("--ik_gc_gain", type=float, default=0.05)
    p.add_argument("--stage_extra", type=float, default=0.0, help="m: the staging point this much farther back along the approach")
    p.add_argument("--reach_thumb", type=float, default=None, help="rad: thumb_1 during the reach (0.15 = the cup, 0.6 = open)")
    p.add_argument("--reach_fingers", type=float, default=None, help="rad: index_1 / middle_1 during the reach (1.4 = the cup, 0 = open)")
    p.add_argument("--seat_in", type=float, default=0.0, help="m, as play_harvest_robot.py")
    p.add_argument("--hold_follow", type=float, default=0.0, help="as play_harvest_robot.py")
    p.add_argument("--hold_follow_speed", type=float, default=0.5)
    p.add_argument("--pull_straight", type=int, default=0)
    p.add_argument("--fixed_base", type=int, default=0)
    a = p.parse_args()
    if a.control == "ik":
        assert a.robot_info
        os.environ.update(APPLE_PICKER_PALM_CONTACT_X_M="0.073", APPLE_PICKER_PALM_SURFACE_M="0.017")   # as bench_ped.sh ik
    if a.robot_info:
        a.ext_hold = 0.0                                     # the outside camera is not on the robot
    cfg = Cfg()
    for k, v in vars(a).items():
        setattr(cfg, k, v)
    rows = [json.loads(l) for l in open(a.dump)]
    if a.only:
        rows = [r for r in rows if int(r["seed"]) == a.only[0] and int(r["env"]) == a.only[1]]
    base = os.path.splitext(a.dump)[0]
    jobs = [(r, f"{base}_seed{r['seed']}.npz", cfg, a.video, a.verbose) for r in rows]
    t0 = time.time()
    if a.jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            res = pool.map(_job, jobs, chunksize=1)
    else:
        res = [_job(j) for j in jobs]
    n = len(res)
    dm = sum(int(r.get("mj_deposited", 0)) for r in res)
    di = sum(int(r.get("isaac_deposited", 0)) for r in res)
    both = sum(int(r.get("mj_deposited", 0)) and int(r.get("isaac_deposited", 0)) for r in res)
    print(f"[mj sm] {n} trees in {time.time() - t0:.0f} s: MuJoCo deposited {dm}/{n} = {100 * dm / max(n, 1):.1f}%, "
          f"Isaac {di}/{n}, both {both}, falls {sum(int(r.get('fell', 0)) for r in res)}")
    from collections import Counter
    print("[mj sm] outcomes", dict(Counter(str(r.get("mj_outcome"))[:45] for r in res).most_common(10)))
    if a.out:
        keys = sorted({k for r in res for k in r})
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(res)


if __name__ == "__main__":
    main()
