#!/usr/bin/env python3
"""The ROBOT's own scripted-move code, served to the Isaac bench (play_harvest_robot.py) over stdin / stdout.

Run with the robot-side python (g1_dex3_sim2real: pinocchio, casadi for the picker's body cover); the Isaac python
lacks them. One JSON request per line, one JSON reply per line:

  {"op": "traj", "points": [[7]...], "vmax": rad/s}                       -> {"traj": [[7]...]} at reach_io.DT
        toy_reach.joint_path_traj: the polyline, quintic time scaling, peak joint speed vmax
  {"op": "check", "traj": [[7]...], "waist": [3], "hand": [7] | null}     -> {"ok", "c0", "worst", "end", "bad"}
        Toy.path_check: g1_fruits_picker's body cover (torso, legs, hand), the robot's start / end rule
  {"op": "twist", "q0": [7], "waist": [3], "hand": [7] | null}           -> {"deg", "pts" | null, "why"}
        ToyHarvest.twist's choice: twist_plan at +-deg then +-min_deg, the most joint room, body-checked

  {"op": "grasp_plan", "target": [3], "neighbours": [[3]...], "radius": m, "attempts": n, "standoff": m}
        -> {"ok", "cands": [{"waist", "wps": [[7]...], "q", "el", "az", "why"}], "why"}
        the ORIGINAL control (g1_fruits_picker, IK baseline of the bench): grasp_policy.top_grasps with the TREE
        policy (horizontal palm-first reach, free roll, the "level" approach variants, waist yaw, neighbour
        clearance), grasp_planner.descent_q_waypoints (standoff -> fruit, roll free until contact), the body
        cover on the joint path; target / neighbours in the torso frame AT WAIST 0, like the SM
  {"op": "fk", "q": [7]}  -> {"p": [3], "R": [[3]x3]}  the picker's PoE wrist pose (torso frame, waist 0)

Arm joints in the robot's order (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw); hand in R.DEX3_ORDER.
"""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "sim2real"))
import toy_harvest as TH  # noqa: E402

T, R = TH.T, TH.R
PICKER = os.path.expanduser("~/g1_fruits_picker/apple_picker")
sys.path.insert(0, PICKER)
import _paths  # noqa: E402,F401
import body_collision as BC  # noqa: E402
import grasp_orientation_opt as G  # noqa: E402

HCFG = json.load(open(os.path.join(REPO, "sim2real", "harvest_config.json")))
A = G.ARMS["right"]
me = types.SimpleNamespace(
    hcfg=HCFG, kin=R.G1Kinematics(R.URDF_DEFAULT),
    lo=np.maximum(np.asarray(A.LO, float), R.ARM_TARGET_LO), hi=np.minimum(np.asarray(A.HI, float), R.ARM_TARGET_HI),
    watch=types.SimpleNamespace(BC=BC), PATH_NO_WORSE_M=T.Toy.PATH_NO_WORSE_M, _rotvec=TH.ToyHarvest._rotvec)


def _snap(waist, hand):
    return types.SimpleNamespace(waist_q=np.asarray(waist, float), hand_q=None if hand is None else np.asarray(hand, float))


def check(traj, waist, hand):
    ok, c0, worst, c_end, bad, _ = T.Toy.path_check(me, [np.asarray(q, float) for q in traj], _snap(waist, hand))
    return dict(ok=bool(ok), c0=float(c0), worst=float(worst), end=float(c_end), bad=bad)


def twist(q0, waist, hand):
    Tw = HCFG["twist"]
    q0 = np.asarray(q0, float)
    w3 = np.asarray(waist, float)
    best, whys = None, []
    for deg in (float(Tw.get("deg", 45.0)), float(Tw.get("min_deg", 25.0))):
        for sign in (+1.0, -1.0):
            d = sign * deg
            pts, why = TH.ToyHarvest.twist_plan(me, q0, w3, d)
            if pts is None:
                whys.append(why)
                continue
            room = float(np.min(np.minimum(np.asarray(pts) - me.lo, me.hi - np.asarray(pts))))
            if best is None or abs(d) > abs(best[0]) or (abs(d) == abs(best[0]) and room > best[2]):
                best = (d, pts, room)
    if best is None:
        return dict(deg=0.0, pts=None, why="; ".join(whys[:2]))
    d, pts, _ = best
    traj = T.joint_path_traj([q0] + list(pts), float(Tw.get("speed_rad_s", 0.8)))
    c = check(traj, waist, hand)
    if not c["ok"]:
        return dict(deg=d, pts=None, why=f"the twist path collides with the body (worst {c['worst'] * 100:+.1f} cm)")
    return dict(deg=d, pts=[list(map(float, p)) for p in pts], why="ok", worst=c["worst"])


def arc_path(q0, w3, up, yaw, deg, rod, beta, steps=6, rot_tol=35.0):
    """The TILT (Li et al. 2016): the pocket on a circle of radius rod around the peduncle's estimated top, back (turned
    yaw deg about the vertical) and up, from beta by deg. The hand's orientation is only loosely kept (rot_tol).
    -> ([q per step], "ok") or (None, why). Same solver and limits rule as twist_plan."""
    margin = float(HCFG["twist"].get("margin_rad", 0.08))
    lo, hi = np.minimum(me.lo + margin, q0), np.maximum(me.hi - margin, q0)

    def pose(q):
        fr = me.kin.frames(w3, q)
        return TH.AP.hand_frame(fr)[0], fr.palm_R
    p0, R0 = pose(q0)
    b = -np.asarray(me.kin.frames(w3, q0).palm_normal, float)
    b = b - (b @ up) * up
    if np.linalg.norm(b) < 0.2:
        return None, "the palm looks up or down"
    b /= np.linalg.norm(b)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    b = c * b + s * np.cross(up, b)
    W = np.diag([1.0, 1.0, 1.0, 0.05, 0.05, 0.05])               # position first
    q, out, b0 = q0.copy(), [], np.radians(beta)
    for k in range(1, steps + 1):
        a = b0 + np.radians(deg) * k / steps
        pt = p0 + rod * ((np.sin(a) - np.sin(b0)) * b + (np.cos(b0) - np.cos(a)) * up)
        for _ in range(30):
            p, Rq = pose(q)
            if np.linalg.norm(pt - p) < 1.5e-3 and _ > 2:
                break
            e = W @ np.concatenate([pt - p, me._rotvec(R0 @ Rq.T)])
            J = np.zeros((6, 7))
            for j in range(7):
                dq = np.zeros(7)
                dq[j] = 1e-4
                pj, Rj = pose(q + dq)
                J[:3, j], J[3:, j] = (pj - p) / 1e-4, me._rotvec(Rj @ Rq.T) / 1e-4
            J = W @ J
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 2e-4 * np.eye(6), e), lo, hi)
        p, Rq = pose(q)
        if np.linalg.norm(p - pt) > 0.008:
            return None, f"yaw {yaw:+.0f}: out of the joint limits at {deg * k / steps:.0f} deg"
        if np.linalg.norm(me._rotvec(R0 @ Rq.T)) > np.radians(rot_tol):
            return None, f"yaw {yaw:+.0f}: the hand would turn too much at {deg * k / steps:.0f} deg"
        out.append(q.copy())
    return out, "ok"


def arc(q0, waist, hand, up, rod, beta, degs, yaws, time_s):
    """the largest tilt with a direction whose joint path is clear of the body -> the timed joint path"""
    q0, w3, whys = np.asarray(q0, float), np.asarray(waist, float), []
    up = np.asarray(up, float)
    up = np.array([np.cos(w3[0]) * up[0] - np.sin(w3[0]) * up[1], np.sin(w3[0]) * up[0] + np.cos(w3[0]) * up[1], up[2]])   # torso -> pelvis
    up /= np.linalg.norm(up)
    for deg in degs:
        best = None
        for yaw in yaws:
            pts, why = arc_path(q0, w3, up, float(yaw), float(deg), float(rod), float(beta))
            if pts is None:
                whys.append(why)
                continue
            traj = T.joint_path_traj([q0] + pts, 1.0, min_s=float(time_s) * float(deg) / float(degs[0]))
            c = check(traj, waist, hand)
            if not c["ok"]:
                whys.append(f"yaw {yaw:+.0f}: hits the body ({c['worst'] * 100:+.1f} cm)")
                continue
            move = float(np.abs(np.asarray(pts) - q0).max())
            if best is None or move < best[0]:
                best = (move, yaw, traj, c["worst"])
        if best is not None:
            return dict(ok=True, deg=float(deg), yaw=float(best[1]), traj=[list(map(float, q)) for q in best[2]], worst=best[3], why="ok")
    return dict(ok=False, deg=0.0, yaw=0.0, traj=None, why="; ".join(whys[:3]))


# the SM's settings on the robot (g1_fruits_picker/apple_picker/tuning.json): the depth trim of the target, and the standoff,
# shorter for a close fruit
X_TRIM = float(os.environ.get("IK_X_TRIM", 0.02))
STANDOFF_MIN, STANDOFF_X_MIN = 0.05, 0.11


def _trim(target):
    t = np.asarray(target, float).reshape(3).copy()
    t[0] += X_TRIM
    return t


def _standoff(gc, so):
    """the SM's _standoff_m"""
    ax, x0 = float(np.asarray(gc.approach, float)[0]), float(np.asarray(gc.p_wrist, float)[0])
    return min(so, max(STANDOFF_MIN, (x0 - (STANDOFF_X_MIN + 0.01)) / ax)) if ax > 1e-6 else so


def grasp_plan(target, neighbours, radius, attempts=3, standoff=0.09):
    import grasp_policy as GP
    from grasp_planner import GraspCommand, descent_q_waypoints, grasp_command
    from scipy.spatial.transform import Rotation as Rot
    tp = _trim(target)
    nb = [(np.asarray(p, float).reshape(3), "red_apple") for p in neighbours]
    cands = GP.top_grasps(tp, nb, arm="right", use_waist=True, policy=GP.TreeReachPolicy(), radius=float(radius),
                          obstacles=[], n=int(attempts))
    out, whys = [], []
    todo = []
    if not cands:                                # the SM's last rung: the cone search
        gc = grasp_command(tp, nb, arm="right", use_waist=True, policy=GP.TreeReachPolicy(), obstacles=[], fallback=True,
                           radius=float(radius))
        if gc.ok:
            todo.append((gc, 0.0, 0.0))
    for rpy, info in cands:
        R_ = Rot.from_euler("zyx", [rpy[2], rpy[1], rpy[0]]).as_matrix()
        tt = np.asarray(info["target_torso"], float)
        gc = GraspCommand(ok=True, side=info["arm"], waist_rad=float(info["waist_rad"]), rpy=np.asarray(rpy, float),
                          p_wrist=np.asarray(info.get("p_wrist", tt - R_ @ G.PALM_CONTACT), float),
                          approach=np.asarray(info["approach"], float), target_torso=tt,
                          q=np.asarray(info["q"], float), margin_deg=float(info["margin_deg"]),
                          crowded=bool(info["crowded"]), policy=str(info.get("policy", "")))
        todo.append((gc, float(info.get("approach_el_deg", 0.0)), float(info.get("approach_az_deg", 0.0))))
    for gc, el, az in todo:
        wps = descent_q_waypoints(gc, standoff_m=_standoff(gc, float(standoff)))
        if wps is None:
            whys.append(f"el {el:+.0f} az {az:+.0f}: no IK along the descent")
            continue
        traj = T.joint_path_traj([np.asarray(q, float) for q in wps], 0.5)
        c = check(traj, [float(gc.waist_rad), 0.0, 0.0], None)
        if not c["ok"]:
            whys.append(f"el {el:+.0f} az {az:+.0f}: the descent hits the body ({c['worst'] * 100:+.1f} cm)")
            continue
        out.append(dict(waist=float(gc.waist_rad), wps=[list(map(float, q)) for q in wps], q=list(map(float, gc.q)),
                        el=el, az=az, crowded=bool(gc.crowded), approach=list(map(float, gc.approach)),
                        body=float(c["worst"])))
    return dict(ok=bool(out), cands=out, why="; ".join(whys) if whys else ("ok" if out else "no reachable tree pose"))


def grasp_refine(target, neighbours, radius, waist, el, az, standoff=0.09):
    """The SM's _redetect_and_refine: after the waist turn, the same grasp re-solved for the fresh sighting with the
    waist FIXED and the same approach variant. target / neighbours in the torso frame AFTER the turn."""
    import grasp_policy as GP
    from grasp_planner import descent_q_waypoints, grasp_command
    nb = [(np.asarray(p, float).reshape(3), "red_apple") for p in neighbours]
    for cone in (False, True):                   # the SM's ladder: the same approach, else the cone search
        gc = grasp_command(_trim(target), nb, arm="right", use_waist=False, policy=GP.TreeReachPolicy(), obstacles=[],
                           fallback=cone, radius=float(radius), approach=(float(el), float(az)))
        if gc.ok:
            break
    if not gc.ok:
        return dict(ok=False, why="refined target not reachable")
    wps = descent_q_waypoints(gc, standoff_m=_standoff(gc, float(standoff)))
    if wps is None:
        return dict(ok=False, why="no IK for the refined approach")
    return dict(ok=True, why="ok", cand=dict(waist=float(waist), wps=[list(map(float, q)) for q in wps], q=list(map(float, gc.q)),
                                             el=float(el), az=float(az), crowded=bool(gc.crowded),
                                             approach=list(map(float, gc.approach))))


def fk(q):
    Tm = A.fk(np.asarray(q, float))
    return dict(p=list(map(float, Tm[:3, 3])), R=[list(map(float, r)) for r in Tm[:3, :3]])


def main():
    print(json.dumps({"ready": True, "dt": R.DT}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            m = json.loads(line)
            op = m["op"]
            if op == "traj":
                out = {"traj": [list(map(float, q)) for q in T.joint_path_traj(m["points"], float(m["vmax"]),
                                                                              min_s=float(m.get("min_s", 0.0)) or 1e-3)]}
            elif op == "check":
                out = check(m["traj"], m["waist"], m.get("hand"))
            elif op == "twist":
                out = twist(m["q0"], m["waist"], m.get("hand"))
            elif op == "arc":
                out = arc(m["q0"], m["waist"], m.get("hand"), m["up"], m["rod"], m["beta"], m["degs"], m["yaws"], m["time_s"])
            elif op == "grasp_plan":
                out = grasp_plan(m["target"], m.get("neighbours", []), float(m.get("radius", 0.04)),
                                 int(m.get("attempts", 3)), float(m.get("standoff", 0.09)))
            elif op == "grasp_refine":
                out = grasp_refine(m["target"], m.get("neighbours", []), float(m.get("radius", 0.04)), float(m["waist"]),
                                   float(m["el"]), float(m["az"]), float(m.get("standoff", 0.09)))
            elif op == "fk":
                out = fk(m["q"])
            else:
                out = {"error": f"unknown op {op}"}
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
