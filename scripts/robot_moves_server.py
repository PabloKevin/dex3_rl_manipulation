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
            else:
                out = {"error": f"unknown op {op}"}
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
