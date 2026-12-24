"""Evaluate a HAU-format leg policy (.npz: the original or a fine-tune export) in G1-LegFT-Play-v0, same seed for an
A/B: falls, standing hold drift (cm), heading drift (deg), torso angular velocity p90, per disturbance mode.

  $PY -u g1_legft/scripts/eval.py --headless --npz <file.npz> --num_envs 64 --seconds 60 [--seed 7] [--json out.json]
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--npz", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--stand_only", action="store_true", help="twist always 0")
parser.add_argument("--json", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.networks import MLP  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
os.chdir(REPO)
import g1_legft  # noqa: E402, F401
from g1_legft import hau  # noqa: E402
from g1_legft.env_cfg import G1LegFTEnvCfg_PLAY  # noqa: E402


def main():
    npz = args.npz or hau.DEFAULT_NPZ
    cfg = G1LegFTEnvCfg_PLAY()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.episode_length_s = args.seconds + 5.0
    if args.stand_only:
        cfg.commands.twist.stand_prob = 1.0
    env = gym.make("G1-LegFT-Play-v0", cfg=cfg).unwrapped
    P = hau.load(npz)
    actor = MLP(int(P["mean"].shape[0]), 13, [512, 256, 128], "elu").to(env.device)
    hau.load_into_actor(actor, P)
    obs, _ = env.reset()
    tw = env.command_manager.get_term("twist")
    hv = env.command_manager.get_term("harvest")
    robot = env.scene["robot"]
    torso = robot.find_bodies("torso_link")[0][0]
    wid = [robot.joint_names.index(j) for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_knee_joint", "right_elbow_joint")]
    print("[eval] kp/kd waist yaw/roll/pitch, knee, r elbow:", robot.data.joint_stiffness[0, wid].tolist(), robot.data.joint_damping[0, wid].tolist(), flush=True)
    N, steps = env.num_envs, int(args.seconds / env.step_dt)
    fell = torch.zeros(N, dtype=torch.bool, device=env.device)
    hold, yaw, wtor, stand = [], [], [], []
    for _ in range(steps):
        with torch.no_grad():
            a = actor(obs["policy"])
        obs, _, term, trunc, _ = env.step(a)
        fell |= term
        e, ey = tw.hold_error()
        hold.append((100 * e.norm(dim=-1)).cpu()); yaw.append(torch.rad2deg(ey.abs()).cpu())
        wtor.append(robot.data.body_ang_vel_w[:, torso].norm(dim=-1).cpu()); stand.append(tw.standing.cpu())
    hold, yaw, wtor, stand = (torch.stack(x).numpy() for x in (hold, yaw, wtor, stand))
    mt = hv.mode_trace.cpu().numpy()
    res = dict(npz=npz, seed=args.seed, envs=N, seconds=args.seconds, falls=int(fell.sum()))

    def block(m):
        s = stand[:, m]
        h, y, w = hold[:, m][s], yaw[:, m][s], wtor[:, m]
        return dict(n=int(m.sum()), hold_cm_p50=float(np.median(h)) if h.size else None, hold_cm_p90=float(np.percentile(h, 90)) if h.size else None,
                    yaw_deg_p50=float(np.median(y)) if y.size else None, yaw_deg_p90=float(np.percentile(y, 90)) if y.size else None,
                    torso_w_p90=float(np.percentile(w, 90)))
    res["all"] = block(np.ones(N, bool))
    res["trace"] = block(mt)
    res["random"] = block(~mt)
    print(json.dumps(res, indent=1), flush=True)
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
