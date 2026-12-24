"""Probe: the HAU leg policy (envs/mdp/leg_policy_loco.py) on flat ground with the bench's robot cfg.
Stand --stand s, forward --vx for 4 s, sideways --vy for 3 s, stop 3 s; prints the base every 0.5 s.
  python scripts/legpol_probe.py --headless [--iters 4] [--arms q0|bench]
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--policy", default="/home/pablo_kevin/g1-leg-policy-/policy/v142_378550_rise_policy.npz")
p.add_argument("--iters", type=int, default=4)
p.add_argument("--vx", type=float, default=0.3)
p.add_argument("--vy", type=float, default=0.2)
p.add_argument("--stand", type=float, default=3.0)
p.add_argument("--arms", choices=["q0", "bench"], default="q0", help="bench: the right arm at the bench's READY-like pose")
p.add_argument("--dt", type=float, default=0.005)
p.add_argument("--decim", type=int, default=4)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from envs.apple_grasp_env_cfg import G1_DEX3_CFG  # noqa: E402
from envs.mdp import leg_policy_loco as LP  # noqa: E402

ROBOT = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
LP.configure_robot(ROBOT, args.policy, solver_iters=args.iters)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot = ROBOT


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt, device="cuda:0"))
sim_utils.GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0,
                                                                         friction_combine_mode="max")).func("/World/ground", sim_utils.GroundPlaneCfg())
scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=3.0))
sim.reset()
robot = scene["robot"]
loco = LP.LegPolicyLoco(robot, args.policy, 1, "cuda:0", dt=args.dt * args.decim)
tgt = robot.data.default_joint_pos.clone()
for j, k in enumerate(loco.body_ids):
    tgt[:, k] = loco.q0[j]
if args.arms == "bench":
    for n, v in zip(["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"],
                    [0.3, -0.6, 0.8, 1.0, 0.0, 0.0, 0.0]):
        tgt[:, robot.joint_names.index(f"right_{n}_joint")] = v
print("default q legs", [round(float(robot.data.default_joint_pos[0, k]), 3) for k in loco.leg_ids], flush=True)
T_ = args.stand
for k in range(int((T_ + 10.0) / (args.dt * args.decim))):
    T = k * args.dt * args.decim
    loco.cmd[:, :3] = 0.0
    if T_ <= T < T_ + 4.0:
        loco.cmd[0, 0] = args.vx
    elif T_ + 4.0 <= T < T_ + 7.0:
        loco.cmd[0, 1] = args.vy
    robot.set_joint_position_target(tgt)
    loco.step()
    for _ in range(args.decim):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(args.dt)
    if k % 25 == 0:
        r = robot.data.root_pos_w[0]
        g = robot.data.projected_gravity_b[0]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
        yaw = float(2 * torch.atan2(robot.data.root_quat_w[0, 3], robot.data.root_quat_w[0, 0])) * 57.3
        print(f"[probe] t {T:4.1f} cmd {[round(v, 2) for v in loco.twist[0].tolist()]} base x {float(r[0]):+.3f} "
              f"y {float(r[1]):+.3f} z {float(r[2]):.3f} tilt {tilt:4.1f} yaw {yaw:+.1f}", flush=True)
os._exit(0)
