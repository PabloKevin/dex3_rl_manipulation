"""Probe: Unitree's whole-body loco policy (envs/mdp/unitree_loco.py) on flat ground, Unitree's robot config.
Stand 2 s, forward --vx for 4 s, sideways --vy for 3 s, stop 2 s; prints the base every 0.5 s.
  python scripts/loco_probe.py --headless [--usd ours|unitree] [--arms zero|default]
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--usd", choices=["ours", "unitree"], default="unitree")
p.add_argument("--arms", choices=["zero", "default"], default="zero")
p.add_argument("--waist", type=float, default=0.0)
p.add_argument("--right_home", type=int, default=0)
p.add_argument("--bench_cfg", type=int, default=0, help="1: the bench's G1_DEX3_CFG + unitree_loco.configure_robot")
p.add_argument("--drop", nargs="*", default=[], help="(bench_cfg) actuator groups to replace by Unitree's")
p.add_argument("--goal", type=float, nargs=2, default=None, help="closed-loop step test (dx dy, m)")
p.add_argument("--vmin", type=float, default=0.2)
p.add_argument("--gain", type=float, default=1.5)
p.add_argument("--stop_r", type=float, default=0.04)
p.add_argument("--vx", type=float, default=0.3)
p.add_argument("--vy", type=float, default=0.2)
p.add_argument("--props", default="", help="(bench_cfg) r: probe rigid props, a: probe articulation props, s: soft limit 0.9")
p.add_argument("--arm_mod", default="", help="(bench_cfg) v: arm vel limit 37 (sim), d: arm kd 2, k: Unitree arm kp")
p.add_argument("--wz", type=float, default=0.0)
p.add_argument("--vx2", type=float, default=0.0)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from envs.mdp import unitree_loco as UL  # noqa: E402

USD = {"unitree": "/home/pablo_kevin/unitree_sim_isaaclab/assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0.usd"}
if args.usd == "ours":
    from envs.apple_grasp_env_cfg import G1_DEX3_USD_PATH
    USD["ours"] = G1_DEX3_USD_PATH

acts = {}
for k, (kp, kd, eff) in UL.GAINS.items():
    acts["l_" + k.replace(".*_", "")] = ImplicitActuatorCfg(joint_names_expr=[k], stiffness=kp, damping=kd,
                                                             effort_limit_sim=eff, velocity_limit_sim=30.0, armature=0.01)
acts["shoulders"] = ImplicitActuatorCfg(joint_names_expr=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"],
                                        stiffness=100.0, damping=2.0, effort_limit_sim=25.0, velocity_limit_sim=37.0, armature=0.01)
acts["arms"] = ImplicitActuatorCfg(joint_names_expr=[".*_shoulder_yaw_joint", ".*_elbow_joint"], stiffness=50.0,
                                   damping=2.0, effort_limit_sim=25.0, velocity_limit_sim=37.0, armature=0.01)
acts["wrist"] = ImplicitActuatorCfg(joint_names_expr=[".*_wrist_.*"], stiffness=40.0, damping=2.0,
                                    effort_limit_sim=25.0, velocity_limit_sim=37.0, armature=0.01)
acts["hands"] = ImplicitActuatorCfg(joint_names_expr=[".*_hand_.*"], stiffness=100.0, damping=10.0,
                                    effort_limit_sim=300.0, velocity_limit_sim=100.0, armature=0.1)
jp = {".*_hip_pitch_joint": -0.20, ".*_knee_joint": 0.42, ".*_ankle_pitch_joint": -0.23, ".*_elbow_joint": 0.87,
      "left_shoulder_roll_joint": 0.18, "left_shoulder_pitch_joint": 0.35, "right_shoulder_roll_joint": -0.18,
      "right_shoulder_pitch_joint": 0.35}
ROBOT = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD[args.usd], activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=True, linear_damping=0.0,
                                                     angular_damping=0.0, max_linear_velocity=1000.0,
                                                     max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                                                                   solver_position_iteration_count=4,
                                                                   solver_velocity_iteration_count=1)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.80), joint_pos=jp, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.90, actuators=acts)


if args.bench_cfg:
    from envs.apple_grasp_env_cfg import G1_DEX3_CFG
    ROBOT = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    UL.configure_robot(ROBOT)
    a_ = dict(ROBOT.actuators)
    for k in args.drop:
        a_.pop(k, None)
        if k in acts:
            a_["u_" + k] = acts[k]
    if "arms_all" in args.drop:
        for k in ("right_arm", "left_arm"):
            a_.pop(k, None)
        for k in ("shoulders", "arms", "wrist"):
            a_["u_" + k] = acts[k]
    ROBOT.actuators = a_
    for k in ("right_arm", "left_arm"):
        if k in ROBOT.actuators:
            c = ROBOT.actuators[k]
            if "v" in args.arm_mod:
                c.velocity_limit = None; c.velocity_limit_sim = 37.0
            if "d" in args.arm_mod:
                c.damping = 2.0
            if "k" in args.arm_mod:
                c.stiffness = 50.0
            if "a" in args.arm_mod:
                c.armature = 0.01
            if "e" in args.arm_mod:
                c.effort_limit = None; c.effort_limit_sim = 25.0
    if "r" in args.props:
        ROBOT.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=True, linear_damping=0.0,
                                                     angular_damping=0.0, max_linear_velocity=1000.0,
                                                     max_angular_velocity=1000.0, max_depenetration_velocity=1.0)
    if "a" in args.props:
        ROBOT.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                                                                   solver_position_iteration_count=4, solver_velocity_iteration_count=1)
    if "s" in args.props:
        ROBOT.soft_joint_pos_limit_factor = 0.90
    print("actuators:", list(a_.keys()), flush=True)


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = sim_utils.GroundPlaneCfg()
    robot = ROBOT


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
scfg = SceneCfg(num_envs=1, env_spacing=3.0)
scfg.ground = None
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
scene = InteractiveScene(scfg)
sim.reset()
robot = scene["robot"]
loco = UL.UnitreeLoco(robot, os.path.join(REPO, "envs/assets/unitree_wholebody_loco.pt"), 1, "cuda:0")
tgt_all = robot.data.default_joint_pos.clone()
if args.arms == "zero":
    for n in UL.ARMS:
        tgt_all[:, robot.joint_names.index(n)] = 0.0
tgt_all[:, robot.joint_names.index("waist_yaw_joint")] = args.waist
if args.right_home:
    for n, v in zip(["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"],
                    [0.3, -0.6, 0.8, 1.0, 0.0, 0.0, 0.0]):
        tgt_all[:, robot.joint_names.index(f"right_{n}_joint")] = v
print("joint order (first 29):", robot.joint_names[:29] == UL.OLD_ORDER, flush=True)
if args.goal is not None:
    import math
    for k in range(int(1.5 / 0.02)):
        robot.set_joint_position_target(tgt_all); loco.step(robot.data.joint_pos_target)
        for _ in range(4):
            scene.write_data_to_sim(); sim.step(render=False); scene.update(0.005)
    p0 = robot.data.root_pos_w[0, :2].clone()
    goal = p0 + torch.tensor(args.goal, device="cuda:0")
    v = torch.zeros(2, device="cuda:0"); done_t = None; tin = None
    for k in range(int(12.0 / 0.02)):
        e = goal - robot.data.root_pos_w[0, :2]
        en = float(e.norm())
        spd = float(robot.data.root_lin_vel_w[0, :2].norm())
        if done_t is None:
            vd = e * args.gain
            if float(vd.norm()) < args.vmin:
                vd = e / max(en, 1e-6) * args.vmin
            vd = torch.maximum(torch.minimum(vd, torch.tensor([0.3, 0.45], device="cuda:0")), -torch.tensor([0.3, 0.45], device="cuda:0"))
            if en < args.stop_r:
                vd = vd * 0
                tin = tin if tin is not None else k
                if spd < 0.05 and (k - tin) * 0.02 > 0.5:
                    done_t = k * 0.02
            else:
                tin = None
        else:
            vd = torch.zeros(2, device="cuda:0")
        v = v + (vd - v).clamp(-0.02, 0.02)
        loco.cmd[0, :2] = v
        robot.set_joint_position_target(tgt_all); loco.step(robot.data.joint_pos_target)
        for _ in range(4):
            scene.write_data_to_sim(); sim.step(render=False); scene.update(0.005)
    e = goal - robot.data.root_pos_w[0, :2]
    print(f"[step] goal {args.goal} vmin {args.vmin} gain {args.gain} stop_r {args.stop_r}: stopped at "
          f"{done_t} s, final error ({float(e[0]) * 100:+.1f}, {float(e[1]) * 100:+.1f}) cm", flush=True)
    os._exit(0)
T = 0.0
for k in range(int(11.0 / 0.02)):
    T = k * 0.02
    loco.cmd[:, :3] = 0.0
    if 2.0 <= T < 6.0:
        loco.cmd[0, 0] = args.vx
    elif 6.0 <= T < 9.0:
        loco.cmd[0, 1] = args.vy
        loco.cmd[0, 2] = args.wz
        loco.cmd[0, 0] = args.vx2
    robot.set_joint_position_target(tgt_all)
    loco.step(robot.data.joint_pos_target)
    for _ in range(4):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(0.005)
    if k % 25 == 0:
        r = robot.data.root_pos_w[0]
        print(f"[probe] t {T:4.1f} cmd {[round(v, 2) for v in loco.cmd[0, :3].tolist()]} base x {float(r[0]):+.3f} "
              f"y {float(r[1]):+.3f} z {float(r[2]):.3f} yaw {float(2*torch.atan2(robot.data.root_quat_w[0,3], robot.data.root_quat_w[0,0]))*57.3:+.1f}", flush=True)
os._exit(0)
