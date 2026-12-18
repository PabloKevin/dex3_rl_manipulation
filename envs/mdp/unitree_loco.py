"""Unitree's whole-body locomotion policy (unitree_sim_isaaclab assets/model/policy.onnx, the G1-29dof Dex3
"Wholebody" tasks) as a leg controller for our Isaac Lab scenes.

The policy drives the 12 LEG joints only; the waist and the arms are commanded by someone else (here: our reach /
grasp chain), like the real G1 (factory locomotion + arm_sdk). Reproduced from
unitree_sim_isaaclab/action_provider/action_provider_wh_dds.py:

  obs (per frame, 91): root ang vel (body) 3 | projected gravity 3 | command [vx, vy, yaw rate, 0.8] 4 |
                       q - q_default of 12 legs + 14 arms 26 | dq of the same 26 | last action 29
  the last action: the 29 body joints in Unitree's "old" order -- the 12 legs as the policy's RAW outputs, the waist
  and the arms as ABSOLUTE commanded positions (the provider's quirk, kept);
  10 frames of history (oldest first; filled with the first frame at a reset), clipped to +-100 -> 910 inputs
  action (12): leg target = clip(a, +-100) * 0.25 + q_default, at 50 Hz (physics 200 Hz, 4 substeps)

Converted to TorchScript (envs/assets/unitree_wholebody_loco.pt: 910-512-256-128-12 ELU MLP, matches onnxruntime
within 1e-5).

Unitree's training robot (robots/unitree.py G129_CFG_WITH_DEX3_WHOLEBODY): legs kp 150 (hip yaw/roll) / 200 (hip
pitch, knee), kd 5; ankles kp 20 kd 2; waist kp 200 kd 5; root at 0.80 m; free base.
"""
from __future__ import annotations

import torch

LEGS = ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_hip_roll_joint", "right_hip_roll_joint",
        "left_hip_yaw_joint", "right_hip_yaw_joint", "left_knee_joint", "right_knee_joint",
        "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARMS = [f"{s}_{j}_joint" for s in ("left", "right") for j in
        ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
OLD_ORDER = ["left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint", "left_hip_roll_joint",
             "right_hip_roll_joint", "waist_roll_joint", "left_hip_yaw_joint", "right_hip_yaw_joint",
             "waist_pitch_joint", "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
             "right_shoulder_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
             "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
             "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint",
             "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint",
             "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint"]
#: Unitree's default joint positions (their init_state): the obs offsets and the leg action offset
DEFAULT = {"left_hip_pitch_joint": -0.20, "right_hip_pitch_joint": -0.20, "left_knee_joint": 0.42,
           "right_knee_joint": 0.42, "left_ankle_pitch_joint": -0.23, "right_ankle_pitch_joint": -0.23,
           "left_elbow_joint": 0.87, "right_elbow_joint": 0.87, "left_shoulder_roll_joint": 0.18,
           "left_shoulder_pitch_joint": 0.35, "right_shoulder_roll_joint": -0.18, "right_shoulder_pitch_joint": 0.35}
ROOT_Z = 0.80
#: Unitree's training gains (stiffness, damping, effort limit) for the joints the leg controller owns
GAINS = {
    ".*_hip_yaw_joint": (150.0, 5.0, 88.0), ".*_hip_roll_joint": (150.0, 5.0, 139.0),
    ".*_hip_pitch_joint": (200.0, 5.0, 88.0), ".*_knee_joint": (200.0, 5.0, 139.0),
    ".*_ankle_pitch_joint": (20.0, 2.0, 35.0), ".*_ankle_roll_joint": (20.0, 2.0, 35.0),
    "waist_yaw_joint": (200.0, 5.0, 88.0), "waist_roll_joint": (200.0, 5.0, 35.0), "waist_pitch_joint": (200.0, 5.0, 35.0),
}


def configure_robot(robot_cfg):
    """Free base, Unitree's leg / waist / ankle actuators and standing pose on our G1 ArticulationCfg (in place)."""
    from isaaclab.actuators import ImplicitActuatorCfg
    robot_cfg.spawn.articulation_props.fix_root_link = False
    robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = max(
        1, robot_cfg.spawn.articulation_props.solver_velocity_iteration_count or 0)
    # The walker only steps with Unitree's solver setting (4 position iterations) AND rotor armature on the arm
    # joints (0.01, as in Unitree's cfg): with our 8 iterations or armature-free arms it leans ~5 cm and never
    # lifts a foot (bisected in scripts/loco_probe.py, 2026-12-18).
    robot_cfg.spawn.articulation_props.solver_position_iteration_count = 4
    acts = dict(robot_cfg.actuators)
    acts.pop("legs", None)
    for k in ("right_arm", "left_arm"):
        if k in acts:
            acts[k] = acts[k].replace(armature=0.01)
    for k, (kp, kd, eff) in GAINS.items():
        acts["loco_" + k.replace(".*_", "").replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[k], stiffness=kp, damping=kd, effort_limit_sim=eff, velocity_limit_sim=30.0, armature=0.01)
    robot_cfg.actuators = acts
    jp = dict(robot_cfg.init_state.joint_pos)
    for k in [k for k in jp if any(s in k for s in ("hip", "knee", "ankle"))]:
        jp.pop(k)
    jp.update({".*_hip_pitch_joint": -0.20, ".*_hip_roll_joint": 0.0, ".*_hip_yaw_joint": 0.0, ".*_knee_joint": 0.42,
               ".*_ankle_pitch_joint": -0.23, ".*_ankle_roll_joint": 0.0, "waist_pitch_joint": 0.0, "waist_roll_joint": 0.0})
    for k in [k for k in jp if k.startswith("left_") and any(j in k for j in ("shoulder", "elbow", "wrist"))]:
        jp.pop(k)
    jp["left_(shoulder|elbow|wrist).*"] = 0.0          # the idle left arm hangs straight: the walker steps then
    robot_cfg.init_state.joint_pos = jp
    p = robot_cfg.init_state.pos
    robot_cfg.init_state.pos = (p[0], p[1], ROOT_Z)


class UnitreeLoco:
    def __init__(self, robot, path: str, num_envs: int, device):
        self.robot, self.N, self.dev = robot, num_envs, device
        names = list(robot.joint_names)
        self.leg_ids = [names.index(n) for n in LEGS]
        self.obs_ids = [names.index(n) for n in LEGS + ARMS]
        self.old_ids = [names.index(n) for n in OLD_ORDER]
        self.q0_obs = torch.tensor([DEFAULT.get(n, 0.0) for n in LEGS + ARMS], device=device)
        self.q0_leg = torch.tensor([DEFAULT.get(n, 0.0) for n in LEGS], device=device)
        self.leg_in_old = [OLD_ORDER.index(n) for n in LEGS]
        self.pol = torch.jit.load(path, map_location=device).eval()
        self.cmd = torch.zeros(num_envs, 4, device=device)
        self.cmd[:, 3] = 0.8
        self.hist = None
        self.last = torch.zeros(num_envs, 29, device=device)        # the "old order" last action
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

    def reset(self, ids):
        self.fresh[ids] = True
        self.last[ids] = 0.0

    def step(self, body_targets: torch.Tensor):
        """body_targets [N, num_joints]: the absolute targets of every joint this step (waist / arms from the
        chain); writes the leg targets. Call once per env step (50 Hz), before env.step."""
        r = self.robot
        d = r.data
        q = d.joint_pos[:, self.obs_ids] - self.q0_obs
        dq = d.joint_vel[:, self.obs_ids]
        # the provider's last action: legs raw (kept in self.last), waist / arms absolute commanded
        last = body_targets[:, self.old_ids].clone()
        last[:, self.leg_in_old] = self.last[:, self.leg_in_old]
        frame = torch.cat([d.root_ang_vel_b, d.projected_gravity_b, self.cmd, q, dq, last], dim=-1)   # [N, 91]
        if self.hist is None:
            self.hist = frame.unsqueeze(1).repeat(1, 10, 1)
        self.hist = torch.where(self.fresh.view(-1, 1, 1), frame.unsqueeze(1).repeat(1, 10, 1),
                                torch.cat([self.hist[:, 1:], frame.unsqueeze(1)], dim=1))
        self.fresh[:] = False
        with torch.no_grad():
            a = self.pol(self.hist.reshape(self.N, -1).clamp(-100.0, 100.0))
        self.last[:, self.leg_in_old] = a
        tgt = a.clamp(-100.0, 100.0) * 0.25 + self.q0_leg
        r.set_joint_position_target(tgt, joint_ids=self.leg_ids)
        import os
        self._k = getattr(self, "_k", 0) + 1
        if os.environ.get("LOCO_DEBUG") and self._k % 25 == 0:
            print(f"[loco] k {self._k} cmd {self.cmd[0].tolist()} root {[round(v, 3) for v in d.root_pos_w[0].tolist()]} "
                  f"a {[round(v, 2) for v in a[0].tolist()]} q-tgt {[round(v, 3) for v in (d.joint_pos[0, self.leg_ids] - tgt[0]).tolist()]} "
                  f"tgt_buf {[round(v, 2) for v in d.joint_pos_target[0, self.leg_ids].tolist()]}", flush=True)
        return tgt
