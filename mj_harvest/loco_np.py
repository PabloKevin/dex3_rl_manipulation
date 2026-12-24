"""Unitree's whole-body walker in numpy for MuJoCo, batched over B robots: the same inputs / history / action
mapping as envs/mdp/unitree_loco.py (UnitreeLoco), the weights from mj_harvest/assets/unitree_loco.npz.
Constants copied from envs/mdp/unitree_loco.py (that module imports torch / Isaac Lab)."""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

LEGS = ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_hip_roll_joint", "right_hip_roll_joint",
        "left_hip_yaw_joint", "right_hip_yaw_joint", "left_knee_joint", "right_knee_joint",
        "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"]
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
DEFAULT = {"left_hip_pitch_joint": -0.20, "right_hip_pitch_joint": -0.20, "left_knee_joint": 0.42,
           "right_knee_joint": 0.42, "left_ankle_pitch_joint": -0.23, "right_ankle_pitch_joint": -0.23,
           "left_elbow_joint": 0.87, "right_elbow_joint": 0.87, "left_shoulder_roll_joint": 0.18,
           "left_shoulder_pitch_joint": 0.35, "right_shoulder_roll_joint": -0.18, "right_shoulder_pitch_joint": 0.35}


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class MLP:
    def __init__(self, path, mean=None, std=None):
        z = np.load(path)
        self.L = [(z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(int(z["n"]))]
        self.mean = z["mean"].astype(np.float32) if "mean" in z else None
        self.std = z["std"].astype(np.float32) if "std" in z else None

    def __call__(self, x):
        h = np.asarray(x, np.float32)
        if self.mean is not None:
            h = (h - self.mean) / self.std
        for i, (w, b) in enumerate(self.L):
            h = h @ w.T + b
            if i < len(self.L) - 1:
                h = elu(h)
        return h


def rot_inv(q, v):
    # v_body = R(q)^T v
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    return np.einsum("bji,bj->bi", R, v)


class UnitreeLocoNP:
    def __init__(self, joint_names: list[str], B: int, path: str | None = None):
        """joint_names: the model's hinge joints in qpos order (after the free joint)"""
        self.B = B
        self.pol = MLP(path or os.path.join(HERE, "assets/unitree_loco.npz"))
        ix = {n: i for i, n in enumerate(joint_names)}
        self.leg_ids = np.array([ix[n] for n in LEGS])
        self.obs_ids = np.array([ix[n] for n in LEGS + ARMS])
        self.old_ids = np.array([ix[n] for n in OLD_ORDER])
        self.q0_obs = np.array([DEFAULT.get(n, 0.0) for n in LEGS + ARMS], np.float32)
        self.q0_leg = np.array([DEFAULT.get(n, 0.0) for n in LEGS], np.float32)
        self.leg_in_old = np.array([OLD_ORDER.index(n) for n in LEGS])
        self.cmd = np.zeros((B, 4), np.float32)
        self.cmd[:, 3] = 0.8
        self.hist = np.zeros((B, 10, 91), np.float32)
        self.last = np.zeros((B, 29), np.float32)
        self.fresh = np.ones(B, bool)

    def reset(self, ids):
        self.fresh[ids] = True
        self.last[ids] = 0.0

    def step(self, quat, ang_vel_b, q, dq, body_targets):
        """quat [B,4] wxyz (pelvis), ang_vel_b [B,3] (pelvis frame), q / dq [B,nj] hinge joints (qpos order),
        body_targets [B,nj] absolute targets of every hinge joint this step -> leg targets [B,12]"""
        g = rot_inv(quat, np.tile(np.array([0, 0, -1.0], np.float32), (self.B, 1)))
        qo = q[:, self.obs_ids] - self.q0_obs
        dqo = dq[:, self.obs_ids]
        last = body_targets[:, self.old_ids].copy()
        last[:, self.leg_in_old] = self.last[:, self.leg_in_old]
        frame = np.concatenate([ang_vel_b, g, self.cmd, qo, dqo, last], -1).astype(np.float32)
        roll = np.concatenate([self.hist[:, 1:], frame[:, None]], 1)
        self.hist = np.where(self.fresh[:, None, None], np.repeat(frame[:, None], 10, 1), roll)
        self.fresh[:] = False
        a = self.pol(np.clip(self.hist.reshape(self.B, -1), -100, 100))
        self.last[:, self.leg_in_old] = a
        return np.clip(a, -100, 100) * 0.25 + self.q0_leg
