#!/usr/bin/env python3
"""Export the harvest chain's torch networks to numpy npz for the MuJoCo bench (run in env_isaaclab, CPU):
the Unitree walker, the v6.5 arm-pose policy (normalisation kept) and the aim map (outcome model + its meta).

  CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/env_isaaclab/bin/python mj_harvest/export_nets.py
"""
import json
import os

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "mj_harvest/assets")
V65 = "logs/rsl_rl/apple_arm_pose_v65/2026-12-23_06-41-32_v65/exported/policy.pt"


def lin(sd, prefix):
    ks = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith(prefix) and k.endswith("weight")}, key=lambda s: int(s.split(".")[-1]))
    return [(sd[k + ".weight"].numpy(), sd[k + ".bias"].numpy()) for k in ks]


def save(name, layers, **extra):
    d = {f"W{i}": w for i, (w, b) in enumerate(layers)} | {f"b{i}": b for i, (w, b) in enumerate(layers)}
    np.savez(os.path.join(OUT, name), n=len(layers), **d, **extra)
    print("saved", name, [w.shape for w, _ in layers])


def main():
    os.makedirs(OUT, exist_ok=True)
    loco = torch.jit.load(os.path.join(REPO, "envs/assets/unitree_wholebody_loco.pt"), map_location="cpu")
    save("unitree_loco.npz", lin(loco.state_dict(), ""))
    arm = torch.jit.load(os.path.join(REPO, V65), map_location="cpu")
    sd = arm.state_dict()
    save("arm_v65.npz", lin(sd, "actor."), mean=sd["mean"].numpy()[0], std=sd["std"].numpy()[0] + 0.01)
    a = torch.load(os.path.join(REPO, "envs/assets/aim_map_v65.pt"), map_location="cpu", weights_only=False)
    sd = {k: v for k, v in a["state_dict"].items()}
    print("aim state_dict", {k: tuple(v.shape) for k, v in sd.items()})
    meta = {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in a.items() if k != "state_dict"}
    pre = sorted({k.rsplit(".", 2)[0] if k.count(".") > 1 else "" for k in sd})
    layers = lin(sd, pre[0] + "." if pre[0] else "")
    save("aim_v65.npz", layers, mean=a["mean"].numpy(), std=a["std"].numpy())
    json.dump(meta, open(os.path.join(OUT, "aim_v65_meta.json"), "w"), indent=1, default=str)
    # self-check against torch
    x = torch.randn(5, 34)
    y = arm(x).detach().numpy()
    z = np.load(os.path.join(OUT, "arm_v65.npz"))
    h = (x.numpy() - z["mean"]) / z["std"]
    for i in range(int(z["n"])):
        h = h @ z[f"W{i}"].T + z[f"b{i}"]
        if i < int(z["n"]) - 1:
            h = np.where(h > 0, h, np.exp(np.minimum(h, 0)) - 1)
    print("arm check max err", float(np.abs(h - y).max()))


if __name__ == "__main__":
    main()
