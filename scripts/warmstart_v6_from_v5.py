#!/usr/bin/env python3
"""Warm start for AppleArmPose-v6 (34 inputs) from an AppleArmPose-v5 checkpoint (37 inputs).

v6 drops v5's input columns 27 (via flag), 28 (fruit flag) and 36 (waist yaw). Each dropped column's contribution
at its v6 value (via 0, fruit 1, waist 0) is folded into the first layer's bias (actor AND critic), through the
checkpoint's own normalizer: b += W[:, c] * (value - mean_c) / (std_c + eps). The new network then gives EXACTLY
v5's output for a v5 input with those three values -- checked here on random inputs before saving.
Normalizers keep the 34 remaining columns' statistics; action noise std as in v5 (or --std); fresh Adam state,
iteration 0.

    ~/miniconda3/envs/env_isaaclab/bin/python scripts/warmstart_v6_from_v5.py \\
        --src logs/rsl_rl/apple_arm_pose_v5/2026-11-13_05-14-18/model_1399.pt
"""
import argparse
import os

import torch

DROP = {27: 0.0, 28: 1.0, 36: 0.0}          # v5 column -> its fixed value in v6
EPS = 1e-2                                   # rsl_rl EmpiricalNormalization default

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--src", required=True)
p.add_argument("--dst", default="logs/rsl_rl/apple_arm_pose_v6/warmstart_v5/model_0.pt")
p.add_argument("--std", type=float, default=None, help="set every action dim's noise std (default: keep v5's)")
args = p.parse_args()

ck = torch.load(args.src, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
n_in = sd["actor.0.weight"].shape[1]
assert n_in == 37, f"expected a 37-input v5 checkpoint, got {n_in}"
keep = [c for c in range(n_in) if c not in DROP]
out = {}
for net in ("actor", "critic"):
    mean = sd[f"{net}_obs_normalizer._mean"][0]
    std = sd[f"{net}_obs_normalizer._std"][0]
    W, b = sd[f"{net}.0.weight"], sd[f"{net}.0.bias"]
    b_new = b.clone()
    for c, val in DROP.items():
        b_new += W[:, c] * (val - mean[c]) / (std[c] + EPS)
    out[f"{net}.0.weight"] = W[:, keep].clone()
    out[f"{net}.0.bias"] = b_new
for k, t in sd.items():
    if k in out:
        continue
    if k.endswith("_obs_normalizer._mean") or k.endswith("_obs_normalizer._var") or k.endswith("_obs_normalizer._std"):
        out[k] = t[:, keep].clone()
    elif k == "std" and args.std is not None:
        out[k] = torch.full_like(t, args.std)
    else:
        out[k] = t.clone()


def forward(state, net, x):
    h = (x - state[f"{net}_obs_normalizer._mean"]) / (state[f"{net}_obs_normalizer._std"] + EPS)
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith(f"{net}.") and k.endswith(".weight")})
    for i, li in enumerate(layers):
        h = h @ state[f"{net}.{li}.weight"].T + state[f"{net}.{li}.bias"]
        if i < len(layers) - 1:
            h = torch.nn.functional.elu(h)
    return h


g = torch.Generator().manual_seed(0)
x = torch.randn(2048, n_in, generator=g) * sd["actor_obs_normalizer._std"] + sd["actor_obs_normalizer._mean"]
for c, val in DROP.items():
    x[:, c] = val
for net in ("actor", "critic"):
    y5 = forward(sd, net, x)
    y6 = forward(out, net, x[:, keep])
    err = float((y5 - y6).abs().max())
    print(f"{net}: max |v5 - v6| on 2048 inputs (via 0, fruit 1, waist 0): {err:.2e}")
    assert err < 1e-4, f"{net} output differs"

groups = ck["optimizer_state_dict"]["param_groups"]
os.makedirs(os.path.dirname(args.dst), exist_ok=True)
torch.save({"model_state_dict": out, "optimizer_state_dict": {"state": {}, "param_groups": groups},
            "iter": 0, "infos": None}, args.dst)
print(f"saved {args.dst}: actor in {out['actor.0.weight'].shape[1]}, std {[round(float(v), 3) for v in out['std']]}")
