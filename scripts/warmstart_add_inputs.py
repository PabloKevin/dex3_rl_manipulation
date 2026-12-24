#!/usr/bin/env python3
"""Warm start from an rsl_rl actor-critic checkpoint, optionally with NEW INPUT COLUMNS appended (zero weights in the
first layer of actor and critic, normalizer mean 0 / std 1): the new network acts exactly as the source for any value
of the new inputs -- checked on random inputs before saving. Fresh Adam state, iteration 0.

    # v65 from v6 (same inputs)
    python scripts/warmstart_add_inputs.py --src logs/rsl_rl/apple_arm_pose_v6/2026-12-14_07-57-31_v6/model_1399.pt \\
        --dst logs/rsl_rl/apple_arm_pose_v65/warmstart_v6/model_0.pt
    # v7 from v65 (+3 trunk inputs)
    python scripts/warmstart_add_inputs.py --src <v65 model> --dst logs/rsl_rl/apple_arm_pose_v7/warmstart_v65/model_0.pt --add 3
"""
import argparse
import os

import torch

EPS = 1e-2

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--src", required=True)
p.add_argument("--dst", required=True)
p.add_argument("--add", type=int, default=0, help="input columns appended (zero weights)")
p.add_argument("--std", type=float, default=None, help="set every action dim's noise std")
args = p.parse_args()

ck = torch.load(args.src, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
n_in = sd["actor.0.weight"].shape[1]
A = args.add
out = {}
for k, t in sd.items():
    if A and k.endswith(".0.weight") and (k.startswith("actor.") or k.startswith("critic.")):
        out[k] = torch.cat([t, torch.zeros(t.shape[0], A)], dim=1)
    elif A and k.endswith("_obs_normalizer._mean"):
        out[k] = torch.cat([t, torch.zeros(t.shape[0], A)], dim=1)
    elif A and (k.endswith("_obs_normalizer._var") or k.endswith("_obs_normalizer._std")):
        out[k] = torch.cat([t, torch.ones(t.shape[0], A)], dim=1)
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
xn = torch.cat([x, torch.randn(2048, A, generator=g)], dim=1)
for net in ("actor", "critic"):
    err = float((forward(sd, net, x) - forward(out, net, xn)).abs().max())
    print(f"{net}: max |src - new| on 2048 inputs (new columns random): {err:.2e}")
    assert err < 1e-4
groups = ck["optimizer_state_dict"]["param_groups"]
os.makedirs(os.path.dirname(args.dst), exist_ok=True)
torch.save({"model_state_dict": out, "optimizer_state_dict": {"state": {}, "param_groups": groups},
            "iter": 0, "infos": None}, args.dst)
print(f"saved {args.dst}: inputs {n_in} -> {out['actor.0.weight'].shape[1]}")
