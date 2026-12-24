#!/usr/bin/env python3
"""Export an rsl_rl actor (+ its observation normaliser) to TorchScript WITHOUT the simulator:
<run>/exported/policy.pt, the same function as play.py's export (normalise with the checkpoint's mean / std (eps 1e-2),
ELU MLP). Checked against an existing export when --check is given.

    python scripts/export_jit_offline.py logs/rsl_rl/apple_arm_pose_v8/<run>/model_799.pt [--check other/policy.pt]
"""
import argparse, os
import torch

p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("--check", default=None); a = p.parse_args()
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
lin = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight")})


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for j, i in enumerate(lin):
            W = sd[f"actor.{i}.weight"]
            m = torch.nn.Linear(W.shape[1], W.shape[0]); m.weight.data.copy_(W); m.bias.data.copy_(sd[f"actor.{i}.bias"])
            layers.append(m)
            if j < len(lin) - 1:
                layers.append(torch.nn.ELU())
        self.actor = torch.nn.Sequential(*layers)
        has = "actor_obs_normalizer._mean" in sd
        self.register_buffer("mean", sd["actor_obs_normalizer._mean"] if has else torch.zeros(1, sd[f"actor.{lin[0]}.weight"].shape[1]))
        self.register_buffer("std", sd["actor_obs_normalizer._std"] if has else torch.ones(1, sd[f"actor.{lin[0]}.weight"].shape[1]))

    def forward(self, x):
        return self.actor((x - self.mean) / (self.std + 1e-2))


m = torch.jit.script(Policy().eval())
out = os.path.join(os.path.dirname(a.ckpt), "exported", "policy.pt")
os.makedirs(os.path.dirname(out), exist_ok=True)
m.save(out)
print("saved", out)
if a.check:
    ref = torch.jit.load(a.check, map_location="cpu")
    x = torch.randn(512, m.mean.shape[1]) * 2
    print("max |new - ref|", float((m(x) - ref(x)).abs().max()))
