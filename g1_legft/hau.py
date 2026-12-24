"""HAU leg policy (.npz from /home/pablo_kevin/g1-leg-policy-) <-> rsl_rl actor, and its observation layout.

The .npz network: x_n = (x - mean) / std, MLP 534-512-256-128-13 (ELU), action a (13: 12 legs + waist yaw),
target = q0 + scale * a. In the fine-tune the actor sees the RAW observation; the normalisation is folded into the
first layer (W' = W / std, b' = b - W' mean), exactly, so iteration 0 of the fine-tune IS the HAU policy.
`export_npz` unfolds it again (same mean / std) and writes an .npz their runtime (and our bench, --loco) load
unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

DEFAULT_NPZ = "/home/pablo_kevin/g1-leg-policy-/policy/v142_378550_rise_policy.npz"
#: frame terms in the .npz order: gyro, gravity, q - q0 (29), dq (29), last action (13), twist (3), bend (2), gate
FRAME_DIMS = [3, 3, 29, 29, 13, 3, 2]


def load(path: str = DEFAULT_NPZ) -> dict:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def layout(P: dict) -> tuple[list[int], int]:
    """(frame term dims incl. the gate slot, history length) of a policy file."""
    dims = list(FRAME_DIMS)
    dims[4] = int(P[f"w{int(P['n_layers']) - 1}"].shape[0])
    obs_dim = int(P["mean"].shape[0])
    fd = sum(dims)
    if obs_dim % fd:
        for g in (9, 7):
            if obs_dim % (fd + g) == 0:
                dims.append(g)
                break
    H = obs_dim // sum(dims)
    assert H * sum(dims) == obs_dim, (obs_dim, dims)
    return dims, H


def folded_layers(P: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    n = int(P["n_layers"])
    W = [np.asarray(P[f"w{i}"], np.float64) for i in range(n)]
    b = [np.asarray(P[f"b{i}"], np.float64) for i in range(n)]
    mean, std = np.asarray(P["mean"], np.float64), np.asarray(P["std"], np.float64)
    W0 = W[0] / std[None, :]
    b0 = b[0] - W0 @ mean
    return [(W0, b0)] + list(zip(W[1:], b[1:]))


def load_into_actor(actor: torch.nn.Sequential, P: dict) -> None:
    """Copy the folded HAU MLP into an rsl_rl MLP (Linear at indices 0, 2, 4, ...)."""
    lins = [m for m in actor if isinstance(m, torch.nn.Linear)]
    L = folded_layers(P)
    assert len(lins) == len(L), (len(lins), len(L))
    with torch.no_grad():
        for m, (W, b) in zip(lins, L):
            assert tuple(m.weight.shape) == W.shape, (m.weight.shape, W.shape)
            m.weight.copy_(torch.as_tensor(W, dtype=m.weight.dtype))
            m.bias.copy_(torch.as_tensor(b, dtype=m.bias.dtype))


def export_npz(actor: torch.nn.Sequential, P: dict, path: str, note: str = "") -> None:
    """Unfold an actor back to the HAU .npz format (all other keys copied from the base file)."""
    lins = [m for m in actor if isinstance(m, torch.nn.Linear)]
    mean, std = np.asarray(P["mean"], np.float64), np.asarray(P["std"], np.float64)
    out = dict(P)
    for i, m in enumerate(lins):
        W = m.weight.detach().cpu().double().numpy()
        b = m.bias.detach().cpu().double().numpy()
        if i == 0:
            b = b + W @ mean
            W = W * std[None, :]
        out[f"w{i}"] = W.astype(np.asarray(P[f"w{i}"]).dtype)
        out[f"b{i}"] = b.astype(np.asarray(P[f"b{i}"]).dtype)
    if note:
        out["finetune_note"] = np.array(note)
    np.savez(path, **out)


def mlp_np(P: dict, x: np.ndarray) -> np.ndarray:
    """Reference forward pass of the .npz (as policy.py: normalise, ELU MLP)."""
    x = (x - P["mean"]) / P["std"]
    n = int(P["n_layers"])
    for i in range(n):
        x = x @ P[f"w{i}"].T + P[f"b{i}"]
        if i < n - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return x
