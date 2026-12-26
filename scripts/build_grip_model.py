"""Grip-quality world model (2026-12-26): P(the apple survives the detach + the carry + the deposit | the grasp
as the robot senses it right after the close). Robot-available features only: the thumb / index joint angles, the
thumb pad forces, the joint-angle fit's offset estimate and blocked-finger flag, the regrasps so far. Trained on
the bench CSVs (logs/v7_work/bench/*.csv): rows that closed on the apple and then either deposited or failed while
holding it (detach, twist, carry, deposit). Grouped CV (by bench x seed) for the AUC, then a fit on everything.

usage: python scripts/build_grip_model.py [--out envs/assets/grip_model.pt]
"""
import argparse
import csv
import glob
import math

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--bench_dir", default="logs/v7_work/bench")
p.add_argument("--out", default="envs/assets/grip_model.pt")
p.add_argument("--epochs", type=int, default=400)
a = p.parse_args()

F = ["close_q_t1", "close_q_t2", "close_q_i1", "close_pad_t1", "close_pad_t2", "fit_off_cm", "blk_T", "blk_I", "blk_M", "regrasps"]


def blocked3(s):
    """the fit's blocked string ('TIM' = thumb, index, middle on the apple; lower case = closed on air) -> 3 floats,
    -1 each when there was no fit"""
    s = (s or "").strip()
    if len(s) != 3:
        return [-1.0, -1.0, -1.0]
    return [float(ch.isupper()) for ch in s]
HOLD_FAILS = ("detach", "rtwist", "twist", "to_dep", "deposit", "check", "carry_up", "settle", "flip", "tilt", "return")


def num(x, d=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


X, y, g = [], [], []
for f in sorted(glob.glob(f"{a.bench_dir}/*.csv")):
    try:
        rows = list(csv.DictReader(open(f)))
    except Exception:
        continue
    if not rows or "close_pad_t1" not in rows[0] or "fit0_off_cm" not in rows[0]:
        continue
    for r in rows:
        if r["close_pad_t1"] == "":
            continue
        dep = r["deposited"] == "1"
        if not dep and r.get("fail_state", "") not in HOLD_FAILS:
            continue
        k = int(num(r.get("regrasps", ""), 0) or 0)
        off = num(r.get(f"fit{min(k, 2)}_off_cm", ""))
        if math.isnan(off):
            off = num(r.get("fit0_off_cm", ""))
        bl = r.get(f"fit{min(k, 2)}_blocked", r.get("fit0_blocked", ""))
        x = [num(r["close_q_t1"]), num(r["close_q_t2"]), num(r["close_q_i1"]), num(r["close_pad_t1"]),
             num(r["close_pad_t2"]), off, *blocked3(bl), float(k)]
        X.append(x)
        y.append(float(dep))
        g.append(f"{f}:{r.get('seed', '')}")
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)
miss = np.isnan(X)
X[miss] = -1.0
print(f"{len(y)} grasps, {y.mean() * 100:.1f}% deposited; missing values {miss.sum()}")


def train(Xt, yt, epochs):
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(len(F), 32), torch.nn.ELU(), torch.nn.Linear(32, 32), torch.nn.ELU(),
                              torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    xt = torch.tensor((Xt - mu) / sd)
    yt_ = torch.tensor(yt).unsqueeze(-1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt_)
        loss.backward()
        opt.step()
    return net, mu, sd


def predict(m, Xs):
    net, mu, sd = m
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor((Xs - mu) / sd))).squeeze(-1).numpy()


def auc(yv, pv):
    o = np.argsort(pv)
    r = np.empty(len(pv))
    r[o] = np.arange(1, len(pv) + 1)
    npos = yv.sum()
    nneg = len(yv) - npos
    return (r[yv == 1].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1)


torch.manual_seed(0)
groups = np.array(g)
ug = np.unique(groups)
rng = np.random.RandomState(0)
rng.shuffle(ug)
fold = {u: k % 5 for k, u in enumerate(ug)}
fid = np.array([fold[u] for u in groups])
pcv = np.zeros(len(y))
for k in range(5):
    m = train(X[fid != k], y[fid != k], a.epochs)
    pcv[fid == k] = predict(m, X[fid == k])
print(f"grouped 5-fold AUC {auc(y, pcv):.3f}, Brier {np.mean((pcv - y) ** 2):.3f}")
for q in (0.5, 0.6, 0.7, 0.8):
    s = pcv < q
    print(f"  p < {q}: flagged {s.sum()} ({s.mean() * 100:.0f}%), their failure {100 * (1 - y[s].mean()) if s.any() else 0:.0f}%, "
          f"the others' {100 * (1 - y[~s].mean()):.0f}%")
net, mu, sd = train(X, y, a.epochs)
torch.save({"features": F, "state_dict": net.state_dict(), "mean": mu, "std": sd, "n": len(y),
            "cv_auc": float(auc(y, pcv)), "dims": [len(F), 32, 32, 1]}, a.out)
print("saved", a.out)
