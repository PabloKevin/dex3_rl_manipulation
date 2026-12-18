"""Documentation statistics for the harvest milestone bench (CPU only).

Reads the bench CSVs (one row per tree) and the per-step trace npz files written by
play_harvest_robot.py --trace_dir, and writes markdown tables + static PNG figures.

  python scripts/doc_stats.py --csv logs/harvest_v6/LBa.csv logs/harvest_v6/LBb.csv \
      --traces logs/harvest_v6/traces/LB --out docs/harvest_milestone
"""
import argparse, glob, os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- palette (dataviz reference instance, light mode, static images) ----
S1, S2, S3, S4, S5, S6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OK_C, FAIL_C = S1, S2          # outcome identity (secondary encoding: marker o / x)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
    "lines.linewidth": 2, "axes.axisbelow": True})

# earlier milestones (80 trees, seeds 11-15, same tree generator)
MILESTONES = [("v5 reach + aim map", "D2_v5_aim.csv"), ("v6 reach (visibility)", "H2_v6_aim.csv"),
              ("synchronous 3-finger close", "L1_sync_preload.csv"), ("approach waypoint", "P05_rb05.csv"),
              ("thumb tip, small apples", "T5_small39.csv"), ("palm push-in", "P_deep0.csv"),
              ("twist + slow pull", ("TW80a.csv", "TW80b.csv")), ("walking (Q<0.5)", ("WK3a.csv", "WK3b.csv"))]

FAIL_GROUP = {  # bench fail state -> documented phase
    "start": "power-on / walk", "escape": "power-on / walk", "walk": "power-on / walk",
    "to_ready": "reach", "approach": "reach", "pregrasp": "grasp (close)", "grasp": "grasp (close)",
    "regrasp": "grasp (close)", "twist": "detach (twist/pull)", "rtwist": "detach (twist/pull)",
    "jtwist": "detach (twist/pull)", "roll": "detach (twist/pull)", "detach": "detach (twist/pull)",
    "return": "transport", "check": "transport", "to_home": "transport", "waist_dep": "transport",
    "to_dep": "transport", "deposit": "deposit", "release": "deposit", "back": "deposit"}
PHASES = ["power-on / walk", "reach", "grasp (close)", "detach (twist/pull)", "transport", "deposit", "timeout / other"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def pct(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100*p:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"


def desc(s, unit=""):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return dict(n=0)
    return dict(n=len(s), mean=s.mean(), sd=s.std(), median=s.median(), p5=s.quantile(.05),
                p25=s.quantile(.25), p75=s.quantile(.75), p95=s.quantile(.95), max=s.max())


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def f(x, nd=1):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def desc_rows(d, spec):
    rows = []
    for col, label, nd in spec:
        if col not in d:
            continue
        s = desc(d[col])
        if s["n"] == 0:
            continue
        rows.append([label, s["n"], f(s["mean"], nd), f(s["sd"], nd), f(s["median"], nd), f(s["p5"], nd),
                     f(s["p95"], nd), f(s["max"], nd)])
    return md_table(rows, ["metric", "n", "mean", "SD", "median", "P5", "P95", "max"])


def phase_of(r):
    if r.deposited == 1:
        return "deposited"
    fs = r.get("fail_state")
    if isinstance(fs, str) and fs in FAIL_GROUP:
        return FAIL_GROUP[fs]
    return "timeout / other"


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--traces", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench_dir", default="logs/harvest_v6")
    ap.add_argument("--walk_dist", type=float, default=0.52)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = pd.concat([pd.read_csv(c) for c in a.csv], ignore_index=True)
    d = d.copy()
    d["walked"] = (pd.to_numeric(d.get("walks"), errors="coerce").fillna(0) > 0).astype(int)
    d["phase"] = d.apply(phase_of, axis=1)
    n, k = len(d), int(d.deposited.sum())
    md = [f"# Harvest milestone bench statistics\n", f"Trees: {n}, seeds {d.seed.min()}-{d.seed.max()} "
          f"({d.seed.nunique()} seeds x {d.groupby('seed').size().max()} envs). 95% intervals are Wilson.\n"]

    # ---------------- T1 headline ----------------
    nw = int(d.walked.sum())
    fell = int(pd.to_numeric(d.get("fell"), errors="coerce").fillna(0).sum())
    rows = [["harvest success (apple in basket)", pct(k, n)],
            ["trees needing a walk", pct(nw, n)],
            ["success | no walk", pct(int(d[d.walked == 0].deposited.sum()), n - nw)],
            ["success | walked", pct(int(d[d.walked == 1].deposited.sum()), nw) if nw else "-"],
            ["robot falls", pct(fell, n)],
            ["neighbour apples knocked off (trees with >= 1)",
             pct(int((pd.to_numeric(d.neighbours_knocked, errors='coerce').fillna(0) > 0).sum()), n)],
            ["apple force above bruise threshold",
             pct(int((d.apple_force_max_N > d.damage_thr_N).sum()), int(d.apple_force_max_N.notna().sum()))]]
    md += ["## T1 Headline\n", md_table(rows, ["measure", "value [95% CI]"]), ""]

    # ---------------- T2 per seed ----------------
    rows = []
    for s, g in d.groupby("seed"):
        rows.append([s, f"{int(g.deposited.sum())}/{len(g)}", int(g.walked.sum()),
                     f(g.t_deposited.median(), 1) if "t_deposited" in g else ""])
    md += ["## T2 Per seed\n", md_table(rows, ["seed", "deposited", "walks", "median cycle s"]), ""]
    sd = d.groupby("seed").deposited.mean()
    md += [f"Per-seed success: mean {100*sd.mean():.1f}%, SD {100*sd.std():.1f} pp, "
           f"min {100*sd.min():.0f}%, max {100*sd.max():.0f}%.\n"]

    # ---------------- T3 milestone ladder ----------------
    rows, ladder = [], []
    for name, fn in MILESTONES:
        fns = fn if isinstance(fn, tuple) else (fn,)
        paths = [os.path.join(a.bench_dir, x) for x in fns]
        if not all(os.path.exists(p) for p in paths):
            continue
        m = pd.concat([pd.read_csv(p) for p in paths])
        kk, nn = int(m.deposited.sum()), len(m)
        ladder.append((name, kk, nn))
        rows.append([name, pct(kk, nn)])
    sub = d[d.seed.between(11, 15)]
    if len(sub):
        ladder.append(("this bench, seeds 11-15", int(sub.deposited.sum()), len(sub)))
        rows.append(["**this bench, seeds 11-15**", pct(int(sub.deposited.sum()), len(sub))])
    ladder.append((f"this bench, all {d.seed.nunique()} seeds", k, n))
    rows.append([f"**this bench, all {d.seed.nunique()} seeds**", pct(k, n)])
    md += ["## T3 Milestone ladder (same tree generator; earlier rows seeds 11-15)\n",
           md_table(rows, ["stage", "success [95% CI]"]), ""]

    # ---------------- T4 loss by phase ----------------
    fails = d[d.deposited == 0]
    cnt = fails.phase.value_counts()
    rows = [[p, int(cnt.get(p, 0)), f"{100*cnt.get(p,0)/n:.1f}%"] for p in PHASES if cnt.get(p, 0)]
    md += ["## T4 Losses by phase\n", md_table(rows, ["phase", "trees", "% of all trees"]), ""]
    if "outcome" in fails:
        oc = fails.outcome.fillna("").value_counts()
        md += [md_table([[o or "(blank)", c] for o, c in oc.items()], ["bench outcome tag", "trees"]), ""]

    # ---------------- T5 success by condition ----------------
    def by(col, bins, labels, title):
        x = pd.to_numeric(d[col], errors="coerce")
        cat = pd.cut(x, bins, labels=labels)
        r = []
        for lab in labels:
            g = d[cat == lab]
            if len(g):
                r.append([title, lab, pct(int(g.deposited.sum()), len(g))])
        return r
    rows = []
    rows += by("apple_r_mm", [0, 39, 43, 99], ["small (< 39 mm)", "medium (39-43)", "large (> 43)"], "apple radius")
    rows += by("dist_sh", [0, .40, .45, .50, .55, 9], ["< 0.40 m", "0.40-0.45", "0.45-0.50", "0.50-0.55", ">= 0.55"],
               "shoulder distance")
    rows += by("z_sh", [-9, -.2, 0, .15, 9], ["< -0.20 m", "-0.20-0", "0-0.15", ">= 0.15"], "height vs shoulder")
    rows += by("aim_q", [-1, .5, .8, .9, 2], ["< 0.5", "0.5-0.8", "0.8-0.9", ">= 0.9"], "aim-map Q")
    rows += by("regrasps", [-1, 0, 99], ["0", ">= 1"], "regrasps")
    rows += by("walked", [-1, 0, 1], ["no", "yes"], "walked")
    md += ["## T5 Success by condition\n", md_table(rows, ["factor", "level", "success [95% CI]"]), ""]

    # ---------------- T6 timing ----------------
    dd = d[d.deposited == 1]
    md += ["## T6 Cycle time (deposited trees, s)\n", desc_rows(dd, [
        ("t_deposited", "power-on to apple in basket", 1), ("t_escape", "power-on escape", 2),
        ("t_walk", "walking", 1), ("t_reach", "reach (ready + approach)", 1), ("t_grasp", "grasp (close + regrasp)", 1),
        ("t_twist", "twist", 1), ("t_detach", "pull / detach", 1), ("t_transport", "transport + deposit", 1)]), ""]

    # ---------------- T7 grasp quality ----------------
    md += ["## T7 Reach and grasp quality\n", desc_rows(d, [
        ("reach_err_cm", "reach end error (cm)", 2), ("close_off_cm", "apple offset from pocket at close (cm)", 2),
        ("appr_push_cm", "apple pushed during approach (cm)", 2), ("grip_detach_N", "grip force at detach (N)", 1),
        ("grip_min_transport_N", "min grip force in transport (N)", 1), ("apple_force_max_N", "peak link-apple force (N)", 1),
        ("land_cm", "landing distance from basket centre (cm)", 1)]),
        ""]
    if "damage_thr_N" in d:
        mg = (d.damage_thr_N - d.apple_force_max_N).dropna()
        md += [f"Bruise margin (threshold - peak force): median {mg.median():.1f} N, P5 {mg.quantile(.05):.1f} N, "
               f"{int((mg < 0).sum())}/{len(mg)} trees over the threshold.\n"]

    # ---------------- T8 walking + balance ----------------
    w = d[d.walked == 1]
    md += ["## T8 Walking and balance\n", desc_rows(d, [
        ("walk1_cm", "planned step length (cm)", 1), ("walk1_err_cm", "step end error (cm)", 1),
        ("walkback_err_cm", "return step error (cm)", 1), ("walk_s", "walking time per tree (s)", 1),
        ("loco_tilt_max_deg", "max torso tilt, all trees (deg)", 1), ("loco_drift_max_cm", "max base drift, all trees (cm)", 1)]),
        f"\nWalked on {len(w)}/{n} trees ({100*len(w)/n:.1f}%); falls {fell}.\n"]

    # ---------------- T9 escape + smoothness ----------------
    md += ["## T9 Power-on escape and arm smoothness\n", desc_rows(d, [
        ("esc_lag", "escape max tracking lag (rad)", 3), ("esc_qd", "escape max joint speed (rad/s)", 2),
        ("esc_s", "escape duration (s)", 2), ("arm_qd_max", "arm max joint speed (rad/s)", 2),
        ("arm_qdd_max", "arm max joint accel (rad/s^2)", 1), ("arm_jerk_rms", "arm RMS jerk (rad/s^3)", 1)]), ""]
    if "esc_name" in d:
        rows = [[nm, len(g), f(pd.to_numeric(g.esc_lag).max(), 3), f"{int(g.deposited.sum())}/{len(g)}"]
                for nm, g in d.groupby("esc_name")]
        md += [md_table(rows, ["limp start pose", "trees", "max lag rad", "deposited"]), ""]

    # ================= figures =================
    figs = []
    # F1 apple positions top + side
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for okv, c, mk, lab in [(1, OK_C, "o", "deposited"), (0, FAIL_C, "x", "failed")]:
        g = d[d.deposited == okv]
        kw = dict(c=c, marker=mk, s=18 if mk == "o" else 26, linewidths=1.4 if mk == "x" else 0.8, label=lab)
        if mk == "o":
            kw.update(edgecolors="white")
        ax[0].scatter(g.y_sh, g.x_sh, **kw)
        ax[1].scatter(g.dist_sh, g.z_sh, **kw)
    th = np.linspace(-np.pi, np.pi, 200)
    ax[0].plot(a.walk_dist * np.sin(th), a.walk_dist * np.cos(th), color=INK2, lw=1, ls="--")
    ax[0].text(0.02, a.walk_dist + 0.01, f"walk trigger {a.walk_dist:.2f} m", color=INK2, fontsize=8)
    ax[0].set(xlabel="lateral y from shoulder (m)", ylabel="forward x from shoulder (m)", title="Apple positions, top view")
    ax[0].set_aspect("equal")
    ax[0].set_xlim(min(d.y_sh.min(), -0.1) - 0.08, max(d.y_sh.max(), 0.1) + 0.08)
    ax[0].set_ylim(min(d.x_sh.min(), 0.1) - 0.08, max(d.x_sh.max(), a.walk_dist) + 0.06)
    ax[0].invert_xaxis()
    ax[1].axvline(a.walk_dist, color=INK2, lw=1, ls="--")
    ax[1].set(xlabel="distance from shoulder (m)", ylabel="height vs shoulder (m)", title="Side view")
    ax[1].legend(loc="upper right")
    figs.append(save(fig, a.out, "F1_apple_positions.png"))

    # F2 success vs distance with CI
    bins = np.arange(0.25, 0.70, 0.05)
    x = pd.to_numeric(d.dist_sh, errors="coerce")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for lo in bins[:-1]:
        g = d[(x >= lo) & (x < lo + 0.05)]
        if len(g) < 3:
            continue
        p, l, h = wilson(int(g.deposited.sum()), len(g))
        ax.errorbar(lo + 0.025, 100 * p, yerr=[[100 * (p - l)], [100 * (h - p)]], fmt="o", color=S1, ms=6,
                    ecolor=S1, elinewidth=1.2, capsize=3, mec="white")
        ax.text(lo + 0.025, 100 * l - 4, f"n={len(g)}", ha="center", va="top", fontsize=7, color=INK2)
    ax.axvline(a.walk_dist, color=INK2, lw=1, ls="--")
    ax.text(a.walk_dist + 0.005, 8, "walk trigger", color=INK2, fontsize=8)
    ax.set(xlabel="apple distance from shoulder (m)", ylabel="success (%)", ylim=(0, 105),
           title="Success vs reach distance (95% Wilson CI)")
    figs.append(save(fig, a.out, "F2_success_vs_distance.png"))

    # F3 milestone ladder
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(ladder) + 0.8))
    for i, (nm, kk, nn) in enumerate(ladder):
        p, l, h = wilson(kk, nn)
        last = nm.startswith("this bench")
        ax.barh(i, 100 * p, color=S1 if last else "#9dc8f7", height=0.62)
        ax.plot([100 * l, 100 * h], [i, i], color=INK, lw=1.2)
        ax.text(100 * h + 1, i, f"{100*p:.0f}%  ({kk}/{nn})", va="center", fontsize=8, color=INK)
    ax.axvline(90, color=INK2, lw=1, ls="--")
    ax.set_yticks(range(len(ladder)), [x[0] for x in ladder])
    ax.invert_yaxis()
    ax.set(xlim=(0, 110), xlabel="harvest success (%)", title="Milestone ladder")
    ax.grid(axis="y", visible=False)
    figs.append(save(fig, a.out, "F3_milestone_ladder.png"))

    # F4 loss by phase
    lc = [(p, int(cnt.get(p, 0))) for p in PHASES if cnt.get(p, 0)]
    lc.sort(key=lambda t: -t[1])
    if lc:
        fig, ax = plt.subplots(figsize=(6, 0.4 * len(lc) + 0.9))
        ax.barh(range(len(lc)), [c for _, c in lc], color=S2, height=0.6)
        for i, (_, c) in enumerate(lc):
            ax.text(c + 0.2, i, f"{c} ({100*c/n:.1f}%)", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(lc)), [p for p, _ in lc])
        ax.invert_yaxis()
        ax.set(xlabel="failed trees", title=f"Where the {n-k} failures happened (of {n} trees)")
        ax.grid(axis="y", visible=False)
        figs.append(save(fig, a.out, "F4_losses_by_phase.png"))

    # F5 cycle time: stacked median bar + CDF (two panels, one axis each)
    parts = [("t_escape", "escape"), ("t_walk", "walk"), ("t_reach", "reach"), ("t_grasp", "grasp"),
             ("t_twist", "twist"), ("t_detach", "pull"), ("t_transport", "transport + deposit")]
    parts = [(c, l) for c, l in parts if c in dd]
    cols = [S1, S2, S3, S4, S5, S6, "#6a4ce2"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    left = 0
    for j, (c, l) in enumerate(parts):
        v = float(pd.to_numeric(dd[c], errors="coerce").fillna(0).mean())
        ax[0].barh(0, v, left=left, color=cols[j], height=0.5, edgecolor="white", linewidth=2, label=l)
        if v > 1.2:
            ax[0].text(left + v / 2, 0, f"{v:.1f}", ha="center", va="center", fontsize=8,
                       color="#0b0b0b" if cols[j] in (S4, S5) else "white")
        left += v
    ax[0].set(yticks=[], xlabel="mean seconds (deposited trees)", title="Where the cycle time goes")
    ax[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
    ax[0].grid(axis="y", visible=False)
    for okv, c, ls, lab in [(0, INK, "-", "no walk"), (1, INK2, "--", "walked")]:
        t = np.sort(pd.to_numeric(dd[dd.walked == okv].t_deposited, errors="coerce").dropna())
        if len(t):
            ax[1].step(t, np.arange(1, len(t) + 1) / len(t) * 100, where="post", color=c, ls=ls,
                       label=f"{lab} (n={len(t)})")
    ax[1].set(xlabel="power-on to apple in basket (s)", ylabel="% of deposited trees", title="Cycle time CDF")
    ax[1].legend(loc="lower right")
    figs.append(save(fig, a.out, "F5_cycle_time.png"))

    # F6 quality histograms (small multiples)
    hs = [("reach_err_cm", "reach end error (cm)"), ("close_off_cm", "apple offset at close (cm)"),
          ("appr_push_cm", "apple pushed on approach (cm)"), ("grip_min_transport_N", "min grip in transport (N)"),
          ("land_cm", "landing from basket centre (cm)"), ("walk1_err_cm", "walk step error (cm)")]
    hs = [h for h in hs if h[0] in d and pd.to_numeric(d[h[0]], errors="coerce").notna().sum() >= 3]
    if hs:
        nc = 3
        nr = math.ceil(len(hs) / nc)
        fig, axs = plt.subplots(nr, nc, figsize=(10, 2.6 * nr))
        axs = np.atleast_1d(axs).ravel()
        for axh, (c, lab) in zip(axs, hs):
            v = pd.to_numeric(d[c], errors="coerce")
            for okv, col, nm in [(1, OK_C, "deposited"), (0, FAIL_C, "failed")]:
                vv = v[d.deposited == okv].dropna()
                if len(vv):
                    axh.hist(vv, bins=20, range=(v.min(), v.quantile(.99) + 1e-6), color=col, alpha=0.85,
                             label=nm, edgecolor="white", linewidth=1)
            axh.axvline(v.median(), color=INK, lw=1, ls=":")
            axh.set(title=lab, ylabel="trees")
        axs[0].legend()
        for axh in axs[len(hs):]:
            axh.axis("off")
        fig.tight_layout()
        figs.append(save(fig, a.out, "F6_quality_histograms.png"))

    # F7 walk step vectors
    if len(w) and "walk1_cm" in w:
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        ax.scatter(w.walk1_cm, w.walk1_err_cm, c=np.where(w.deposited == 1, OK_C, FAIL_C), s=30, edgecolors="white")
        ax.set(xlabel="planned step length (cm)", ylabel="step end error (cm)", title="Walking steps")
        figs.append(save(fig, a.out, "F7_walk_steps.png"))

    # F8 per-seed success with CI
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, (s, g) in enumerate(d.groupby("seed")):
        p, l, h = wilson(int(g.deposited.sum()), len(g))
        ax.errorbar(i, 100 * p, yerr=[[100 * (p - l)], [100 * (h - p)]], fmt="o", color=S1, ms=5, capsize=2,
                    elinewidth=1, mec="white")
    ax.axhline(100 * k / n, color=INK, lw=1)
    ax.text(len(sd) - 0.5, 100 * k / n + 1.5, f"pooled {100*k/n:.1f}%", ha="right", fontsize=8, color=INK)
    ax.axhline(90, color=INK2, lw=1, ls="--")
    ax.set_xticks(range(len(sd)), [str(s) for s in sd.index], fontsize=7)
    ax.set(xlabel="seed (16 trees each)", ylabel="success (%)", ylim=(0, 105), title="Per-seed success (95% CI)")
    figs.append(save(fig, a.out, "F8_per_seed.png"))

    # F9 smoothness distributions
    sm = [("arm_qd_max", "max joint speed (rad/s)"), ("arm_jerk_rms", "RMS jerk (rad/s^3)"),
          ("esc_lag", "escape max lag (rad)"), ("loco_tilt_max_deg", "max torso tilt (deg)")]
    sm = [s for s in sm if s[0] in d and pd.to_numeric(d[s[0]], errors="coerce").notna().sum() >= 3]
    if sm:
        fig, axs = plt.subplots(1, len(sm), figsize=(2.6 * len(sm), 2.6))
        for axh, (c, lab) in zip(np.atleast_1d(axs), sm):
            v = pd.to_numeric(d[c], errors="coerce").dropna()
            axh.hist(v, bins=20, color=S1, edgecolor="white", linewidth=1)
            axh.axvline(v.median(), color=INK, lw=1, ls=":")
            axh.set(title=lab, ylabel="trees")
        fig.tight_layout()
        figs.append(save(fig, a.out, "F9_smoothness.png"))

    # F10 example trace
    if a.traces:
        tr = sorted(glob.glob(os.path.join(a.traces, "*.npz")))
        pick = None
        for p in tr:
            z = np.load(p, allow_pickle=True)
            if int(z["deposited"]) == 1:
                pick = (p, z)
                break
        if pick:
            p, z = pick
            D, C, NM = z["data"], list(z["cols"]), list(z["names"])
            col = lambda nmc: D[:, C.index(nmc)]
            t, st = col("t"), col("state").astype(int)
            fig, axs = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True,
                                    gridspec_kw=dict(height_ratios=[2, 1.4, 0.5]))
            for j, (qi, lab, c) in enumerate([(0, "shoulder pitch", S1), (1, "shoulder roll", S2), (3, "elbow", S3)]):
                axs[0].plot(t, col(f"q{qi}"), color=c, label=lab)
                axs[0].plot(t, col(f"qcmd{qi}"), color=c, lw=1, ls="--")
            axs[0].set(ylabel="joint angle (rad)", title=f"Example episode ({os.path.basename(p)}): "
                       "measured (solid) vs commanded (dashed)")
            axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
            axs[0].set_title(axs[0].get_title(loc="left"), loc="left", pad=28)
            for nmc, lab, c in [("f_thumb", "thumb", S1), ("f_index", "index", S2), ("f_middle", "middle", S3)]:
                axs[1].plot(t, col(nmc), color=c, label=lab, lw=1.5)
            axs[1].set(ylabel="pad force (N)")
            axs[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
            # state band
            ch = np.r_[0, np.nonzero(np.diff(st))[0] + 1, len(st)]
            groups = {"escape": S5, "walk": S4, "reach": S1, "grasp": S3, "detach": S2, "transport": "#6a4ce2"}
            for a0, a1 in zip(ch[:-1], ch[1:]):
                nm = NM[st[a0]] if st[a0] < len(NM) else "?"
                g = FAIL_GROUP.get(nm, "")
                key = {"power-on / walk": "walk" if nm == "walk" else "escape", "reach": "reach",
                       "grasp (close)": "grasp", "detach (twist/pull)": "detach", "transport": "transport",
                       "deposit": "transport"}.get(g)
                if key is None:
                    continue
                axs[2].axvspan(t[a0], t[min(a1, len(t) - 1)], color=groups[key], lw=0)
            for key, c in groups.items():
                axs[2].plot([], [], color=c, lw=6, label=key)
            axs[2].set(yticks=[], xlabel="time (s)")
            axs[2].legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.9), fontsize=8)
            axs[2].grid(False)
            figs.append(save(fig, a.out, "F10_example_trace.png"))

    with open(os.path.join(a.out, "tables.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print("figures:", *figs, sep="\n  ")


if __name__ == "__main__":
    main()
