"""Esquemas propios del capítulo 2."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Arc
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 10, "mathtext.fontset": "stixsans"})
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras"); B, G, A = "#1f5f8b", "#555555", "#b5482a"
def arr(ax, a, b, c="k", lw=1.6): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0))
# lazo agente-entorno
f, ax = plt.subplots(figsize=(6.3, 2.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
for x, w, t in ((.3, 2.9, "**Agente**\npolítica $\\pi_\\theta(a_t\\,|\\,o_t)$"), (6.6, 3.1, "**Entorno**\nrobot, árbol y manzana")):
    a, b = t.replace("**", "").split("\n"); ax.add_patch(FancyBboxPatch((x, 1.5), w, 1.6, boxstyle="round,pad=0.05", fc="#eef4f8", ec=B, lw=1.4))
    ax.text(x + w / 2, 2.62, a, ha="center", va="center", weight="bold"); ax.text(x + w / 2, 2.0, b, ha="center", va="center")
ax.plot([1.75, 1.75, 8.15], [3.15, 4.0, 4.0], color="k", lw=1.6); arr(ax, (8.15, 4.0), (8.15, 3.15)); ax.text(4.95, 4.13, "acción $a_t$: objetivos de posición articular", ha="center", va="bottom")
ax.plot([8.15, 8.15, 1.75], [1.45, .65, .65], color="k", lw=1.6); arr(ax, (1.75, .65), (1.75, 1.45)); ax.text(4.95, .75, "observación $o_{t+1}$ y recompensa $r_{t+1}$", ha="center", va="bottom")
f.savefig(f"{O}/lazo_mdp.png", dpi=220, bbox_inches="tight"); plt.close(f)
# cono de fricción y agarre de tres contactos
f, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.1)); mu = .6; th = np.arctan(mu)
a.set_xlim(-2, 2); a.set_ylim(-.9, 2.75); a.fill_between([-2, 2], -.55, 0, color="#dddddd"); a.plot([-2, 2], [0, 0], color=G); a.text(-1.95, -.32, "superficie del fruto", va="center", fontsize=9)
h = 2.05; a.add_patch(Polygon([[0, 0], [-mu * h, h], [mu * h, h]], fc="#d6e6f0", ec=B, lw=1.2)); arr(a, (0, 0), (0, 1.75), B); a.text(.07, 1.78, "$f_n$", color=B, va="bottom")
arr(a, (0, 0), (.62, 1.45), A); a.text(.68, 1.42, "$f$", color=A); arr(a, (0, 0), (.62, 0), G); a.text(.68, .09, "$f_t$", color=G)
a.add_patch(Arc((0, 0), 1.5, 1.5, theta1=90, theta2=90 + np.degrees(th), color="k", lw=1)); a.text(-.27, .86, "$\\alpha$", ha="center"); a.set_title("(a)", fontsize=10); a.set_aspect("equal"); a.axis("off")
b.set_xlim(-2, 2); b.set_ylim(-1.75, 1.9); b.add_patch(Circle((0, 0), 1, fc="#f6e3dd", ec=A, lw=1.4)); b.set_aspect("equal"); b.axis("off"); b.set_title("(b)", fontsize=10)
for an, n in ((180, "pulgar"), (40, "índice"), (-40, "medio")):
    r = np.radians(an); p = np.array([np.cos(r), np.sin(r)]); d = -p; t = np.array([-d[1], d[0]]); L = .75
    b.add_patch(Polygon([p, p + L * (d + mu * t), p + L * (d - mu * t)], fc="#d6e6f0", ec=B, lw=1, alpha=.85)); arr(b, p * 1.6, p * 1.02, "k"); q = p * 1.68; b.text(q[0] + (.0 if an != 180 else .05), q[1] + (.12 if an == 40 else -.14 if an == -40 else .2), n, ha="center", va="center", fontsize=9)
f.savefig(f"{O}/cono_friccion.png", dpi=220, bbox_inches="tight")
