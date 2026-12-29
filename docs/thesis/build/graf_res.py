"""Figuras del capítulo 4. Datos: ../benchmarks/bench/*.csv y la corrida real 2026-10-20_12-09-22_robot (cámara y brief.log)."""
import csv, json, os, datetime as dt, numpy as np, matplotlib.pyplot as plt
from math import sqrt
from PIL import Image
from diagramas import O, ejes, co
A, N, V, G = "#257de0", "#f47230", "#1a9e80", "#b8bec5"; H = os.path.dirname(os.path.abspath(__file__)); B = H + "/../benchmarks/bench/"
def L(f): return {(int(r["seed"]), int(r["env"])): r for r in csv.DictReader(open(B + f))}
def W(k, n, z=1.96): p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return 100 * p, 100 * (c - h), 100 * (c + h)
es = lambda x, d=1: f"{int(x * 10**d + .5 + 1e-9) / 10**d:.{d}f}".replace(".", ","); sv = lambda f, n: (f.savefig(f"{O}/{n}.png", dpi=220, bbox_inches="tight", pad_inches=.04), plt.close(f))
D = L("def4_pedc_240.csv"); v = L("v65.csv"); ok = lambda d, ks=None: sum(int(d[k]["deposited"]) for k in (ks or d))
# 1. líneas base, mismos 160 árboles
R = [("Sistema original", ok(L("ik_picker.csv")), G), ("Cinemática inversa\ny agarre propio", ok(L("ik_cal.csv")), N), ("Política v6.5\ny agarre propio", ok(v), A), ("Sistema final", ok(D, v), A)]
f, ax = plt.subplots(figsize=(6.4, 2.6)); ejes(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e6e6e6", lw=.8)
for i, (n, k, c) in enumerate(R):
    p, a, b = W(k, 160); y = 3 - i; ax.plot([a, b], [y, y], c=c, lw=2.2, solid_capstyle="round"); ax.plot(p, y, "o", c=c, ms=9, mec="w", mew=1.5); ax.text(b + 2, y, f"{es(p)} %", va="center", fontsize=9.5)
ax.axhspan(.5, 2.5, color="#eef3f8", zorder=0, lw=0); ax.text(101, 2.38, "igual condición: solo\ncambia la aproximación", fontsize=8, ha="right", va="top", color="#444"); ax.set_yticks([3, 2, 1, 0], [r[0] for r in R], fontsize=9.5); ax.set_ylim(-.5, 3.5); ax.set_xlim(0, 102); ax.set_xlabel("Árboles con la manzana depositada (%)"); sv(f, "res_lineas_base")
# 2. pérdidas por etapa
def cat(o):
    for s, n in (("the hand ended", 0), ("nothing between", 1), ("the apple slipped", 2), ("nothing in the hand", 2), ("dropped", 3), ("done", 4)):
        if o.startswith(s): return n
    raise ValueError(o)
c = np.bincount([cat(r["outcome"]) for r in D.values() if r["deposited"] == "0"], minlength=5); rest = 240 - np.cumsum(c); print("pérdidas", c, rest); assert rest[-1] == 180
f, ax = plt.subplots(figsize=(6.6, 2.9)); ejes(ax); ax.grid(visible=False); ax.spines["bottom"].set_visible(False); ax.set_xticks([])
for i, (n, k, q) in enumerate(zip(["Árboles evaluados", "La mano llegó a la fruta", "La fruta quedó entre los dedos", "Se desprendió sin soltarse", "Llegó sobre la canasta", "Quedó en la canasta"], [240, *rest], [0, *c])):
    ax.barh(-i, k, .62, color=V if i == 5 else A); ax.text(k - 5, -i, k, ha="right", va="center", color="w", fontsize=9.5, fontweight="bold")
    if q: ax.barh(-i, q, .62, left=k + 1.2, color=N); ax.text(k + q + 5, -i, f"–{q}", va="center", fontsize=9.5)
ax.set_yticks([-i for i in range(6)], ["Árboles evaluados", "La mano llegó a la fruta", "La fruta quedó entre los dedos", "Se desprendió sin soltarse", "Llegó sobre la canasta", "Quedó en la canasta"], fontsize=9.5); ax.tick_params(length=0); ax.set_xlim(0, 262); sv(f, "res_embudo")
# 3. distancia al hombro
e = [0, .35, .40, .45, .50, .55, 9]; X = np.array([float(r["dist_sh"]) for r in D.values()]); K = np.array([int(r["deposited"]) for r in D.values()]); f, ax = plt.subplots(figsize=(6.4, 2.9)); ejes(ax)
for i, (a, b) in enumerate(zip(e, e[1:])):
    s = (X >= a) & (X < b); p, l, h = W(K[s].sum(), s.sum()); q = A if i in (2, 3) else G; ax.plot([i, i], [l, h], c=q, lw=2.2, solid_capstyle="round"); ax.plot(i, p, "o", c=q, ms=9, mec="w", mew=1.5); ax.text(i + .13, p, f"{es(p, 0)} %", va="center", fontsize=9); print(a, b, K[s].sum(), s.sum())
s = (X >= .4) & (X < .5); print("40-50", K[s].sum(), s.sum(), W(K[s].sum(), s.sum()), "resto", K[~s].sum(), (~s).sum(), W(K[~s].sum(), (~s).sum()))
ax.set_xticks(range(6), [f"{t}\nn = {((X >= a) & (X < b)).sum()}" for t, a, b in zip(["menos de 35", "35 a 40", "40 a 45", "45 a 50", "50 a 55", "más de 55"], e, e[1:])], fontsize=9); ax.tick_params(axis="x", length=0); ax.set_ylim(0, 100); ax.set_xlim(-.5, 5.7); ax.set_ylabel("Cosecha (%)"); ax.set_xlabel("Distancia de la manzana al hombro (cm)"); sv(f, "res_distancia")
# 4. fuerza máxima
F = np.sort([float(r["apple_force_max_N"]) for r in D.values()]); f, ax = plt.subplots(figsize=(6.4, 2.9)); ejes(ax); ax.step(F, 100 * np.arange(1, 241) / 240, c=A, lw=2, where="post"); q = 100 * (F <= 24.33).mean(); print("bajo 24,33:", q, (F > 24.33).sum(), "fuera del eje:", (F > 100).sum())
ax.axvspan(20, 40, color="#fdebe0", lw=0, zorder=0); ax.axvline(24.33, c=N, lw=1.4); ax.plot(24.33, q, "o", c=A, ms=7, mec="w", mew=1.2); ax.annotate(f"{es(q, 0)} % de los árboles\nno supera 24,33 N", (24.33, q), (45, 22), fontsize=9, va="center", arrowprops=dict(arrowstyle="-", lw=.7, color="#666")); ax.text(45, 52, "banda: umbral sorteado\npor fruta, 20 a 40 N", fontsize=8.6, va="center", color="#8a3c10")
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel("Fuerza máxima sobre la manzana (N)"); ax.set_ylabel("Árboles acumulados (%)"); sv(f, "res_fuerza")
# 5. corrida real: secuencia del intento 5 y mano en la postura de espera en los seis
R = H + "/../../../logs/sim2real/toy_reach_single/2026-10-20_12-09-22_robot/"; I = [(j["rx"], R + f"camera/{i:02d}/" + j["file"]) for i in range(9) for j in map(json.loads, open(R + f"camera/{i:02d}/index.jsonl")) if j["kind"] == "color"]
im = lambda t: Image.open(min(I, key=lambda x: abs(x[0] - dt.datetime.fromisoformat("2026-10-20 " + t).timestamp()))[1])
f = plt.figure(figsize=(7.1, 2.75)); g = f.add_gridspec(2, 1, hspace=.42, height_ratios=(1.05, 1)); a = g[0].subgridspec(1, 4, wspace=.03); b = g[1].subgridspec(1, 6, wspace=.05)
for k, (t, n) in enumerate((("12:13:46", "Antes de avanzar"), ("12:14:06.500", "Agarre"), ("12:14:11.800", "Tracción"), ("12:14:19", "Retorno con la fruta"))): x = f.add_subplot(a[k]); x.imshow(im(t)); x.axis("off"); x.set_title(n, fontsize=8.8, pad=3)
for k, (t, r, h) in enumerate((("12:10:50.500", 71, 0), ("12:11:43", 51, 1), ("12:12:30", 50, 1), ("12:13:22", 65, 0), ("12:14:19", 53, 1), ("12:15:39", 54, 1))):
    x = f.add_subplot(b[k]); x.imshow(im(t).crop((290, 140, 424, 240))); x.set_xticks([]); x.set_yticks([]); [s.set(color=V if h else N, lw=2.5) for s in x.spines.values()]; x.set_title(f"Intento {k + 1}", fontsize=8.8, pad=3); x.set_xlabel(f"{'con fruta' if h else 'vacía'}\ncierre: {r} %", fontsize=8.8, labelpad=3)
f.text(.115, .9, "(a)", fontsize=9, ha="right"); f.text(.115, .44, "(b)", fontsize=9, ha="right"); sv(f, "res_corrida_real")
