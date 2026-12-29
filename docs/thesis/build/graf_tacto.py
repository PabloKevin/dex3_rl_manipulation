"""Gráfico del caso táctil. Datos: logs/sim2real/tactile_calib.json y logs/harvest_v6/{H_v6_aim,K_v6_aim_group_pads,L1_sync_preload}.csv"""
import csv, json, os, numpy as np, matplotlib.pyplot as plt
from diagramas import O, ejes, co
L = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../logs/")
g = json.load(open(L + "sim2real/tactile_calib.json"))["gains_counts_per_N"]
Z = [("thumb_dist", "Pulgar, punta"), ("palm", "Palma"), ("index_dist", "Índice, punta"), ("middle_dist", "Medio, punta"), ("index_prox", "Índice, base"), ("middle_prox", "Medio, base"), ("thumb_prox", "Pulgar, base")]
f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.42)); ejes(a); ejes(b)
y = np.arange(len(Z))[::-1]; v = [g[k] for k, _ in Z]
a.set_xscale("log"); a.hlines(y, 50, v, color="#d5d5d5", lw=1); a.plot(v, y, "o", color="#257de0", ms=8); a.set_xlim(50, 14000); a.set_ylim(-.6, 6.6); a.grid(False); a.set_yticks(y); a.set_yticklabels([n for _, n in Z]); a.set_xticks([100, 1000]); a.set_xticklabels(["100", "1.000"]); a.minorticks_off()
for q, w in zip(v, y): a.text(q * 1.25, w, f"{q:,.0f}".replace(",", "."), va="center", fontsize=8.5)
a.set_xlabel("Cuentas por newton (escala logarítmica)"); a.set_title("(a) Sensibilidad por zona de la mano", fontsize=9, loc="left")
def wil(k, n, z=1.96): p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return c - h, c + h
for i, (fn, t) in enumerate((("H_v6_aim", "Cierre\ninicial,\nsensor ideal"), ("K_v6_aim_group_pads", "Cierre\ninicial, con\nerrores"), ("L1_sync_preload", "Cierre\nrediseñado,\ncon errores"))):
    r = list(csv.DictReader(open(f"{L}harvest_v6/{fn}.csv"))); k = sum(int(float(x["deposited"])) for x in r); n = len(r); lo, hi = wil(k, n); p = 100 * k / n
    b.bar(i, p, .56, color="#257de0"); b.errorbar(i, p, [[p - 100 * lo], [100 * hi - p]], color="#333", lw=1.1, capsize=3); b.text(i, 4, f"{k}/{n}", ha="center", color="white", fontsize=9, weight="bold"); print(t.replace("\n", " "), k, n, round(100 * lo, 1), round(100 * hi, 1))
    b.text(i, -4, t, ha="center", va="top", fontsize=7.6)
b.set_xticks([]); b.set_xlim(-.55, 2.55); b.set_ylim(0, 100); b.set_ylabel("Cosechas completas (%)"); b.set_title("(b) Efecto en la cosecha simulada", fontsize=9, loc="left")
f.savefig(f"{O}/tacto_real.png", dpi=220, bbox_inches="tight"); plt.close(f)
