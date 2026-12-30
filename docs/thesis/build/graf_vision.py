"""Figuras de visión, oclusión, cámaras a futuro y línea de tiempo (3.5.9 y cap. 6). Datos: envs/assets/reach_workspace_single_v2.npz y grabación 2026-10-20_12-09-22_robot/camera/04."""
import os, glob, numpy as np, matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Polygon, Rectangle
from diagramas import O, RL, PR, UN, SE, FI, ejes
from diagramas_cap3 import marco, fl, caja, AM
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../")
A = np.array([[.00654, .748896, .662655], [-.999922, -.002155, .012304], [-.010642, .662684, -.748823]]); T = np.array([.045963, .032093, .427292]); SH = np.array([.00395, -.10021, .24778])  # envs/apple_reach_visible_env_cfg.py y mapa v6.5
def ve(P, r=.04, m=5):
    q = (P - T) @ A; z = np.clip(q[:, 2], 1e-6, None); u, v, rp = 215.8 + 303.1 * q[:, 0] / z, 123.3 - 303 * q[:, 1] / z, 303.1 * r / z + m
    return (q[:, 2] >= .25) & (q[:, 2] <= 1.2) & (u >= rp) & (u + rp <= 424) & (v >= rp) & (v + rp <= 240)
d = np.load(R + "envs/assets/reach_workspace_single_v2.npz"); g = [(d[k][1:] + d[k][:-1]) / 2 for k in ("x_edges", "y_edges", "z_edges")]
G = np.stack(np.meshgrid(*g, indexing="ij"), -1)[d["feasible"]]; s = ve(G + SH); az = np.degrees(np.arctan2(G[:, 1], G[:, 0]))
print(f"celdas {len(G)} visibles {s.sum()} = {s.mean():.3f}; derecha>30: {(az < -30).mean():.3f} visibles {s[az < -30].sum()}; sobre el hombro {(G[:, 2] > 0).mean():.3f} visibles {s[G[:, 2] > 0].sum()}")
f, ax = plt.subplots(1, 2, figsize=(7.1, 3.6), gridspec_kw=dict(wspace=.3)); az_, gr = "#257de0", "#c9c9c9"
def pts(ax, i, j, sx=1):
    P = {}
    for p, v in zip(G + SH, s): k = (round(p[i], 3), round(p[j], 3)); P[k] = P.get(k, False) or v
    K = np.array(list(P)); V = np.array(list(P.values())); ax.scatter(sx * K[~V, 0], K[~V, 1], s=13, c=gr, marker="s", lw=0); ax.scatter(sx * K[V, 0], K[V, 1], s=13, c=az_, marker="s", lw=0)
a, b = ax; ejes(a); ejes(b); pts(a, 0, 2); pts(b, 1, 0, -1)
e = [np.radians(x) for x in (26.3, 69.6)]; a.add_patch(Polygon([T[[0, 2]]] + [T[[0, 2]] + 1.25 * np.array([np.cos(q), -np.sin(q)]) for q in e], fc=SE[0], ec=SE[1], alpha=.45, lw=1, zorder=0))
a.plot(*T[[0, 2]], "o", c="k", ms=5); a.annotate("cámara", T[[0, 2]], (.72, .52), fontsize=8.3, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.7, color="#444")); a.axhline(SH[2], c="#444", lw=.8, ls=":"); a.text(.83, SH[2] + .015, "altura del hombro", fontsize=7.8, ha="right")
a.set_xlim(-.22, .85); a.set_ylim(-.33, .85); a.set_xlabel("Hacia adelante (m)"); a.set_ylabel("Altura respecto del torso (m)"); a.set_title("(a) Vista lateral", fontsize=9, loc="left")
h = np.radians(35); b.add_patch(Polygon([(-T[1], T[0]), (-T[1] - 1.2 * np.sin(h), T[0] + 1.2 * np.cos(h)), (-T[1] + 1.2 * np.sin(h), T[0] + 1.2 * np.cos(h))], fc=SE[0], ec=SE[1], alpha=.45, lw=1, zorder=0))
b.plot(-T[1], T[0], "o", c="k", ms=5); b.plot(-SH[1], SH[0], "^", c="k", ms=6); b.annotate("cámara", (-T[1], T[0]), (-.36, -.03), fontsize=8.3); b.annotate("hombro", (-SH[1], SH[0]), (.03, -.13), fontsize=8.3)
b.set_xlim(-.47, .85); b.set_ylim(-.22, .85); b.set_xlabel("Hacia la derecha del robot (m)"); b.set_ylabel("Hacia adelante (m)"); b.set_title("(b) Vista superior", fontsize=9, loc="left")
for x in ax: x.set_aspect("equal")
for k, (c, t) in enumerate(((az_, "alcanzable y visible"), (gr, "alcanzable, no visible"), (SE[0], "campo visual"))): f.patches.append(Rectangle((.13 + .27 * k, -.055), .016, .025, transform=f.transFigure, fc=c, ec="#777", lw=.5)); f.text(.152 + .27 * k, -.042, t, va="center", fontsize=8.5)
f.savefig(f"{O}/camara_alcance.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# secuencia real
F = sorted(glob.glob(R + "logs/sim2real/toy_reach_single/2026-10-20_12-09-22_robot/camera/04/color/*.jpg")); f, ax = plt.subplots(1, 3, figsize=(7.1, 1.95), gridspec_kw=dict(wspace=.03))
for x, i, t in zip(ax, (276, 301, 310), ("(a) manzana visible", "(b) mano cercana, a los 4 s", "(c) manzana casi oculta, a los 6 s")): x.imshow(Image.open(F[i]).crop((110, 25, 400, 240))); x.axis("off"); x.set_title(t, fontsize=8.3)
f.savefig(f"{O}/oclusion_real.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# línea de tiempo
E = [("14/10", "Calibración táctil: la palma casi no registra fuerzas pequeñas", SE), ("16/10", "La cámara ve una parte reducida de la zona de entrenamiento", SE), ("17/10", "Aproximación entrenada solo con manzanas visibles", RL), ("19/10", "Política de postura, embarcada en el robot; barrido de cintura", RL),
     ("20/10", "Cosechas sucesivas y autónomas en la maqueta", FI), ("21/10", "Últimas pruebas físicas; agarre aprendido poco confiable", PR), ("13/11", "Aproximación v5 y mapa de llegada", RL), ("14/12", "Aproximación v6; cierre con sensores imperfectos", PR), ("18/12", "Marcha del robot incorporada al banco de pruebas", UN), ("22/12", "Tronco con contacto y manzanas colgantes", UN),
     ("23/12", "Aproximación v6.5, con tronco virtual", RL), ("27/12", "Pedúnculo con contacto; banco repetido en MuJoCo", UN), ("29/12", "Solo información del robot; ley medida del pedúnculo", UN), ("29/12", "Inclinación, odometría y acomodamiento de la palma", PR)]
f, ax = plt.subplots(figsize=(7.1, 5.6)); n = len(E); ax.set_xlim(0, 100); ax.set_ylim(-1.6, n); ax.axis("off")
ax.add_patch(Rectangle((0, n - 6), 100, 6, fc="#fdf3ec", lw=0)); ax.add_patch(Rectangle((0, 0), 100, n - 6, fc="#eef5fd", lw=0)); ax.plot([20, 20], [.2, n - .2], c="#555", lw=1.6)
ax.text(3, n - 3, "Pruebas en\nel robot", rotation=90, ha="center", va="center", fontsize=9, weight="bold"); ax.text(3, (n - 6) / 2, "Solo\nsimulación", rotation=90, ha="center", va="center", fontsize=9, weight="bold")
for i, (q, t, c) in enumerate(E): y = n - .5 - i; ax.text(17.5, y, q, ha="right", va="center", fontsize=9); ax.plot(20, y, "o", c=c[1], ms=8); ax.add_patch(Rectangle((24, y - .36), 74, .72, fc=c[0], ec=c[1], lw=1.1)); ax.text(25.5, y, t, va="center", fontsize=8.8)
for k, (t, c) in enumerate((("Percepción", SE), ("Aproximación", RL), ("Agarre", PR), ("Simulador", UN), ("Prueba", FI))): ax.add_patch(Rectangle((7 + 19 * k, -1.2), 2.6, .5, fc=c[0], ec=c[1])); ax.text(10.6 + 19 * k, -.95, t, va="center", fontsize=8.5)
f.savefig(f"{O}/linea_tiempo.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# cámaras a futuro
f, ax = plt.subplots(figsize=(7.1, 4.5)); W, H = 100, 63; ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); marco(ax, W, H, "ibd", "Propuesta: varias cámaras, una activa por etapa", 58)
C = [("Externa", "ve al robot y al árbol", FI), ("Sobre la cabeza", "campo visual amplio", FI), ("Cabeza (actual)", "vista frontal cercana", SE), ("Muñeca", "sin oclusión del brazo", FI)]
U = [("Búsqueda", "manzanas fuera de vista", UN), ("Traslado", "posición del humanoide", UN), ("Selección", "manzana y llegada", RL), ("Aproximación", "lazo visual cerrado", RL)]
bo = lambda t, s: f"$\\bf{{{t.replace(' ', chr(92) + ' ')}}}$\n{s}"; Y = [45, 33, 21, 9]
for (t, q, c), y in zip(C, Y): caja(ax, 4, y, 27, 9, bo(t, q), c); fl(ax, (31, y + 4.5), (40, y + 4.5))
for (t, q, c), y in zip(U, Y): caja(ax, 69, y, 27, 9, bo(t, q), c); fl(ax, (60, y + 4.5), (69, y + 4.5))
caja(ax, 40, 9, 20, 45, bo("Gestor de", "").strip() + "\n" + bo("cámaras", "") + "\nelige la fuente\nsegún la etapa\n\nenvía una sola\nimagen por vez\n\nlimita el ancho\nde banda", PR)
for x, t, c in ((10, "existente", SE), (32, "a incorporar", FI)): ax.add_patch(Rectangle((x, 3), 3, 2.4, fc=c[0], ec=c[1])); ax.text(x + 4, 4.2, t, va="center", fontsize=8.3)
f.savefig(f"{O}/ibd_camaras.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
