"""Diagramas SysML y gráfico del capítulo 3 (arquitectura de control y seguridad). Colores = equipo donde se ejecuta."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle
from diagramas import RL as PC, PR as JE, UN, SE, FI, O, dot, cmp, co, ejes
RO, AM = ("#fbd5d5", "#a82424"), ("#fdebc0", "#8a5f00")
def marco(ax, w, h, k, t, l): ax.add_patch(Rectangle((.3, .3), w - .6, h - .6, fc="none", ec="#444", lw=1.1)); ax.add_patch(Polygon([[.3, h - .3], [l, h - .3], [l, h - 3], [l - 2, h - 5], [.3, h - 5]], fc="white", ec="#444", lw=1.1)); ax.text(1.8, h - 2.7, f"$\\bf{{{k}}}$ {t}", va="center", fontsize=9)
def fl(ax, a, b, ls="-", c="k", cs=None): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=cs))
def caja(ax, x, y, w, h, t, c, fs=8.8, r=1.2): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=c[0], ec=c[1], lw=1.3)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.2)
# 1. bdd del sistema físico
dot("bdd_sistema", ("bdd", "Sistema de cosecha: equipos y funciones (robot real, octubre de 2026)"), "\n".join([
  cmp("s", "sistema", "Sistema de cosecha", ["operador, computadora y robot"], FI),
  cmp("a", "equipo", "Computadora externa", ["interfaz del operador", "secuencia de la tarea", "órdenes a la mano"], PC),
  cmp("r", "equipo", "Robot Unitree G1", ["cuerpo, sensores y cómputo"], FI),
  cmp("j", "equipo", "Computadora embarcada (Jetson)", ["detección de manzanas", "política de aproximación", "servidor de brazo y protecciones"], JE),
  cmp("p", "equipo", "Placa de control", ["equilibrio y marcha", "arbitraje del mando de los brazos"], UN), cmp("m", "equipo", "Controladores de motor", ["lazo PD por articulación", "lazo de corriente"], UN),
  cmp("c", "sensor", "Sensado", ["cámara de profundidad", "codificadores articulares", "tacto de la Dex3-1"], SE),
  "edge [dir=back, arrowtail=diamond]; {rank=same; a->s [dir=forward, arrowhead=diamond, arrowtail=none];} s->r; r->j; r->p; r->m; r->c;"]), ", splines=line, ranksep=.5")
# 2. niveles: de la intención al motor
N = [("6", "Operador", "¿Qué se quiere?", "elegir y dar inicio", "por evento", PC), ("5", "Percepción", "¿Dónde está?", "posición de la manzana", "6 a 10 Hz", JE), ("4", "Tarea", "¿Qué corresponde hacer?", "objetivo de la palma", "50 Hz", PC),
     ("3", "Política", "¿Hacia dónde mover?", "7 posiciones deseadas", "50 Hz", JE), ("2", "Servidor de brazo", "¿Es válida la orden?", "mensaje articular", "90 Hz", JE), ("1", "Placa de control", "¿Quién manda el brazo?", "consigna aceptada", "firmware", UN), ("0", "Controlador de motor", "¿Cuánto torque?", "corriente en las bobinas", "firmware", UN)]
f, ax = plt.subplots(figsize=(7.1, 6.5)); W, H = 100, 92; ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); marco(ax, W, H, "act", "De la intención al motor", 34)
for i, (n, t, q, s, fr, c) in enumerate(N):
    y = 74.5 - i * 11.3; caja(ax, 6, y, 40, 8.2, f"$\\bf{{{n}.\\ {t.replace(' ', chr(92) + ' ')}}}$\n{q}", c)
    ax.text(82, y + 4.1, fr, ha="center", va="center", fontsize=8.6)
    if i < 6: fl(ax, (26, y), (26, y - 3.1))
    ax.text(48.5, y + 4.1, "→  " + s, va="center", fontsize=8.8)
ax.text(50.5, 84.8, "Entrega al nivel siguiente", fontsize=8, color="#444"); ax.text(82, 84.8, "Ritmo", ha="center", fontsize=8, color="#444")
for y0, y1 in ((10.8, 44.7),): ax.plot([92, 95, 95, 92], [10.8, 10.8, 44.7, 44.7], color=SE[1], lw=1.4, ls="--"); fl(ax, (92.4, 44.7), (90, 44.7), c=SE[1]); ax.text(97.2, 27.7, "posición y velocidad medidas (500 Hz)", rotation=90, ha="center", va="center", fontsize=8, color="#222")
for x, t, c in ((6, "Computadora externa", PC), (37, "Computadora embarcada", JE), (71, "Unitree", UN)): ax.add_patch(Rectangle((x, 2), 3, 2.4, fc=c[0], ec=c[1])); ax.text(x + 4, 3.2, t, va="center", fontsize=8.3)
f.savefig(f"{O}/act_niveles.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# 3. máquina de estados
f, ax = plt.subplots(figsize=(7.1, 4.6)); W, H = 100, 65; ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); marco(ax, W, H, "stm", "Modos del servidor de brazo", 39)
caja(ax, 5, 34, 25, 14, "$\\bf{Original}$\ncontrol previo\n(cinemática inversa)", FI); caja(ax, 66, 34, 27, 14, "$\\bf{Política}$\nsigue la consigna\nrecibida a 50 Hz", PC)
caja(ax, 66, 7, 27, 12, "$\\bf{Detención}$\nretiene la posición, 1 s", RO); caja(ax, 35, 7, 24, 12, "$\\bf{Liberación}$\nbrazo dócil, 4 s", AM); caja(ax, 5, 7, 23, 12, "$\\bf{Descenso}$\nrigidez nula, 2 s", SE)
ax.add_patch(Circle((17.5, 55), 1.3, fc="k")); fl(ax, (17.5, 53.7), (17.5, 48))
fl(ax, (30, 45), (66, 45)); ax.text(48, 46.2, "pedido de control", ha="center", fontsize=8.3); fl(ax, (66, 37.5), (30, 37.5)); ax.text(48, 38.7, "fin o 0,5 s sin señal de vida", ha="center", fontsize=8.3)
fl(ax, (79.5, 34), (79.5, 19)); ax.text(77.8, 26.5, "parada del operador, brazo trabado,\nsalto de consigna o sensado perdido", ha="right", va="center", fontsize=8.3)
fl(ax, (66, 13), (59, 13)); fl(ax, (35, 13), (28, 13)); ax.text(31.5, 21.2, "restablecer", ha="center", fontsize=8.3); ax.plot([31.5, 31.5], [13.4, 20.3], color="#999", lw=.8, ls=":"); fl(ax, (15, 19), (15, 34))
f.savefig(f"{O}/stm_seguridad.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# 4. ganancias durante la parada (constantes de dual_config.py: 1 s, 4 s, kp 100->20, kd 10->12)
t = np.array([-1, 0, 1, 5, 6.5]); f, A = plt.subplots(2, 1, figsize=(5.9, 3.7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1], hspace=.18))
for ax, y, c, l, m, tk in ((A[0], [100, 100, 100, 20, 20], "#257de0", "Rigidez $k_p$\n(N·m/rad)", 118, [0, 50, 100]), (A[1], [10, 10, 10, 12, 12], "#257de0", "Amort. $k_d$\n(N·m·s/rad)", 15, [0, 10])):
    ejes(ax); ax.axvspan(0, 1, color=RO[0], alpha=.7, lw=0); ax.axvspan(1, 5, color=AM[0], alpha=.7, lw=0); ax.plot(t, y, color=c, lw=2); ax.set_ylim(0, m); ax.set_yticks(tk); ax.set_ylabel(l, fontsize=8.5)
for x, s in ((.5, "Detención"), (3, "Liberación"), (5.75, "Reposo dócil"), (-.5, "Política")): A[0].text(x, 109, s, ha="center", va="center", fontsize=8.3)
A[1].set_xlim(-1, 6.5); A[1].set_xlabel("Tiempo desde la parada (s)"); f.savefig(f"{O}/parada_ganancias.png", dpi=220, bbox_inches="tight"); plt.close(f)
