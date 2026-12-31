"""Diagramas SysML (Graphviz) y gráficos de los capítulos 1 y 2. Fuente editable: este archivo."""
import os, subprocess, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras")
# relleno, borde. El epígrafe de cada figura explica el color.
RL, PR, UN, SE, FI, SU = ("#cce3fd", "#1757ac"), ("#fde0cd", "#b8480c"), ("#dedaf8", "#4a34a8"), ("#c9f0e6", "#00705a"), ("#efefef", "#666666"), ("#fdebc0", "#8a5f00")  # SU: red con entrenamiento supervisado (mapa de llegada)
def dot(n, frame, body, extra=""):
    s = f'''digraph G {{ graph [fontname="Liberation Sans", fontsize=11, labeljust=l, labelloc=t, newrank=true, nodesep=.3, ranksep=.32, splines=ortho, pad=.08 {extra}];
 node [fontname="Liberation Sans", fontsize=11, shape=box, style="rounded,filled", penwidth=1.3, margin=".14,.08"]; edge [fontname="Liberation Sans", fontsize=10, arrowsize=.75, penwidth=1.2];
 subgraph cluster_f {{ label=<<b>{frame[0]}</b> {frame[1]}>; color="#444444"; penwidth=1.2; margin=14; {body} }} }}'''
    open(f"{O}/{n}.dot", "w").write(s); subprocess.run(["dot", "-Tpng", "-Gdpi=220", "-o", f"{O}/{n}.png"], input=s.encode(), check=True)
def nd(i, t, c, st="", **k):
    e = "".join(f', {a}="{b}"' for a, b in k.items()); l = (f'<<font point-size="9">«{st}»</font><br/>{t}>' if st else f"<{t}>")
    return f'{i} [label={l}, fillcolor="{c[0]}", color="{c[1]}"{e}];'
INI = '[shape=circle, style=filled, fillcolor=black, color=black, label="", width=.2, fixedsize=true]'; FIN = '[shape=doublecircle, style=filled, fillcolor=black, label="", width=.15, fixedsize=true]'

# act: cosecha de una manzana
def act():
    f, ax = plt.subplots(figsize=(7.1, 5.4)); ax.set_xlim(0, 100); ax.set_ylim(-9, 67); ax.axis("off")
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle
    ax.add_patch(Rectangle((.5, -8.5), 99, 75, fc="none", ec="#444", lw=1.1)); ax.add_patch(Polygon([[.5, 66.5], [37, 66.5], [37, 63.5], [35, 61.5], [.5, 61.5]], fc="white", ec="#444", lw=1.1)); ax.text(2, 64, "$\\bf{act}$ Cosecha de una manzana", va="center", fontsize=9)
    def bx(x, y, w, h, st, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=c[0], ec=c[1], lw=1.3)); ax.text(x + w / 2, y + h - 2.4, f"«{st}»", ha="center", va="center", fontsize=7.6); ax.text(x + w / 2, y + (h - 3.2) / 2, t, ha="center", va="center", fontsize=9, linespacing=1.15)
    def ar(P, ls="-"):
        P = np.array(P); ax.plot(P[:-1, 0], P[:-1, 1], color="k", lw=1.15, ls=ls) if len(P) > 2 else None
        ax.annotate("", P[-1], P[-2], arrowprops=dict(arrowstyle="-|>", color="k", lw=1.15, ls=ls, shrinkA=0, shrinkB=0))
    def dia(x, y): ax.add_patch(Polygon([[x - 2.4, y], [x, y + 3], [x + 2.4, y], [x, y - 3]], fc="white", ec="k", lw=1.2, zorder=3))
    def fin(x, y): ax.add_patch(Circle((x, y), 1.7, fc="white", ec="k", lw=1.2)); ax.add_patch(Circle((x, y), 1.0, fc="k"))
    ax.add_patch(Circle((4.5, 51), 1.4, fc="k"))
    bx(10, 45, 21, 12, "cámara", "Medir dónde está\nla manzana", SE); bx(37, 45, 27, 12, "red supervisada", "Elegir la llegada\ny el giro de cintura", SU); bx(71, 45, 25, 12, "política aprendida", "$\\bf{Aproximación}$", RL)
    bx(71, 26, 25, 12, "programado con tacto", "$\\bf{Agarre}$", PR); bx(39, 26, 25, 12, "programado", "$\\bf{Desprendimiento}$\ninclinación y tracción", PR); bx(4, 26, 21, 12, "programado", "Transporte", PR); bx(4, 10, 21, 12, "política aprendida", "Depósito", RL)
    dia(32, 32); dia(32, 18.5); fin(29.5, 7); fin(64, 18.5)
    ar([(5.9, 51), (10, 51)]); ar([(31, 51), (37, 51)]); ar([(64, 51), (71, 51)]); ar([(83.5, 45), (83.5, 38)]); ar([(71, 32), (64, 32)]); ar([(39, 32), (34.4, 32)]); ar([(29.6, 32), (25, 32)])
    ar([(14.5, 26), (14.5, 22)]); ar([(14.5, 10), (14.5, 7), (27.8, 7)]); ar([(32, 29), (32, 21.5)]); ar([(34.4, 18.5), (62.3, 18.5)])
    ax.plot([29.6, 27.5, 27.5, 20.5], [18.5, 18.5, 41.5, 41.5], color="k", lw=1.15, ls="--"); ax.annotate("", (20.5, 45), (20.5, 41.3), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.15, shrinkA=0, shrinkB=0))
    ax.text(33.2, 24.3, "[sin fruta en la mano]", fontsize=8, va="center"); ax.text(36, 20.2, "[cayó o ya se reintentó]", fontsize=8, va="center"); ax.text(28.4, 41.6, "[la cámara la ve: un reintento]", fontsize=8, va="center"); ax.text(32, 7, "depositada", fontsize=8, va="center"); ax.text(66.5, 18.5, "no cosechada", fontsize=8, va="center")
    ax.add_patch(FancyBboxPatch((4, -5.5), 92, 8, boxstyle="round,pad=0,rounding_size=1.6", fc=UN[0], ec=UN[1], lw=1.3)); ax.text(50, -1.5, "«controlador de Unitree»  Equilibrio y marcha durante toda la tarea", ha="center", va="center", fontsize=9)
    f.savefig(f"{O}/act_cosecha.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
act()

# act: ciclo iterativo
dot("act_iterativo", ("act", "Desarrollo iterativo del sistema"), "\n".join([
  f"i {INI}; f {FIN};",
  nd("a", "Modelar robot, árbol<br/>y contacto", RL, "simulación"), nd("b", "Entrenar y evaluar<br/>la política", RL, "simulación"), nd("c", "Probar con la maqueta<br/>octubre de 2026", PR, "robot real"), nd("d", "Interpretar registros<br/>y notas", SE, "análisis"),
  nd("e", "Corregir el simulador<br/>y el control", RL, "simulación"), nd("g", "Evaluar la versión final<br/>en dos motores de física", RL, "simulación"), nd("h", "Validar la versión final<br/>en el robot", FI, "trabajo futuro", style="rounded,filled,dashed"),
  "{rank=same; i->a->b->c;} {rank=same; g->e [style=invis]; e->d [dir=back];} c->d; e->b; b->g; g->h [style=dashed]; {rank=same; f->h [dir=back, style=dashed];}"]))

# bdd: relación entre los fundamentos teóricos y las fases
def cmp(i, st, t, rows, c):
    r = "".join(f'<tr><td align="left">{x}</td></tr>' for x in rows)
    return f'{i} [shape=plain, style="", label=<<table border="1" cellborder="0" cellspacing="0" cellpadding="3" color="{c[1]}" bgcolor="white"><tr><td bgcolor="{c[0]}"><font point-size="9">«{st}»</font><br/><b>{t}</b></td></tr><hr/>{r}</table>>];'
dot("bdd_fundamentos", ("bdd", "Exigencias de la cosecha y fundamentos teóricos"), "\n".join([
  cmp("t", "tarea", "Cosechar una manzana", ["llegar, sujetar, separar y retirar"], FI),
  cmp("a", "fase", "Aproximación", ["llegar sin empujar el fruto", "evitar el tronco"], RL), cmp("b", "fase", "Agarre", ["sujetar sin deslizar", "no superar el umbral de daño"], PR), cmp("c", "fase", "Desprendimiento", ["vencer el pedúnculo", "conservar el agarre"], PR),
  cmp("x", "fundamento", "Movimiento", ["cinemática y control PD", "aprendizaje por refuerzo"], SE), cmp("y", "fundamento", "Contacto", ["fricción y clausura de fuerza", "percepción táctil"], SE), cmp("z", "fundamento", "Biomecánica", ["zona de abscisión", "daño por compresión"], SE),
  cmp("s", "fundamento", "Transferencia", ["simulación y aleatorización", "corrección con el robot"], SE),
  "{rank=same; a->c->b [style=invis, weight=100];} {rank=same; x->y->z [style=invis, weight=100];} t->a [dir=back, arrowtail=diamond]; t->b [dir=back, arrowtail=diamond]; t->c [dir=back, arrowtail=diamond];",
  "edge [style=dashed, arrowhead=vee]; a->x; b->y; b->z; c->y; c->z; y->s [style=invis]; x->s; y->s;"]).replace("y->s [style=invis]; ", ""), ", splines=line, ranksep=.45")

# ibd: de la política al contacto
def ibd():
    from matplotlib.patches import Rectangle, Polygon
    f, ax = plt.subplots(figsize=(7.1, 2.35)); ax.set_xlim(0, 100); ax.set_ylim(0, 33); ax.axis("off")
    ax.add_patch(Rectangle((.5, .5), 99, 32, fc="none", ec="#444", lw=1.1)); ax.add_patch(Polygon([[.5, 32.5], [45, 32.5], [45, 29.5], [43, 27.5], [.5, 27.5]], fc="white", ec="#444", lw=1.1)); ax.text(2, 30, "$\\bf{ibd}$ Cadena de control de una articulación", va="center", fontsize=9)
    X = [(3, 17, "Política o\ncinem. inversa", RL), (31, 15, "Control PD\n$k_p,\\ k_d$", PR), (57, 15, "Motor y\neslabón", UN), (83, 14, "Manzana", SE)]
    for x, w, t, c in X: ax.add_patch(Rectangle((x, 12), w, 11, fc=c[0], ec=c[1], lw=1.3)); ax.text(x + w / 2, 20.9, "«bloque»", ha="center", va="center", fontsize=7.4); ax.text(x + w / 2, 15.9, t, ha="center", va="center", fontsize=8.8, linespacing=1.15)
    for a, b, t in ((20, 31, "$q_d$"), (46, 57, "$\\tau$"), (72, 83, "fuerza")):
        ax.annotate("", (b - 1, 17.5), (a + 1, 17.5), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, shrinkA=0, shrinkB=0)); ax.text((a + b) / 2, 19.2, t, ha="center", fontsize=9)
        for q in (a, b): ax.add_patch(Rectangle((q - .8, 16.3), 1.6, 2.4, fc="white", ec="k", lw=1, zorder=4))
    ax.plot([64.5, 64.5, 38.5], [12, 5.5, 5.5], color="k", lw=1.2); ax.annotate("", (38.5, 12), (38.5, 5.4), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, shrinkA=0, shrinkB=0)); ax.text(51.5, 6.7, "$q$ y velocidad medidas", ha="center", fontsize=8.6)
    f.savefig(f"{O}/ibd_control.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
ibd()

# gráficos
from matplotlib.ticker import FuncFormatter
co = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
def ejes(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#999")
    ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors="#444", length=3); ax.xaxis.set_major_formatter(co); ax.yaxis.set_major_formatter(co)
th = np.linspace(0, 30, 200); F = .015 * th**2 - 1.155 * th + 26.09
f, ax = plt.subplots(figsize=(5.6, 3.1)); ejes(ax)
for mu, c, y in ((.35, "#f47230", 6.2), (.6, "#257de0", 1.6)): ax.plot(th, F / (3 * mu), color=c, lw=2, solid_capstyle="round"); ax.text(30.5, F[-1] / (3 * mu), f"µ = {mu:g}".replace(".", ","), va="center", fontsize=9)
[(ax.axhline(q, color="#666", lw=1.2, ls="--"), ax.text(30, q + .5, t, ha="right", va="bottom", fontsize=8.5, color="#444")) for q, t in ((24.33, "Red Fuji: 24,33 N"), (11.23, "Pink Lady: 11,23 N"))]
ax.set_xlim(0, 30); ax.set_ylim(0, 28); ax.set_yticks([0, 10, 20]); ax.set_xlabel("Ángulo de flexión del pedúnculo (°)"); ax.set_ylabel("Fuerza mínima por dedo (N)")
f.savefig(f"{O}/margen_fuerza.png", dpi=220, bbox_inches="tight"); plt.close(f)
r = np.linspace(.4, 1.6, 400); e = .2
f, A = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=False)
for ax, s, t in ((A[0], 1, "(a) Acción mejor que lo esperado"), (A[1], -1, "(b) Acción peor que lo esperado")):
    ejes(ax); y = np.minimum(r * s, np.clip(r, 1 - e, 1 + e) * s); ax.plot(r, r * s, color="#aaaaaa", lw=1.4, ls="--"); ax.plot(r, y, color="#257de0", lw=2); ax.plot([1], [s], "o", color="#257de0", ms=7, mec="white", mew=1.5)
    ax.set_title(t, fontsize=9, loc="left"); ax.set_xticks([.8, 1, 1.2]); ax.set_xticklabels(["1 − ε", "1", "1 + ε"]); ax.set_xlabel("Cociente de probabilidades $\\rho_t$")
A[0].set_ylabel("Término del objetivo"); A[0].text(1.6, 1.13, "con recorte", ha="right", va="top", fontsize=8.5); A[0].text(1.36, 1.5, "sin recorte", ha="right", fontsize=8.5, color="#555")
f.tight_layout(); f.savefig(f"{O}/ppo_recorte.png", dpi=220, bbox_inches="tight"); plt.close(f)
