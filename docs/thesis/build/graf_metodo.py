"""Figuras de 3.5.2, 3.5.4 y 3.5.5: escena simulada, curvas de entrenamiento y máquina de estados de la cosecha."""
import os, subprocess, glob, sys, json, numpy as np, matplotlib.pyplot as plt
from PIL import Image
from diagramas import O, RL, PR, UN, SE, FI, SU, dot, nd, ejes, INI, FIN
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../"); C = f"{O}/curvas_v5_v6_v65.json"
V = R + "logs/v7_work/video/orchard_def4/isaac_orchard_def4_pedc_s221.mp4"; f, ax = plt.subplots(2, 2, figsize=(7.1, 4.3), gridspec_kw=dict(wspace=.03, hspace=.12)); D = 46.28
for x, k, b, t in zip(ax.flat, (1, 4, 6, 11), ((.03, .145, .65),) * 4, ("(a) Aproximación", "(b) Agarre", "(c) Desprendimiento", "(d) Depósito")):
    p = f"/tmp/_f{os.getpid()}_{k}.png"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(D * k / 13), "-i", V, "-frames:v", "1", p], check=True); i = Image.open(p).convert("RGB"); w, h = i.size; H = .58
    x.imshow(i.crop((int(b[0] * w), int(b[1] * h), int(b[2] * w), int((b[1] + H) * h)))); x.axis("off"); x.set_title(t, fontsize=9, loc="left"); os.remove(p)
f.savefig(f"{O}/escena_sim.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# curvas (extraídas de TensorBoard con el entorno de Isaac Lab: extraer_curvas.py)
c = json.load(open(C)); f, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(wspace=.28)); x0 = 0; co = {"v5": "#257de0", "v6": "#f47230", "v6.5": "#1a9e80"}
for a in ax: ejes(a)
for n in ("v5", "v6", "v6.5"):
    for a, k in zip(ax, ("reached_share", "swept_share")):
        y = np.array(c[n][k]) * 100; y = np.convolve(y, np.ones(25) / 25, "valid"); X = x0 + (np.arange(len(y)) + 24) * 4096 * 32 / 1e6; a.plot(X, y, c=co[n], lw=2)
        if k == "reached_share": a.text(X.mean(), 88, n, ha="center", color="#222", fontsize=9)
    x0 += len(c[n]["reached_share"]) * 4096 * 32 / 1e6
    if n != "v6.5": [a.axvline(x0, c="#999", lw=.8, ls=":") for a in ax]
for a, t in zip(ax, ("(a) Objetivos alcanzados (%)", "(b) Fruta desplazada más de 2 cm (%)")): a.set_ylim(0, 100); a.set_title(t, fontsize=9, loc="left"); a.set_xlabel("Transiciones acumuladas (millones)")
f.savefig(f"{O}/curvas_entrenamiento.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# stm de la cosecha
dot("stm_cosecha", ("stm", "Cosecha de una manzana (sistema híbrido, simulación)"), f'''
 i {INI}; f {FIN}; rankdir=TB;
 {nd("p","<b>Preparación</b><br/>la cámara mide la manzana; una red<br/>elige la llegada y el giro de cintura",SU)} {nd("w","<b>Traslado</b><br/>camina y vuelve<br/>a medir",UN)}
 {nd("a","<b>Aproximación</b><br/>punto de espera y avance, con la<br/>posición corregida por odometría",RL)} {nd("s","<b>Acomodamiento</b><br/>la palma avanza hasta sentir<br/>presión, 2,5 cm como máximo",PR)} {nd("g","<b>Agarre</b><br/>cierre conjunto, contacto<br/>y precarga",PR)} {nd("r","<b>Corrección</b><br/>reubica la palma<br/>y vuelve a cerrar",PR)}
 {nd("d","<b>Desprendimiento</b><br/>inclina la fruta hasta 75°<br/>o tira en línea recta",PR)} {nd("v","<b>Verificación</b><br/>¿los dedos siguen<br/>frenados por la fruta?",FI)} {nd("t","<b>Transporte</b><br/>trayectoria programada",PR)} {nd("b","<b>Depósito</b><br/>palma sobre la canasta<br/>y apertura",RL)} {nd("x","<b>Sin fruta en la mano</b><br/>brazo recogido: un intento más,<br/>si la cámara la ve",FI)}
 i->p; p->a [xlabel="alcanzable "]; p->w [constraint=false, label="lejos"]; w->p [constraint=false]; a->s; s->g; g->d [xlabel="pulgar y otro dedo frenados "]; g->r [constraint=false, label="  si no  "]; r->g [constraint=false]; d->v; v->t [xlabel="sí "]; t->b; b->f; {{rank=same; w; p;}} {{rank=same; r; g;}} {{rank=same; v; x;}}
 v->x [constraint=false, label="  no  "]; x->p [constraint=false];''')
# ibd: qué información usa cada decisión (y qué dato exacto del simulador queda fuera)
from matplotlib.patches import Rectangle
from diagramas_cap3 import marco, fl, caja, RO
f, ax = plt.subplots(figsize=(7.1, 5.3)); W_, H_ = 100, 75; ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis("off"); marco(ax, W_, H_, "ibd", "De los sensores a las decisiones (sistema híbrido)", 62)
b_ = lambda t: "\n".join("$\\bf{" + p.replace(" ", "\\ ") + "}$" for p in t.split("\n"))
for x, t in ((14, "Sensores"), (47.5, "Estimaciones"), (82.5, "Decisiones")): ax.text(x, 66, t, ha="center", va="center", fontsize=9.5, weight="bold", color="#333")
S_ = [("Cámara de la cabeza", "antes de avanzar", 53), ("Unidad inercial y\npiernas", "codificadores", 41), ("Codificadores\ndel brazo", "", 29), ("Codificadores\nde los dedos", "y sensores táctiles", 17)]
E_ = [("Posición recordada\nde la fruta", "medición + odometría", 47), ("Llegada", "la palma está en ese punto", 32), ("Fruta en la mano", "dedos frenados, presión", 17)]
Q_ = [("Aproximación", "política aprendida", 53, RL), ("Acomodar y cerrar", "", 41, PR), ("Inclinar y tirar", "", 29, PR), ("Transportar o\nreintentar", "", 17, PR)]
for t, s, y in S_: caja(ax, 3, y, 22, 9, b_(t) + ("\n" + s if s else ""), SE, 8.3)
for t, s, y in E_: caja(ax, 35, y, 26, 10.5, b_(t) + "\n" + s, FI, 8.5)
for t, s, y, c in Q_: caja(ax, 71, y, 24, 9, b_(t) + ("\n" + s if s else ""), c, 8.5)
for a, b in (((25, 57.5), (35, 54.5)), ((25, 45.5), (35, 50)), ((25, 34.5), (35, 38)), ((25, 21.5), (35, 21.5)), ((61, 54), (71, 57.5)), ((61, 36.5), (71, 43.5)), ((61, 49), (71, 35.5)), ((61, 21.5), (71, 21.5)), ((48, 47), (48, 42.5)), ((61, 24.5), (71, 31)), ((61, 26.5), (71, 41.8))): fl(ax, a, b)
ax.add_patch(Rectangle((3, 3), 92, 9.5, fc=RO[0], ec=RO[1], lw=1.3, ls="--")); ax.text(5, 7.75, b_("Estado exacto del simulador"), va="center", fontsize=8.8); ax.text(40, 7.75, "sin conexión con las decisiones: solo sirve para\nla recompensa del entrenamiento y para calificar", va="center", fontsize=8.3)
f.savefig(f"{O}/ibd_informacion.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
# inclinación: ley de Li et al. (2016) y arco de la palma
from matplotlib.patches import Circle
sys.path.insert(0, R + "envs/mdp"); from peduncle_law import S_RATIO; th = np.linspace(0, 30, 100); F_ = .015 * th**2 - 1.155 * th + 26.09
f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw=dict(wspace=.12, width_ratios=(1.15, 1))); ejes(a); a.fill_between(th, F_ * min(S_RATIO), F_ * max(S_RATIO), color=RL[0], lw=0); a.plot(th, F_, c="#257de0", lw=2); m_ = th < 10; a.plot(th[m_], F_[m_], c="w", lw=2.2, ls=(0, (2, 2)))
a.axhline(12, c="#f47230", lw=1.4, ls="--"); a.text(30, 12.7, "agarre simulado: 12 N", ha="right", fontsize=8.3, color="#8a3c10"); a.text(11.5, 34, "dispersión entre frutos", fontsize=8.3, color="#1757ac"); a.set_xlim(0, 30); a.set_ylim(0, 42); a.set_xlabel("Flexión del pedúnculo (°)"); a.set_ylabel("Fuerza de separación (N)"); a.set_title("(a) Ley medida (trazos: extrapolación)", fontsize=9, loc="left")
b.set_xlim(-7, 4.8); b.set_ylim(-7.8, 2.6); b.set_aspect("equal"); b.axis("off"); b.set_title("(b) Recorrido de la palma", fontsize=9, loc="left"); b.plot([2.2, 0], [1.6, 0], c="#6b4a2b", lw=5, solid_capstyle="round"); b.text(2.5, 1.6, "rama", fontsize=8.5, va="center")
for g_, al in ((0, 1), (75, .5)):
    u = np.array([-np.sin(np.radians(g_)), -np.cos(np.radians(g_))]); c_ = u * 5; b.plot([0, u[0] * 3.1], [0, u[1] * 3.1], c="#3f7a2e", lw=2.2, alpha=al); b.add_patch(Circle(c_, 1.9, fc="#e88b80", ec="#a82424", lw=1.2, alpha=al))
b.annotate("", (-4.83 + .35, -1.29 - 1.95 - .5), (-1.9, -5.35), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5, connectionstyle="arc3,rad=-.22")); b.text(-4.6, -5.7, "hasta 75°", fontsize=8.8, ha="center"); b.plot(0, 0, "o", c="k", ms=5); b.annotate("extremo estimado\ndel pedúnculo", (0, 0), (2.9, -1.3), fontsize=8.3, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.7, color="#444", shrinkB=4)); b.text(2.2, -5, "posición\ninicial", fontsize=8.3, va="center")
f.savefig(f"{O}/inclinacion.png", dpi=220, bbox_inches="tight", pad_inches=.03); plt.close(f)
