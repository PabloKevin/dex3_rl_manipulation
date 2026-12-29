"""Figuras de 3.5.2, 3.5.4 y 3.5.5: escena simulada, curvas de entrenamiento y máquina de estados de la cosecha."""
import os, subprocess, glob, sys, json, numpy as np, matplotlib.pyplot as plt
from PIL import Image
from diagramas import O, RL, PR, UN, SE, FI, dot, nd, ejes, INI, FIN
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
dot("stm_cosecha", ("stm", "Cosecha de una manzana (sistema final, simulación)"), f'''
 i {INI}; f {FIN}; rankdir=TB;
 {nd("p","<b>Preparación</b><br/>mide la manzana, consulta el mapa,<br/>gira la cintura",PR)} {nd("w","<b>Traslado</b><br/>camina si queda<br/>fuera de alcance",UN)}
 {nd("a","<b>Aproximación</b><br/>punto de espera y avance<br/>hacia la fruta",RL)} {nd("g","<b>Agarre</b><br/>cierre conjunto, contacto<br/>y precarga",PR)} {nd("r","<b>Corrección</b><br/>reubica la palma<br/>y vuelve a cerrar",PR)}
 {nd("d","<b>Desprendimiento</b><br/>giro de 45° y tracción",PR)} {nd("t","<b>Transporte</b><br/>trayectoria programada",PR)} {nd("b","<b>Depósito</b><br/>palma sobre la canasta<br/>y apertura",RL)} {nd("x","<b>Sin fruta en la mano</b><br/>un intento más,<br/>si sigue colgada",FI)}
 i->p; p->a [xlabel="alcanzable "]; p->w [constraint=false, label="lejos"]; w->p [constraint=false]; a->g; g->d; g->r [constraint=false, label="  dedo en el aire  "]; r->g [constraint=false]; d->t; t->b; b->f; {{rank=same; w; p;}} {{rank=same; g; r;}} {{rank=same; d; x;}}
 d->x [constraint=false]; x->p [constraint=false];''')
