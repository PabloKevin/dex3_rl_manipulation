"""Figura B.1: cronograma real. Fuentes: git log, fechas de logs/rsl_rl, instalación de IsaacLab (02/03) y registros del robot;
abril a junio, lectura y redacción: Pablo (30/12/2026); propuesta enviada el 22/07 y anteproyecto el 25/09, un mes de redacción cada uno."""
import datetime as dt, matplotlib.pyplot as plt, matplotlib.dates as md
from diagramas import O
d = lambda s: dt.datetime.strptime(s, "%d/%m/%Y")
F = [("Entorno de simulación", "#257de0", [("02/03/2026", "11/10/2026"), ("22/12/2026", "28/12/2026")]),
     ("Diseño y entrenamiento de políticas", "#8a5cd1", [("24/07/2026", "09/08/2026"), ("15/09/2026", "20/10/2026"), ("10/11/2026", "15/11/2026"), ("14/12/2026", "25/12/2026")]),
     ("Secuencia de cosecha y control", "#1a9e80", [("30/09/2026", "21/10/2026"), ("10/11/2026", "15/11/2026"), ("14/12/2026", "29/12/2026")]),
     ("Implementación y pruebas en el robot", "#d64550", [("09/10/2026", "21/10/2026")]),
     ("Bancos de prueba en simulación", "#f47230", [("10/11/2026", "15/11/2026"), ("14/12/2026", "30/12/2026")]),
     ("Lectura, análisis y redacción", "#5f6b76", [("02/03/2026", "31/05/2026"), ("22/06/2026", "22/07/2026"), ("25/08/2026", "25/09/2026"), ("15/11/2026", "12/12/2026"), ("28/12/2026", "18/01/2027")])]
f, ax = plt.subplots(figsize=(7, 2.75)); n = len(F)
for i, (t, c, B) in enumerate(F):
    if i % 2 == 0: ax.axhspan(n - 1 - i - .5, n - 1 - i + .5, color="#f5f7f9", lw=0, zorder=0)
    for a, b in B: ax.barh(n - 1 - i, d(b) - d(a) + dt.timedelta(1), left=d(a), height=.52, color=c, zorder=3)
ax.set_yticks(range(n)[::-1], [x[0] for x in F], fontsize=9); ax.set_ylim(-.5, n - .5); ax.set_xlim(d("25/02/2026"), d("25/01/2027"))
ax.xaxis.set_major_locator(md.MonthLocator()); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: "ene feb mar abr may jun jul ago sep oct nov dic".split()[md.num2date(x).month - 1]))
for l in ax.get_xticklabels(): l.set_ha("left")
ax.tick_params(length=0, labelsize=9); ax.grid(axis="x", color="#dde2e6", lw=.8, zorder=1); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.text(d("01/03/2026"), -1.35, "2026", fontsize=9, color="#555"); ax.text(d("01/01/2027"), -1.35, "2027", fontsize=9, color="#555")
f.savefig(f"{O}/cronograma.png", dpi=220, bbox_inches="tight", pad_inches=.04)
