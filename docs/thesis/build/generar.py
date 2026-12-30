"""Uso: python generar.py  -> ../Tesis_PabloKevinPereira.docx y ../cambios_capitulo1.md. Tres pasadas: etiquetas, páginas, índices."""
import os, re, subprocess, sys, tempfile
import contenido as C
OUT = os.path.join(C.HERE, "..", "Tesis_PabloKevinPereira.docx"); T = tempfile.mkdtemp()
def pdf(f):
    env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib/libreoffice/program")
    cmd = ["/usr/lib/libreoffice/program/soffice.bin", f"-env:UserInstallation=file://{T}/lo", "--headless", "--convert-to", "pdf", "--outdir", T, f]
    r = subprocess.run(cmd, env=env, capture_output=True, timeout=100)
    if r.returncode == 81: r = subprocess.run(cmd, env=env, capture_output=True, timeout=100)  # 81: reinicio al crear el perfil
    r.check_returncode()
    p = os.path.join(T, os.path.basename(f)[:-5] + ".pdf"); return p, subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True, text=True).stdout.split("\f")
n = lambda s: re.sub(r"\W+", "", s).lower()
ROM = ["", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx"]
D = C.construir(T + "/a.docx"); lab = D.lab; D = C.construir(T + "/b.docx", lab, {}, D.toc); pages = {}
src = T + "/b.docx"
for _ in range(4):  # hasta que la numeración de páginas del índice no cambie (normalmente 2 conversiones)
    final, tx = pdf(src); prev = pages; N = [n(x) for x in tx]; c1 = max(i for i, x in enumerate(N) if x.startswith("capítulo1elproblema")); cur = 0; pages = {}
    for k, l, t, b in D.toc:
        key = n(t)[:45]; pre = l == 1 and k == "H" and not t.startswith(("CAP", "CONC", "RECO", "BIBL", "ANEXO"))
        rng = range(1, c1) if pre else range(c1, len(N))
        hit = [i for i in rng if (N[i].startswith(key) if (pre or (k == "H" and l == 1)) else key in N[i])]
        if not hit: print("SIN PÁGINA", t); continue
        i = hit[0]; pages[b] = ("s/n" if key.startswith("actadeeval") else ROM[i + 1] if i < 2 else ROM[i]) if pre else str(i - c1 + 1)
    if pages == prev: break
    src = OUT; D = C.construir(OUT, lab, pages, D.toc)
else: print("AVISO: la numeración de páginas no se estabilizó")
with open(os.path.join(C.HERE, "..", "cambios_capitulo1.md"), "w") as f:
    f.write("# Cambios en el planteamiento del problema\n\nEn los objetivos solo se quitaron dos comas (general y quinto). Estos son los cambios del planteamiento respecto del anteproyecto corregido.\n\n## 0\n- **Párrafo agregado:** " + C.VIABLE + "\n")
    for i, (a, b, m) in enumerate(C.CAMBIOS, 1): f.write(f"\n## {i}\n- **Antes:** {a}\n- **Después:** {b}\n- **Motivo:** {m}\n")
print("ok", len(D.toc), "entradas", final)
