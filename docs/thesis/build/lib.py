"""Generador del .docx de la tesis: marcado breve -> Word (estilos, ecuaciones OMML, índices, comentarios)."""
import copy, io, re, zipfile
import comparaciones
from lxml import etree
import docx
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_COLOR_INDEX, WD_TAB_ALIGNMENT as TA, WD_TAB_LEADER as TL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
import latex2mathml.converter as l2m

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
def m(tag, *kids):
    e = etree.Element(f"{{{M}}}{tag}", nsmap={"m": M})
    for k in kids: e.append(k)
    return e
def mval(tag, v):
    e = m(tag); e.set(f"{{{M}}}val", v); return e
def mrun(t, plain=False):
    r = m("r")
    if plain: r.append(m("rPr", mval("sty", "p")))
    x = m("t"); x.text = t; x.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(x); return r
def seq(k):
    """Agrupa paréntesis y corchetes en delimitadores OMML que crecen con su contenido."""
    out, st = [], []
    for c in k:
        x = (c.text or "") if etree.QName(c).localname == "mo" else ""
        if x in ("(", "[", "\u27e8"): st.append((x, out)); out = []
        elif x in (")", "]", "\u27e9") and st:
            o, prev = st.pop(); d = m("d", m("dPr", mval("begChr", o), mval("endChr", x)), m("e", *out)); out = prev + [d]
        else: out += conv(c)
    while st: o, prev = st.pop(); out = prev + [mrun(o)] + out
    return out
def flat(k): return [y for c in k for y in (flat(list(c)) if etree.QName(c).localname in ("mrow", "mstyle", "mpadded") else [c])]
def conv(n):
    t = etree.QName(n).localname; k = list(n)
    def wrap(tag, x): return m(tag, *conv(x))
    if t in ("math", "mrow", "mstyle", "mpadded"): return seq(flat(k))
    if t == "mi": return [mrun(n.text or "", len(n.text or "") > 1)]
    if t in ("mn", "mo"): x = (n.text or "").replace("|", "\u2223"); return [mrun(x, x.isalpha() and len(x) > 1)]
    if t == "mtext": return [mrun(n.text or "", True)]
    if t == "mspace": return [mrun("\u2003")]
    if t == "msub": return [m("sSub", wrap("e", k[0]), wrap("sub", k[1]))]
    if t == "msup": return [m("sSup", wrap("e", k[0]), wrap("sup", k[1]))]
    if t == "msubsup": return [m("sSubSup", wrap("e", k[0]), wrap("sub", k[1]), wrap("sup", k[2]))]
    if t == "mfrac": return [m("f", wrap("num", k[0]), wrap("den", k[1]))]
    if t == "msqrt": return [m("rad", m("radPr", mval("degHide", "1")), m("deg"), m("e", *seq(flat(k))))]
    if t == "munderover":
        ch = "".join(k[0].itertext())
        return [m("nary", m("naryPr", mval("chr", ch), mval("limLoc", "undOvr")), wrap("sub", k[1]), wrap("sup", k[2]), m("e"))]
    if t == "munder": return [m("limLow", wrap("e", k[0]), wrap("lim", k[1]))]
    if t == "mover":
        ch = {"˙": "\u0307", "^": "\u0302", "\u02c6": "\u0302"}.get("".join(k[1].itertext()), "\u0302")
        return [m("acc", m("accPr", mval("chr", ch)), wrap("e", k[0]))]
    raise ValueError(t)
def omath(tex):
    root = etree.fromstring(l2m.convert(tex).encode())
    return m("oMath", *conv(root))

TOK = re.compile(r"(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*|\[COMPLETAR[^\]]*\])")

class Tesis:
    def __init__(self, base, pages=None):
        z = zipfile.ZipFile(base); buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as o:
            for n in z.namelist():
                d = z.read(n)
                if n == "word/document.xml":
                    d = re.sub(rb'(w:(?:top|bottom|left|right|header|footer|w|h|line|before|after|firstLine|hanging|start|end)=")(-?\d+)\.\d+"', rb'\1\2"', d)
                o.writestr(n, d)
        buf.seek(0)
        self.media = {n.split("/")[-1]: z.read(n) for n in z.namelist() if "/media/" in n}
        self.d = docx.Document(buf); self.src = copy.deepcopy(self.d.element.body)
        self.pages = pages or {}; self.toc = []; self.lab = {}; self.cnt = {}; self.ch = "0"; self.first = True; self.bm = 100
        self._styles()
    # ── estilos ──
    def _font(self, st, size, bold=False, italic=False, color=None):
        f = st.font; f.name = "Arial"; f.size = Pt(size); f.bold = bold; f.italic = italic
        f.color.rgb = RGBColor(0, 0, 0)
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("ascii", "hAnsi", "cs", "eastAsia"): rf.set(qn("w:" + a), "Arial")
    def _styles(self):
        S = self.d.styles
        for n, sz, b, a, al in (("Heading 1", 12, 18, 12, AL.CENTER), ("Heading 2", 12, 18, 6, AL.LEFT),
                                ("Heading 3", 11, 18, 6, AL.LEFT), ("Heading 4", 11, 18, 6, AL.LEFT)):
            s = S[n]; self._font(s, sz, True); p = s.paragraph_format
            p.space_before, p.space_after, p.alignment, p.keep_with_next, p.line_spacing = Pt(b), Pt(a), al, True, 1.5
            p.left_indent = p.first_line_indent = Cm(0)
        from docx.enum.style import WD_STYLE_TYPE as T
        def new(n, sz, **k):
            s = S.add_style(n, T.PARAGRAPH); s.base_style = S["Normal"]; self._font(s, sz, k.get("bold", False)); p = s.paragraph_format
            p.space_before, p.space_after = Pt(k.get("b", 0)), Pt(k.get("a", 0)); p.line_spacing = k.get("ls", 1.5)
            p.alignment = k.get("al", AL.JUSTIFY); p.first_line_indent = Cm(k.get("fi", 0)); p.left_indent = Cm(k.get("li", 0))
            p.keep_with_next = k.get("kn", False); p.widow_control = True
        new("Tesis Primero", 11); new("Tesis Texto", 11, fi=0.5); new("Tesis Cita", 11, ls=1.0, li=1, b=6, a=6)
        new("Tesis Tabla Titulo", 10, ls=1.0, b=12, a=4, kn=True, al=AL.LEFT); new("Tesis Figura Titulo", 10, ls=1.0, b=4, a=12, al=AL.CENTER)
        new("Tesis Nota", 9, ls=1.0, b=3, a=12); new("Tesis Celda", 9, ls=1.0, al=AL.LEFT, b=1, a=1); new("Tesis Imagen", 11, ls=1.0, al=AL.CENTER, b=10, kn=True)
        new("Tesis Ecuacion", 11, b=6, a=6); new("Tesis Lista", 11, li=1.25); new("Tesis Referencia", 11, li=1.27, fi=-1.27, al=AL.LEFT); new("Tesis Preliminar", 12, bold=True, b=18, a=12, al=AL.CENTER, kn=True)
        F = S["footer"] if "footer" in [x.name for x in S] else S.add_style("footer", T.PARAGRAPH); self._font(F, 10)
        new("Tesis Indice", 10, ls=1.15, al=AL.LEFT)
    # ── texto ──
    def ref(self, t):
        def f(x):
            k, n = x.group(1), x.group(2)
            if k in "CO": return comparaciones.NUM[k, n]
            w = {"F": "Figura ", "T": "Tabla ", "E": "Ecuación ", "S": "sección "}[k]
            v = self.labels.get(k + n)
            if v is None: raise KeyError(k + n)
            return w + (f"({v})" if k == "E" else v)
        return re.sub(r"\{([FTESCO]):(\w+)\}", f, t)
    def runs(self, p, t, size=None):
        out = []
        for s in TOK.split(self.ref(t)):
            if not s: continue
            if s[0] == "$": p._p.append(omath(s[1:-1])); continue
            if s.startswith("[COMPLETAR"): r = p.add_run(s); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif s.startswith("**"): r = p.add_run(s[2:-2]); r.bold = True
            elif s[0] == "*" and len(s) > 2: r = p.add_run(s[1:-1]); r.italic = True
            else: r = p.add_run(s)
            out.append(r)
        return out
    def note(self, runs, c):
        if c and runs: self.d.add_comment([runs[0], runs[-1]], text=c, author="Claude", initials="C")
    def P(self, t, c=None, style=None):
        p = self.d.add_paragraph(style=style or ("Tesis Primero" if self.first else "Tesis Texto")); self.note(self.runs(p, t), c)
        self.first = False; return p
    def L(self, items, num=False, c=None):
        for i, t in enumerate(items):
            p = self.d.add_paragraph(style="Tesis Lista"); pr = p._p.get_or_add_pPr(); np = OxmlElement("w:numPr")
            for tag, v in (("w:ilvl", 0), ("w:numId", self.num(num, i == 0))):
                e = OxmlElement(tag); e.set(qn("w:val"), str(v)); np.append(e)
            pr.insert_element_before(np, "w:spacing", "w:ind", "w:jc", "w:rPr"); r = self.runs(p, t)
            self.note(r, c.get(i) if isinstance(c, dict) else c if i == 0 else None)
        self.first = False
    def num(self, num, new):
        if new or not hasattr(self, "_nid"):
            N = self.d.part.numbering_part.element
            ids = [int(x.get(qn("w:abstractNumId"))) for x in N.findall(qn("w:abstractNum"))]; nid = [int(x.get(qn("w:numId"))) for x in N.findall(qn("w:num"))]
            a, n = max(ids + [0]) + 1, max(nid + [0]) + 1
            f, tx = ("decimal", "%1.") if num else ("bullet", "•")
            ab = etree.fromstring(f'<w:abstractNum xmlns:w="{W}" w:abstractNumId="{a}"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="{f}"/><w:lvlText w:val="{tx}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="709" w:hanging="354"/></w:pPr></w:lvl></w:abstractNum>')
            N.insert(len(ids), ab)
            N.append(etree.fromstring(f'<w:num xmlns:w="{W}" w:numId="{n}"><w:abstractNumId w:val="{a}"/></w:num>')); self._nid = n
        return self._nid
    def H(self, lvl, t, key=None, num=True):
        if num:
            self.cnt["h%d" % lvl] = self.cnt.get("h%d" % lvl, 0) + 1
            for j in range(lvl + 1, 5): self.cnt["h%d" % j] = 0
            n = ".".join([self.ch] + [str(self.cnt["h%d" % j]) for j in range(2, lvl + 1)]); t = f"{n} {t}"
            if key: self.lab["S" + key] = n
        self.head(t, lvl)
    def head(self, t, lvl, style=None):
        p = self.d.add_paragraph(style=style or f"Heading {lvl}"); self.bm += 1; b = f"_Toc{self.bm}"
        s = OxmlElement("w:bookmarkStart"); s.set(qn("w:id"), str(self.bm)); s.set(qn("w:name"), b); p._p.append(s); p.add_run(t)
        e = OxmlElement("w:bookmarkEnd"); e.set(qn("w:id"), str(self.bm)); p._p.append(e); self.toc.append(("H", lvl, t, b)); self.first = True
    def cap(self, k, key, t, style):
        self.cnt[k] = self.cnt.get(k, 0) + 1; n = f"{self.ch}.{self.cnt[k]}"; self.lab[k + key] = n
        w = {"F": "Figura", "T": "Tabla"}[k]; p = self.d.add_paragraph(style=style); self.bm += 1; b = f"_Toc{self.bm}"
        s = OxmlElement("w:bookmarkStart"); s.set(qn("w:id"), str(self.bm)); s.set(qn("w:name"), b); p._p.append(s)
        r = p.add_run(f"{w} {n}. "); r.bold = True; self.runs(p, t)
        e = OxmlElement("w:bookmarkEnd"); e.set(qn("w:id"), str(self.bm)); p._p.append(e)
        short = re.sub(r"[*$]", "", self.ref(t)).replace("et al. (", "et al.~(").split(". ")[0].split(": (")[0].replace("~", " ").rstrip("."); self.toc.append((k, 1, f"{w} {n}. {short}", b))
    def FIG(self, key, img, w, t):
        p = self.d.add_paragraph(style="Tesis Imagen"); data = self.media.get(img) or open(img, "rb").read()
        s = p.add_run().add_picture(io.BytesIO(data), width=Cm(w)); s._inline.docPr.set("descr", re.sub(r"[*$]", "", self.ref(t))[:240])
        self.cap("F", key, t, "Tesis Figura Titulo"); self.first = False
    def TAB(self, key, t, rows, w, nota=None):
        self.cap("T", key, t, "Tesis Tabla Titulo"); T = self.d.add_table(rows=0, cols=len(w)); T.autofit = False
        pr = T._tbl.tblPr; tw = pr.find(qn("w:tblW"))
        if tw is None: tw = OxmlElement("w:tblW"); pr.append(tw)
        tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(int(sum(w) * 567)))
        bd = OxmlElement("w:tblBorders")
        for a in ("top", "bottom", "insideH"):
            e = OxmlElement("w:" + a); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8" if a != "insideH" else "4"); e.set(qn("w:color"), "000000" if a != "insideH" else "BFBFBF"); bd.append(e)
        pos = next((x for x in pr if x.tag in [qn('w:' + n) for n in ('shd', 'tblLayout', 'tblCellMar', 'tblLook', 'tblCaption', 'tblDescription')]), None)
        pr.append(bd) if pos is None else pos.addprevious(bd)
        for c, x in zip(T.columns, w): c.width = Cm(x)
        for i, row in enumerate(rows):
            R = T.add_row(); trp = R._tr.get_or_add_trPr(); e = OxmlElement("w:cantSplit"); trp.append(e)
            if i == 0: trp.append(OxmlElement("w:tblHeader"))
            for c, x, tx in zip(R.cells, w, row):
                c.width = Cm(x); p = c.paragraphs[0]; p.style = "Tesis Celda"; p.paragraph_format.keep_with_next = len(rows) <= 12; rr = self.runs(p, tx)
                if i == 0:
                    for r in rr: r.bold = True
                    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "E7EEF4"); c._tc.get_or_add_tcPr().append(sh)
        self.d.add_paragraph(style="Tesis Nota"); self.runs(self.d.paragraphs[-1], nota or ""); self.first = False
    def EQ(self, key, tex):
        self.cnt["E"] = self.cnt.get("E", 0) + 1; n = f"{self.ch}.{self.cnt['E']}"; self.lab["E" + key] = n
        p = self.d.add_paragraph(style="Tesis Ecuacion"); f = p.paragraph_format
        f.tab_stops.add_tab_stop(Cm(7.75), TA.CENTER); f.tab_stops.add_tab_stop(Cm(15.5), TA.RIGHT)
        p.add_run("\t"); p._p.append(omath(tex)); p.add_run(f"\t({n})"); self.first = True
    # ── secciones ──
    def section(self, fmt=None, start=None, first_blank=False, reuse=False, romano=None):
        if reuse:  # la sección final del documento base ya empieza en página nueva
            s = self.d.sections[-1]
            for x in list(s._sectPr):
                if x.tag in (qn("w:headerReference"), qn("w:footerReference")): s._sectPr.remove(x)
        else: s = self.d.add_section(WD_SECTION.NEW_PAGE); s.page_width, s.page_height = Cm(21), Cm(29.7); s.orientation = 0
        s.left_margin = s.top_margin = Cm(3); s.right_margin = s.bottom_margin = Cm(2.5)
        for x in s._sectPr.findall(qn("w:pgNumType")): s._sectPr.remove(x)
        if fmt or start:
            e = OxmlElement("w:pgNumType")
            if fmt: e.set(qn("w:fmt"), fmt)
            if start: e.set(qn("w:start"), str(start))
            s._sectPr.append(e); 
        s.different_first_page_header_footer = first_blank
        for h in (s.header, s.first_page_header, s.first_page_footer): h.is_linked_to_previous = False
        s.footer.is_linked_to_previous = False; p = s.footer.paragraphs[0]; p.style = self.d.styles["footer"]; p.alignment = AL.CENTER
        for typ, tx in (("begin", None), (None, "PAGE"), ("separate", None), (0, "1"), ("end", None)):
            r = p.add_run(); r.font.name = "Arial"; r.font.size = Pt(10)
            if typ: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ); r._r.append(e)
            elif tx == "PAGE": e = OxmlElement("w:instrText"); e.text = " PAGE "; r._r.append(e)
            else: r.text = tx
        if romano:  # texto fijo: Google Docs no conserva el formato romano. Dos valores: primera página y resto (sección de dos páginas)
            s.different_first_page_header_footer = len(romano) == 2
            for pie, tx in zip((s.first_page_footer, s.footer) if len(romano) == 2 else (s.footer,), romano):
                p = pie.paragraphs[0]; p.style = self.d.styles["footer"]; p.alignment = AL.CENTER
                for x in list(p.runs): x._r.getparent().remove(x._r)
                q = p.add_run(tx); q.font.name = "Arial"; q.font.size = Pt(10)
        # orden del esquema: pgSz pgMar pgNumType titlePg
        sp = s._sectPr
        for tag in ("w:pgNumType", "w:cols", "w:titlePg", "w:docGrid"):
            for x in sp.findall(qn(tag)): sp.remove(x); sp.append(x)
        return s
    def chapter(self, ch, title, key=None, start=None, letter=False):
        self.section(fmt="decimal" if start else None, start=start, first_blank=True); self.ch = str(ch)
        for k in ("h2", "h3", "h4", "F", "T", "E"): self.cnt[k] = 0
        self.head(title, 1)
    # ── índices ──
    def index(self, kind, entries):
        def fc(p, t):
            r = p.add_run(); e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)
        L = [e for e in entries if e[0] == kind]
        for i, (k, lvl, t, b) in enumerate(L):
            p = self.d.add_paragraph(style="Tesis Indice"); p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), TA.RIGHT, TL.DOTS)
            p.paragraph_format.left_indent = Cm(0.6 * (lvl - 1)); p.paragraph_format.right_indent = Cm(0)
            if i == 0 and kind == "H":
                fc(p, "begin"); r = p.add_run(); e = OxmlElement("w:instrText"); e.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); e.text = ' TOC \\o "1-4" \\h \\z \\u '; r._r.append(e); fc(p, "separate")
            h = OxmlElement("w:hyperlink"); h.set(qn("w:anchor"), b); r = p.add_run(f"{t}\t{self.pages.get(b, '')}"); r.bold = lvl == 1 and kind == "H"; h.append(r._r); p._p.append(h)
            if i == len(L) - 1 and kind == "H": fc(p, "end")
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
