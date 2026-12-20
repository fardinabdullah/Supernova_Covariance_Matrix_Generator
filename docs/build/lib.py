"""Small layout library for the sncov PDF documents (ReportLab).

Fonts: Calibri, Consolas and Segoe UI from C:/Windows/Fonts (the project is developed on Windows)."""
import re
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle, XPreformatted)
from reportlab.platypus.tableofcontents import TableOfContents

F = "C:/Windows/Fonts/"
for name, file in (("Body", "calibri.ttf"), ("Body-B", "calibrib.ttf"), ("Body-I", "calibrii.ttf"),
                   ("Body-BI", "calibriz.ttf"), ("Mono", "consola.ttf"), ("Mono-B", "consolab.ttf"),
                   ("Head", "segoeuib.ttf"), ("Head-L", "segoeuil.ttf"), ("Sym", "seguisym.ttf")):
    pdfmetrics.registerFont(TTFont(name, F + file))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-B", italic="Mono", boldItalic="Mono-B")

INK, MUTED, ACCENT = colors.HexColor("#1d2530"), colors.HexColor("#5b6573"), colors.HexColor("#1f5fa8")
BOXES = {  # kind: (label, border, background)
    "analogy": ("Analogy", "#1b8a5a", "#eef8f2"),
    "key": ("Key idea", "#1f5fa8", "#eef4fb"),
    "code": ("In the code", "#555f6d", "#f3f4f6"),
    "warn": ("Careful", "#c0601a", "#fdf3ea"),
    "check": ("Check yourself", "#6b3fa0", "#f4eefa"),
    "say": ("Say it like this", "#0f7c86", "#eaf7f8"),
    "example": ("Worked example", "#8a6d00", "#fbf7e6"),
    "real": ("Implemented vs. future", "#a3324a", "#fbeef1"),
    "tip": ("Tip", "#1b8a5a", "#eef8f2"),
    "do": ("Do this", "#a3324a", "#fbeef1"),
}

S = {
    "body": ParagraphStyle("body", fontName="Body", fontSize=10.6, leading=14.6, textColor=INK, spaceAfter=5.5),
    "small": ParagraphStyle("small", fontName="Body", fontSize=9.4, leading=12.4, textColor=INK),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.3, leading=11.9, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Body-B", fontSize=9.3, leading=11.9, textColor=colors.white),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.6, leading=14.2, textColor=INK,
                             leftIndent=15, bulletIndent=3, spaceAfter=2.5),
    "eq": ParagraphStyle("eq", fontName="Body", fontSize=12, leading=17, alignment=TA_CENTER, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="Body-I", fontSize=9.2, leading=11.8, textColor=MUTED, alignment=TA_CENTER,
                          spaceBefore=2, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName="Head", fontSize=20, leading=25, textColor=ACCENT, spaceBefore=0, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="Head", fontSize=13.5, leading=18, textColor=INK, spaceBefore=11, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="Body-B", fontSize=11.4, leading=15, textColor=ACCENT, spaceBefore=7, spaceAfter=2.5),
    "part": ParagraphStyle("part", fontName="Head", fontSize=30, leading=36, textColor=ACCENT, alignment=TA_LEFT),
    "partsub": ParagraphStyle("partsub", fontName="Head-L", fontSize=14, leading=20, textColor=MUTED),
    "mono": ParagraphStyle("mono", fontName="Mono", fontSize=8.3, leading=10.6, textColor=INK),
    "boxtitle": ParagraphStyle("boxtitle", fontName="Body-B", fontSize=10, leading=13, spaceAfter=2),
    "toc0": ParagraphStyle("toc0", fontName="Body-B", fontSize=11.5, leading=16, spaceBefore=6, textColor=ACCENT),
    "toc1": ParagraphStyle("toc1", fontName="Body", fontSize=10.3, leading=13.6, leftIndent=14),
}

TAG_OK = r"/?(b|i|u|sub|super|font|br|strike|a|para)\b"


def md(s: str) -> str:
    """Light markup: `code`, **bold**, _{sub}, ^{super}; escapes stray & and <."""
    parts = s.split("`")                 # m_B, C_ii, σ_int ... -> subscripts, outside `code` only
    for k in range(0, len(parts), 2):
        parts[k] = SUBSCRIPT.sub(r"\1_{\2}", parts[k])
    s = "`".join(parts)
    s = re.sub(r"&(?!#?\w+;)", "&amp;", s)
    s = re.sub(r"<(?!" + TAG_OK + ")", "&lt;", s)
    s = re.sub(r"`([^`]+)`", lambda m: '<font name="Mono" size="9.2">' + m.group(1).replace("_{", "_\u0000{") + "</font>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<super>\1</super>", s)
    s = s.replace("\u0000", "")
    for ch in SYMBOLS:
        s = s.replace(ch, f'<font name="Sym">{ch}</font>')
    return s


SUBSCRIPT = re.compile(r"(?<![A-Za-z0-9_])(Δμ|[A-Za-zσμρλδΣγη]²?)_([A-Za-z0-9]+)")

#: characters Calibri lacks; drawn with Segoe UI Symbol instead
SYMBOLS = "∝★✓✕⚠⏳"


class Book:
    def __init__(self):
        self.story = []
        self.texts = []           # every string, for the glyph check
        self.part_no = 0
        self.ch_no = 0
        self.fig_no = 0

    # ---------------------------------------------------------------- text
    def _p(self, text, style="body"):
        self.texts.append(text)
        return Paragraph(md(text), S[style] if isinstance(style, str) else style)

    def p(self, *texts):
        for t in texts:
            self.story.append(self._p(t))

    def bl(self, items, style="bullet"):
        for it in items:
            self.texts.append(it)
            self.story.append(Paragraph(md(it), S[style], bulletText="•"))
        self.story.append(Spacer(1, 3))

    def nl(self, items):
        for i, it in enumerate(items, 1):
            self.texts.append(it)
            self.story.append(Paragraph(md(it), S["bullet"], bulletText=f"{i}."))
        self.story.append(Spacer(1, 3))

    def eq(self, text, note=None):
        self.texts.append(text)
        cells = [[Paragraph(md(text), S["eq"])]]
        if note:
            self.texts.append(note)
            cells.append([Paragraph(md(note), ParagraphStyle("en", parent=S["cap"], spaceAfter=0))])
        t = Table(cells, colWidths=[15.6 * cm])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fb")),
                               ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d4e3")),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.story += [Spacer(1, 2), t, Spacer(1, 6)]

    def code(self, text, title=None):
        self.texts.append(text)
        x = XPreformatted(text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), S["mono"])
        cells = ([[Paragraph(md(title), S["small"])]] if title else []) + [[x]]
        if title:
            self.texts.append(title)
        t = Table(cells, colWidths=[15.6 * cm])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f5f7")),
                               ("LINEBEFORE", (0, 0), (0, -1), 2.2, colors.HexColor("#8792a2")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 4),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        self.story += [Spacer(1, 2), t, Spacer(1, 6)]

    def table(self, rows, widths, header=True, size=None, zebra=True):
        st_c = S["cell"] if size is None else ParagraphStyle("c2", parent=S["cell"], fontSize=size, leading=size * 1.28)
        st_h = S["cellh"] if size is None else ParagraphStyle("h2c", parent=S["cellh"], fontSize=size, leading=size * 1.28)
        data = []
        for r, row in enumerate(rows):
            data.append([])
            for c in row:
                self.texts.append(str(c))
                sty = st_h if (header and r == 0) else st_c
                data[-1].append(Paragraph(md(str(c)).replace('size="9.2"', f'size="{sty.fontSize * 0.93:.1f}"'), sty))
        tot = sum(widths)
        t = Table(data, colWidths=[w / tot * 15.6 * cm for w in widths], repeatRows=1 if header else 0)
        style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cfd6df")),
                 ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                 ("LEFTPADDING", (0, 0), (-1, -1), 4.5), ("RIGHTPADDING", (0, 0), (-1, -1), 4.5)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f5d8f")))
        if zebra:
            for r in range(1 if header else 0, len(rows)):
                if (r % 2 == 0) if header else (r % 2 == 1):
                    style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f5f7fa")))
        t.setStyle(TableStyle(style))
        self.story += [Spacer(1, 2), t, Spacer(1, 7)]

    def box(self, kind, content, title=None):
        """content: list of strings; a string starting with '- ' is a bullet; ('code', text) is code."""
        label, border, bg = BOXES[kind]
        head = label + (f": {title}" if title else "")
        self.texts.append(head)
        flow = [Paragraph(md(head), ParagraphStyle("bt", parent=S["boxtitle"], textColor=colors.HexColor(border)))]
        for c in content:
            if isinstance(c, tuple):
                self.texts.append(c[1])
                flow.append(XPreformatted(c[1].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), S["mono"]))
            elif c.startswith("- "):
                self.texts.append(c[2:])
                flow.append(Paragraph(md(c[2:]), ParagraphStyle("bb", parent=S["bullet"], fontSize=10.2, leading=13.4,
                                                                leftIndent=13), bulletText="•"))
            else:
                self.texts.append(c)
                flow.append(Paragraph(md(c), ParagraphStyle("bp", parent=S["body"], fontSize=10.2, leading=13.8,
                                                            spaceAfter=3)))
        t = Table([[flow]], colWidths=[15.6 * cm])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                               ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(border)),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.story += [Spacer(1, 3), t, Spacer(1, 7)]

    def fig(self, path, width_cm, caption):
        self.fig_no += 1
        from reportlab.lib.utils import ImageReader
        iw, ih = ImageReader(path).getSize()
        img = Image(path, width=width_cm * cm, height=width_cm * cm * ih / iw)
        cap = f"Figure {self.fig_no}. {caption}"
        self.texts.append(cap)
        self.story.append(KeepTogether([Spacer(1, 3), img, Paragraph(md(cap), S["cap"])]))

    # ---------------------------------------------------------------- structure
    def part(self, title, subtitle, intro):
        self.part_no += 1
        self.story.append(PageBreak())
        label = f"Part {roman(self.part_no)}"
        self.texts += [title, subtitle] + intro
        h = Paragraph(md(f"{label}<br/>{title}"), S["part"])
        h._toc = (0, f"{label}. {title}")
        self.story += [Spacer(1, 5 * cm), h, Spacer(1, 10), Paragraph(md(subtitle), S["partsub"]), Spacer(1, 1.2 * cm)]
        for t in intro:
            self.story.append(Paragraph(md(t), S["body"]))

    def chapter(self, title):
        self.ch_no += 1
        self.story.append(PageBreak())
        text = f"{self.ch_no}. {title}"
        self.texts.append(text)
        h = Paragraph(md(text), S["h1"])
        h._toc = (1, text)
        self.story.append(h)

    def plain_chapter(self, title, toc_level=1):
        self.story.append(PageBreak())
        self.texts.append(title)
        h = Paragraph(md(title), S["h1"])
        h._toc = (toc_level, title)
        self.story.append(h)

    def h2(self, text):
        self.texts.append(text)
        h = Paragraph(md(text), S["h2"])
        h._outline = 2
        self.story += [CondPageBreak(3.2 * cm), h]

    def h3(self, text):
        self.texts.append(text)
        self.story += [CondPageBreak(2.2 * cm), Paragraph(md(text), S["h3"])]

    def space(self, h=6):
        self.story.append(Spacer(1, h))

    def pagebreak(self):
        self.story.append(PageBreak())


def roman(n):
    return ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][n]


class Doc(BaseDocTemplate):
    def __init__(self, path, title, header="sncov", header_level=1):
        self.header = header
        self.header_level = header_level      # contents level shown at the top right of each page
        super().__init__(path, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=2.2 * cm,
                         bottomMargin=2.0 * cm, title=title, author="sncov project",
                         subject="Supernova covariance matrix tool", creator="ReportLab")
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [fr], onPage=lambda c, d: None),
                               PageTemplate("main", [fr], onPageEnd=self._decor)])
        self.current = ""
        self._key = 0

    def _decor(self, c, d):
        c.saveState()
        c.setFont("Body", 8.5)
        c.setFillColor(MUTED)
        c.drawString(self.leftMargin, A4[1] - 1.35 * cm, self.header)
        c.drawRightString(A4[0] - self.rightMargin, A4[1] - 1.35 * cm, self.current[:80])
        c.setStrokeColor(colors.HexColor("#d5dbe3"))
        c.setLineWidth(0.4)
        c.line(self.leftMargin, A4[1] - 1.5 * cm, A4[0] - self.rightMargin, A4[1] - 1.5 * cm)
        c.drawCentredString(A4[0] / 2, 1.15 * cm, str(d.page))
        c.restoreState()

    def beforeDocument(self):
        self._key = 0                  # same bookmark names on every layout pass, so the contents settle
        self._last_level = 0
        self.current = ""

    def afterFlowable(self, f):
        toc = getattr(f, "_toc", None)
        if toc:
            level, text = toc
            self._key += 1
            key = f"k{self._key}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(re.sub("<[^>]+>", " ", text).replace("  ", " "), key, level=level, closed=level == 0)
            self.notify("TOCEntry", (level, text, self.page, key))
            self._last_level = level
            if level == self.header_level or text.startswith("Appendix"):
                self.current = re.sub("<[^>]+>", " ", text)
        elif getattr(f, "_outline", None) == 2:
            self._key += 1
            key = f"k{self._key}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(re.sub("<[^>]+>", "", f.getPlainText()), key,
                                      level=getattr(self, "_last_level", 0) + 1, closed=True)


def make_toc():
    toc = TableOfContents()
    toc.levelStyles = [S["toc0"], S["toc1"]]
    toc.dotsMinLevel = 1
    return toc


def glyph_check(texts):
    """Characters that Calibri or Consolas cannot draw (would show as boxes)."""
    from reportlab.pdfbase.pdfmetrics import getFont
    body = getFont("Body").face.charToGlyph
    mono = getFont("Mono").face.charToGlyph
    bad = set()
    for t in texts:
        for ch in re.sub("<[^>]+>", "", t):
            if ord(ch) > 126 and ord(ch) not in body and ord(ch) not in mono and not (
                    ch in SYMBOLS and ord(ch) in getFont("Sym").face.charToGlyph):
                bad.add(ch)
    return bad
