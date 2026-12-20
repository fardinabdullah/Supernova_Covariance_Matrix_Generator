"""Render docs/DOCUMENTATION.md as a printable PDF (docs/sncov_documentation.pdf).

Handles the Markdown used in that file: headings, paragraphs, bullet and numbered lists,
tables, fenced code blocks and block quotes (rendered as formula boxes)."""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, NextPageTemplate, PageBreak, Paragraph, Spacer, Table, TableStyle

from lib import S, Book, Doc, glyph_check, make_toc, md

LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


SUB = re.compile(r"(?<![\w])(Δμ|[A-Za-zσμρλ])_([A-Za-z0-9]+)")


def inline(s: str) -> str:
    """Markdown links -> their text; escaped pipes -> pipes; C_ii-style names -> subscripts
    (outside `code` spans only)."""
    s = re.sub(r"<(https?://[^>]+)>", r"\1", LINK.sub(r"\1", s)).replace("\\|", "|")
    parts = s.split("`")
    for k in range(0, len(parts), 2):
        parts[k] = SUB.sub(r"\1_{\2}", parts[k])
    return "`".join(parts)


def split_row(line: str):
    cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [inline(c.strip()) for c in cells]


def col_widths(rows):
    n = len(rows[0])
    plain = lambda x: re.sub(r"[`*]|_\{|\}", "", x)
    head = [len(plain(c)) for c in rows[0]]
    lens = [max(len(plain(r[i])) for r in rows) for i in range(n)]
    # compress long columns, but never below the header's width
    return [max(head[i] * 1.9, min(lens[i], 60) ** 0.75 * 2.2, 6) for i in range(n)]


def build(md_path: Path, out: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    b = Book()
    title = lines[0].lstrip("# ").strip()
    subtitle = lines[2].strip("* ") if len(lines) > 2 else ""

    # ---------------------------------------------------------------- cover
    cover_t = ParagraphStyle("ct", parent=S["part"], fontSize=30, leading=36)
    b.story += [Spacer(1, 5 * cm), Paragraph("sncov", cover_t), Spacer(1, 6),
                Paragraph("Supernova Distance Covariance Toolkit", S["partsub"]), Spacer(1, 20),
                Paragraph(md(subtitle), ParagraphStyle("cs", parent=S["body"], textColor=colors.HexColor("#5b6573"))),
                Spacer(1, 2.5 * cm)]
    b.texts += [title, subtitle]

    i = 1
    # intro paragraphs and the document table, up to "## Contents"
    intro, i = [], 3
    while i < len(lines) and not lines[i].startswith("## "):
        intro.append(lines[i])
        i += 1
    body_start = i
    b.story += [NextPageTemplate("main")]
    # render the intro on the cover page
    _render(b, intro, cover=True)
    b.story += [PageBreak(), Paragraph("Contents", S["h1"]), make_toc(), PageBreak()]

    # skip the hand-written contents list
    rest = lines[body_start:]
    out_lines, skip = [], False
    for ln in rest:
        if ln.startswith("## Contents"):
            skip = True
            continue
        if skip and ln.startswith("---"):
            skip = False
            continue
        if not skip:
            out_lines.append(ln)
    _render(b, out_lines)

    bad = glyph_check(b.texts)
    if bad:
        print("warning, glyphs missing from the fonts:", "".join(sorted(bad)))
    Doc(str(out), "sncov reference documentation", header="sncov · reference documentation",
        header_level=0).multiBuild(b.story)
    print("wrote", out)


def _render(b: Book, lines, cover=False):
    i = 0
    para = []

    def flush():
        if para:
            b.p(inline(" ".join(x.strip() for x in para)))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("```"):
            flush()
            j = i + 1
            block = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                block.append(lines[j])
                j += 1
            b.code("\n".join(block))
            i = j + 1
            continue
        if s.startswith("## "):
            flush()
            text = inline(s[3:])
            b.texts.append(text)
            h = Paragraph(md(text), S["h1"])
            h._toc = (0, text)
            b.story += [CondPageBreak(12 * cm), Spacer(1, 10), h]
            i += 1
            continue
        if s.startswith("### "):
            flush()
            text = inline(s[4:])
            b.texts.append(text)
            h = Paragraph(md(text), S["h2"])
            h._toc = (1, text)
            b.story += [CondPageBreak(3.2 * cm), h]
            i += 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not re.match(r"^\|[\s:\-|]+\|$", lines[i].strip()):
                    rows.append(split_row(lines[i]))
                i += 1
            n = max(len(r) for r in rows)
            rows = [r + [""] * (n - len(r)) for r in rows]
            b.table(rows, col_widths(rows), size=8.9 if n > 3 else None)
            continue
        if s.startswith(">"):
            flush()
            q = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q.append(lines[i].strip().lstrip("> ").strip())
                i += 1
            b.eq(inline(" ".join(q)).replace("**", ""))
            continue
        if re.match(r"^(- |\d+\. )", s):
            flush()
            items, numbered = [], bool(re.match(r"^\d+\.", s))
            while i < len(lines) and (re.match(r"^(- |\d+\. )", lines[i].strip()) or
                                      (lines[i].startswith("  ") and lines[i].strip())):
                t = lines[i].strip()
                if re.match(r"^(- |\d+\. )", t):
                    items.append(re.sub(r"^(- |\d+\. )", "", t))
                else:
                    items[-1] += " " + t
                i += 1
            (b.nl if numbered else b.bl)([inline(x) for x in items])
            continue
        if s == "---" or s == "":
            flush()
            i += 1
            continue
        para.append(ln)
        i += 1
    flush()


if __name__ == "__main__":
    import sys
    here = Path(__file__).resolve().parent
    build(here.parent / "DOCUMENTATION.md", Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "sncov_documentation.pdf")
