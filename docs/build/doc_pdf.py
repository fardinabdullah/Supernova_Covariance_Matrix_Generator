"""Render docs/DOCUMENTATION.md as a printable PDF (docs/sncov_documentation.pdf).

Handles the Markdown used in that file: headings, paragraphs, bullet and numbered lists,
tables, fenced code blocks and block quotes (rendered as formula boxes)."""

from __future__ import annotations

import re
from pathlib import Path

from lib import Book, Doc, S, glyph_check, make_toc, md
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import CondPageBreak, NextPageTemplate, PageBreak, Paragraph, Spacer

LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
RULE = re.compile(r"^\|[\s:\-|]+\|$")  # the line under the header of a table


def inline(s: str) -> str:
    """Markdown links -> their text; escaped pipes -> pipes."""
    return re.sub(r"<(https?://[^>]+)>", r"\1", LINK.sub(r"\1", s)).replace("\\|", "|")


def split_row(line: str):
    cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [inline(c.strip()) for c in cells]


def col_widths(rows, size):
    """Widths in cm (15.6 together): no word is broken where that is possible, the rest goes to the columns with more text."""

    def width(text, head):
        font = "Mono" if "`" in text else "Body-B" if head or "**" in text else "Body"
        return pdfmetrics.stringWidth(re.sub(r"[`*]", "", text), font, size * (0.95 if font == "Mono" else 1)) / cm

    need, least = [], []
    for col in zip(*rows, strict=True):
        whole = max(width(x, k == 0) for k, x in enumerate(col))
        word = max(width(w + ("`" if "`" in x else ""), k == 0) for k, x in enumerate(col) for w in x.split() or [""])
        least.append((whole if whole < 2 else min(word, 5)) + 0.4)
        need.append(min(whole, 14) + 0.4)
    free = 15.6 - sum(least)
    if free <= 0:
        return [w * 15.6 / sum(least) for w in least]
    more = sum(n - w for n, w in zip(need, least, strict=True))
    if more <= free:  # everything fits on one line
        return [n * 15.6 / sum(need) for n in need]
    return [w + free * (n - w) / more for n, w in zip(need, least, strict=True)]


def build(md_path: Path, out: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    b = Book()
    title = lines[0].lstrip("# ").strip()
    subtitle = lines[2].strip("* ") if len(lines) > 2 else ""

    # ---------------------------------------------------------------- cover
    cover_t = ParagraphStyle("ct", parent=S["part"], fontSize=30, leading=36)
    b.story += [
        Spacer(1, 5 * cm),
        Paragraph("sncov", cover_t),
        Spacer(1, 6),
        Paragraph("Supernova Distance Covariance Toolkit", S["partsub"]),
        Spacer(1, 20),
        Paragraph(md(subtitle), ParagraphStyle("cs", parent=S["body"], textColor=colors.HexColor("#5b6573"))),
        Spacer(1, 2.5 * cm),
    ]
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
    Doc(str(out), "sncov reference documentation", header="sncov · reference documentation", header_level=0).multiBuild(
        b.grouped()
    )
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
            b.story += [CondPageBreak(4.5 * cm), Spacer(1, 10), h]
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
        if s.startswith("|") and i + 1 < len(lines) and RULE.match(lines[i + 1].strip()):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not RULE.match(lines[i].strip()):
                    rows.append(split_row(lines[i]))
                i += 1
            n = max(len(r) for r in rows)
            rows = [r + [""] * (n - len(r)) for r in rows]
            size = 8.9 if n > 3 else None
            b.table(rows, col_widths(rows, size or S["cell"].fontSize), size=size)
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
            while i < len(lines) and (
                re.match(r"^(- |\d+\. )", lines[i].strip()) or (lines[i].startswith("  ") and lines[i].strip())
            ):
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
    build(
        here.parent / "DOCUMENTATION.md",
        Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "sncov_documentation.pdf",
    )
