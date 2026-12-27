"""The presentation: every method of sncov, followed down to single cells.

    python docs/build/slides.py                  writes docs/sncov_presentation.pdf and sncov_presentation_notes.pdf
    python docs/build/slides.py --deck FOLDER    also writes the slides as separate HTML files (for a slide editor)

Every number comes from cellcalc.py, where it is worked out by hand and compared with sncov, or from the last
validation and test run.  The PDF is printed by Microsoft Edge or Google Chrome.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from math import erfc
from pathlib import Path

import cell_by_cell as cbc
import cellcalc as cc
import numpy as np
from cell_by_cell import br, g, sci, u
from lib import browser

ROOT = cc.ROOT
TITLE = "From light curves to the covariance matrix, cell by cell"
FONTS = {
    "stix-two-text": (
        "STIX Two Text",
        "https://fonts.googleapis.com/css2?family=STIX+Two+Text:wght@400..700&display=swap",
    ),
    "inter": ("Inter", "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"),
}
OWN, SHARED, INK, GREY, LINE = "#1F5A9D", "#A4480A", "#121B33", "#5B6579", "#D9D4C7"
BANDS = {"g": "#2E7D6B", "r": "#9B3A63", "i": "#6B6F7C"}  # filters: neither the blue nor the orange of the errors

CSS = """:root {
  --ink: #121B33; --text: #37435B; --muted: #5B6579; --paper: #F7F5EF; --panel: #FFFDF9; --line: #D9D4C7;
  --own: #1F5A9D; --own-soft: #DCE8F5; --shared: #A4480A; --shared-soft: #FAE3CF; --night: #0E1830; --pale: #D5DEEE;
}
body { font-family: Inter, Arial, sans-serif; color: var(--text); }
h1, h2, h3, p, table { margin: 0; }
section { background: var(--paper); padding: 112px 128px 152px; display: flex; flex-direction: column; counter-increment: page; }
section::after { content: counter(page); position: absolute; right: 128px; bottom: 64px; font-size: 24px; color: var(--muted); }
.night { background: var(--night); color: var(--pale); }
.night::after { color: var(--pale); }
.over { font-size: 24px; font-weight: 600; line-height: 1.3; color: var(--muted); margin-bottom: 10px; }
.title { font-family: 'STIX Two Text', Cambria, Georgia, serif; font-size: 60px; font-weight: 600; line-height: 1.1; color: var(--ink); }
.cover { font-family: 'STIX Two Text', Cambria, Georgia, serif; font-size: 92px; font-weight: 600; line-height: 1.08; color: #F7F5EF; }
.body { flex: 1; display: flex; gap: 72px; margin-top: 40px; }
.col { display: flex; flex-direction: column; gap: 26px; }
.text { font-size: 28px; line-height: 1.42; }
.lab { font-size: 24px; line-height: 1.35; color: var(--muted); }
.eq { font-family: 'STIX Two Text', Cambria, Georgia, serif; font-size: 34px; line-height: 1.4; color: var(--ink); }
.big { font-family: 'STIX Two Text', Cambria, Georgia, serif; font-size: 52px; line-height: 1.35; color: var(--ink); }
.pale { color: var(--pale); }
.sub { font-size: 30px; font-weight: 600; line-height: 1.3; color: var(--ink); }
.own { color: var(--own); }
.shared { color: var(--shared); }
.step { display: flex; flex-direction: column; gap: 4px; border-top: 1px solid var(--line); padding-top: 14px; }
.card { flex: 1; display: flex; flex-direction: column; gap: 14px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 32px; }
.src { position: absolute; left: 128px; bottom: 64px; width: 1500px; font-size: 24px; line-height: 1.3; color: var(--muted); }
.tick { position: absolute; font-size: 24px; line-height: 30px; color: var(--muted); white-space: nowrap; }
.mark { position: absolute; font-size: 24px; line-height: 30px; font-weight: 600; color: var(--ink); white-space: nowrap; }
.node { position: absolute; box-sizing: border-box; display: flex; flex-direction: column; justify-content: center; gap: 2px; background: var(--panel); border: 2px solid var(--muted); border-radius: 8px; padding: 10px 20px; }
.nodehead { font-size: 26px; font-weight: 600; line-height: 1.25; color: var(--ink); text-align: center; }
.nodetext { font-size: 24px; line-height: 1.3; text-align: center; }
table { font-size: 26px; font-variant-numeric: tabular-nums; }
th { color: var(--ink); font-weight: 600; }
.t24 { font-size: 24px; }
.t28 { font-size: 28px; }
.t32 { font-size: 32px; }
.t33 { font-size: 33px; line-height: 2; }
.n { text-align: right; }
.d { text-align: right; background: var(--own-soft); color: var(--own); font-weight: 600; }
.o { text-align: right; background: var(--shared-soft); color: var(--shared); }
.k { text-align: right; background: #ECE8DC; color: var(--ink); }
.sum { font-weight: 600; color: var(--ink); }
"""


# ---------------------------------------------------------------------- small pieces of HTML
def H(text: str) -> str:
    """Our notation as HTML: m_B, x_1, _{..}, ^{..}, **bold**, {o|own error} in blue, {s|shared error} in orange."""
    t = html.escape(str(text), quote=False)
    t = re.sub(r"\^\{(.+?)\}", r"<sup>\1</sup>", t)
    t = re.sub(r"_\{(.+?)\}", r"<sub>\1</sub>", t)
    t = re.sub(r"(?<=[A-Za-zμσχ])_([A-Za-z0-9α-ω])(?![A-Za-z0-9α-ω_])", r"<sub>\1</sub>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\{o\|(.+?)\}", r'<span class="own">\1</span>', t)
    t = re.sub(r"\{s\|(.+?)\}", r'<span class="shared">\1</span>', t)
    return t.replace(" mag", "\u00a0mag").replace("\n", "<br>").replace("'", "’")


def P(text, cls="text", style="") -> str:
    return f'<p class="{cls}"' + (f' style="{style}"' if style else "") + f">{H(text)}</p>"


def step(label, formula) -> str:
    return f'<div class="step">{P(label, "lab") if label else ""}{P(formula, "eq")}</div>'


def short(x, n=4) -> str:
    """5.2811·10^{−4}, without spaces."""
    return sci(x, n).replace(" · ", "·")


def col(*parts, width=None, cls="col") -> str:
    return f'<div class="{cls}" style="' + (f"width:{width}px" if width else "flex:1") + f'">{"".join(parts)}</div>'


def body(*columns) -> str:
    return f'<div class="body">{"".join(columns)}</div>'


def table(rows, widths, cls="", cell=None) -> str:
    """First row = header.  widths in %; cell(i, j) gives the class of a cell (default: numbers to the right)."""
    out = [f"<table{f' class={chr(34)}{cls}{chr(34)}' if cls else ''}>"]
    for i, row in enumerate(rows):
        out.append("<tr>")
        for j, value in enumerate(row):
            c = (cell(i, j) if cell else None) or ""
            tag, width = ("th", f' style="width:{widths[j]}%"') if i == 0 else ("td", "")
            klass = f' class="{c}"' if c else ""
            out.append(f"<{tag}{klass}{width}>{H(value)}</{tag}>")
        out.append("</tr>")
    return "".join(out) + "</table>"


def slide(name, over, title, content, notes, source="", cls="") -> tuple[str, str]:
    head = (P(over, "over") if over else "") + (f'<h2 class="title">{H(title)}</h2>' if title else "")
    foot = P(source, "src") if source else ""
    note = html.escape(" ".join(notes.split()), quote=False).replace("'", "’")
    return (
        name,
        f'<section id="{name}"{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>\n{head}\n{content}\n{foot}\n<aside>{note}</aside>\n</section>\n',
    )


class Fig:
    """A chart: lines and areas as a drawing, all words as text on top of it."""

    def __init__(self, w, h, x, y, label, pad=(96, 24, 50, 84)):
        self.w, self.h, self.x, self.y, self.label = w, h, x, y, label
        self.l, self.r, self.t, self.b = pad
        self.draw, self.words = [], []

    def X(self, v):
        return self.l + (v - self.x[0]) / (self.x[1] - self.x[0]) * (self.w - self.l - self.r)

    def Y(self, v):
        return self.h - self.b - (v - self.y[0]) / (self.y[1] - self.y[0]) * (self.h - self.t - self.b)

    def line(self, xs, ys, color, width=4, dash=""):
        d = " ".join(f"{self.X(a):.1f},{self.Y(b):.1f}" for a, b in zip(xs, ys, strict=True))
        self.draw.append(
            f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"'
            + (f' stroke-dasharray="{dash}"' if dash else "")
            + "/>"
        )

    def area(self, xs, ys, color, opacity=0.25):
        d = " ".join(f"{self.X(a):.1f},{self.Y(b):.1f}" for a, b in zip(xs, ys, strict=True))
        self.draw.append(
            f'<polygon points="{self.X(xs[0]):.1f},{self.Y(0):.1f} {d} {self.X(xs[-1]):.1f},{self.Y(0):.1f}" fill="{color}" fill-opacity="{opacity}"/>'
        )

    def dots(self, xs, ys, color, r=8, err=None):
        for k, (a, b) in enumerate(zip(xs, ys, strict=True)):
            if err is not None:
                self.draw.append(
                    f'<line x1="{self.X(a):.1f}" x2="{self.X(a):.1f}" y1="{self.Y(b - err[k]):.1f}" y2="{self.Y(b + err[k]):.1f}" stroke="{color}" stroke-width="3"/>'
                )
            self.draw.append(f'<circle cx="{self.X(a):.1f}" cy="{self.Y(b):.1f}" r="{r}" fill="{color}"/>')

    def bars(self, xs, ys, width, color):
        for a, b in zip(xs, ys, strict=True):
            x0, x1 = self.X(a - width / 2), self.X(a + width / 2)
            self.draw.append(
                f'<rect x="{x0:.1f}" y="{self.Y(b):.1f}" width="{x1 - x0:.1f}" height="{self.Y(0) - self.Y(b):.1f}" fill="{color}"/>'
            )

    def word(self, left, top, text, width=200, align="left", cls="tick", color=""):
        extra = f";color:{color}" if color else ""
        self.words.append(
            f'<p class="{cls}" style="left:{left:.0f}px;top:{top:.0f}px;width:{width}px;text-align:{align}{extra}">{H(text)}</p>'
        )

    def axes(self, xt, yt, xname, yname, fx=str, fy=str):
        for v in yt:
            y = self.Y(v)
            self.draw.insert(
                0,
                f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LINE}" stroke-width="2"/>',
            )
            self.word(0, y - 15, fy(v), self.l - 14, "right")
        self.draw.append(
            f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{self.h - self.b}" y2="{self.h - self.b}" stroke="{GREY}" stroke-width="2"/>'
        )
        for v in xt:
            self.word(self.X(v) - 70, self.h - self.b + 8, fx(v), 140, "center")
        self.word(self.l, self.h - 34, xname, self.w - self.l - self.r, "center")
        self.word(self.l, 0, yname, 600)
        return self

    def html(self) -> str:
        return (
            f'<div style="position:relative;width:{self.w}px;height:{self.h}px">'
            f'<svg aria-label="{html.escape(self.label)}" style="position:absolute;left:0;top:0" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">{"".join(self.draw)}</svg>'
            f"{''.join(self.words)}</div>"
        )


# ---------------------------------------------------------------------- the idea
def real_matrix(per_survey=10):
    """Correlations of real Pantheon+ supernovae from four surveys, calculated by sncov: the picture on the first slide."""
    t = cbc.cc.pd.read_csv(cc.PANTHEON / "Pantheon+SH0ES.dat", sep=r"\s+", dtype={"CID": str})
    t = t[(t.zHD > 0.03) & ~t.CID.duplicated(keep=False)]
    pick = [
        t[t.IDSURVEY == s].sort_values("zHD").iloc[:: max(1, (t.IDSURVEY == s).sum() // per_survey)][:per_survey]
        for s in (150, 1, 15, 4)
    ]
    C = cc.sn_run([cc.pd.concat(pick, ignore_index=True)], fit_cosmo=False).covariance.cov
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def cover(D):
    R = D.get("cover") if "cover" in D else real_matrix()
    n, size = len(R), 17.5
    top = np.sort(np.abs(R[np.triu_indices(n, 1)]))[-1]
    cells = []
    for i in range(n):
        for j in range(n):
            a = 1.0 if i == j else (abs(R[i, j]) / top) ** 0.5
            color = "#F2A950" if i == j else ("#E8D9BF" if R[i, j] > 0 else "#7FA3D6")
            cells.append(
                f'<rect x="{j * size:.1f}" y="{i * size:.1f}" width="{size - 1.5}" height="{size - 1.5}" fill="{color}" fill-opacity="{0.05 + 0.95 * a if i != j else 1:.2f}"/>'
            )
    w = round(n * size)
    art = f'<svg aria-label="Matrix of {n} by {n} cells: a bright diagonal and fainter blocks for supernovae of the same survey" width="{w}" height="{w}" viewBox="0 0 {w} {w}">{"".join(cells)}</svg>'
    left = (
        '<div class="col" style="flex:1;justify-content:center;gap:40px">'
        f'<h1 class="cover">{H("From light curves to the covariance matrix")}</h1>'
        + P(
            "Every method of the sncov toolkit, followed down to single cells",
            "text pale",
            "font-size:34px;width:800px",
        )
        + "</div>"
    )
    right = f'<div class="col" style="width:{w}px;justify-content:center;gap:20px">{art}{P(f"{n} real supernovae from four surveys: how strongly their errors are linked", "lab pale")}</div>'
    notes = """Our tool turns observations of supernovae into a covariance matrix. My task was to build this matrix. Today I take single
    cells of the matrix and show every calculation that leads to them, for every method in the tool. The picture is a real result:
    supernovae from four surveys. The bright diagonal is each supernova with itself. The faint blocks are supernovae measured by the same
    survey, which share errors."""
    return slide("cover", "", "", body(left, right), notes, cls="night")


def one_cell(D):
    S = D["four"]
    C, names, s = S["C"], S["names"], S["S"][2]
    rows = [["", *names]] + [[a, *[u(C[i, j]) for j in range(4)]] for i, a in enumerate(names)]
    mark = lambda i, j: "n" if i == 0 and j else (("d" if i == j else "o") if i and j else "")
    left = col(
        table(rows, [20, 20, 20, 20, 20], "t33", mark),
        P("Unit: 10^{−6} mag². The table is the same above and below the diagonal.", "lab"),
        width=940,
    )
    right = col(
        P("On the diagonal: {o|the error of one distance}", "sub"),
        P(f"error of {s['name']} = √{C[2, 2]:.6f} = {np.sqrt(C[2, 2]):.3f} mag", "eq"),
        '<div style="height:72px"></div>',
        P("Beside the diagonal: {s|the shared error of two}", "sub"),
        P(f"6057 and 18965: {u(C[1, 2])} · 10^{{−6}} mag²", "eq"),
        P("Both were measured by the same telescope, so a calibration error moves both in the same direction.", "text"),
    )
    notes = """This is a complete covariance matrix for four real supernovae. A number on the diagonal is the squared error of one distance.
    Take the square root and you get the error in magnitudes. A number beside the diagonal says how much error two supernovae have in
    common. If it is zero, their errors are independent. A list of errors would only give us the diagonal. The matrix also keeps the links."""
    return slide(
        "one-cell",
        "The idea",
        "What one cell says",
        body(left, right),
        notes,
        "Four supernovae of the Pantheon+ sample, calculated with the standard settings",
    )


def rule(D):
    card = lambda head, eq, note, c: f'<div class="card">{P(head, "sub " + c)}{P(eq, "eq")}{P(note, "lab")}</div>'
    content = (
        '<div class="col" style="flex:1;margin-top:44px;justify-content:space-between">'
        + '<div class="col" style="gap:14px">'
        + P("C_{ij} = Σ_{k} {s|s_{k}(i) · s_{k}(j)}", "big")
        + P("C_{ii} = Σ {o|(own error)²} + Σ_{k} {s|s_{k}(i)²}", "big")
        + P("s_{k}(i) says how far the distance of supernova i moves when the shared cause k is wrong by one error.")
        + "</div>"
        + P(
            "Example: supernova 1 has an own error of 0.10 mag, supernova 2 of 0.12 mag. The calibration of their telescope is uncertain by 0.01 mag."
        )
        + '<div style="display:flex;gap:32px">'
        + card("Cell (1, 1)", "{o|0.10²} + {s|0.01²} = 0.0101", "own error and shared error", "own")
        + card("Cell (2, 2)", "{o|0.12²} + {s|0.01²} = 0.0145", "own error and shared error", "own")
        + card("Cell (1, 2)", "{s|0.01 · 0.01} = 0.0001", "only what both share", "shared")
        + "</div></div>"
    )
    notes = """There is only one rule, and every method of the tool uses it. Each cause of error moves a distance by some amount. For two
    supernovae we multiply the two shifts of the same cause and add up all causes. On the diagonal we also add the supernova's own errors,
    which it shares with nobody. In the example, the own errors give 0.01 and 0.0144, and the telescope adds 0.0001 to every cell. The rest
    of the talk is about where these errors come from."""
    return slide("rule", "The idea", "The rule for every cell", content, notes)


def ways(D):
    box = lambda x, y, w, h, head, text="", color="", fill="": (
        f'<div class="node" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px'
        + (f";border-color:{color}" if color else "")
        + (f";background:{fill}" if fill else "")
        + f'">{P(head, "nodehead")}{P(text, "nodetext") if text else ""}</div>'
    )
    line = lambda x, y1, y2: (
        f'<x-connector x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" style="color:{GREY};border-width:3px"></x-connector>'
    )
    parts = [
        box(0, 0, 380, 104, "Light curves", "SALT method"),
        box(428, 0, 380, 104, "Table", "with m_B, x_1, c"),
        box(856, 0, 380, 104, "Light curves", "direct method"),
        box(1284, 0, 380, 104, "Table", "with distances"),
        box(0, 148, 380, 88, "SALT fit", "gives x_0, x_1, c"),
        box(856, 148, 380, 88, "MLCS2k2 fit", "gives μ, Δ, A_V"),
        box(0, 280, 808, 104, "Matrix 1: errors of m_B, x_1 and c", "3N × 3N cells", OWN),
        box(0, 428, 808, 72, "α and β: fitted with Matrix 1, or published"),
        box(856, 280, 808, 220, "Errors added to each distance", "{o|own: scatter, lensing, motion, redshift}\n{s|shared: calibration, redshift offset, dust, correction, host}"),
        box(0, 544, 1664, 112, "Matrix 2: errors of the distances, N × N cells", "each cell = {o|own errors (diagonal only)} + {s|shared errors}", INK, "#ECE8DC"),
        line(190, 104, 148), line(190, 236, 280), line(618, 104, 280), line(404, 384, 428), line(404, 500, 544),
        line(1046, 104, 148), line(1046, 236, 280), line(1474, 104, 280), line(1260, 500, 544),
    ]  # fmt: skip
    host = f'<div style="position:relative;width:1664px;height:660px;margin-top:36px">{"".join(parts)}</div>'
    notes = """There are four ways into the tool. If we have our own light curves, we can use SALT, which is the standard, or the direct
    method, which gives the distance at once. If somebody gives us a table, it holds either the light-curve numbers or finished distances.
    The left side builds Matrix 1 first and needs alpha and beta. The right side does not. In the end all ways lead to the same kind of
    matrix, with the same shared errors. I will go through them from left to right."""
    return slide("ways", "The idea", "Four ways in, one matrix", host, notes)


def everything(D):
    own = [
        ["{o|Own error (in C_{ii})}", "Expression"],
        ["light curve, SALT", "σ²(m_B) + α²σ²(x_1) + β²σ²(c) + 2α cov(m_B, x_1) − 2β cov(m_B, c) − 2αβ cov(x_1, c)"],
        ["light curve, direct", "σ²(μ)"],
        ["scatter", "0.10²"],
        ["lensing", "(0.055 · z)²"],
        ["motion of the galaxy", "(slope · (1 + z) · 250 / 299,792)²"],
        ["redshift error", "(slope · σ_z)²"],
        ["error of the correction", "σ²(correction)"],
    ]
    shared = [
        ["{s|Shared cause}", "Shift s of a distance"],
        ["calibration", "0.01, one cause per survey"],
        ["offset of all redshifts", "slope · 0.00004"],
        ["dust in our galaxy", "0.05 · E(B−V) · (4.1 − β)"],
        ["bias correction", "0.1 · correction"],
        ["mass of the host galaxy", "+0.005 or −0.005"],
    ]
    left = col(table(own, [34, 66]), width=920)
    right = col(
        table(shared, [44, 56]),
        P("Two supernovae share a cause: s(i) · s(j) is added to their cell.", "text"),
        P("slope = dμ/dz, how fast the distance modulus changes with redshift", "lab"),
    )
    notes = """This is the complete expression with the standard settings. On the left are the errors that belong to one supernova. They
    stand only on the diagonal. The first line is the error from the light curve. With SALT it has six parts, because brightness, shape and
    colour are mixed with alpha and beta. On the right are the errors that several supernovae share. Each has one number per supernova, its
    shift. All the numbers here, such as 0.10 or 0.01, are settings and can be changed."""
    return slide(
        "everything",
        "The idea",
        "Everything a cell can contain",
        body(left, right),
        notes,
        "Unit of the errors and shifts: mag",
    )


# ---------------------------------------------------------------------- light curves with SALT
def one_point(D):
    F = D["salt"]
    r, x, s = F["r"], F["point"], F["step"]
    w, ph = x["w"], x["photons"] * 1e5
    f = Fig(
        600,
        540,
        (3600, 5650),
        (0, 10),
        "Photons in every step of 5 angstrom through the g filter; the step at 4,622.5 angstrom is marked",
    )
    f.area(w, ph, BANDS["g"], 0.22)
    f.line(w, ph, BANDS["g"])
    k = int(np.argmin(abs(w - s["w"])))
    f.line([w[k], w[k]], [0, ph[k]], SHARED, 5)
    f.axes(
        [4000, 4500, 5000, 5500],
        [0, 2, 4, 6, 8, 10],
        "wavelength (Å)",
        "photons in a 5 Å step (10^{−5})",
        lambda v: f"{v:,}",
    )
    f.word(f.X(w[k]) + 14, f.Y(1.6), "4,622.5 Å", 160, "left", "mark", SHARED)
    left = col(
        step(
            "Light of the SALT model at one wavelength", "F = x_0 · [ M_0 + x_1 · M_1 ] · 10^{−0.4 · c · CL} / (1 + z)"
        ),
        step(
            f"At {s['w']:,.1f} Å",
            f"F = {short(F['fit_x0'])} · [ {short(s['m0'])} + {br(r.x1)} · ({short(s['m1'])}) ]\n· {s['red']:.5f} / {1 + r.z:.4f} = {short(s['F'])}",
        ),
        step(
            "Photons in this step of 5 Å: light · transmission · wavelength · width / (h·c)",
            f"{short(s['F'])} · {s['T']:.4f} · {s['w']:,.1f} · 5 / ({short(s['hc'])}) = {short(s['photons'])}",
        ),
        step(
            f"All {len(w)} steps added, compared with a star of magnitude 0",
            f"10^{{0.4 · 27.5}} · {x['photons'].sum():.7f} / {x['zero']:,.1f} = **{x['model']:.2f}**",
        ),
        width=1000,
    )
    notes = f"""We start with the first number, one measured point. The telescope measured {x["seen"]:.0f} plus or minus {x["err"]:.0f} in the g
    filter. What does the model expect? SALT gives the light of a supernova at every wavelength. The filter lets only a part of it through.
    So we go through the filter in small steps of 5 angstrom, count the photons in each step, and add them up. The picture shows these
    steps. The result is {x["model"]:.0f}. This is the only place where the shape of the filter enters, so we must know our filters well."""
    return slide(
        "one-point",
        "Light curves with SALT: the fit",
        "What the model expects for one point",
        body(left, col(f.html(), width=600)),
        notes,
        f"{F['one']} of a simulated survey (demo E), filter g, day {x['mjd']:.2f}. Measured: {x['seen']:.2f} ± {x['err']:.2f}",
    )


def light_curve(D):
    F = D["salt"]
    r, x, pts = F["r"], F["point"], F["points"]
    m = F["model_obj"]
    f = Fig(
        860,
        580,
        (-15, 45),
        (0, 4000),
        "Light curve with 54 measured points in the filters g, r and i and the fitted model as lines",
    )
    t = np.linspace(-14, 44, 80)
    for b, color in BANDS.items():
        q = pts[pts["filter"] == f"sdss{b}"]
        f.line(t, m.bandflux(f"sdss{b}", r.t0 + t * 1.0, 27.5, "ab"), color, 3)
        f.dots(q.mjd - r.t0, q.flux, color, 7, q.fluxerr.to_numpy())
    f.axes(
        [-10, 0, 10, 20, 30, 40],
        [0, 1000, 2000, 3000],
        "days from the brightest moment",
        "brightness (flux)",
        lambda v: g(v, 0),
        lambda v: f"{v:,}",
    )
    for k, (b, color) in enumerate(BANDS.items()):
        f.word(f.w - 190, 32 + 34 * k, f"filter {b}", 160, "right", "mark", color)
    p = pts[(pts["filter"] == "sdssg") & (abs(pts.mjd - x["mjd"]) < 0.01)].iloc[0]
    pull = (p.flux - p.model) / p.total
    right = col(
        step(
            "Error of the point: measurement and model", f"√( {p.fluxerr:.2f}² + {p.model_err:.2f}² ) = {p.total:.2f}"
        ),
        step("Difference in units of this error", f"( {p.flux:.2f} − {p.model:.2f} ) / {p.total:.2f} = {pull:.3f}"),
        step(f"Squared and added for all {len(pts)} points", f"χ² = Σ (difference / error)² = **{F['chi2']:.2f}**"),
        P(
            f"The points of one filter also share a small error of the model's colour. With it, this point counts {p.part:.3f} instead of {pull**2:.3f}. The sum contains it for all points."
        ),
    )
    notes = f"""Now we compare the model with all {len(pts)} points of this supernova. For each point we divide the difference by its error. The
    error has two parts: the measurement error, and the error of the SALT model itself. We square and add. The result, chi squared, is
    {F["chi2"]:.1f}. With {len(pts)} points and four fitted numbers, anything up to about {int(r.ndof)} is a good fit. Here the lines are the best model
    and the dots are the measurements."""
    return slide(
        "light-curve",
        "Light curves with SALT: the fit",
        "From 54 points to χ²",
        body(col(f.html(), width=860), right),
        notes,
        f"{F['one']}, z = {r.z:.4f}: 18 nights in three filters",
    )


def valley(D):
    F = D["salt"]
    r, sc, H4 = F["r"], F["scan"]["c"], F["H"]
    cs, q = np.array([a for a, _ in sc]), np.array([b for _, b in sc])
    f = Fig(
        700,
        540,
        (-0.165, -0.075),
        (15, 36),
        "χ² for five values of the colour c: a valley with its lowest point at −0.120",
        (76, 24, 50, 84),
    )
    t = np.linspace(cs[0], cs[-1], 60)
    f.line(t, np.polyval(np.polyfit(cs - cs[2], q, 4), t - cs[2]), GREY, 4)
    f.dots(cs, q, INK, 9)
    f.axes([-0.16, -0.14, -0.12, -0.10, -0.08], [15, 20, 25, 30, 35], "colour c", "χ²", lambda v: g(v, 2))
    f.word(f.X(cs[2]) - 150, f.Y(20) + 12, f"{q[2]:.2f} at c = {g(cs[2], 4)}", 300, "center", "mark")
    e = cs[3] - cs[2]
    alone = np.sqrt(2 / H4[3, 3])
    rows = [
        ["", "best value", "error"],
        ["x_0 (10^{−4})", f"{r.x0 * 1e4:.4f}", f"{r.x0_err * 1e4:.4f}"],
        ["x_1", g(r.x1), f"{r.x1_err:.4f}"],
        ["c", g(r.c), f"{r.c_err:.4f}"],
    ]
    right = col(
        step(
            "Steepness of the valley (second derivative)",
            f"H = ( {q[1]:.3f} − 2 · {q[2]:.3f} + {q[3]:.3f} ) / {e:.5f}² = {(q[1] - 2 * q[2] + q[3]) / e**2:,.0f}",
        ),
        step("Error of c, if the other numbers were known", f"√( 2 / H ) = {alone:.4f}"),
        step(
            "All four numbers free: t_0, x_0, x_1, c",
            f"covariance = 2 · H^{{−1}}, a 4 × 4 matrix; error of c = {np.sqrt(F['P'][3, 3]):.4f}",
        ),
        table(rows, [40, 30, 30], cell=lambda i, j: "n" if j else ""),
    )
    notes = f"""How do we find the best numbers? We move them until chi squared is as small as possible. Here I show the colour c. The lowest
    point is the best value. The error comes from the shape of the valley. A steep valley means that c is well known, a flat valley means
    that it is poorly known. If only c were free, the error would be {alone:.4f}. But the other numbers can move too, and then the error grows to
    {np.sqrt(F["P"][3, 3]):.4f}. That is what the inverse of the 4 by 4 matrix does. Here the first covariances appear."""
    return slide(
        "valley",
        "Light curves with SALT: the fit",
        "The best colour and its error",
        body(col(f.html(), width=700), right),
        notes,
        f"{F['one']}. x_0 is given on the scale of the published tables ({F['scale']:.4f} times the value of the fit)",
    )


def matrix_one(D):
    F = D["salt"]
    r, o = F["r"], F["o"]
    fit = F["smb"] ** 2
    A = F["six"][:3, :3]
    rows = [["10^{−6}", "m_B", "x_1", "c"]] + [
        [nm, *[u(A[i, j]) for j in range(3)]] for i, nm in enumerate(("m_B", "x_1", "c"))
    ]
    left = col(
        step("From brightness to magnitude", f"m_B = −2.5 · log_{{10}}( {sci(r.x0, 4)} ) + 10.635 = {F['mb']:.4f}"),
        step(
            "Its error",
            f"σ(m_B) = 1.0857 · {r.x0_err * 1e4:.4f} / {r.x0 * 1e4:.4f} = {F['smb']:.6f},  squared: {u(fit)} · 10^{{−6}}",
        ),
        step(
            "Errors that the light curve does not show",
            f"{{o|{u(o['int'], 0)} scatter + {u(o['lens'])} lensing + {u(o['vel'])} motion}} + {{s|{u(o['cal'], 0)} calibration + {u(o['zs'], 2)} redshift offset}} = {u(F['rest'])}",
        ),
        step("The first cell of Matrix 1", f"{u(fit)} + {u(F['rest'])} = **{u(A[0, 0])}**"),
        width=960,
    )
    right = col(
        table(rows, [22, 28, 28, 22], "t32", lambda i, j: "n" if i == 0 and j else ("k" if i and j else "")),
        P(
            f"The nine cells of {F['one']}. The other covariances come straight from the fit. With {F['n']} supernovae Matrix 1 has {3 * F['n']} × {3 * F['n']} cells.",
            "text",
        ),
    )
    notes = """Matrix 1 holds the errors of the three light-curve numbers. First we turn the brightness into a magnitude. Then we add errors
    that the light curve cannot show: supernovae are not all equally bright, light is bent on its way, galaxies move, and the telescope's
    calibration is not perfect. All of these change the brightness as a whole, so they go into the m_B cell. These nine numbers belong to one
    supernova. The app shows them for each supernova, and they can be downloaded."""
    return slide(
        "matrix-one",
        "Light curves with SALT: Matrix 1",
        "Matrix 1: the errors of m_B, x_1 and c",
        body(left, right),
        notes,
        f"{F['one']}. Unit of the cells: 10^{{−6}}",
    )


def alpha_beta(D):
    F = D["salt"]
    a, b, e = F["alpha"], F["beta"], F["ab"].errors
    off = (b - 2.9) / e["beta"]
    one_in = round(1 / erfc(off / 2**0.5), -1)  # how often chance alone puts a value at least this far away
    rows = [["χ²", *[f"β\u00a0=\u00a0{b + d:.3f}" for d in (-0.3, 0, 0.3)]]] + [
        [f"α\u00a0=\u00a0{a + d:.3f}", *[f"{F['scan_ab'][i][j]:.2f}" for j in range(3)]]
        for i, d in enumerate((-0.02, 0, 0.02))
    ]
    left = col(
        step("Distance with a trial α and β", "μ = m_B − M + α · x_1 − β · c"),
        step("Residual of supernova i", "r_i = μ_i − μ_{expected}(z_i) − common shift"),
        step(
            "Errors of these distances, from the six parts of Matrix 1",
            "C(α, β) = V_0 + α²V_a + β²V_b + 2α V_{0a} − 2β V_{0b} − 2αβ V_{ab}",
        ),
        step("What is made as small as possible", "χ² = Σ_{ij} r_i · (C^{−1})_{ij} · r_j"),
        width=900,
    )
    right = col(
        table(rows, [25, 25, 25, 25], "t28", lambda i, j: "k" if (i, j) == (2, 2) else ("n" if j else "")),
        P(f"α = {a:.3f} ± {e['alpha']:.3f}\nβ = {b:.2f} ± {e['beta']:.2f}", "big"),
        P(f"Found from {F['n']} supernovae. The tool needs at least 20 for this fit.", "text"),
    )
    notes = f"""Alpha and beta say how much brighter a slowly fading supernova is, and how much fainter a red one is. We do not have to take them
    from a paper. With the right values the distances follow the redshifts best. For every trial value the tool calculates all distances and
    also builds their covariance matrix again. The table shows chi squared around the best values. Any other pair gives a larger number. For
    this we need Matrix 1. A common shift of all distances is fitted too, so neither the Hubble constant nor the true brightness matters.
    The simulated survey was made with alpha 0.165 and beta 2.90. Beta is {off:.1f} errors away, which happens by chance in about one of
    {one_in:.0f} surveys."""
    return slide(
        "alpha-beta",
        "Light curves with SALT: α and β",
        "α and β from the supernovae themselves",
        body(left, right),
        notes,
        "Simulated survey of 110 supernovae (demo E)",
    )


def diagonal_cell(D):
    F = D["salt"]
    r, a, b, N9 = F["r"], F["alpha"], F["beta"], F["nine"]
    A = F["six"][:3, :3]
    w = [1, a, -b]
    head = ["10^{−6}", "m_B:  × 1", f"x_1:  × {g(a, 5)}", f"c:  × {br(-b, 5)}"]
    rows = [head] + [
        [f"{nm}:  × {t}", *[f"{u(A[i, j])} → **{u(N9[i, j])}**" for j in range(3)]]
        for i, (nm, t) in enumerate((("m_B", "1"), ("x_1", g(a, 5)), ("c", br(-b, 5))))
    ]
    flat = [N9[i, j] for i in range(3) for j in range(3)]
    total = u(flat[0]) + "".join((" + " if v > 0 else " − ") + u(abs(v)) for v in flat[1:])
    content = (
        '<div class="col" style="flex:1;margin-top:36px;gap:28px">'
        + step(
            "The distance",
            f"μ = {F['mb']:.4f} + 19.253 + {a:.5f} · {br(r.x1, 5)} − {b:.5f} · {br(r.c, 5)} = **{F['mu']:.4f}**",
        )
        + P("Each cell of Matrix 1 is multiplied by the weight of its row and the weight of its column:", "text")
        + table(rows, [22, 26, 26, 26], "t32", lambda i, j: "n" if i == 0 and j else ("k" if i and j else ""))
        + step("The nine products added", f"{total} = **{u(F['own'])}**")
        + step(
            "Error of the distance",
            f"√{F['own']:.6f} = {np.sqrt(F['own']):.4f} mag,  so μ = {F['mu']:.3f} ± {np.sqrt(F['own']):.3f}",
        )
        + "</div>"
    )
    x = w[1] * w[2] * A[1, 2]
    notes = f"""This is the central step, from Matrix 1 to Matrix 2. The distance is a mixture of brightness, shape and colour, with the weights 1,
    alpha and minus beta. The error of a mixture follows from the same weights. We take each of the nine cells, multiply it by the weight of
    its row and by the weight of its column, and add everything up. For example shape with colour: {g(w[1], 5)} times {g(w[2], 5)} times
    {u(A[1, 2])} gives {u(x)}. The sum is {u(F["own"])}. The square root is the error of the distance, {np.sqrt(F["own"]):.3f} magnitudes."""
    return slide(
        "diagonal-cell",
        "Light curves with SALT: Matrix 2",
        f"Matrix 2: the cell ({F['one']}, {F['one']})",
        content,
        notes,
        "Unit of the cells: 10^{−6} mag². The printed numbers are rounded, so the last digit of a sum can differ by 1",
    )


def by_cause(D):
    F = D["salt"]
    o, lc = F["o"], F["lc"]
    rows = [
        ("scatter of the supernovae", o["int"], OWN),
        ("colour c", lc[2], OWN),
        ("brightness m_B", lc[0], OWN),
        ("motion of the galaxy", o["vel"], OWN),
        ("shape x_1", lc[1], OWN),
        ("m_B together with x_1", lc[3], OWN),
        ("calibration (shared)", o["cal"], SHARED),
        ("lensing", o["lens"], OWN),
        ("redshift offset (shared)", o["zs"], SHARED),
        ("x_1 together with c", lc[5], OWN),
        ("m_B together with c", lc[4], OWN),
    ]
    zero, scale, h = 700, 0.082 * 1e6, 52
    draw = [f'<line x1="{zero}" x2="{zero}" y1="0" y2="{h * len(rows)}" stroke="{GREY}" stroke-width="2"/>']
    words = []
    for i, (name, v, color) in enumerate(rows):
        w = max(abs(v) * scale, 2)
        left = zero if v > 0 else zero - w
        draw.append(f'<rect x="{left:.1f}" y="{i * h + 9}" width="{w:.1f}" height="{h - 18}" fill="{color}"/>')
        words.append(
            f'<p class="tick" style="left:0px;top:{i * h + 11}px;width:480px;color:{"#37435B" if color == OWN else SHARED}">{H(name)}</p>'
        )
        words.append(
            f'<p class="mark" style="left:{(left + w + 14) if v > 0 else zero + 14:.0f}px;top:{i * h + 11}px;width:160px">{u(v, 1 if abs(v) > 5e-6 else 2)}</p>'
        )
    height = h * len(rows)
    chart = (
        f'<div style="position:relative;width:1664px;height:{height}px;margin-top:40px">'
        f'<svg aria-label="Bars for the eleven parts of the cell: the scatter of 10,000 is by far the largest" style="position:absolute;left:0;top:0" width="1664" height="{height}" viewBox="0 0 1664 {height}">{"".join(draw)}</svg>{"".join(words)}</div>'
    )
    total = P(f"Sum: **{u(F['own'])}** · 10^{{−6}} mag², the same as with the nine products", "text", "margin-top:22px")
    notes = f"""The same number can be sorted by cause. The largest part is the natural scatter of supernovae, 0.1 magnitudes. The light curve
    comes next, mostly through the colour, because beta is about three and multiplies the colour error. The two negative bars are
    covariances: when the fit makes a supernova a little too faint, it also makes it too red, and the two errors partly cancel. The two
    shared errors are small here, {u(o["cal"], 0)} and about 1. But they are the ones that also stand beside the diagonal."""
    return slide(
        "by-cause",
        "Light curves with SALT: Matrix 2",
        "The same cell, sorted by cause",
        chart + total,
        notes,
        f"{F['one']}. {'{o|Blue: own errors.}'} {'{s|Orange: shared errors.}'} Unit: 10^{{−6}} mag²",
    )


def pair_cell(D):
    F = D["salt"]
    o, o2, C = F["o"], F["o2"], F["C"]
    n = np.arange(1, len(C) + 1)
    full = np.array([np.sqrt(C[:k, :k].sum()) / k for k in n])
    alone = np.array([np.sqrt(np.trace(C[:k, :k])) / k for k in n])
    f = Fig(
        780,
        540,
        (0, 112),
        (0, 0.06),
        "Error of the average distance against the number of supernovae: with shared errors it stops falling, without them it goes on falling",
    )
    f.line(n[3:], full[3:], SHARED, 5)
    f.line(n[3:], alone[3:], OWN, 5, "14 10")
    f.axes(
        [0, 20, 40, 60, 80, 100],
        [0, 0.02, 0.04, 0.06],
        "number of supernovae",
        "error of the average distance (mag)",
        str,
        lambda v: f"{v:.2f}",
    )
    f.word(330, f.Y(full[60]) - 58, f"with the shared cells: {full[-1]:.4f}", 420, "left", "mark", SHARED)
    f.word(330, f.Y(alone[60]) + 34, f"diagonal only: {alone[-1]:.4f}", 420, "left", "mark", OWN)
    r = F["off"] / np.sqrt(F["own"] * F["other_own"])
    left = col(
        step(
            "Only causes that both supernovae share",
            f"{{s|0.01 · 0.01}} + {{s|({o['slope']:.4f} · 0.00004) · ({o2['slope']:.4f} · 0.00004)}}",
        ),
        step(
            "Calibration + redshift offset",
            f"{u(o['cal'], 2)} + {u(F['off'] - o['cal'], 2)} = **{u(F['off'], 2)}** · 10^{{−6}} mag²",
        ),
        P(
            f"The correlation of the two is only {r:.4f}. But this cell exists for all {F['n'] * (F['n'] - 1) // 2:,} pairs of the survey.",
            "text",
        ),
        P(
            "Own errors average out when more supernovae are added. Shared errors stay. A list of errors would claim a result that is too good.",
            "text",
        ),
        width=800,
    )
    notes = f"""Now a cell beside the diagonal. Scatter, lensing, motion and the light-curve errors belong to one supernova each, so they
    disappear. Only the calibration and the common redshift offset remain. The result is about 102, much smaller than the 12,921 on the
    diagonal. Does such a small number matter? Look at the picture. If we average many supernovae, the own errors shrink, but the shared
    part does not. With all 110 supernovae the honest error of the average is {full[-1]:.4f}. Without the shared cells we would claim
    {alone[-1]:.4f}. This is the reason for the whole matrix."""
    return slide(
        "pair-cell",
        "Light curves with SALT: Matrix 2",
        f"Matrix 2: the cell ({F['one']}, {F['two']})",
        body(left, col(f.html(), width=780)),
        notes,
        "The picture uses the matrix of the simulated survey of 110 supernovae",
    )


def new_filters(D):
    import sncosmo

    F = D["filters"]
    own, sdss = F["curve"], sncosmo.get_bandpass("sdssg")
    f = Fig(
        800,
        540,
        (3700, 5900),
        (0, 1.0),
        "Transmission of the g filter of the invented telescope and of the SDSS g filter",
    )
    w = np.linspace(3750, 5750, 160)
    f.line(own[:, 0] * 10, own[:, 1] / own[:, 1].max(), INK, 5)
    f.line(w, sdss(w) / sdss(w).max(), GREY, 4, "14 10")
    f.axes(
        [4000, 4500, 5000, 5500],
        [0, 0.5, 1.0],
        "wavelength (Å)",
        "transmission, largest value = 1",
        lambda v: f"{v:,}",
        lambda v: f"{v:.1f}",
    )
    rows = [
        [f"{F['name']}, fitted with", "distance μ", "own cell"],
        ["the telescope's own curves", f"{F['mus'][0]:.3f}", u(F["cells"][0])],
        ["the curves of SDSS", f"{F['mus'][1]:.3f}", u(F["cells"][1])],
    ]
    right = col(
        P(
            "A new telescope needs only a small table for each filter: wavelength and transmission. The option --filters reads it.",
            "text",
        ),
        table(rows, [52, 24, 24], cell=lambda i, j: ("sum n" if i == 1 else "n") if j else ("sum" if i == 1 else "")),
        P(
            f"With the wrong curves this distance is off by {abs(F['mus'][1] - F['mus'][0]):.2f} mag, three times its error.",
            "text",
        ),
        P(
            "Tested with 12 simulated supernovae: the colour comes out right to 0.003 mag with the own curves, and wrong by 0.085 mag with the curves of SDSS.",
            "text",
        ),
    )
    notes = """This slide is about our own observatory. A new telescope has its own filters, and no program knows them. So the tool accepts the
    measured filter curves as small tables. The solid line is the filter of an invented telescope, the dashed line is the SDSS filter with
    the same name. They look alike, but if we use the wrong one, the distance is wrong by a third of a magnitude. So the filter curves of the
    new telescope must be measured carefully."""
    return slide(
        "new-filters",
        "Light curves with SALT: a new telescope",
        "The filter curves of a new telescope",
        body(col(f.html(), width=800), right),
        notes,
        "Solid line: g filter of an invented telescope (demo F). Dashed line: g filter of SDSS. Cells in 10^{−6} mag²",
    )


# ---------------------------------------------------------------------- the direct method
def grid_point(D):
    T = D["direct"]
    x = T["points"]
    p = x[(x["filter"] == "sdssg") & (abs(x.mjd - 60010) < 0.3)].iloc[0]
    A, Suf, Suu = T["A"], T["Suf"] / 1e15, T["Suu"] / 1e30
    left = col(
        step(
            "The model: the distance is one factor of the brightness",
            "brightness of point k = A · u_k(t_0, Δ, A_V),   A = 10^{−0.4 · μ}",
        ),
        step(
            "Error of a point: measurement and model",
            f"s = √( {p.fluxerr:.1f}² + ( 0.04605 · {p.best:,.1f} )² ) = {p.s:.1f}",
        ),
        step(
            "Two sums over all 54 points", f"S_{{uf}} = Σ u · f / s² = {Suf:,.3f},   S_{{uu}} = Σ u² / s² = {Suu:,.4f}"
        ),
        step(
            "The best factor and the distance",
            f"A = {Suf:,.3f} / {Suu:,.4f} · 10^{{−15}} = {A * 1e15:.6f}·10^{{−15}}\nμ = −2.5 · log_{{10}} A = **{T['mu']:.4f}**",
        ),
        step(
            "Its error, and how well the curve fits",
            f"σ_{{μ}} = 1.0857 / ( A · √S_{{uu}} ) = {T['smu']:.4f},   χ² = Σ f² / s² − S_{{uf}}² / S_{{uu}} = {T['chi2']:.2f}",
        ),
        width=1080,
    )
    n = T["node"]
    right = col(
        P("The grid", "sub"),
        P(
            f"The date t_0, the shape Δ and the dust A_V are not known. The tool tries {T['grid']:,} combinations.",
            "text",
        ),
        P("This one", "sub"),
        P(f"t_0 = {n[0]:.2f}\nΔ = {n[1]:.2f}\nA_V = {n[2]:.2f}", "eq"),
        P("No search is needed for μ. For each combination it is written down exactly.", "text"),
    )
    notes = """The second method for light curves is the direct method. It uses another model, MLCS2k2, which was trained on supernovae with
    known distances. Here the distance itself is a parameter of the fit. The brightness of every point is a common factor A times a known
    number u. For a chosen date, shape and dust, the best factor follows from two sums, so we can write the distance down at once. This is
    one point of the grid. It gives the distance 37.371 with a very small error, because shape and dust are still fixed."""
    return slide(
        "grid-point",
        "Light curves with the direct method",
        "One grid point gives one distance",
        body(left, right),
        notes,
        f"{T['one']} of a simulated survey (demo A), z = {T['r'].z:.4f}. u is given in units of 10^{{15}}",
    )


def all_grid_points(D):
    T = D["direct"]
    figs = []
    for data, lim, ticks, name, fmt in (
        (T["by_delta"], (-0.16, 0.24), [-0.1, 0, 0.1, 0.2], "light-curve shape Δ", 1),
        (T["by_av"], (-0.006, 0.144), [0, 0.05, 0.1], "dust A_V (mag)", 2),
    ):
        xs, ys = np.array([a for a, _ in data]), np.array([b for _, b in data]) * 100
        f = Fig(
            400,
            420,
            lim,
            (0, 20),
            f"Weights of the grid points for each value of {name.replace('_', '')}",
            (64, 12, 50, 84),
        )
        f.bars(xs, ys, (xs[1] - xs[0]) * 0.82, OWN)
        f.axes(ticks, [0, 5, 10, 15, 20], name, "weight (%)", lambda v, d=fmt: g(v, d) if v else "0")
        figs.append(f.html())
    P3, m = T["P"], T["mean"]
    right = col(
        step(
            "Weight of a grid point: fit, volume, and what is known about dust",
            "w = e^{−χ²/2} · σ_{μ} · e^{−A_V/0.33},   then Σ w = 1",
        ),
        step("The distance is the weighted mean", f"μ = Σ w · μ_w = {m[0]:.4f}"),
        step(
            "Its variance: spread between the points + error inside each point",
            f"Σ w · (μ_{{w}} − μ)² + Σ w · σ_{{μ}}²\n= {T['spread']:.6f} + {T['inside']:.6f} = {P3[0, 0]:.6f}",
        ),
        step("Error", f"√{P3[0, 0]:.6f} = {np.sqrt(P3[0, 0]):.4f},   so μ = **{m[0]:.3f} ± {np.sqrt(P3[0, 0]):.3f}**"),
        P(f"The tool, with its own grid: {T['r'].mu:.4f} ± {T['r'].mu_err:.4f}. No random numbers are used.", "text"),
    )
    left = f'<div style="display:flex;gap:24px;width:824px">{"".join(figs)}</div>'
    notes = """Now all grid points together. A combination that fits the points well gets a large weight, a bad one gets almost none. We also
    know that much dust is rare, so large values count less. The two pictures show the weights for the shape and for the dust. The distance is
    the weighted mean. Its error is larger than before, 0.05 instead of 0.01, because we do not know shape and dust exactly. The same light
    curve always gives the same answer, because the method uses no random numbers."""
    return slide(
        "all-grid-points",
        "Light curves with the direct method",
        "All grid points give the distance and its error",
        body(left, right),
        notes,
        f"{T['one']}, {T['grid']:,} grid points",
    )


def direct_cells(D):
    T = D["direct"]
    o = T["o"]
    rows = [
        [f"Cell ({T['one']}, {T['one']})", "Calculation", "10^{−6} mag²"],
        ["fit of the light curve", f"{np.sqrt(o['fit']):.6f}²", u(o["fit"])],
        ["scatter", "0.10²", u(o["int"])],
        ["lensing", f"(0.055 · {T['r'].z:.5f})²", u(o["lens"])],
        ["motion of the galaxy", f"({o['slope']:.4f} · {1 + T['r'].z:.5f} · 250 / 299,792)²", u(o["vel"])],
        ["{s|calibration}", "0.01²", u(o["cal"])],
        ["{s|redshift offset}", f"({o['slope']:.4f} · 0.00004)²", u(o["zs"], 2)],
        ["Sum", "", u(T["own"])],
    ]
    left = col(
        table(
            rows, [30, 52, 18], cell=lambda i, j: ("sum n" if j == 2 else "sum") if i == 7 else ("n" if j == 2 else "")
        ),
        step(
            f"Cell ({T['one']}, {T['two']})",
            f"{{s|0.01 · 0.01}} + {{s|({o['slope']:.4f} · 0.00004) · ({T['o2']['slope']:.4f} · 0.00004)}} = **{u(T['pair'], 2)}**",
        ),
        width=1060,
    )
    right = col(
        P("What is different from SALT", "sub"),
        P("There is no m_B, x_1, c, no Matrix 1, and no α or β.", "text"),
        P("What is the same", "sub"),
        P("All other errors, and the rule for shared errors.", "text"),
        P("Limits", "sub"),
        P(
            "Use it for redshifts below 0.15. Its distances have their own zero point, so they cannot be mixed with SALT distances.",
            "text",
        ),
    )
    notes = f"""With the direct method only the first line of the cell is different. The light curve gives the error of the distance itself, so we
    just square it. Everything else is added as before. The cell between two supernovae again holds only the calibration and the redshift
    offset. The method is simpler, but it was trained on nearby supernovae. Beyond a redshift of about 0.15 its distances drift, and the tool
    writes a warning. For our own survey I suggest SALT as the main method and this one as a second opinion. Here the diagonal cell is
    {u(T["own"])}."""
    return slide(
        "direct-cells",
        "Light curves with the direct method",
        "The cells of the direct method",
        body(left, right),
        notes,
    )


# ---------------------------------------------------------------------- tables
def table_own(D):
    s = D["four"]["S"][2]
    a, b, lc = cc.ALPHA, cc.BETA, s["lc"]
    rows = [
        [f"Own errors of {s['name']}", "Calculation", "10^{−6} mag²"],
        ["m_B", f"{s['smb']:.6f}²", u(lc[0])],
        ["x_1", f"{a}² · {s['sx1']:.5f}²", u(lc[1])],
        ["c", f"{b}² · {s['sc']:.6f}²", u(lc[2])],
        ["m_B with x_1", f"2 · {a} · {s['cmx']:.7f}", u(lc[3])],
        ["m_B with c", f"−2 · {b} · {s['cmc']:.7f}", u(lc[4])],
        ["x_1 with c", f"−2 · {a} · {b} · {s['cxc']:.6f}", u(lc[5])],
        ["scatter, lensing", f"0.10² + (0.055 · {s['z']:.5f})²", f"{u(s['int'])} + {u(s['lens'])}"],
        ["redshift error", f"({s['slope']:.3f} · {s['zerr']:.5f})²", u(s["red"])],
        ["error of the correction", f"{s['sbias']:.3f}²", u(s["sb"])],
        ["Sum", "", u(s["stat"])],
    ]
    left = col(
        table(
            rows, [32, 42, 26], cell=lambda i, j: ("sum n" if j == 2 else "sum") if i == 10 else ("n" if j == 2 else "")
        ),
        width=1080,
    )
    right = col(
        P("The distance", "sub"),
        P(
            f"μ = {s['mb']:.4f} + 19.253\n+ {a} · {br(s['x1'])}\n− {b} · {br(s['c'])}\n− {s['bias']:.4f} = **{s['mu']:.4f}**",
            "eq",
        ),
        P(
            "The light curves were already fitted by the survey team. The table gives m_B, x_1, c, their errors and their covariances, so Matrix 1 comes from the file.",
            "text",
        ),
        P(f"With four supernovae α and β cannot be fitted. The published values {a} and {b} are used.", "text"),
    )
    notes = """The second way in is a table that somebody has already fitted. Here I use real supernovae of the Pantheon+ sample. The table
    gives the three light-curve numbers with errors and covariances. The first six lines are the nine products from before, written as six
    terms, because the matrix is symmetric. Then come scatter, lensing and the redshift. The motion of the galaxy has no line of its own here,
    because the redshift errors of Pantheon+ already contain it. The tool recognises that by itself."""
    return slide(
        "table-own",
        "Starting from a table",
        "A table with m_B, x_1 and c: the own errors",
        body(left, right),
        notes,
        "Real supernova 18965, observed by SDSS. The printed numbers are rounded, so the last digit of a sum can differ by 1",
    )


def table_shared(D):
    S = D["four"]
    p, q = S["S"][1], S["S"][2]
    names = dict(
        cal="calibration (both SDSS)",
        zshift="offset of all redshifts",
        dust="dust maps wrong by 5 %",
        bias="correction wrong by 10 %",
        host="step with the host mass",
    )
    how = dict(
        cal="0.01",
        zshift="slope · 0.00004",
        dust="0.05 · E(B−V) · (4.1 − 3.112)",
        bias="0.1 · correction",
        host="±0.005",
    )
    rows = [["{s|Shared cause}", "Shift", p["name"], q["name"], "Product (10^{−6})"]]
    total = 0.0
    for k, t in names.items():
        v = p["shift"][k] * q["shift"][k]
        total += v
        rows.append([t, how[k], g(p["shift"][k], 6), g(q["shift"][k], 6), u(v, 2)])
    rows.append([f"Cell ({p['name']}, {q['name']})", "", "", "", u(total, 2)])
    own = sum(v**2 for v in q["shift"].values())
    content = (
        '<div class="col" style="flex:1;margin-top:40px;gap:32px">'
        + table(
            rows,
            [27, 29, 13, 13, 18],
            "t28",
            lambda i, j: ("o" if j == 4 else "sum") if i == 6 else ("n" if j > 1 else ""),
        )
        + step(
            f"The diagonal cell ({q['name']}, {q['name']}): own errors + its five shifts squared",
            f"{{o|{u(q['stat'])}}} + {{s|{u(own)}}} = **{u(S['C'][2, 2])}** · 10^{{−6}} mag²,   error √{S['C'][2, 2]:.6f} = {np.sqrt(S['C'][2, 2]):.4f} mag",
        )
        + P(
            "A product can be negative: the two host galaxies lie on different sides of the mass step, so an error of the step moves the distances in opposite directions.",
            "text",
        )
        + "</div>"
    )
    notes = f"""Here are the shared errors of two real supernovae. For each cause the table shows how far each distance would move. The two shifts
    are multiplied, and the products are added. The largest part is the calibration, because the same survey measured both. The last line is
    negative. One supernova is in a light galaxy and the other in a heavy one. If the correction for this is wrong, one distance goes up and the
    other goes down. The result is {u(total, 2)}. The diagonal cell gets its five shifts squared, together {u(own)}."""
    return slide(
        "table-shared",
        "Starting from a table",
        "A table with m_B, x_1 and c: the shared errors",
        content,
        notes,
        "Two real supernovae of Pantheon+. The shifts are in mag",
    )


def distances(D):
    M = D["dist"]
    a, b = M["a"], M["b"]
    G = M["given"]
    case = lambda head, *parts: f'<div class="card">{P(head, "sub")}{"".join(parts)}</div>'
    content = (
        '<div style="display:flex;gap:32px;margin-top:44px">'
        + case(
            "Distance and error",
            P(f"The quoted error {a['err']} is the complete own error. Only the shared errors are missing.", "text"),
            P(f"{{o|{a['err']}²}} + {{s|0.01²}}\n+ {{s|({a['slope']:.4f} · 0.00004)²}} = **{u(M['own'])}**", "eq"),
            P(f"cell ({a['name']}, {a['name']})", "lab"),
            P(
                f"{{s|0.01²}} + {{s|({a['slope']:.4f} · 0.00004)}}\n{{s|· ({b['slope']:.4f} · 0.00004)}} = **{u(M['pair'], 2)}**",
                "eq",
            ),
            P(f"cell ({a['name']}, {b['name']})", "lab"),
        )
        + case(
            "Distances with a complete matrix",
            P(
                "A published matrix already contains everything. Its size tells the tool that it belongs to the table.",
                "text",
            ),
            P(f"given: {G[0, 1]:.4f}\nresult: **{G[0, 1]:.4f}**", "eq"),
            P("Nothing is added. All cells stay as they are.", "text"),
        )
        + case(
            "Distances with one extra error",
            P("The file holds only an additional error. The option --supplied-matrix systematic says so.", "text"),
            P(f"{M['pair0']:.8f} + {G[0, 1]:.4f}\n= **{M['added']:.8f}**", "eq"),
            P("calculated cell + given cell", "lab"),
        )
        + "</div>"
    )
    notes = """The last way in is a table with finished distances. The quoted error is taken as complete, so nothing is added to it. But a list of
    errors says nothing about what the supernovae share, so the tool adds the calibration and the redshift offset. If the survey published its
    own matrix, the tool uses it cell by cell and adds nothing, because otherwise errors would be counted twice. In the third case the file
    holds only one additional error, and then it is added."""
    return slide(
        "distances",
        "Starting from a table",
        "A table with distances",
        content,
        notes,
        "Simulated distances (demo C). Cells in 10^{−6} mag² on the left, in mag² in the middle and on the right",
    )


# ---------------------------------------------------------------------- options
def own_options(D):
    V, s, q, W = D["four"]["V"], D["four"]["S"][2], D["scatter"], D["twice"]
    lc = sum(s["lc"])
    rest = sum(v**2 for v in s["shift"].values())
    rows = [
        ["{o|Option}", "What changes", "C(18965, 18965)"],
        ["standard settings", "", u(V["base"]["own"])],
        [
            "scatter per survey, here 0.08",
            f"{u(V['base']['own'])} − 0.10² + 0.08²",
            u(V["sigma_int per survey"]["own"]),
        ],
        [
            "motion added to the redshift error",
            f"+ ({s['slope']:.4f} · {1 + s['z']:.5f} · 250 / 299,792)² = + {u(s['vel'])}",
            u(V["velocity on its own"]["own"]),
        ],
        [
            "error model of the survey",
            f"{s['scale']:.3f} · {u(lc)} + {u(s['add'])} + {u(s['red'])} + {u(rest)}",
            u(V["survey error model"]["own"]),
        ],
        ["minimum error 0.02", "+ 0.02²", u(V["error floor"]["own"])],
    ]
    t = W["terms"]
    left_sum = q["r"] ** 2 / (q["fixed"] + q["best"] ** 2)
    rest = u(sum(t[k] for k in ("cal", "zshift", "dust", "bias", "host")))
    cards = [
        (
            "Scatter fitted from the data",
            f"Σ r² / (v + σ_{{int}}²) = N − 1 = {q['n'] - 1}",
            f"Six supernovae of SDSS: the sum is {left_sum.sum():.2f} for σ_{{int}} = **{q['best']:.4f} mag**. "
            "v holds all other variances.",
        ),
        (
            "One supernova observed twice",
            f"{u(t['int'], 0)} + {u(t['lens'])} + {u(t['vel'])} + {rest} = **{u(W['C'][0, 1])}**",
            "Cell between two measurements of 2005hc: here the scatter, the lensing and the motion are shared too. "
            "Correlation 0.76.",
        ),
    ]
    inside = [P(head, "sub") + P(formula, "eq") + P(words, "text") for head, formula, words in cards]
    bottom = '<div style="display:flex;gap:32px">' + "".join(f'<div class="card">{x}</div>' for x in inside) + "</div>"
    content = f'<div class="col" style="flex:1;margin-top:36px;gap:32px">{table(rows, [32, 48, 20], cell=lambda i, j: ("n sum" if i else "n") if j == 2 else "")}{bottom}</div>'
    r = W["C"][0, 1] / np.sqrt(W["C"][0, 0] * W["C"][1, 1])
    assert f"{r:.2f}" == "0.76"
    notes = """The tool has options for the own errors. I always show the same cell, so we can see what each option does. A survey can have its own
    scatter. Some surveys publish their own error model, which then replaces our standard terms. The scatter can also be fitted: we look for
    the value at which the distances scatter as much as their errors say. A special case is a supernova that two telescopes observed. It is the
    same explosion, so even its scatter and its motion are shared. That is why this cell beside the diagonal is as large as a diagonal cell."""
    return slide(
        "own-options",
        "Options",
        "Options for the own errors",
        content,
        notes,
        "Unit: 10^{−6} mag². The printed numbers are rounded, so the last digit of a sum can differ by 1",
    )


def shared_options(D):
    S = D["four"]
    V, p, q, d = S["V"], S["S"][1], S["S"][2], S["deriv_mu"]
    a = 0.01 * (1 - cc.BETA * 0.2)
    two = lambda k: f"{g(d[k, 0], 6)}; {g(d[k, 1], 6)}"
    rows = [
        ["{s|Option}", "Shift of 6057", "Shift of 18965", "Diagonal", "Pair"],
        ["standard settings", "", "", u(V["base"]["own"]), u(V["base"]["pair"])],
        [
            "calibration 0.005 for this survey",
            "0.005",
            "0.005",
            u(V["calibration per survey"]["own"]),
            u(V["calibration per survey"]["pair"]),
        ],
        [
            "calibration that changes the colour",
            f"0.01 · (1 − 0.2 β) = {a:.6f}",
            f"{a:.6f}",
            u(V["calibration with colour"]["own"]),
            u(V["calibration with colour"]["pair"]),
        ],
        [
            "true brightness M wrong by 0.02",
            "0.02",
            "0.02",
            u(V["absolute brightness"]["own"]),
            u(V["absolute brightness"]["pair"]),
        ],
        [
            "position of the host-mass step",
            "0",
            "−0.05",
            u(V["position of the host step"]["own"]),
            u(V["position of the host step"]["pair"]),
        ],
        [
            "column of shifts from a file",
            g(S["column"][1], 3),
            g(S["column"][2], 3),
            u(V["column of shifts"]["own"]),
            u(V["column of shifts"]["pair"]),
        ],
        [
            "α, β from a paper: x_1 · 0.004; −c · 0.04",
            f"{g(p['x1'] * 0.004, 6)}; {g(-p['c'] * 0.04, 6)}",
            f"{g(q['x1'] * 0.004, 6)}; {g(-q['c'] * 0.04, 6)}",
            u(V["published alpha, beta"]["own"]),
            u(V["published alpha, beta"]["pair"]),
        ],
        ["derivatives (Union3), two causes", two(1), two(2), u(V["derivatives"]["own"]), u(V["derivatives"]["pair"])],
        ["the same as six matrices (JLA)", "", "", u(V["six blocks"]["own"]), u(V["six blocks"]["pair"])],
        [
            "one 3N × 3N matrix (JLA)",
            "nine cells, weights 1, α, −β",
            "",
            u(V["3N x 3N matrix"]["own"]),
            u(V["3N x 3N matrix"]["pair"]),
        ],
        [
            "finished matrix, scale 1.5",
            "+ 1.5² · given cell",
            "",
            u(V["matrix from a file"]["own"]),
            u(V["matrix from a file"]["pair"]),
        ],
    ]
    content = f'<div style="margin-top:36px">{table(rows, [33, 25, 20, 11, 11], "t24", lambda i, j: ("n sum" if i else "n") if j > 2 else "")}</div>'
    notes = """These are all types of shared error the tool knows. The rule is always the same: shift times shift. Only the way in which the shift is
    given is different. For our own telescope the first lines matter most, because we must measure our own calibration error. The last lines are
    the forms in which the big surveys JLA and Union3 publish their errors. The tool reads all of them. The derivatives and the six matrices are
    two ways to write the same errors, and they give the same cell, as they should."""
    return slide(
        "shared-options",
        "Options",
        "Options for the shared errors",
        content,
        notes,
        "Diagonal: C(18965, 18965). Pair: C(6057, 18965). Shifts in mag, cells in 10^{−6} mag². The last five use small example files",
    )


def errors_of_alpha_beta(D, ratio):
    S = D["four"]
    V, p, q = S["V"], S["S"][1], S["S"][2]
    card = lambda head, color, *parts: (
        f'<div class="card" style="gap:24px">{P(head, "sub " + color)}{"".join(parts)}</div>'
    )
    content = (
        '<div style="display:flex;gap:40px;margin-top:48px">'
        + card(
            "Fitted to the same supernovae",
            "own",
            P(
                "No extra term. The errors of α and β come from the measurement errors that are already in the matrix.",
                "text",
            ),
            P("(true error)² / Matrix 2", "lab"),
            P(f"{ratio[0]} ± {ratio[1]}", "big"),
            P(f"{ratio[2]} with an extra term", "eq"),
            P(
                f"Mean of {ratio[3]} simulated surveys, where the true distances are known. The right value is 1. Below 1 the matrix is slightly too careful.",
                "text",
            ),
        )
        + card(
            "Taken from a paper",
            "shared",
            P("One more shared error, because a wrong α or β moves all supernovae together.", "text"),
            P("shift = x_1 · σ_α   and   −c · σ_β", "eq"),
            P(
                f"Pair: {u(V['base']['pair'])} + ({g(p['x1'] * 0.004, 6)}) · ({g(q['x1'] * 0.004, 6)}) + ({g(-p['c'] * 0.04, 6)}) · {g(-q['c'] * 0.04, 6)} = **{u(V['published alpha, beta']['pair'])}**",
                "eq",
            ),
            P(f"Diagonal: {u(V['base']['own'])} → **{u(V['published alpha, beta']['own'])}**", "eq"),
            P("Example with α = 0.148 ± 0.004 and β = 3.112 ± 0.040.", "lab"),
        )
        + "</div>"
    )
    notes = f"""A question that often comes up: do the errors of alpha and beta belong in Matrix 2? It depends on where alpha and beta come from. If we
    fit them to our own supernovae, their errors come from the same measurement errors that are already in the cells. We tested this with
    {ratio[3]} simulated surveys, where the true distance is known. The errors fit to the matrix within two percent. With an extra term the matrix
    would be further off. But if we take alpha and beta from a paper, their errors are new information, and all supernovae share them. Then the
    tool adds them."""
    return slide(
        "alpha-beta-errors",
        "Options",
        "When the errors of α and β count",
        content,
        notes,
        "Pair: C(6057, 18965). Diagonal: C(18965, 18965). Unit: 10^{−6} mag²",
    )


# ---------------------------------------------------------------------- after the cells
def merging(D):
    M, S = D["merge"], D["four"]
    G, names = M["got"], [*M["names"], *S["names"]]
    rows = [["", *names]] + [[a, *[u(G[i, j]) for j in range(7)]] for i, a in enumerate(names)]

    def mark(i, j):
        if not (i and j):
            return "n" if j else ""
        old = (i <= 3) + (j <= 3)
        return {2: "k", 1: "o", 0: "d"}[old]

    t = M["terms"]
    left = col(
        table(rows, [16, 12, 12, 12, 12, 12, 12, 12], "t24", mark),
        P(
            "Grey: published cells, unchanged. {o|Blue: the new matrix.} {s|Orange: cells between the samples, calculated by the tool.}",
            "text",
        ),
        width=1080,
    )
    right = col(
        P(f"Cell ({M['names'][1]}, {S['names'][2]}), both SDSS", "sub"),
        table(
            [
                ["{s|Shared cause}", "10^{−6} mag²"],
                ["calibration", u(t["cal"], 2)],
                ["redshift offset", u(t["zshift"], 2)],
                ["dust", u(t["dust"], 2)],
                ["correction", u(t["bias"], 2)],
                ["host-mass step", u(t["host"], 2)],
                ["Sum", u(M["X"][1, 2], 2)],
            ],
            [60, 40],
            cell=lambda i, j: ("o" if j else "sum") if i == 6 else ("n" if j else ""),
        ),
        P("Both samples must use the same α and β.", "text"),
    )
    notes = """A small new survey becomes most useful when we join it to a big published sample. The published matrix stays as it is, and so does our new
    one. What is missing are the cells between an old and a new supernova. They cannot be zero, because both samples use the same dust maps and
    the same corrections, and sometimes even the same telescope. The tool calculates each of these cells with the usual rule. In the full test
    we joined 401 new supernovae to the 1701 rows of Pantheon+."""
    return slide(
        "merging",
        "After the cells",
        "Joining a published sample",
        body(left, right),
        notes,
        "Three published and four new supernovae of Pantheon+. Unit: 10^{−6} mag²",
    )


def possible(D):
    K, S = D["checks"], D["four"]
    C, L, e, B = S["C"] * 1e6, K["L"] * 1e3, K["eig"], K["bad"]
    left = col(
        step("The square root L of the matrix, number by number", f"L_{{11}} = √{g(C[0, 0], 1)} = {L[0, 0]:.3f}"),
        step("", f"L_{{21}} = {C[0, 1]:.2f} / {L[0, 0]:.3f} = {L[1, 0]:.4f}"),
        step("", f"L_{{22}} = √( {g(C[1, 1], 1)} − {L[1, 0]:.4f}² ) = {L[1, 1]:.3f}"),
        step("", f"L_{{32}} = ( {C[2, 1]:.2f} − ({g(L[2, 0], 4)}) · {L[1, 0]:.4f} ) / {L[1, 1]:.3f} = {L[2, 1]:.4f}"),
        P(
            "The other numbers follow in the same way. If a number under a root were negative, no measurement could have such a matrix.",
            "text",
        ),
        width=860,
    )
    rows = [
        ["Check", "Result"],
        ["all cells filled, both halves equal", "passed"],
        ["largest correlation, at most 1", f"{np.abs(K['corr'] - np.eye(4)).max():.4f}"],
        ["eigenvalues, all positive", f"{u(e[0], 0)} to {u(e[-1], 0)}"],
        ["χ² of the distances, 3 expected", f"{K['chi2']:.3f}"],
    ]
    right = col(
        table(rows, [64, 36], cell=lambda i, j: "n" if j else ""),
        P("When a check fails", "sub"),
        P(
            f"The tool changes the matrix to the nearest possible one and reports it. A real case is {B['name']} of Pantheon+: its rounded numbers gave a variance of {u(K['var_before'])}. After the repair it is {u(K['var_after'])}.",
            "text",
        ),
        P("A large change means that the input is wrong.", "text"),
    )
    notes = """Not every table of numbers can be a covariance matrix. A variance can never be negative, for no combination of the distances. The tool
    tests this in several ways. On the left is the Cholesky decomposition, a square root of the matrix. Each number follows from the ones
    before. The eigenvalues say the same: all must be positive. Then we compare the distances with the expected curve. Chi squared should be
    about as large as the number of supernovae minus the fitted numbers. If a published table is rounded too much, the tool repairs it and says
    so in the report."""
    return slide(
        "possible",
        "After the cells",
        "Is it a possible covariance matrix?",
        body(left, right),
        notes,
        "The four supernovae of the first slides. L is given in 0.001 mag, variances in 10^{−6} mag²",
    )


# ---------------------------------------------------------------------- tests, limits, end
def test_run() -> tuple[int, int]:
    """(passed, failed) automatic tests from validation/TEST_REPORT.md."""
    text = (ROOT / "validation" / "TEST_REPORT.md").read_text(encoding="utf-8")
    m = re.search(r"\*\*(\d+) passed, (\d+) failed", text)
    return int(m[1]), int(m[2])


def tested(D):
    passed, failed, rows = cbc.test_results()
    tests, broken = test_run()
    short = {
        "67 real supernovae of CfA3 and Pantheon+": "67 real supernovae of CfA3",
        "JLA, 740 supernovae: recipe of the team": "JLA, 740 supernovae: their recipe",
    }
    rows = [[short.get(c, c) for c in r] for r in rows if r[0] != "heliocentric redshifts"]
    content = (
        '<div class="col" style="margin-top:24px;gap:16px">'
        + P(
            f"**{passed + failed} comparisons** with known results: {passed} passed, {failed} failed.   **{tests + broken} automatic tests**: {tests} passed, {broken} failed."
        )
        + table([["Method", "Compared with", "Result"], *rows], [27, 34, 39], "t24")
        + "</div>"
    )
    notes = f"""Is all of this right? We tested it in three ways. First, with real surveys: from the published errors of JLA and Union3 we
    calculated the matrix a second time in a separate program, and every cell agrees. The published matrix of Pantheon+ is met to 1.5 percent. Second, with simulated surveys, where we know the truth: over 100,000 surveys the errors that really occurred agree with
    the matrix. Third, the cells in this talk were calculated twice, once step by step as shown and once by the tool. For the direct method we
    also used real supernovae. The complete list of all {passed + failed} comparisons is in the validation report, and anyone can repeat it with one command."""
    return slide("tested", "Tests and limits", "How the methods were tested", content, notes)


def limits(D):
    row = lambda head, text: (
        f'<div style="display:flex;gap:56px;border-top:1px solid #D9D4C7;padding-top:28px">{P(head, "sub", "width:440px")}{P(text, "text", "flex:1")}</div>'
    )
    content = (
        '<div class="col" style="flex:1;margin-top:52px;gap:36px">'
        + row(
            "Cosmology",
            "The tool ends at the distances and their covariance matrix. The Hubble constant and other properties of the universe are the next step, done by others with these two files.",
        )
        + row(
            "Calibration error of a new telescope",
            "0.01 mag is a typical published value. The observatory must measure its own value for each filter. It decides how good a large survey can become.",
        )
        + row(
            "Supernovae too faint to be seen",
            "A survey misses faint supernovae, which shifts the average distance. The tool applies a correction from the table and carries its error, but working it out needs simulations of the survey.",
        )
        + row(
            "The kind of object",
            "All objects must be supernovae of type Ia. The quality cuts remove bad light curves, not every wrong object.",
        )
        + "</div>"
    )
    notes = """It is just as important to say what the tool does not do. It gives the distances and the matrix, and stops there. Three things must come from
    the survey itself. The calibration error must be measured for our telescope. The correction for faint supernovae needs simulations of our
    survey. And somebody must make sure that the objects really are type Ia supernovae. If these inputs are wrong, the matrix cannot be right,
    even if every formula is correct."""
    return slide("limits", "Tests and limits", "What the tool leaves to others", content, notes)


def ending(D):
    F, T, S, M = D["salt"], D["direct"], D["four"], D["dist"]
    item = lambda n, head, pair: (
        f'<div class="col" style="flex:1;gap:6px;border-top:2px solid #5B7199;padding-top:20px">{P(n, "big", "color:#F7F5EF")}{P(head, "text pale")}{P(pair, "lab pale")}</div>'
    )
    content = (
        '<div class="col" style="flex:1;justify-content:space-between">'
        + f'<h2 class="title" style="color:#F7F5EF">{H("One rule for every method")}</h2>'
        + '<div class="col" style="gap:16px">'
        + P("C_{ij} = Σ_{k} s_{k}(i) · s_{k}(j)", "big", "color:#F7F5EF;font-size:76px")
        + P("On the diagonal the supernova's own errors are added.", "text pale", "font-size:32px")
        + "</div>"
        + '<div style="display:flex;gap:40px">'
        + item(u(F["own"]), "light curves, SALT", f"pair cell: {u(F['off'], 2)}")
        + item(u(T["own"]), "light curves, direct method", f"pair cell: {u(T['pair'], 2)}")
        + item(u(S["C"][2, 2]), "table with m_B, x_1, c", f"pair cell: {u(S['C'][1, 2], 2)}")
        + item(u(M["own"]), "table with distances", f"pair cell: {u(M['pair'], 2)}")
        + "</div>"
        + P(
            "The cells of this talk in 10^{−6} mag²: large on the diagonal, pair cells beside it. Every step with all numbers: docs/sncov_cell_by_cell.pdf",
            "lab pale",
        )
        + "</div>"
    )
    notes = """To sum up: there are four ways to get the distances, and many options, but only one rule for the cells. Multiply the shifts of shared
    causes, add them up, and add the own errors on the diagonal. These four numbers are the diagonal cells we calculated today. The document
    in the project folder shows all steps with all numbers, so every cell can be checked with a pocket calculator. Thank you."""
    return slide("ending", "", "", content, notes, cls="night")


# ---------------------------------------------------------------------- the deck
PARTS = {
    "cover": "What a cell says and the one rule behind it",
    "one-point": "Light curves with SALT: from the first point to Matrix 2",
    "grid-point": "The direct method: distances without alpha and beta",
    "table-own": "Tables: light-curve numbers or finished distances",
    "own-options": "Every option that changes a cell",
    "merging": "Joining samples, checking the matrix, tests and limits",
}


def refit_ratio():
    """What the 150 simulated surveys with fitted alpha, beta gave: (ratio, its error, ratio with an extra term, surveys)."""
    text = (ROOT / "validation" / "results.csv").read_text(encoding="utf-8-sig")
    m = re.search(
        r"(\d+) surveys of \d+ supernovae: α.*?Matrix 2 = ([\d.]+) ± ([\d.]+), and ([\d.]+) if the errors", text
    )
    return m[2], m[3], m[4][:-1] if len(m[4]) > 5 else m[4], m[1]


def make(D) -> list[tuple[str, str]]:
    return [
        cover(D), one_cell(D), rule(D), ways(D), everything(D),
        one_point(D), light_curve(D), valley(D), matrix_one(D), alpha_beta(D), diagonal_cell(D), by_cause(D), pair_cell(D), new_filters(D),
        grid_point(D), all_grid_points(D), direct_cells(D),
        table_own(D), table_shared(D), distances(D),
        own_options(D), shared_options(D), errors_of_alpha_beta(D, refit_ratio()),
        merging(D), possible(D), tested(D), limits(D), ending(D),
    ]  # fmt: skip


def write_deck(slides, folder: Path) -> None:
    """The slides as files of a slide editor: an index, the shared styles, and one HTML file per slide."""
    root = Path(folder) / "project"
    (root / "slides").mkdir(parents=True, exist_ok=True)
    order = [n for n, _ in slides]
    index = {
        "v": 5,
        "createdOnFiles": {"v": 1, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "lists": "css",
        "format": {"v": 1, "shared": ["project/deck.css"]},
        "title": TITLE,
        "order": order,
        "cover": order[0],
        "sections": {
            f"s{i}": {"description": text, "start": start} for i, (start, text) in enumerate(PARTS.items(), 1)
        },
        "faces": {k: {"family": family, "href": href} for k, (family, href) in FONTS.items()},
        "designSystems": [],
    }
    (root / "deck.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (root / "deck.css").write_text(CSS, encoding="utf-8")
    for name, text in slides:
        (root / "slides" / f"{name}.html").write_text(text, encoding="utf-8")


def for_printing(slides) -> list[str]:
    """The slides without the parts that only a slide editor understands: arrows become drawings."""

    def arrow(m):
        a = dict(re.findall(r'(\w+)="([^"]*)"', m[0]))
        x, y1, y2 = float(a["x1"]), float(a["y1"]), float(a["y2"])
        return (
            f'<svg style="position:absolute;left:0;top:0;overflow:visible" width="1" height="1"><line x1="{x}" x2="{x}" y1="{y1}" y2="{y2 - 9}" stroke="{GREY}" stroke-width="3"/>'
            f'<path d="M{x - 7} {y2 - 12} L{x + 7} {y2 - 12} L{x} {y2} Z" fill="{GREY}"/></svg>'
        )

    return [re.sub(r"<x-connector[^>]*></x-connector>", arrow, text) for _, text in slides]


def page(inside: str, layout: str) -> str:
    """A web page with slides, for printing."""
    links = "".join(f'<link rel="stylesheet" href="{html.escape(h)}">' for _, h in FONTS.values())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>{links}<style>
html, body {{ margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ counter-reset: page 0 }}
section {{ position: relative; width: 1920px; height: 1080px; box-sizing: border-box; overflow: hidden }}
sub, sup {{ line-height: 0 }}
table {{ border-collapse: collapse; width: 100% }}
td, th {{ padding: .35em .6em; text-align: left; border-bottom: 1px solid {LINE} }}
aside {{ display: none }}
{CSS}
{layout}</style></head><body>{inside}</body></html>"""


def one_per_page(slides) -> str:
    return page("".join(for_printing(slides)), "@page { size: 1920px 1080px; margin: 0 } section { break-after: page }")


SHEET = (2618, 3702)  # an A4 page in the scale of the slides; the finished PDF is brought to the size of the paper
A4 = (595.28, 841.89)  # points


def with_notes(slides) -> str:
    """Two slides on a sheet of paper, each with what to say below it."""
    items = []
    for text in for_printing(slides):
        say = re.search(r"<aside>(.*?)</aside>", text, re.S)[1]
        items.append(f'<div class="item">{text}<p class="say">{say}</p></div>')
    sheets = (f'<div class="sheet">{"".join(items[i : i + 2])}</div>' for i in range(0, len(items), 2))
    layout = f"""@page {{ size: {SHEET[0]}px {SHEET[1]}px; margin: 0 }}
.sheet {{ width: 1920px; height: {SHEET[1] - 132}px; padding: 130px {(SHEET[0] - 1920) // 2}px 0; overflow: hidden; break-after: page }}
.item {{ height: 1770px }}
.item section {{ outline: 3px solid {LINE} }}
.say {{ font-size: 45px; line-height: 1.45; margin: 50px 0 0; color: #222 }}"""
    return page("".join(sheets), layout)


def write_pdf(web_page: str, pages: int, out: Path, paper: tuple[float, float] | None = None) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        source, made = Path(tmp) / "slides.html", Path(tmp) / "slides.pdf"
        source.write_text(web_page, encoding="utf-8")
        command = [
            browser(),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={tmp}/profile",
            "--disable-extensions",
            "--disable-background-networking",
            "--no-pdf-header-footer",
            "--virtual-time-budget=8000",
            f"--print-to-pdf={made}",
            source.as_uri(),
        ]
        subprocess.run(
            command,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
        for _ in range(40):  # the browser may still be writing after its first process has ended
            if made.exists() and made.stat().st_size:
                break
            time.sleep(0.5)
        from pypdf import PdfReader, PdfWriter

        writer = PdfWriter(clone_from=PdfReader(made))
        if len(writer.pages) != pages:
            raise SystemExit(f"{out.name}: {len(writer.pages)} pages instead of {pages}")
        if paper:
            for p in writer.pages:
                p.scale_to(*paper)
        writer.add_metadata({"/Title": TITLE})
        writer.write(out)
    print("wrote", out)


def build(D: dict, out: Path, deck: Path | None = None) -> None:
    slides = make(D)
    if deck:
        write_deck(slides, deck)
        print("wrote", deck)
    write_pdf(one_per_page(slides), len(slides), out)
    write_pdf(with_notes(slides), (len(slides) + 1) // 2, out.with_name(f"{out.stem}_notes.pdf"), A4)


if __name__ == "__main__":
    data = cc.collect(print)
    cbc.salt_model(data)
    folder = Path(sys.argv[sys.argv.index("--deck") + 1]) if "--deck" in sys.argv else None
    build(data, ROOT / "docs" / "sncov_presentation.pdf", folder)
