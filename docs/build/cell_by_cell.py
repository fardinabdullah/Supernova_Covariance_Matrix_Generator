"""Build docs/sncov_cell_by_cell.pdf: every method of the tool, from the first number to the value in the matrix.

    python docs/build/cell_by_cell.py

All numbers come from cellcalc.py, which works them out by hand and compares them with sncov.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import cellcalc as cc
import figures
import numpy as np
import walkthrough
from figures import BLUE, GREEN, GREY, LIGHT, ORANGE, PURPLE, plt
from lib import Book, Doc, S, glyph_check, make_toc
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import NextPageTemplate, PageBreak, Paragraph, Spacer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
#: the chapters in their order; the text refers to them by these names
CH = {
    name: k + 1
    for k, name in enumerate(
        "cell map basics points m1 ab m2 filters direct direct2 table dist own shared outside paper merge checks files same tests".split()
    )
}


def refs(x):
    """@name@ in a text becomes the number of that chapter."""
    if isinstance(x, str):
        x = re.sub(r"@(\w+)@", lambda m: str(CH[m[1]]), x)
        return x.replace(" · 10^{−6} mag²", "\u00a0·\u00a010^{−6}\u00a0mag²")  # a number and its unit on one line
    return type(x)(refs(v) for v in x) if isinstance(x, (list, tuple)) else x


class Pages(Book):
    """A Book that knows the chapter numbers."""


def _with_refs(method):
    return lambda self, *a, **k: method(self, *refs(a), **{key: refs(v) for key, v in k.items()})


for _name in ("p", "bl", "nl", "eq", "table", "box", "fig", "chapter", "h2", "h3"):
    setattr(Pages, _name, _with_refs(getattr(Book, _name)))

SURVEY = {"1": "SDSS", "4": "SNLS", "15": "PS1", "5": "CSP", "64": "CfA3", "57": "KAIT"}


# ---------------------------------------------------------------------- numbers as text
def g(x, n=4):
    """A number with n decimals and a real minus sign."""
    s = f"{x:,.{n}f}"
    return (s if float(s.replace(",", "")) else s.lstrip("-")).replace("-", "−")


def u(x, n=1):
    """A variance in units of 0.000001 mag²."""
    s = f"{x * 1e6:,.{n}f}"
    return s.replace("-", "−") if float(s.replace(",", "")) else "0"


def sci(x, n=3):
    m, e = f"{x:.{n}e}".split("e")
    return f"{m} · 10^{{{int(e)}}}".replace("-", "−")


def br(x, n=4):
    """In brackets when negative, as in a printed calculation."""
    return f"({g(x, n)})" if x < 0 else g(x, n)


# ---------------------------------------------------------------------- figures
def method_map():
    fig, ax = plt.subplots(figsize=(10.4, 8.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 10.6)
    ax.axis("off")
    A = figures._arrow
    B = lambda ax, x, y, w, h, text, *more: figures._box(ax, x, y, w, h, refs(text), *more)
    ax.text(0.1, 10.3, "What you have", fontsize=13, fontweight="bold", color=GREY, va="center")
    top = 8.3
    B(
        ax,
        0.1,
        top,
        2.9,
        1.6,
        "Raw light curves\n+ SALT method\n\n(chapters @points@ to @filters@)",
        LIGHT["blue"],
        BLUE,
        11,
    )
    B(
        ax,
        3.4,
        top,
        2.9,
        1.6,
        "Table with\nm_B, x₁, c\n\n(chapter @table@)".replace("m_B", "$\\mathregular{m_B}$"),
        LIGHT["green"],
        GREEN,
        11,
    )
    B(
        ax,
        6.7,
        top,
        2.9,
        1.6,
        "Raw light curves\n+ direct method\n\n(chapters @direct@ and @direct2@)",
        LIGHT["blue"],
        BLUE,
        11,
    )
    B(ax, 10.0, top, 2.9, 1.6, "Table with\ndistances μ ± σ\n\n(chapter @dist@)", LIGHT["orange"], ORANGE, 11)
    B(ax, 0.1, 6.35, 2.9, 1.2, "SALT fit of each\nlight curve: x₀, x₁, c", "white", BLUE, 11)
    A(ax, 1.55, top, 1.55, 7.6, BLUE)
    B(ax, 6.7, 6.35, 2.9, 1.2, "MLCS2k2 fit of each\nlight curve: μ, Δ, $\\mathregular{A_V}$", "white", BLUE, 11)
    A(ax, 8.15, top, 8.15, 7.6, BLUE)
    B(
        ax,
        0.1,
        4.35,
        6.2,
        1.3,
        "Matrix 1: errors of $\\mathregular{m_B}$, x₁ and c  (3N × 3N)\nfit errors + scatter, lensing, motion + shared errors",
        LIGHT["green"],
        GREEN,
        11.5,
    )
    A(ax, 1.55, 6.35, 1.55, 5.7, BLUE)
    A(ax, 4.85, top, 4.85, 5.7, GREEN)
    B(ax, 0.1, 2.75, 6.2, 0.95, "α and β: fitted with Matrix 1, or from a paper (@ab@, @paper@)", "white", GREEN, 11.5)
    A(ax, 3.2, 4.35, 3.2, 3.75, GREEN)
    B(
        ax,
        0.1,
        0.6,
        9.5,
        1.45,
        "Matrix 2: errors of the distances  (N × N)\neach cell = own errors (only on the diagonal) + shared errors",
        LIGHT["purple"],
        PURPLE,
        12.5,
        True,
    )
    A(ax, 3.2, 2.75, 3.2, 2.1, GREEN)
    B(
        ax,
        6.7,
        3.0,
        6.2,
        1.9,
        "Errors that are added to a distance\nscatter, lensing, motion, redshift (@own@)\nshared errors (@shared@), matrices from outside (@outside@)",
        "white",
        GREY,
        11,
    )
    A(ax, 8.15, 6.35, 8.15, 4.95, BLUE)
    A(ax, 11.45, top, 11.45, 4.95, ORANGE)
    A(ax, 8.15, 3.0, 8.15, 2.1, GREY)
    B(ax, 10.0, 0.6, 2.9, 1.45, "Checks (@checks@)\nMerging (@merge@)\nFiles (@files@)", "white", PURPLE, 11)
    A(ax, 9.65, 1.32, 9.95, 1.32, PURPLE)
    p = ROOT / "docs" / "sncov_method_map.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return str(p)


def dust_and_shape(D):
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.7), sharey=False)
    for ax, key, lab, col in (
        (axs[0], "by_delta", "light-curve shape Δ", BLUE),
        (axs[1], "by_av", "dust $\\mathregular{A_V}$ (mag)", ORANGE),
    ):
        x, y = np.array(D[key]).T
        ax.bar(x, 100 * y, width=0.85 * (x[1] - x[0]), color=col)
        ax.set_xlabel(lab)
        ax.set_ylabel("weight (%)")
        ax.grid(axis="y", color="#e6e9ee", lw=0.7)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return figures._save(fig, "cell_direct_weights")


def heat(C, names, name):
    """The 4 x 4 matrix as a coloured table: the size of each cell compared with its row and column."""
    n = len(C)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.set_xlim(-1.4, n)
    ax.set_ylim(n, -0.7)
    ax.axis("off")
    for i in range(n):
        ax.text(-0.1, i + 0.5, names[i], ha="right", va="center", fontsize=11, color=GREY)
        ax.text(i + 0.5, -0.3, names[i], ha="center", va="center", fontsize=11, color=GREY)
        for j in range(n):
            fc = LIGHT["purple"] if i == j else LIGHT["orange"]
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, fc=fc, ec=PURPLE if i == j else ORANGE, lw=1))
            ax.text(j + 0.5, i + 0.5, u(C[i, j]), ha="center", va="center", fontsize=12)
    return figures._save(fig, name)


# ---------------------------------------------------------------------- the chapters
def start(b, D):
    n = len(D["compared"])
    b.story += [
        Spacer(1, 26),
        Paragraph("sncov, cell by cell", ParagraphStyle("T", parent=S["part"], fontSize=28, leading=34)),
        Spacer(1, 6),
        Paragraph(
            "Every method of the tool, from the first number to the value in the covariance matrix", S["partsub"]
        ),
        Spacer(1, 16),
    ]
    b.p(
        "The tool turns observations of supernovae into a **covariance matrix**: a table that says how uncertain each distance is, and "
        "which errors several distances share. This document takes single cells of that table and shows every calculation that leads to "
        "them. It does so for each method and each option the tool has.",
    )
    b.box(
        "key",
        [
            "Every result printed here was calculated twice: with the formulas as printed, and by the tool. The script that writes this "
            f"document compares the two and stops if they differ. It compared **{n} numbers**.",
            "Where a sum or a fit was done in a different way than in the tool, the text gives both numbers.",
        ],
        "how do we know these are the tool's numbers?",
    )
    b.h3("How to read the numbers")
    b.bl(
        [
            "Printed numbers are rounded, the calculation is not. If you repeat a step from the printed values, the last digit can differ.",
            "The unit of a cell is mag², a brightness difference squared. Small values are given in units of 10^{−6} mag²: 12,921 means 0.012921 mag².",
            "The light curves in chapters @points@ to @direct2@ are simulated surveys (the demo files). The supernovae in chapters @table@ to @checks@ are real ones from Pantheon+.",
        ]
    )
    b.story += [NextPageTemplate("main"), PageBreak(), Paragraph("Contents", S["h1"]), make_toc()]


def what_a_cell_is(b, D):
    b.chapter("What one cell says", part="The basics")
    b.p(
        "With N supernovae the matrix has N rows and N columns, one for each supernova. The cell in row i and column j belongs to the "
        "pair of supernovae i and j."
    )
    b.table(
        [
            ["Cell", "Meaning"],
            [
                "On the diagonal (i = j)",
                "How uncertain this one distance is. The value is the error squared: an error of 0.12 mag gives 0.0144 mag².",
            ],
            [
                "Beside the diagonal (i ≠ j)",
                "How much error the two distances share. If one telescope error makes both too large, the value is positive.",
            ],
        ],
        [4.4, 11.2],
    )
    b.h2("The rule for every cell")
    b.p("Each cause of error k moves the distance of supernova i by an amount s_k(i). Then")
    b.eq(
        "C_{ij} = Σ_{k} s_{k}(i) · s_{k}(j)\nfor causes that both supernovae share",
        "on the diagonal the supernova's own errors are added as well: C_{ii} = Σ (own error)² + Σ (shared error)²",
    )
    b.box(
        "example",
        [
            "Supernova 1 has an own error of 0.10 mag, supernova 2 of 0.12 mag. Both were measured with the same telescope, whose calibration is uncertain by 0.01 mag.",
            "Cell (1, 1) = 0.10² + 0.01² = 0.0101.  Cell (2, 2) = 0.12² + 0.01² = 0.0145.  Cell (1, 2) = 0.01 · 0.01 = 0.0001.",
            f"The correlation is 0.0001 / √(0.0101 · 0.0145) = {1e-4 / np.sqrt(0.0101 * 0.0145):.4f}.",
        ],
        "two supernovae",
    )
    b.p(
        "Errors are squared before they are added, because independent errors partly cancel: 0.10 and 0.01 together make 0.1005, not 0.11."
    )


def all_methods(b, D):
    b.chapter("All methods on one map")
    b.p(
        "There are four ways into the tool. All of them end at the same matrix. The numbers in brackets are the chapters of this document:"
    )
    b.fig(
        method_map(),
        15.6,
        "From the input to the matrix. Matrix 1 belongs to the SALT method; the direct method and finished distances do not need it.",
    )
    b.table(
        [
            ["Way in", "Use it when", "Setting"],
            ["Light curves, SALT", "you have your own observations; any redshift", "the default"],
            [
                "Light curves, direct (MLCS2k2)",
                "the supernovae are near (z below 0.15) and you want no α, β",
                "`--method direct`",
            ],
            ["Table of m_B, x_1, c", "the light curves were already fitted with SALT", "recognised by itself"],
            ["Table of distances", "somebody gives you distances with errors", "recognised by itself"],
        ],
        [4.6, 7.4, 3.6],
    )
    b.h2("The complete expression")
    b.p(
        "These are all errors that the tool puts into a cell with the standard settings. The first group stands only on the diagonal. The second group stands in every cell whose two supernovae share the cause:"
    )
    b.table(
        [
            ["Error", "Expression", "Chapter"],
            ["**Own errors: added to C_ii**", "", ""],
            [
                "light curve, SALT",
                "σ²(m_B) + α² σ²(x_1) + β² σ²(c) + 2α cov(m_B, x_1) − 2β cov(m_B, c) − 2αβ cov(x_1, c)",
                "@m1@, @m2@, @table@",
            ],
            ["light curve, direct method", "σ²(μ)", "@direct@, @direct2@"],
            ["scatter of the supernovae", "σ_int²,  σ_int = 0.1 mag", "@own@"],
            ["lensing by galaxies on the way", "(0.055 · z)²", "@own@"],
            ["motion of the galaxy", "(dμ/dz · (1 + z) · 250 km/s / speed of light)²", "@basics@, @own@"],
            ["error of the redshift", "(dμ/dz · σ_z)²", "@basics@, @own@"],
            ["error of the bias correction", "σ²(correction)", "@table@"],
            ["**Shared errors: s_{k}(i) · s_{k}(j) added to C_ij**", "", ""],
            ["calibration of the telescope", "s = 0.01 mag, one cause for each survey", "@shared@"],
            ["offset of all redshifts", "s = dμ/dz · 0.00004", "@shared@"],
            ["dust of our own galaxy", "s = 0.05 · E(B−V) · (4.1 − β)", "@shared@"],
            ["bias correction", "s = 0.1 · correction", "@shared@"],
            [
                "step with the mass of the host galaxy",
                "s = +0.005 above 10^{10} solar masses, −0.005 below",
                "@shared@",
            ],
        ],
        [5.2, 8.4, 2],
        size=9,
    )
    b.p(
        "The four ways differ only in the first part of the diagonal cell. The shared errors are the same for all of them:"
    )
    b.table(
        [
            ["Way in", "Diagonal cell C_ii", "Cell C_ij"],
            [
                "m_B, x_1, c (from light curves or a table)",
                "six light-curve terms + scatter² + lensing² + motion² or redshift² + correction² + Σ s_{k}(i)²",
                "Σ s_{k}(i) · s_{k}(j)",
            ],
            [
                "Direct distances",
                "σ²(μ) + scatter² + lensing² + motion² or redshift² + Σ s_{k}(i)²",
                "Σ s_{k}(i) · s_{k}(j)",
            ],
            ["Table of distances", "(given error)² + Σ s_{k}(i)²", "Σ s_{k}(i) · s_{k}(j)"],
            ["Distances with a complete matrix", "the given cell", "the given cell"],
        ],
        [4.4, 7.8, 3.4],
        size=9,
    )
    b.p("The rest of this document fills these expressions with numbers, one method after the other.")


def basics(b, D):
    s = D["four"]["S"][2]
    z, zh = s["z"], s["zhel"]
    b.chapter("Three numbers that every method needs")
    b.p(
        f"The example is the supernova {s['name']} of the Pantheon+ sample, at redshift z = {z:.5f}. We meet it again from chapter @table@ on."
    )
    b.h2("The distance expected at a redshift")
    b.p(
        "The tool uses a fixed reference scale with H_0 = 70 and Ωm = 0.3. It is needed only to see how fast the distance changes with "
        "redshift and to check the result. The value of H_0 has no influence on the matrix:"
    )
    b.eq("E(z) = √( 0.3 · (1 + z)³ + 0.7 )" + "\u00a0" * 12 + "I(z) = ∫_{0}^{z} dx / E(x)")
    x = np.linspace(0, z, 5)
    f = 1 / cc.ez(x)
    w = np.array([1, 4, 2, 4, 1])
    simpson = z / 4 / 3 * (w @ f)
    exact = cc.integral(z)
    b.p(f"The integral can be done by hand with Simpson's rule in four equal steps (the exact value is {exact:.6f}):")
    b.table(
        [
            ["x", *[f"{v:.6f}" for v in x]],
            ["1 / E(x)", *[f"{v:.6f}" for v in f]],
            ["factor", *map(str, w)],
        ],
        [2.4, 2.6, 2.6, 2.6, 2.6, 2.6],
        header=False,
    )
    b.eq(f"I = {z:.5f} / 12 · ( 1 + 4 · {f[1]:.6f} + 2 · {f[2]:.6f} + 4 · {f[3]:.6f} + {f[4]:.6f} ) = {simpson:.6f}")
    dc = cc.CK / 70 * exact
    b.eq(
        f"distance D = 299,792.458 / 70 · {exact:.6f} = {dc:.2f} Mpc\nμ_{{expected}} = 5 · log_{{10}}( (1 + {zh:.5f}) · {dc:.2f} ) + 25 = {cc.mu_model(z, zh):.4f}",
        "the factor (1 + z) uses the redshift as seen from the Earth (heliocentric)",
    )
    b.h2("How fast the distance changes with redshift")
    b.p("This slope turns an error of the redshift into an error of the distance. It appears in many cells.")
    b.eq(
        f"slope = dμ/dz = 5 / ln 10 · [ 1 / (1 + z) + 1 / ( E(z) · I(z) ) ]\nslope = 2.17147 · [ 1 / {1 + z:.5f} + 1 / ({cc.ez(z):.6f} · {exact:.6f}) ] = {s['slope']:.3f} mag",
        f"per unit of redshift; a redshift error of 0.001 is therefore an error of {s['slope'] * 0.001:.4f} mag here",
    )
    h = D["helio"]
    b.h2("The redshift without the motion of the Sun")
    b.p(
        "The Sun moves with 369.82 km/s towards the point RA 167.942°, Dec −6.944°, measured against the cosmic microwave background (CMB). "
        "If a file gives only the redshift seen from the Earth, the tool takes this motion out. Example: supernova "
        f"{h['name']} with RA {h['ra']:.3f}°, Dec {h['dec']:.4f}° and z_hel = {h['zhel']:.5f}."
    )
    b.eq(
        "cos θ = sin(Dec) · sin(Dec_{0}) + cos(Dec) · cos(Dec_{0}) · cos(RA − RA_{0})\n"
        f"= {np.sin(np.radians(h['dec'])):.5f} · ({g(np.sin(np.radians(-6.944)), 5)}) + {np.cos(np.radians(h['dec'])):.5f} · {np.cos(np.radians(-6.944)):.5f} · "
        f"{np.cos(np.radians(h['ra'] - 167.942)):.5f} = {h['cos']:.5f}\n"
        f"z = (1 + {h['zhel']:.5f}) · (1 + 369.82 · {h['cos']:.5f} / 299,792.458) − 1 = **{h['z']:.5f}**",
        f"published by Pantheon+: {h['published']:.5f}; without this step the distance would be off by {h['slope']:.1f} · {h['z'] - h['zhel']:.5f} = "
        f"{h['slope'] * (h['z'] - h['zhel']):.3f} mag",
    )


def point_table(b, df, cols, heads, t0=None):
    """All measurements side by side: one row per night, one group of columns per filter."""
    bands = [("sdssg", "g"), ("sdssr", "r"), ("sdssi", "i")]
    days = sorted(df.mjd.unique())
    rows = [["Day", *[f"{h} ({k})" if n == 0 else h for _, k in bands for n, h in enumerate(heads)]]]
    for d in days:
        row = [g(d - 60000, 2)]
        for key, _ in bands:
            x = df[(df["filter"] == key) & (df.mjd == d)]
            row += [g(x[c].iloc[0], n).replace(",", "") if len(x) else "" for c, n in cols]
        rows.append(row)
    k = len(cols)
    b.table(rows, [1.05, *([1.0] * 3 * k)], size=6.9 if k > 4 else 7.6, pad=1.4)


def slices(b, pt, r, x1, c, n=8, zp=27.5):
    """The sum over a filter, printed in n ranges of wavelength."""
    scale = 10 ** (0.4 * zp) / pt["zero"]
    rows = [
        ["Wavelength seen (Å)", "at the supernova (Å)", "T", "M_0", "M_1", "colour factor", "part of the brightness"]
    ]
    unit = np.max(pt["m0"])
    edges = np.linspace(0, len(pt["w"]), n + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (lo + hi) // 2
        rows.append(
            [
                f"{pt['w'][lo]:,.0f} to {pt['w'][hi - 1]:,.0f}",
                f"{pt['rest'][m]:,.0f}",
                f"{pt['T'][m]:.3f}",
                g(pt["m0"][m] / unit, 3),
                g(pt["m1"][m] / unit, 3),
                f"{pt['red'][m]:.3f}",
                g(pt["photons"][lo:hi].sum() * scale, 1),
            ]
        )
    rows.append(["**Sum**", "", "", "", "", "", f"**{g(pt['photons'].sum() * scale, 1)}**"])
    b.table(rows, [3.2, 2.5, 1.4, 1.6, 1.6, 2.0, 3.0], size=8.6, pad=2.2)


def salt_fit(b, D):
    F = D["salt"]
    r, pt, P = F["r"], F["point"], F["points"]
    one = F["one"]
    b.chapter("From the measured points to x_{0}, x_{1} and c", part="Raw light curves with the SALT method")
    b.p(
        f"The example is {one}, one of {F['n']} supernovae in the demo survey `demo/E_survey_lightcurves.csv`. Its redshift is z = {r.z:.4f}. "
        f"The telescope measured it {int(r.npts)} times: on 18 nights, in the filters g, r and i. Every row of the file holds a date, a filter, "
        "a brightness and its error. The error of each measurement is the first number of everything that follows."
    )
    b.h2("The brightness that the model expects for one point")
    b.p(
        f"We take one measurement: filter g on day {pt['mjd']:.2f}. Measured: **{pt['seen']:.2f} ± {pt['err']:.2f}**. What does SALT expect? "
        "SALT describes the light of a type Ia supernova at every wavelength λ and day p, counted from the maximum:"
    )
    b.eq(
        "F = x_{0} · [ M_{0}(p, λ) + x_{1} · M_{1}(p, λ) ] · 10^{−0.4 · c · CL(λ)} / (1 + z)",
        "M_{0}, M_{1} and CL are published tables, the same for every supernova; x_{0}, x_{1}, c belong to this supernova; "
        "λ is the wavelength at the supernova, and the light arrives spread out by 1 + z",
    )
    b.eq(
        f"p = (date − t_{{0}}) / (1 + z) = ({pt['mjd']:.2f} − {r.t0:.2f}) / {1 + r.z:.4f} = {g(pt['phase'], 3)} days",
        "the day at the supernova; time runs slower there by the factor 1 + z",
    )
    st = F["step"]
    b.p(
        "The telescope does not see single wavelengths. It counts all light that passes the filter. So the tool goes through the filter in steps of 5 Å and adds up the light. "
        f"One of the {len(pt['w'])} steps in full:"
    )
    b.table(
        [
            ["Quantity", "Calculation", "Value"],
            ["wavelength at the telescope", "", f"{st['w']:,.1f} Å"],
            ["wavelength at the supernova", f"{st['w']:,.1f} / {1 + r.z:.4f}", f"{st['rest']:,.1f} Å"],
            ["M_0", "SALT table for this day and wavelength", sci(st["m0"], 4)],
            ["M_1", "SALT table for this day and wavelength", sci(st["m1"], 4)],
            ["colour factor", f"10^{{−0.4 · c · CL}} with c = {g(r.c)}", f"{st['red']:.5f}"],
            [
                "light that arrives, F",
                f"{sci(F['fit_x0'], 4)} · [ {sci(st['m0'], 4)} + ({g(r.x1)}) · ({sci(st['m1'], 4)})\u00a0] · {st['red']:.5f} / {1 + r.z:.4f}",
                sci(st["F"], 4),
            ],
            ["transmission of the filter, T", "from the curve of the filter", f"{st['T']:.4f}"],
            [
                "photons in this step",
                f"F · T · λ · {st['dw']:.0f} Å / (h · c),   h · c = {sci(st['hc'], 4)} erg Å",
                sci(st["photons"], 4),
            ],
        ],
        [4.2, 8.2, 3.6],
        size=8.8,
    )
    total = pt["photons"].sum()
    b.p(
        f"All {len(pt['w'])} steps together give {total:.7f} photons. An object of magnitude 0 (3631 Jy at every wavelength) gives {pt['zero']:,.1f} photons in the same sum. "
        "The zero point of the file is 27.5, which means:"
    )
    b.eq(
        f"model = 10^{{0.4 · 27.5}} · {total:.7f} / {pt['zero']:,.1f} = **{pt['flux']:.2f}**",
        f"the tool: {pt['model']:.2f}",
    )
    b.p(
        "The same sum in eight ranges, with the values of T, M_0 and M_1 in the middle of each range (M_0 and M_1 in units of the largest M_0):"
    )
    slices(b, pt, r, r.x1, r.c)
    b.h2("The error of the point")
    x = P.iloc[pt["k"]]
    b.p(
        f"SALT itself is not perfect. Its tables come with an error, here {100 * x.model_err / x.model:.2f} % of {x.model:.1f} = {x.model_err:.2f}. "
        "It is independent of the measurement error, so the squares add:"
    )
    b.eq(f"total error = √( {x.fluxerr:.2f}² + {x.model_err:.2f}² ) = {x.total:.2f}")
    pull = (x.flux - x.model) / x.total
    b.eq(
        f"( measured − model ) / error = ( {x.flux:.2f} − {x.model:.2f} ) / {x.total:.2f} = {g(pull, 3)}",
        f"squared: {pull**2:.3f}",
    )
    pp = F["pair_of_points"]
    b.p(
        "The points of one filter also share a small part of the model error, because a wrong colour in the SALT tables moves them together. So the errors of the "
        f"{len(P)} points are a matrix V with {len(P)} × {len(P)} cells. Two of them, for our point and for the next night in the same filter:"
    )
    b.eq(
        f"V_{{kk}} = {x.fluxerr:.2f}² + {x.model_err:.2f}² = {x.total**2:,.0f}\nV_{{k,k+1}} = {F['same_band']:.6f} · {pp['m'][0]:.1f} · {pp['m'][1]:.1f} = {pp['cov']:,.0f}",
        "between two different filters the cell is zero",
    )
    b.p("The agreement of model and points is one number:")
    b.eq(
        "χ² = Σ_{j} part_{j}\npart_{j} = (measured − model)_{j} · Σ_{k} (V^{−1})_{jk} · (measured − model)_{k}",
        f"without shared errors a part is just the square above; with them our point counts {x.part:.3f} instead of {pull**2:.3f}",
    )

    b.h2(f"All {len(P)} points")
    point_table(
        b,
        P,
        [("flux", 1), ("fluxerr", 1), ("model", 1), ("total", 1), ("part", 3)],
        ["seen", "error", "model", "total", "χ² part"],
    )
    b.p(
        f'"Day" counts from MJD 60000. "error" is the measurement error, "total" includes the model error. The {len(P)} parts add up to **χ² = {F["chi2"]:.2f}**. '
        f"The tool reports {r.chi2:.2f}. With {len(P)} points and 4 fitted numbers a good fit has a χ² of up to about {int(r.ndof)}."
    )
    b.fig(
        walkthrough.light_curve_fig({"lcdata": P, "r": r, "model": F["model_obj"]}),
        12.4,
        f"{one}: the points are the measurements, the lines the fitted model.",
    )

    b.h2("How the best numbers are found")
    b.p(
        "The tool (with the program library sncosmo and its minimiser MINUIT) changes t_0, x_0, x_1 and c until χ² is as small as possible. "
        "The table shows χ² when one number is moved away from its best value and the others stay:"
    )
    rows = [["", "− 2 errors", "− 1 error", "best value", "+ 1 error", "+ 2 errors"]]
    for nm, lab in (("x1", "x_1"), ("c", "c")):
        sc = F["scan"][nm]
        rows += [[lab, *[g(v, 4) for v, _ in sc]], ["χ²", *[f"{q:.2f}" for _, q in sc]]]
    b.table(rows, [1.6, 2.8, 2.8, 2.8, 2.8, 2.8])
    b.p(
        "The best value lies at the bottom of the valley. The first fit uses the measurement errors only, the following ones include the model error, until nothing changes."
    )
    b.p(
        f"One step is left for x_0. The fit gives {sci(F['fit_x0'], 4)}. The published tables of Pantheon+ and DES use a scale that is brighter by 0.27 mag. The tool changes to this scale "
        "once, and from here on x_0 means the new value (setting `snana_mag_offset`):"
    )
    b.eq(
        f"x_{{0}} = 10^{{0.4 · 0.27}} · {sci(F['fit_x0'], 4)} = {F['scale']:.6f} · {sci(F['fit_x0'], 4)} = {sci(r.x0, 4)}"
    )

    b.h2("How the errors of x_{0}, x_{1} and c come out of the fit")
    b.p(
        "A steep valley means a well-known number, a flat one a poorly known number. The steepness is the second derivative of χ². For c it follows from the table above:"
    )
    (cm, qm), (c0, q0), (cp, qp) = F["scan"]["c"][1:4]
    b.eq(
        f"H_{{cc}} = ( {qm:.3f} − 2 · {q0:.3f} + {qp:.3f} ) / {cp - c0:.5f}² = {g((qm - 2 * q0 + qp) / (cp - c0) ** 2, 0)}",
        "all 16 second derivatives are found in this way, those of two numbers by moving both",
    )
    sc = np.array([1, 1e-4, 1, 1])
    H, C = F["H"] * np.outer(sc, sc), F["P"] / np.outer(sc, sc)
    lab = ["t_0 (days)", "x_0 (10^{−4})", "x_1", "c"]
    b.table(
        [["Second derivatives H", *lab], *[[lab[i], *[g(H[i, j], 2) for j in range(4)]] for i in range(4)]],
        [3.6, 3, 3, 3, 3],
    )
    b.p("The covariance matrix of the four numbers is twice the inverse of H:")
    b.table(
        [["P = 2 · H^{−1}", *lab], *[[lab[i], *[g(C[i, j], 6) for j in range(4)]] for i in range(4)]], [3.6, 3, 3, 3, 3]
    )
    terms = H[3] * C[:, 3] / 2
    b.eq(
        "check of the last row: ½ · Σ H_{ck} · P_{kc} = ½ · ( "
        + " + ".join(f"{br(H[3, k], 2)} · {br(C[k, 3], 6)}" for k in range(4))
        + f" ) = {terms.sum():.4f}",
        "a matrix times its inverse gives 1 on the diagonal",
    )
    b.p("The errors are the square roots of the diagonal. The tool lets MINUIT do the same calculation:")
    E = np.sqrt(np.diag(C))
    b.table(
        [
            ["", "best value", "error by hand", "error in the tool"],
            ["x_0 (10^{−4})", f"{r.x0 * 1e4:.4f}", f"{E[1]:.4f}", f"{r.x0_err * 1e4:.4f}"],
            ["x_1", g(r.x1), f"{E[2]:.4f}", f"{r.x1_err:.4f}"],
            ["c", g(r.c), f"{E[3]:.4f}", f"{r.c_err:.4f}"],
            ["covariance of x_1 and c", "", f"{C[2, 3]:.7f}", f"{r.cov_x1_c:.7f}"],
        ],
        [4.6, 3.6, 3.6, 3.6],
    )
    b.p(
        f"The two calculations differ by less than {max(0.1, 100 * F['fit_error_agreement']):.1f} %. From here on the tool's values are used."
    )
    b.h2("The quality cuts")
    b.p("Supernovae that fail are listed with the reason. A supernova goes on only if it passes all of these:")
    b.table(
        [
            ["Condition", f"{one}", ""],
            ["shape: |x_1| at most 3", g(r.x1, 3), "passed"],
            ["colour: c from −0.3 to 0.3", g(r.c, 3), "passed"],
            ["error of x_1 at most 1.5", f"{r.x1_err:.3f}", "passed"],
            ["error of the date of maximum at most 2 days", f"{r.t0_err:.3f}", "passed"],
            ["probability of the fit at least 0.001", f"{r.fitprob:.3f}", "passed"],
        ],
        [8, 4, 3],
    )


def matrix_one(b, D):
    F = D["salt"]
    r, q, o, o2 = F["r"], F["q"], F["o"], F["o2"]
    one, two, n = F["one"], F["two"], F["n"]
    b.chapter("Matrix 1: the errors of m_{B}, x_{1} and c")
    b.h2("From x_{0} to the magnitude m_{B}")
    b.p("x_0 is a brightness. Distances need a magnitude, which is a logarithm:")
    b.eq(
        f"m_{{B}} = −2.5 · log_{{10}}( {sci(r.x0, 4)} ) + 10.635 = −2.5 · ({g(np.log10(r.x0), 6)}) + 10.635 = {F['mb']:.4f}"
    )
    b.p("A small change of x_0 changes m_B by the factor")
    b.eq(f"k = −2.5 / ( ln 10 · x_{{0}} ) = −1.085736 / ( {sci(r.x0, 4)} ) = {g(F['k'], 2)}")
    b.p("This factor turns the error and the covariances of x_0 into those of m_B:")
    b.table(
        [
            ["Quantity", "Calculation", "Result"],
            [
                "error of m_B",
                f"{abs(F['k']):,.2f} · {r.x0_err:.4e}".replace("e-0", " · 10^{−") + "}",
                f"{F['smb']:.6f}",
            ],
            ["cov(m_B, x_1)", f"{g(F['k'], 2)} · ({sci(r.cov_x0_x1)})", f"{F['cmx']:.7f}"],
            ["cov(m_B, c)", f"{g(F['k'], 2)} · ({sci(r.cov_x0_c)})", f"{F['cmc']:.7f}"],
        ],
        [3.4, 8, 3.6],
    )
    b.h2("Errors that the light curve does not show")
    b.p(
        "The fit knows only the errors of the points. Other errors change the brightness of the supernova as a whole. They are added to the m_B cell. "
        f"The slope at z = {r.z:.4f} is {o['slope']:.4f} (chapter @basics@)."
    )
    b.table(
        [
            ["Cause", "Calculation of the error (mag)", "Squared (10^{−6} mag²)", "Shared?"],
            ["Scatter: supernovae are not all equal", "0.1 (a setting)", u(o["int"]), "no"],
            ["Lensing by galaxies on the way", f"0.055 · {r.z:.5f} = {0.055 * r.z:.6f}", u(o["lens"]), "no"],
            [
                "Own motion of the galaxy, 250 km/s",
                f"{o['slope']:.4f} · {1 + r.z:.5f} · 250 / 299,792 = {np.sqrt(o['vel']):.6f}",
                u(o["vel"]),
                "no",
            ],
            ["Calibration of the telescope", "0.01 (a setting)", u(o["cal"]), "yes"],
            [
                "Offset of all redshifts, 0.00004",
                f"{o['slope']:.4f} · 0.00004 = {np.sqrt(o['zs']):.6f}",
                u(o["zs"], 2),
                "yes",
            ],
            ["**Sum**", "", f"**{u(F['rest'])}**", ""],
        ],
        [4.8, 6.4, 2.8, 1.8],
    )
    b.h2(f"The nine cells of {one}")
    b.table(
        [
            ["10^{−6}", "m_B", "x_1", "c"],
            ["m_B", f"{F['smb']:.6f}² + {u(F['rest'])} = **{u(F['six'][0, 0])}**", u(F["cmx"]), u(F["cmc"])],
            ["x_1", u(F["cmx"]), f"{r.x1_err:.6f}² = **{u(r.x1_err**2)}**", u(r.cov_x1_c)],
            ["c", u(F["cmc"]), u(r.cov_x1_c), f"{r.c_err:.6f}² = **{u(r.c_err**2)}**"],
        ],
        [1.6, 6.2, 4, 4],
    )
    b.p(f"In the m_B cell, {F['smb']:.6f}² is {u(F['smb'] ** 2)} in these units.")
    b.h2("Two supernovae: a 6 × 6 part of Matrix 1")
    b.p(
        f"The whole Matrix 1 of this survey has 3 · {n} = {3 * n} rows. This is the part for {one} and {two} (z = {q.z:.4f}, slope {o2['slope']:.4f}):"
    )
    heads = [f"{x} {k}" for x in (one, two) for k in ("m_B", "x_1", "c")]
    b.table(
        [["10^{−6}", *heads], *[[heads[i], *[u(F["six"][i, j]) for j in range(6)]] for i in range(6)]],
        [2.6, *[2.2] * 6],
        size=8.8,
    )
    b.p("Between two supernovae only the shared causes remain, and they act on m_B:")
    b.eq(
        f"0.01 · 0.01 + ( {o['slope']:.4f} · 0.00004 ) · ( {o2['slope']:.4f} · 0.00004 ) = {F['off']:.8f} = {u(F['off'], 2)} · 10^{{−6}}",
        "calibration + redshift offset",
    )
    b.p(
        "The other cells between the two are zero: the shape and colour of one supernova say nothing about the errors of another. All 36 cells agree with the tool's file `covariance_mB_x1_c.npz`."
    )


def alpha_beta(b, D):
    F = D["salt"]
    r, ab, al, be = F["r"], F["ab"], F["alpha"], F["beta"]
    n = F["n"]
    b.chapter("α and β")
    b.p(
        "Supernovae that fade slowly are brighter, and red ones are fainter. α and β say by how much. With them, m_B, x_1 and c become a distance:"
    )
    b.eq(
        "μ = m_{B} − M + α · x_{1} − β · c",
        "M = −19.253 is a published brightness; it moves all distances together and does not change the matrix",
    )
    b.p(
        f"The tool finds α and β from the supernovae themselves, if there are at least 20. With the right values the {n} distances follow the redshifts "
        'best. What "best" means is decided by Matrix 1.'
    )
    b.h2("What is made as small as possible")
    b.eq("χ²(α, β) = Σ_{i,j} r_{i} · [ C(α, β)^{−1} ]_{ij} · r_{j}\nr_{i} = μ_{i}(α, β) − μ_{expected}(z_{i}) − shift")
    b.p(
        "For every trial of α and β the tool calculates all distances again **and** builds the matrix C again from the six parts of Matrix 1:",
    )
    b.eq(
        "C(α, β) = V_{0} + α² V_{a} + β² V_{b} + 2α V_{0a} − 2β V_{0b} − 2αβ V_{ab}",
        "V_{0}: m_B with m_B; V_{a}: x_1 with x_1; V_{b}: c with c; V_{0a}: m_B with x_1; V_{0b}: m_B with c; V_{ab}: x_1 with c",
    )
    exp = cc.mu_model(r.z, r.zhel, F["om"])
    res = F["mb"] - cc.M0 + al * r.x1 - be * r.c - exp - F["m_shift"]
    b.box(
        "example",
        [
            f"With α = {al:.4f} and β = {be:.4f}: μ = {F['mb']:.4f} + 19.253 + {al:.4f} · ({g(r.x1)}) − {be:.4f} · ({g(r.c)}) = {F['mu']:.4f}.",
            f"Expected at z = {r.z:.4f}: {exp:.4f}. Common shift of all supernovae: {g(F['m_shift'])}. So r = {F['mu']:.4f} − {exp:.4f} − {br(F['m_shift'])} = {g(res)} mag.",
            f"The same is done for all {n} supernovae. How χ² is calculated from r and C is shown in full in chapter @checks@, for four supernovae.",
        ],
        f"the residual of {F['one']}",
    )
    b.p(
        "The common shift and Ωm are fitted as well and then dropped. They only make sure that α and β do not depend on the brightness M or on a model of the universe."
    )
    b.h2("The bottom of the valley")
    b.p("χ² for nine pairs of α and β:")
    aa, bb = (al - 0.02, al, al + 0.02), (be - 0.3, be, be + 0.3)
    b.table(
        [
            ["χ²", *[f"β = {x:.4f}" for x in bb]],
            *[
                [
                    f"α = {a:.4f}",
                    *[f"**{v:.3f}**" if (i, j) == (1, 1) else f"{v:.3f}" for j, v in enumerate(F["scan_ab"][i])],
                ]
                for i, a in enumerate(aa)
            ],
        ],
        [3.6, 4, 4, 4],
    )
    b.p(
        f"The smallest value is in the middle: **α = {al:.4f}, β = {be:.4f}**, χ² = {F['chi2ab']:.2f} for {n} supernovae."
    )
    b.h2("Their errors")
    s = F["scan_ab"]
    haa = (s[0][1] - 2 * s[1][1] + s[2][1]) / 0.02**2
    b.p("As in chapter @points@, the errors follow from the second derivatives. From the table above, for α:")
    b.eq(
        f"( {s[0][1]:.3f} − 2 · {s[1][1]:.3f} + {s[2][1]:.3f} ) / 0.02² = {g(haa, 0)}",
        f"with smaller steps the value is {g(F['G'][0, 0], 0)}",
    )
    lab = ["α", "β", *(["Ωm"] if F["free_om"] else []), "shift"]
    G, P = F["G"], F["Pab"]
    k = len(lab)
    b.table(
        [["Second derivatives", *lab], *[[lab[i], *[g(G[i, j], 2) for j in range(k)]] for i in range(k)]],
        [3.4, *[3] * k],
    )
    b.table(
        [["Twice the inverse", *lab], *[[lab[i], *[g(P[i, j], 7) for j in range(k)]] for i in range(k)]],
        [3.4, *[3] * k],
    )
    b.eq(
        f"error of α = √{P[0, 0]:.7f} = {np.sqrt(P[0, 0]):.4f}\nerror of β = √{P[1, 1]:.6f} = {np.sqrt(P[1, 1]):.4f}",
        f"in the tool: {ab.errors['alpha']:.4f} and {ab.errors['beta']:.4f}",
    )
    b.h2("Does the error of α and β go into Matrix 2?")
    b.p(
        "**Not when they are fitted to the same supernovae.** Their error is made of the same measurement errors that are already in the matrix. Adding it "
        "would count these errors twice. This was tested with simulated surveys, where the true distances are known: the mean of (true error)² divided by the "
        "value in Matrix 2 is 0.98, and it would be 0.96 with an extra term. The right value is 1; a value below 1 means that the matrix is slightly too careful.",
        "**Yes when they are taken from a paper.** Then their error is new information, shared by all supernovae. Chapter @paper@ shows this cell.",
    )


def matrix_two(b, D):
    F = D["salt"]
    r, o, o2, al, be = F["r"], F["o"], F["o2"], F["alpha"], F["beta"]
    one, two = F["one"], F["two"]
    b.chapter("The distance and its cells in Matrix 2")
    b.h2("The distance")
    b.eq(f"μ = {F['mb']:.4f} + 19.253 + {al:.5f} · ({g(r.x1, 5)}) − {be:.5f} · ({g(r.c, 5)}) = {F['mu']:.4f}")
    b.h2(f"The cell ({one}, {one})")
    b.p(
        "The distance is a mixture of m_B, x_1 and c with the weights a = (1, α, −β). Its variance is the same mixture of the nine cells of Matrix 1. "
        "Each cell is multiplied by the weight of its row and the weight of its column:"
    )
    w = [1, al, -be]
    lab = ["m_B", "x_1", "c"]
    rows = [["10^{−6}", "m_B: weight 1", f"x_1: weight {al:.5f}", f"c: weight {g(-be, 5)}"]]
    for i in range(3):
        rows.append(
            [
                f"{lab[i]}: weight {g(w[i], 5) if i else 1}",
                *[f"{u(F['six'][i, j])} → **{u(F['nine'][i, j])}**" for j in range(3)],
            ]
        )
    b.table(rows, [3.6, 4, 4, 4])
    b.p(
        f"One of them in full, x_1 with c: {al:.5f} · ({g(-be, 5)}) · {u(r.cov_x1_c, 2)} = {u(F['nine'][1, 2], 2)}. The nine results add up to"
    )
    b.eq(
        f"C({one}, {one}) = "
        + " + ".join(br(v * 1e6, 1) for v in F["nine"].ravel())
        + f" = **{u(F['own'])}** · 10^{{−6}} mag²"
    )
    b.eq(
        f"error of the distance = √{F['own']:.6f} = **{np.sqrt(F['own']):.4f} mag**",
        f"μ({one}) = {F['mu']:.3f} ± {np.sqrt(F['own']):.3f}",
    )
    b.h3("The same cell, sorted by cause")
    lc = F["lc"]
    b.table(
        [
            ["Cause", "Calculation", "10^{−6} mag²"],
            ["m_B", f"{F['smb']:.6f}²", u(lc[0])],
            ["x_1", f"α² · {r.x1_err:.6f}²", u(lc[1])],
            ["c", f"β² · {r.c_err:.6f}²", u(lc[2])],
            ["m_B with x_1", f"2 · α · {F['cmx']:.7f}", u(lc[3])],
            ["m_B with c", f"−2 · β · {F['cmc']:.7f}", u(lc[4])],
            ["x_1 with c", f"−2 · α · β · {r.cov_x1_c:.7f}", u(lc[5])],
            ["scatter", "0.1²", u(o["int"])],
            ["lensing", f"(0.055 · {r.z:.5f})²", u(o["lens"])],
            ["own motion", f"{np.sqrt(o['vel']):.6f}²", u(o["vel"])],
            ["calibration", "0.01²", u(o["cal"])],
            ["redshift offset", f"{np.sqrt(o['zs']):.6f}²", u(o["zs"], 2)],
            [f"**C({one}, {one})**", "", f"**{u(F['own'])}**"],
        ],
        [4.6, 7, 4],
        pad=2.2,
    )
    b.h2(f"The cell ({one}, {two})")
    b.p(
        "The same rule holds, now with the nine cells between the two supernovae. Eight of them are zero, so only m_B with m_B is left, with the weights 1 · 1:"
    )
    b.eq(
        f"C({one}, {two}) = 0.01 · 0.01 + ( {o['slope']:.4f} · 0.00004 ) · ( {o2['slope']:.4f} · 0.00004 ) = **{u(F['off'], 2)}** · 10^{{−6}} mag²"
    )
    rho = F["off"] / np.sqrt(F["own"] * F["other_own"])
    b.table(
        [["10^{−6} mag²", one, two], [one, u(F["own"]), u(F["off"])], [two, u(F["off"]), u(F["other_own"])]], [5, 5, 5]
    )
    b.p(
        f"The correlation is {rho:.4f}. That is small for one pair, but it is there in all {F['n'] * (F['n'] - 1) // 2:,} pairs, and unlike the scatter it does not become smaller when more "
        "supernovae are added. This is why a list of errors is not enough."
    )


def new_telescope(b, D):
    F = D["filters"]
    r, w, pt, obs = F["r"], F["w"], F["point"], F["obs"]
    b.chapter("A new telescope: its own filter curves")
    b.p(
        "A new observatory has filters that no program knows. The tool reads their curves from a file (`--filters`, or the upload box in the app). Only one "
        "thing changes in the whole calculation: the transmission T in the sum of chapter @points@. Everything after the fit stays the same."
    )
    t = F["curve"]
    pick = np.linspace(0, len(t) - 1, 9).astype(int)
    b.p(f"The curve of the g filter in `demo/F_filter_curves.csv` has {len(t)} rows. Nine of them:")
    b.table(
        [["wavelength (nm)", *[f"{t[i, 0]:.0f}" for i in pick]], ["transmission T", *[f"{t[i, 1]:.3f}" for i in pick]]],
        [3, *[1.4] * 9],
        header=False,
        size=8.8,
    )
    b.h2("One brightness value")
    b.p(
        f"Supernova {F['name']} of `demo/F_new_telescope_lightcurves.csv`, filter g, day {obs.mjd:.2f}, z = {r.z:.4f}. Measured: {obs.flux:.1f} ± {obs.fluxerr:.1f}. "
        "Between the rows of the curve the tool draws straight lines. The sum over the wavelengths, in steps of 5 Å:"
    )
    slices(b, pt, r, r.x1, r.c)
    b.p(
        f"The model expects {pt['flux']:.1f}, close to the measured {obs.flux:.1f}. The height of the curve does not matter, because the reference object is seen through the same filter. Its shape and position do."
    )
    b.h2("What happens with the wrong curve")
    b.p(
        "The same light curves, once with the telescope's own curves and once with the curves of another telescope (SDSS), whose filters have the same names:"
    )
    b.table(
        [
            [F["name"], "own curves", "SDSS curves"],
            ["m_B", f"{r.mb:.4f}", f"{w.mb:.4f}"],
            ["x_1", g(r.x1), g(w.x1)],
            ["c", g(r.c), g(w.c)],
            ["distance μ", f"{F['mus'][0]:.3f}", f"{F['mus'][1]:.3f}"],
            ["own cell of Matrix 2 (10^{−6} mag²)", u(F["cells"][0]), u(F["cells"][1])],
        ],
        [6, 4.5, 4.5],
    )
    b.p(
        f"The distance changes by **{F['mus'][1] - F['mus'][0]:.2f} mag**, about {abs(F['mus'][1] - F['mus'][0]) / np.sqrt(F['cells'][0]):.0f} times its error, while the cell hardly changes. "
        "The matrix cannot warn about a wrong filter curve. The curves of the new telescope must therefore be measured before the first analysis."
    )


def direct_fit(b, D):
    F = D["direct"]
    r, P, node = F["r"], F["points"], F["node"]
    b.chapter("From the measured points straight to a distance", part="Raw light curves with the direct method")
    b.p(
        "The model MLCS2k2 was trained on supernovae whose distances are known. Its brightness depends on the distance itself, so the fit gives μ at once. "
        "There is no m_B, no Matrix 1, and no α or β. Four numbers are fitted: the date of the maximum t_0, the distance μ, the shape Δ (positive: fades fast and is faint) "
        "and the dust in the host galaxy A_V."
    )
    b.eq(
        "model brightness of point k = A · u_{k}(t_{0}, Δ, A_{V})\nA = 10^{−0.4 · μ}",
        "u_{k} is the brightness that the point would have at a distance modulus of zero",
    )
    b.p(
        "u_k is found with the same sum over the wavelengths as in chapter @points@. Only the tables are different: MLCS2k2 gives the light for each day and each Δ, and the dust "
        "A_V dims it (dust law with R_V = 1.9)."
    )
    b.p(
        f"The example is {F['one']} of `demo/A_raw_lightcurves.csv`, z = {r.z:.4f}, with {len(P)} measured points. The tool calculates everything on a grid of "
        "(t_0, Δ, A_V) and adds the results up. First, one point of the grid in full."
    )
    b.h2(f"One point of the grid: t_{{0}} = {node[0]:.2f}, Δ = {node[1]:.2f}, A_{{V}} = {node[2]:.2f}")
    b.p(
        "The error s of each point holds the measurement error and an error of the model: 5 % of the brightness, or 10 % far from the maximum (before day −7 or after day 30) "
        "and in filters outside 4000 to 7000 Å at the supernova. The two are added as squares. For the point of filter g on day 10.00:"
    )
    e = P[(P["filter"] == "sdssg") & (np.abs(P.mjd - 60010.0) < 0.01)].iloc[0]
    k5 = 0.4 * np.log(10) * e["size"]
    b.eq(
        f"s = √( {e.fluxerr:.1f}² + ( {k5:.5f} · {e.best:.1f} )² ) = {e.s:.1f}",
        f"{k5:.5f} = 0.4 · ln 10 · {e['size']:.2f}: an error of {e['size']:.2f} mag as a part of the brightness; {e.best:.1f} is the brightness of the best model",
    )
    Q = P.assign(u15=P.u * 1e-15, uf15=P.uf * 1e-15, uu30=P.uu * 1e-30)
    point_table(
        b, Q, [("flux", 0), ("s", 0), ("u15", 0), ("uf15", 2), ("uu30", 2)], ["seen f", "s", "u", "u·f/s²", "u²/s²"]
    )
    b.p(
        "u is given in units of 10^{15}, u·f/s² too, and u²/s² in units of 10^{30}. The sums of the last two columns over all points are"
    )
    b.eq(f"S_{{uf}} = Σ u · f / s² = {F['Suf'] * 1e-15:.3f}\nS_{{uu}} = Σ u² / s² = {F['Suu'] * 1e-30:.4f}")
    b.p(
        "With these two sums the best brightness A can be written down. No search is needed, because A is only a factor:"
    )
    b.eq(
        f"A = S_{{uf}} / S_{{uu}} = {F['Suf'] * 1e-15:.3f} / {F['Suu'] * 1e-30:.4f} · 10^{{−15}} = {F['A'] * 1e15:.6f} · 10^{{−15}}"
    )
    b.eq(f"μ = −2.5 · log_{{10}}( {F['A'] * 1e15:.6f} · 10^{{−15}} ) = {F['mu']:.4f}")
    b.p("The error of μ at this grid point, and how well the curve fits:")
    b.eq(
        f"σ_{{μ}} = 1.085736 / ( A · √S_{{uu}} ) = 1.085736 / ( {F['A'] * 1e15:.6f} · √{F['Suu'] * 1e-30:.4f} ) = {F['smu']:.5f}"
    )
    f2 = F["chi2"] + F["Suf"] ** 2 / F["Suu"]
    b.eq(
        f"χ² = Σ f² / s² − S_{{uf}}² / S_{{uu}} = {f2:,.2f} − {F['Suf'] ** 2 / F['Suu']:,.2f} = {F['chi2']:.2f}",
        "the same as Σ ( (f − A · u) / s )²",
    )
    b.h2("The weight of a grid point")
    b.p(
        "A grid point counts more when its curve fits better. A second factor says what is known about dust: a little is common, a lot is rare."
    )
    b.eq(
        "w = e^{−χ²/2} · σ_{μ} · e^{−A_{V} / 0.33}",
        "A_{V} is never negative; the points at the edge of the grid count half",
    )
    b.p("Then all weights are divided by their sum, so that they add up to 1. Some grid points:")
    b.table(
        [
            ["Δ", "A_V", "μ", "σ_{μ}", "χ²", "weight"],
            *[
                [g(x[1], 4), f"{x[2]:.4f}", f"{x[3]:.4f}", f"{x[4]:.5f}", f"{x[5]:.2f}", f"{x[6]:.6f}"]
                for x in F["sample"]
            ],
        ],
        [2.4, 2.4, 2.8, 2.8, 2.4, 2.8],
    )
    b.fig(
        dust_and_shape(F),
        13.5,
        "The weights of all grid points, added up for each value of Δ (left) and of the dust (right).",
    )
    b.h2("The result: a sum over the grid")
    b.eq(
        "μ = Σ w · μ_{w}\nvariance = Σ w · ( μ_{w} − μ )² + Σ w · σ_{μ}²",
        "the same for Δ and A_{V}, without the last term",
    )
    m, C, T = F["mean"], F["P"], F["tool"]
    b.table(
        [
            ["", f"by hand, {F['grid']:,} grid points", "the tool"],
            ["distance μ", f"{m[0]:.4f}", f"{r.mu:.4f}"],
            ["shape Δ", f"{m[1]:.4f}", f"{r.mlcs_delta:.4f}"],
            ["dust A_V", f"{m[2]:.4f}", f"{r.mlcs_av:.4f}"],
            ["variance of μ", f"{F['spread']:.6f} + {F['inside']:.6f} = {C[0, 0]:.6f}", f"{T[0, 0]:.6f}"],
            ["error of μ", f"{np.sqrt(C[0, 0]):.4f}", f"{r.mu_err:.4f}"],
            ["covariance of μ and Δ", g(C[0, 1], 6), g(T[0, 1], 6)],
            ["covariance of μ and A_V", g(C[0, 2], 6), g(T[0, 2], 6)],
        ],
        [4.6, 6.4, 4],
    )
    b.p(
        "By hand, the brightness of the model was taken straight from sncosmo at every grid point. The tool uses prepared tables and its own grid, which is why the "
        "last digits differ. There are no random numbers: the same light curve always gives the same distance."
    )


def direct_matrix(b, D):
    F = D["direct"]
    r, o, o2, one, two = F["r"], F["o"], F["o2"], F["one"], F["two"]
    b.chapter("Matrix 2 from direct distances")
    b.p(
        "The fit gives the error that comes from the measured points. The errors that the light curve does not show are the same as in chapter @m1@ and are added now."
    )
    b.h2(f"The cell ({one}, {one})")
    b.table(
        [
            ["Cause", "Calculation", "10^{−6} mag²"],
            ["fit of the light curve", f"{r.mu_err:.6f}²", u(o["fit"])],
            ["scatter", "0.1²", u(o["int"])],
            ["lensing", f"(0.055 · {r.z:.5f})²", u(o["lens"])],
            [
                "own motion, 250 km/s",
                f"({o['slope']:.4f} · {1 + r.z:.5f} · 250 / 299,792)² = {np.sqrt(o['vel']):.6f}²",
                u(o["vel"]),
            ],
            ["calibration", "0.01²", u(o["cal"])],
            ["redshift offset", f"({o['slope']:.4f} · 0.00004)²", u(o["zs"], 2)],
            [f"**C({one}, {one})**", "", f"**{u(F['own'])}**"],
        ],
        [4.6, 8, 3.4],
    )
    b.eq(
        f"error of the distance = √{F['own']:.6f} = {np.sqrt(F['own']):.4f} mag",
        f"μ({one}) = {r.mu:.3f} ± {np.sqrt(F['own']):.3f}",
    )
    b.h2(f"The cell ({one}, {two})")
    b.eq(
        f"0.01 · 0.01 + ( {o['slope']:.4f} · 0.00004 ) · ( {o2['slope']:.4f} · 0.00004 ) = {u(F['pair'], 2)} · 10^{{−6}} mag²"
    )
    b.table(
        [["10^{−6} mag²", one, two], [one, u(F["own"]), u(F["pair"])], [two, u(F["pair"]), u(F["other_own"])]],
        [5, 5, 5],
    )
    b.h2("Dust of our own galaxy")
    b.p(
        "The maps of the dust in our own galaxy may be wrong by 5 %. SALT and the direct method react differently to that. For the direct method the tool repeats the sum of chapter @direct@ with a "
        "little more dust, E(B−V) + 0.02, and sees how far μ moves. This gives the slope dμ/dE(B−V). The shared error of a supernova is then"
    )
    b.eq(
        "s = 0.05 · E(B−V) · dμ/dE(B−V)",
        "and s_{i} · s_{j} is added to the cell; it is zero here, because the demo has no such dust",
    )
    b.box(
        "warn",
        [
            "Direct distances have their own zero point: only their differences count. They cannot be mixed with SALT distances or joined to a published sample.",
            "The model was trained on nearby supernovae. Beyond z = 0.15 its distances drift, and the tool says so in the report.",
        ],
    )


def salt_table(b, D):
    F = D["four"]
    s4, C, raw = F["S"], F["C"], F["raw"]
    nm = F["names"]
    b.chapter("A table with m_{B}, x_{1} and c: four real supernovae", part="Starting from a table")
    b.p(
        "Pantheon+ publishes the results of its light-curve fits. These are four of its supernovae. Four are enough to show a complete matrix."
    )
    hd = ["", *[f"{n} ({SURVEY[s['survey']]})" for n, s in zip(nm, s4, strict=True)]]
    row = lambda lab, key, n: [lab, *[g(s[key], n) for s in s4]]
    b.table(
        [
            hd,
            row("redshift z", "z", 5),
            row("m_B", "mb", 4),
            row("x_1", "x1", 4),
            row("c", "c", 4),
            row("error of m_B", "smb", 5),
            row("error of x_1", "sx1", 5),
            row("error of c", "sc", 5),
            ["cov(x_1, c)", *[sci(s["cxc"], 2) for s in s4]],
            ["x_0", *[sci(x, 4) for x in raw.x0]],
            ["cov(x_1, x_0)", *[sci(x, 2) for x in raw.COV_x1_x0]],
            ["cov(c, x_0)", *[sci(x, 2) for x in raw.COV_c_x0]],
            row("redshift error", "zerr", 5),
            row("bias correction", "bias", 4),
            row("its error", "sbias", 4),
            row("dust E(B−V)", "ebv", 4),
            row("host mass (log)", "mass", 3),
        ],
        [3.2, 3.1, 3.1, 3.1, 3.1],
        size=8.6,
        pad=1.6,
    )
    s = s4[2]
    b.p(
        f"The file gives the covariances with x_0. As in chapter @m1@ they are turned into covariances with m_B. For {s['name']}: "
        f"−1.085736 / {raw.x0[2]:.6e} = {g(s['k'], 1)}, so cov(m_B, x_1) = {g(s['cmx'], 7)} and cov(m_B, c) = {g(s['cmc'], 7)}.".replace(
            "e-04", " · 10^{−4}"
        ).replace("e-4", " · 10^{−4}")
    )
    b.h2("The distances")
    b.p(
        "With four supernovae α and β cannot be fitted (20 are needed). The published values α = 0.148 and β = 3.112 are used. Pantheon+ also gives a correction for faint supernovae that were missed; it is subtracted:"
    )
    b.eq("μ = m_{B} + 19.253 + 0.148 · x_{1} − 3.112 · c − correction")
    b.table(
        [
            ["", "Calculation", "μ"],
            *[
                [
                    x["name"],
                    f"{x['mb']:.4f} + 19.253 + 0.148 · ({g(x['x1'])}) − 3.112 · ({g(x['c'])}) − {br(x['bias'])}",
                    f"{x['mu']:.4f}",
                ]
                for x in s4
            ],
        ],
        [2.4, 10.6, 2.4],
        size=9,
    )

    b.h2("The errors of each supernova alone")
    lab = ["m_B: σ²", "x_1: α² σ²", "c: β² σ²", "m_B with x_1: 2α cov", "m_B with c: −2β cov", "x_1 with c: −2αβ cov"]
    rows = [["10^{−6} mag²", *nm], *[[lab[k], *[u(x["lc"][k]) for x in s4]] for k in range(6)]]
    rows += [
        ["scatter: 0.1²", *[u(x["int"]) for x in s4]],
        ["lensing: (0.055 z)²", *[u(x["lens"]) for x in s4]],
        ["redshift: (slope · error)²", *[u(x["red"]) for x in s4]],
        ["error of the correction: σ²", *[u(x["sb"]) for x in s4]],
        ["**Sum of the own errors**", *[f"**{u(x['stat'])}**" for x in s4]],
    ]
    b.table(rows, [4.4, 2.8, 2.8, 2.8, 2.8], size=8.8, pad=2)
    b.p(
        "There is no separate line for the motion of the galaxies, because the redshift errors of Pantheon+ already contain it (chapter @own@). The slopes are "
        + ", ".join(f"{x['slope']:.3f}" for x in s4)
        + "."
    )
    b.h2("The errors that supernovae share")
    b.p("For each cause: by how much does the distance move when the cause is off by one error?")
    keys = (
        ("cal", "calibration, one for each survey", "0.01"),
        ("zshift", "offset of all redshifts", "slope · 0.00004"),
        ("dust", "dust maps wrong by 5 %", "0.05 · E(B−V) · (4.1 − β)"),
        ("bias", "correction wrong by 10 %", "0.1 · correction"),
        ("host", "step with the host mass, 0.01", "+0.005 above mass 10, −0.005 below"),
    )
    b.table(
        [["Cause", "Shift (mag)", *nm], *[[t, f, *[g(x["shift"][k], 6) for x in s4]] for k, t, f in keys]],
        [4, 4.2, 1.9, 1.9, 1.9, 1.9],
        size=8.6,
    )
    p = s4[1]
    sh, own = cc.shared(p, s), cc.shared(s, s)
    b.h2(f"The cell ({s['name']}, {s['name']})")
    b.eq(
        f"own errors {u(s['stat'])} + "
        + " + ".join(u(v) for v in own.values())
        + f" = **{u(C[2, 2])}** · 10^{{−6}} mag²",
        "the five shared shifts of the table above, each squared",
    )
    b.eq(f"error of the distance = √{C[2, 2]:.6f} = {np.sqrt(C[2, 2]):.4f} mag")
    b.h2(f"The cell ({p['name']}, {s['name']})")
    b.p(
        "Both were observed by SDSS, so they share the calibration too. Each shift of one is multiplied by the shift of the other:"
    )
    b.table(
        [
            ["Cause", "Calculation", "10^{−6} mag²"],
            *[[t, f"({g(p['shift'][k], 6)}) · ({g(s['shift'][k], 6)})", u(sh[k], 2)] for k, t, _ in keys],
            [f"**C({p['name']}, {s['name']})**", "", f"**{u(C[1, 2], 2)}**"],
        ],
        [5.6, 6.4, 3.4],
        pad=2.2,
    )
    b.p(
        "A cell can be negative. The two supernovae have hosts on different sides of the mass step, so an error of the step moves them in opposite directions."
    )
    b.h2("The complete matrix")
    b.fig(
        heat(C, nm, "cell_four"),
        11.5,
        "All 16 cells in units of 10^{−6} mag². Purple: diagonal. Orange: shared errors. The table is the same above and below the diagonal.",
    )


def distance_table(b, D):
    F, M = D["dist"], D["mixed"]
    a, c = F["a"], F["b"]
    b.chapter("A table with distances")
    b.p(
        "The simplest input: a name, a redshift, a distance and its error. The demo file `C_distances_no_header.txt` has not even column names. Its first lines:"
    )
    b.table([["name", "z", "μ", "error"], *[x[:4] for x in F["first"]]], [4, 4, 4, 4], size=9)
    b.p(
        "The tool recognises the columns from the values. The quoted error counts as the complete own error, so nothing is added to it. Only the shared errors are missing in such a table:"
    )
    b.eq(
        f"C({a['name']}, {a['name']}) = {a['err']:.6f}² + 0.01² + ( {a['slope']:.4f} · 0.00004 )² = **{u(F['own'])}** · 10^{{−6}} mag²"
    )
    b.eq(
        f"C({a['name']}, {c['name']}) = 0.01 · 0.01 + ( {a['slope']:.4f} · 0.00004 ) · ( {c['slope']:.4f} · 0.00004 ) = **{u(F['pair'], 2)}** · 10^{{−6}} mag²"
    )
    b.p(
        "The file names no survey, so one common calibration error is assumed for all. If the quoted errors are only measurement errors, the setting `level_c_err_is_total: false` adds scatter, lensing and motion as in chapter @direct2@."
    )
    b.h2("Distances with their own matrix")
    G = F["given"]
    b.p(
        "Published distances often come with a matrix. If its size fits the table, the tool uses it as it is: every cell of the result is the cell of the file. Nothing is added, because a published matrix is complete."
    )
    b.table(
        [["given matrix", "1", "2", "3"], *[[str(i + 1), *[f"{v:.4f}" for v in G[i]]] for i in range(3)]],
        [4, 3.6, 3.6, 3.6],
        size=9,
    )
    b.p(
        "If the matrix holds only one additional error, say so (`--supplied-matrix systematic`). Then it is added to the calculated cells. For the first two supernovae of the file:"
    )
    b.eq(f"C(1, 2) = calculated {F['pair0']:.8f} + given {G[0, 1]:.4f} = {F['added']:.8f} mag²")
    b.h2("Parameters and distances in one run")
    s = M["s"]
    b.p(
        f"Some supernovae may come with m_B, x_1, c and others with finished distances. The tool then turns the first kind into distances and keeps all their errors. "
        f"For {s['name']} from chapter @table@ the distance is again {s['mu']:.4f}, and its own error is"
    )
    b.eq(
        f"√( {u(s['stat'])} · 10^{{−6}} ) = {np.sqrt(s['stat']):.6f} mag",
        "the sum of the own errors in chapter @table@; the shared errors are added afterwards",
    )
    b.p(
        f"Its diagonal cell is therefore the same as before, {u(D['four']['C'][2, 2])} · 10^{{−6}} mag². In a mixed run α and β are always the ones from the settings."
    )


def own_errors(b, D):
    F, S6, T = D["four"], D["scatter"], D["twice"]
    V, s = F["V"], F["S"][2]
    base = V["base"]
    b.chapter("The supernova's own errors: every option", part="Every option that changes a cell")
    b.p(
        f"From here on we always look at the same two cells of chapter @table@: the diagonal cell of {s['name']}, **{u(base['own'])}**, and its cell with 6057, **{u(base['pair'])}** "
        "(in 10^{−6} mag²). Each option changes one thing."
    )
    b.h2("Scatter: a value for each survey")
    b.p('`sigma_int: {default: 0.1, "1": 0.08}` gives the survey 1 (SDSS) a scatter of 0.08 mag instead of 0.10:')
    b.eq(
        f"{u(base['own'])} − 0.1² + 0.08² = {u(base['own'])} − 10,000 + 6,400 = **{u(V['sigma_int per survey']['own'])}**",
        "the cell between two supernovae does not change",
    )
    b.h2("Scatter: fitted")
    b.p(
        "`sigma_int: fit` lets the data decide. The scatter σ_int of a survey is the value for which the distances scatter exactly as much as their errors say: "
        "the sum of (residual / error)² equals the number of supernovae minus the numbers fitted. Six supernovae of SDSS as an example:"
    )
    b.table(
        [
            ["Supernova", "z", "residual r", "r²", "other variance v", f"r² / (v + {S6['best']:.4f}²)"],
            *[
                [x["name"], f"{x['z']:.4f}", g(r), f"{r * r:.6f}", f"{v:.6f}", f"{r * r / (v + S6['best'] ** 2):.4f}"]
                for x, r, v in zip(S6["S"], S6["r"], S6["fixed"], strict=True)
            ],
            ["**Sum**", "", "", "", "", f"**{S6['total']:.4f}**"],
        ],
        [2.6, 2, 2.6, 2.6, 3, 3.4],
        size=9,
    )
    b.p(
        "The residual is the distance minus the expected distance, minus the common shift of the six. v holds all other terms of the diagonal cell. One number was fitted (the shift), so the sum must be 6 − 1 = 5. "
        "The sum for other values of the scatter:"
    )
    b.table(
        [["σ_int", *[f"{x:.2f}" for x, _ in S6["trial"]]], ["sum", *[f"{y:.2f}" for _, y in S6["trial"]]]],
        [2.4, *[2.4] * 5],
        header=False,
    )
    b.p(
        f"The sum is 5 for **σ_int = {S6['best']:.4f} mag**. The tool finds {S6['tool']:.4f}; it stops when a step is smaller than 0.001. When α and β are fitted too, both fits are repeated in turn until neither changes."
    )
    b.h2("Motion of the galaxies and errors of the redshift")
    b.p(
        "Galaxies move with about 250 km/s in random directions. This changes the redshift, and through the slope the distance. A redshift also has its own measurement error. Three cases:"
    )
    b.table(
        [
            ["Case", "What the tool does", f"{s['name']} (10^{{−6}} mag²)"],
            ["No redshift errors in the table", "motion only: (slope · (1 + z) · 250 / 299,792)²", u(s["vel"])],
            ["Redshift errors without the motion", "both terms", f"{u(s['vel'])} + {u(s['red'])}"],
            ["Redshift errors that contain the motion", "the redshift error only", u(s["red"])],
        ],
        [5.4, 6.8, 3.6],
    )
    b.p(
        f"The tool decides by itself: a typical redshift error above 100 km/s must contain the motion. In Pantheon+ it is {s['zerr']:.5f} · 299,792 = {s['zerr'] * cc.CK:.0f} km/s. "
        f"Forced to add both (`zerr_includes_vpec: false`), the cell would be {u(base['own'])} + {u(s['vel'])} = {u(V['velocity on its own']['own'])}. A column with the velocity error of each supernova is used when it exists."
    )
    b.h2("The survey's own error model")
    lc = sum(s["lc"])
    sh = sum(cc.shared(s, s).values())
    b.p(
        "Pantheon+ and DES publish two numbers for each supernova, from simulations of their survey: a factor for the light-curve error and a variance to add. With `use_survey_error_model: true` "
        "they replace scatter, lensing and the error of the correction:"
    )
    b.eq(
        f"{s['scale']:.3f} · {u(lc)} + {u(s['add'])} + {u(s['red'])} + {u(sh)} = **{u(V['survey error model']['own'])}**",
        "factor · light curve + added variance + redshift + shared errors",
    )
    b.h2("A minimum error")
    b.eq(f"`floor: 0.02` adds 0.02² to every diagonal cell: {u(base['own'])} + 400 = **{u(V['error floor']['own'])}**")
    p, q, t = T["p"], T["q"], T["terms"]
    b.h2("One supernova observed twice")
    b.p(
        f"The supernova 2005hc was observed by two surveys, {SURVEY[p['survey']]} and {SURVEY[q['survey']]}. Both measurements stay in the table. But they are measurements of the same explosion, in the same galaxy: "
        "its scatter, its lensing and its motion are the same in both. So for this pair they are shared errors. The tool finds such pairs by name or by position on the sky. Two supernovae in one galaxy peak on different days, so it does not mix them up:"
    )
    b.table(
        [
            ["Shared by the two measurements", "Calculation", "10^{−6} mag²"],
            ["scatter", "0.1 · 0.1", u(t["int"])],
            ["lensing", f"(0.055 · {p['z']:.5f})²", u(t["lens"], 2)],
            ["motion", f"{T['vel'][0]:.6f} · {T['vel'][1]:.6f}", u(t["vel"])],
            ["calibration", "different surveys", "0"],
            ["redshift offset", f"({p['slope']:.4f} · 0.00004)²", u(t["zshift"], 2)],
            [
                "dust, correction, host mass",
                f"{u(t['dust'], 2)} + {u(t['bias'], 2)} + {u(t['host'], 2)}",
                u(t["dust"] + t["bias"] + t["host"], 2),
            ],
            ["**Cell between the two**", "", f"**{u(sum(t.values()))}**"],
        ],
        [5.6, 6.6, 3.4],
        pad=2.2,
    )
    vel = np.sqrt(p["vel"])
    b.p(
        f"The motion alone would be {p['slope']:.4f} · {1 + p['z']:.5f} · 250 / 299,792 = {vel:.6f} mag. The redshift error, which contains it, is only {np.sqrt(p['red']):.6f} mag. A part cannot be larger than the whole, "
        f"so the smaller number is used. The diagonal cells are {u(T['C'][0, 0])} and {u(T['C'][1, 1])}: the two measurements are correlated by {T['C'][0, 1] / np.sqrt(T['C'][0, 0] * T['C'][1, 1]):.2f}."
    )
    f, e = T["f"], (0.12, 0.09)
    b.p(
        f"For a table of distances the tool does not know how much of a quoted error is shared. It never assumes more than 90 % of the variance. Example at z = 0.03 with the errors 0.12 and 0.09: the shared part would be "
        f"{T['have']:.6f} mag², but 90 % of the variances are {0.9 * e[0] ** 2:.6f} and {0.9 * e[1] ** 2:.6f}. The shared errors are reduced to these limits, and the cell becomes "
        f"√({0.9 * e[0] ** 2:.6f} · {0.9 * e[1] ** 2:.6f}) = {T['limited']:.6f} mag²."
        if f[0] < 1 and f[1] < 1
        else f"For a table of distances the tool does not know how much of a quoted error is shared. It never assumes more than 90 % of the variance. Example at z = 0.03 with the errors 0.12 and 0.09: the shared part would be {T['have']:.6f} mag², but 90 % of 0.09² are only {0.9 * e[1] ** 2:.6f}. The cell becomes {T['limited']:.6f} mag²."
    )


def shared_errors(b, D):
    F = D["four"]
    V, p, s = F["V"], F["S"][1], F["S"][2]
    base = V["base"]
    b.chapter("Shared errors: every type")
    b.p(
        "A shared error is described by one number for each supernova: its shift when the cause is off by one error. The change of a cell is always shift times shift. The base cells are again "
        f"{u(base['own'])} and {u(base['pair'])}. A type whose column is missing in the table is left out, and the report says so."
    )
    row = lambda name, how, key: [name, how, u(V[key]["own"]), u(V[key]["pair"])]
    b.h2("Calibration")
    kc = 0.01 * (1 - cc.BETA * 0.2)
    b.table(
        [
            ["Option", "Calculation", "diagonal", "pair"],
            [
                "0.01 mag for each survey (base)",
                "0.01 · 0.01 for pairs of the same survey",
                u(base["own"]),
                u(base["pair"]),
            ],
            row("another value for SDSS: 0.005", "−0.01² + 0.005² = −75", "calibration per survey"),
            row(
                "it also changes the colour, 0.2 mag per mag",
                f"shift = 0.01 · (1 − 3.112 · 0.2) = {kc:.6f};  {kc:.6f}² − 0.01²",
                "calibration with colour",
            ),
        ],
        [4.6, 6.6, 2.2, 2.2],
    )
    b.p("`per_survey: false` makes one common calibration error for all supernovae. Then 0.01 · 0.01 is in every cell.")
    b.h2("Redshift offset, dust and correction")
    b.p(
        "These three are in the base cells. The shifts were calculated in chapter @table@: slope · 0.00004, then 0.05 · E(B−V) · (4.1 − β), then 0.1 · correction."
    )
    b.p(
        "Why 4.1 − β? If the dust map gives too little dust, the supernova looks fainter by 4.1 · ΔE and redder by ΔE. The colour correction then takes β · ΔE away again."
    )
    b.h2("Step with the mass of the host galaxy")
    b.p(
        "Supernovae in heavy galaxies are slightly brighter. With `gamma` larger than zero the tool corrects the distances by +γ/2 above the mass 10 and −γ/2 below. This moves the distance, not the cell: "
        f"with γ = 0.05 the distance of {s['name']} becomes {s['mu']:.4f} + 0.025 = {F['mu_host'][2]:.4f}. Two things about the step can be uncertain:"
    )
    mv = F["moved"]
    b.table(
        [
            ["Uncertain", "Shift", "diagonal", "pair"],
            ["size of the step (base)", "0.01 · (+½ or −½)", u(base["own"]), u(base["pair"])],
            row(
                "position of the step, 10.0 → 10.7",
                f"{s['name']} has the mass {s['mass']:.2f} and changes sides: {g(mv[2], 2)}; 6057 has {p['mass']:.2f} and stays: 0",
                "position of the host step",
            ),
        ],
        [4.2, 7, 2.2, 2.2],
    )
    b.h2("The true brightness M")
    b.eq(
        f"an error of 0.02 mag moves all distances together: every cell of the matrix gets + 0.02² = + 400:  {u(V['absolute brightness']['own'])} and {u(V['absolute brightness']['pair'])}"
    )
    b.h2("Shifts that you supply as a column")
    x = F["column"]
    b.p(
        f"If somebody worked out how a cause moves each supernova, a column with these numbers is enough (`type: column`). With {g(x[1], 3)} for 6057 and {g(x[2], 3)} for {s['name']}:"
    )
    b.eq(
        f"diagonal: {u(base['own'])} + ({g(x[2], 3)})² = {u(V['column of shifts']['own'])}\npair: {u(base['pair'])} + {g(x[1], 3)} · ({g(x[2], 3)}) = {u(V['column of shifts']['pair'])}",
        "a column with the shifted distances works as well; the tool takes the difference",
    )


def from_outside(b, D):
    F = D["four"]
    V, s = F["V"], F["S"][2]
    base, G = V["base"], F["given"]
    names = ("6057", s["name"])
    b.chapter("Matrices and derivatives from outside")
    b.p(
        "Large surveys publish their systematic errors in different forms. The tool reads all of them. The examples use small made-up numbers and the same two cells."
    )
    b.h2("A finished matrix (`type: matrix`)")
    b.eq(
        f"diagonal: {u(base['own'])} + 1.5² · {u(G[2, 2], 0)} = {u(V['matrix from a file']['own'])}\npair: {u(base['pair'])} + 1.5² · {u(G[1, 2], 0)} = {u(V['matrix from a file']['pair'])}",
        "1.5 is a scale that can be set for every shared error; it enters squared",
    )
    b.p(
        f"The same matrix given next to the table (`--supplied-matrix systematic`) is added without a scale: {u(V['supplied systematic matrix']['own'])} and {u(V['supplied systematic matrix']['pair'])}."
    )
    b.h2("Derivatives of m_{B}, x_{1} and c (`type: eta_derivatives`, as in Union3)")
    b.p(
        "Here the file says how each cause moves the three light-curve numbers. The weights (1, α, −β) turn them into a shift of the distance:"
    )
    E, dm = F["deriv"], F["deriv_mu"]
    rows = [["Supernova", "Cause", "Δm_B", "Δx_1", "Δc", "Δμ = Δm_B + 0.148 · Δx_1 − 3.112 · Δc"]]
    for i, n in ((1, names[0]), (2, names[1])):
        for k in range(2):
            rows.append([n, str(k + 1), g(E[i, 0, k], 3), g(E[i, 1, k], 3), g(E[i, 2, k], 3), g(dm[i, k], 6)])
    b.table(rows, [2.4, 1.6, 2, 2, 2, 6])
    b.eq(f"diagonal: {u(base['own'])} + ({g(dm[2, 0], 6)})² + ({g(dm[2, 1], 6)})² = {u(V['derivatives']['own'])}")
    b.eq(
        f"pair: {u(base['pair'])} + ({g(dm[1, 0], 6)}) · ({g(dm[2, 0], 6)}) + ({g(dm[1, 1], 6)}) · ({g(dm[2, 1], 6)}) = {u(V['derivatives']['pair'])}"
    )
    b.p(
        "Union3 has 517 causes for each of its 2087 supernovae. The sum then has 517 terms in every cell; the rule is the same."
    )
    b.h2("Six matrices (`type: alpha_beta_blocks`, as in JLA)")
    b.p(
        "JLA publishes the shared errors as six matrices, so that they can be used with any α and β. The two causes above, written in this way, give for the pair:"
    )
    B, w = F["blocks"], F["block_weights"]
    lab = dict(v0="V_{0}", va="V_{a}", vb="V_{b}", v0a="V_{0a}", v0b="V_{0b}", vab="V_{ab}")
    wt = dict(v0="1", va="α²", vb="β²", v0a="2α", v0b="−2β", vab="−2αβ")
    rows = [["Matrix", "Its cell (10^{−6})", "Weight", "Product"]]
    rows += [[lab[k], g(B[k][1, 2] * 1e6, 2), f"{wt[k]} = {g(w[k], 6)}", g(w[k] * B[k][1, 2] * 1e6, 3)] for k in lab]
    tot = sum(w[k] * B[k][1, 2] for k in lab)
    rows.append(["**Sum**", "", "", f"**{g(tot * 1e6, 3)}**"])
    b.table(rows, [3, 4, 5, 3.4], pad=2.2)
    b.p(f"{u(base['pair'], 2)} + {u(tot, 2)} = {u(V['six blocks']['pair'], 2)}: the same cell as with the derivatives.")
    b.h2("One matrix for all m_{B}, x_{1} and c (3N × 3N, as in JLA)")
    C9, v = F["nine"][(1, 2)], [1, cc.ALPHA, -cc.BETA]
    big = F["big"][3:6, 6:9]
    b.p(
        f"A matrix with 3 · 4 = 12 rows next to a table of 4 supernovae is recognised as the errors of all light-curve numbers. It takes the place of the light-curve errors in the table. For the pair {names[0]} and {names[1]} the nine cells between them "
        "are each multiplied by the two weights:"
    )
    lab3 = ["m_B", "x_1", "c"]
    b.table(
        [
            ["10^{−6}", *[f"{lab3[j]}: weight {g(v[j], 3) if j else 1}" for j in range(3)]],
            *[
                [
                    f"{lab3[i]}: weight {g(v[i], 3) if i else 1}",
                    *[f"{g(big[i, j] * 1e6, 1)} → **{g(C9[i, j] * 1e6, 2)}**" for j in range(3)],
                ]
                for i in range(3)
            ],
        ],
        [3.6, 4, 4, 4],
    )
    b.eq(f"pair: {u(base['pair'], 2)} + {u(C9.sum(), 2)} = {u(V['3N x 3N matrix']['pair'], 2)}")
    own = F["nine"][(2, 2)].sum()
    b.eq(
        f"diagonal: {u(base['own'])} − {u(sum(s['lc']))} + {u(own)} = {u(V['3N x 3N matrix']['own'])}",
        "the light-curve term of the table is replaced by the nine products of the matrix",
    )


def published(b, D):
    F = D["four"]
    V, p, s = F["V"], F["S"][1], F["S"][2]
    base, k = V["base"], V["published alpha, beta"]
    b.chapter("α and β from a paper, with their errors")
    b.p(
        "Published values are used when there are fewer than 20 supernovae, or when you ask for it. If the paper gives errors, enter them too (`--alpha-beta 0.148 3.112 --alpha-beta-err 0.004 0.04`). "
        "A wrong α moves every supernova by x_1 times the error, a wrong β by −c times the error. So this is a shared error:"
    )
    sa, sb = 0.004, 0.04
    b.table(
        [
            ["Supernova", "shift from α: x_1 · 0.004", "shift from β: −c · 0.04"],
            *[
                [
                    x["name"],
                    f"{g(x['x1'])} · 0.004 = {g(x['x1'] * sa, 6)}",
                    f"−({g(x['c'])}) · 0.04 = {g(-x['c'] * sb, 6)}",
                ]
                for x in (p, s)
            ],
        ],
        [3, 6.2, 6.2],
    )
    b.eq(
        f"diagonal: {u(base['own'])} + ({g(s['x1'] * sa, 6)})² + ({g(-s['c'] * sb, 6)})² = **{u(k['own'])}** · 10^{{−6}} mag²"
    )
    b.eq(
        f"pair: {u(base['pair'])} + ({g(p['x1'] * sa, 6)}) · ({g(s['x1'] * sa, 6)}) + ({g(-p['c'] * sb, 6)}) · ({g(-s['c'] * sb, 6)}) = **{u(k['pair'])}** · 10^{{−6}} mag²"
    )
    b.p(
        "One of the two is red (c > 0) and the other blue (c < 0). A wrong β moves them in opposite directions, so their cell becomes smaller."
    )
    b.box(
        "key",
        [
            "Fitted to these supernovae: no extra term (chapter @ab@). From a paper: extra terms as above. The tool chooses the right one by itself and writes it in the report."
        ],
        "which rule applies?",
    )


def merging(b, D):
    M, F = D["merge"], D["four"]
    B, X, s = M["B"], M["X"], F["S"][2]
    b.chapter("Joining a published sample", part="After the cells")
    b.p(
        "New supernovae become most useful together with a published sample. The published matrix stays as it is, the new matrix too. What is missing are the cells between an old and a new supernova. "
        "The example joins the four supernovae of chapter @table@ to three others with their published cells:"
    )
    b.table(
        [
            ["Published", "survey", "z", *M["names"]],
            *[
                [n, SURVEY.get(x["survey"], x["survey"]), f"{x['z']:.4f}", *[u(v) for v in M["base_cov"][i]]]
                for i, (n, x) in enumerate(zip(M["names"], B, strict=True))
            ],
        ],
        [3, 2.4, 2, 2.8, 2.8, 2.8],
    )
    b.h2(f"The cell ({M['names'][1]}, {s['name']})")
    b.p(
        "Between the samples there are only shared errors. Each cause must act on both. Both supernovae were observed by SDSS, so they even share the calibration:"
    )
    p, t = B[1], M["terms"]
    lab = dict(
        cal="calibration",
        zshift="redshift offset",
        dust="dust maps",
        bias="correction for missed supernovae",
        host="host-mass step",
    )
    b.table(
        [
            ["Cause", "Calculation", "10^{−6} mag²"],
            *[[lab[k], f"({g(p['shift'][k], 6)}) · ({g(s['shift'][k], 6)})", u(t[k], 2)] for k in lab],
            [f"**Cell ({M['names'][1]}, {s['name']})**", "", f"**{u(sum(t.values()), 2)}**"],
        ],
        [6, 6.2, 3.4],
        pad=2.2,
    )
    b.p("All cells between the two samples:")
    b.table(
        [["10^{−6} mag²", *F["names"]], *[[n, *[u(v) for v in X[i]]] for i, n in enumerate(M["names"])]],
        [3.4, 3, 3, 3, 3],
    )
    b.p(
        "The joined matrix has 3 + 4 = 7 rows: the published block, the new block, and these cells beside them, above and below the diagonal. Both samples must use the same α and β, so the values of the settings are kept."
    )


def checks(b, D):
    K, F = D["checks"], D["four"]
    C, L, n, nm = F["C"], K["L"], 4, F["names"]
    b.chapter("Is it a possible covariance matrix?")
    b.p(
        "Not every table of numbers can be a covariance matrix. The tool checks each result. Here are the checks for the four supernovae of chapter @table@:"
    )
    b.table(
        [
            ["Check", "Meaning", "Result"],
            ["complete", "no empty or infinite cell", "passed"],
            ["symmetric", "C_ij = C_ji", "passed"],
            ["diagonal positive", "no variance is zero or negative", f"smallest: {u(np.diag(C).min())}"],
            [
                "correlations",
                "C_ij / √(C_ii · C_jj) between −1 and 1",
                f"largest: {np.max(np.abs(K['corr'] - np.eye(4))):.4f}",
            ],
            [
                "eigenvalues",
                "all positive: no combination of distances has a negative variance",
                ", ".join(u(v, 0) for v in K["eig"]),
            ],
            ["Cholesky", "the matrix has a square root L with L · Lᵀ = C".replace("ᵀ", "^{T}"), "found"],
        ],
        [3.2, 8.2, 4.2],
    )
    b.h2("The square root of the matrix, step by step")
    b.p("L has numbers only on and below the diagonal. They follow one after the other. In units of 0.001 mag:")
    c, m = C * 1e6, L * 1e3
    b.eq(f"L_{{11}} = √{c[0, 0]:,.1f} = {m[0, 0]:.3f}\nL_{{21}} = {c[1, 0]:.2f} / {m[0, 0]:.3f} = {m[1, 0]:.4f}")
    b.eq(f"L_{{22}} = √( {c[1, 1]:,.1f} − {m[1, 0]:.4f}² ) = {m[1, 1]:.3f}")
    b.eq(
        f"L_{{32}} = ( {c[2, 1]:.2f} − ({g(m[2, 0])}) · {m[1, 0]:.4f} ) / {m[1, 1]:.3f} = {m[2, 1]:.4f}",
        "each new number uses only numbers that are already known",
    )
    b.table(
        [["L (0.001 mag)", *nm], *[[nm[i], *[g(m[i, j], 4) if j <= i else "0" for j in range(n)]] for i in range(n)]],
        [3.4, 3, 3, 3, 3],
    )
    b.p(
        f"A negative number under a square root would mean: no covariance matrix. From L also follows ln det C = 2 · Σ ln L_ii = {g(K['det'])}."
    )
    b.h2("Do the distances fit to their errors? χ² by hand")
    b.p(
        "The distances should scatter around the expected curve about as much as the matrix says. The four residuals, distance minus expected distance minus a common shift:"
    )
    b.table(
        [
            ["", "μ", "expected", "difference", "residual r"],
            *[
                [nm[i], f"{x['mu']:.4f}", f"{cc.mu_model(x['z'], x['zhel']):.4f}", g(K["d"][i]), g(K["r"][i])]
                for i, x in enumerate(F["S"])
            ],
        ],
        [3, 3, 3, 3, 3],
    )
    b.p(
        f"The common shift is {g(K['shift'])}, the mean weighted with the matrix. Instead of inverting C, the tool solves L\u00a0·\u00a0y\u00a0=\u00a0r from top to bottom:"
    )
    y, r = K["y"], K["r"]
    b.eq(
        f"y_{{1}} = {br(r[0])} / {L[0, 0]:.6f} = {g(y[0])}\ny_{{2}} = ( {br(r[1])} − ({g(L[1, 0], 6)}) · ({g(y[0])}) ) / {L[1, 1]:.6f} = {g(y[1])}"
    )
    b.p(f"and in the same way y_{{3}} = {g(y[2])} and y_{{4}} = {g(y[3])}. Then".replace("y_{3}", "y_{3}"))
    b.eq(
        f"χ² = y_{{1}}² + y_{{2}}² + y_{{3}}² + y_{{4}}² = {y[0] ** 2:.4f} + {y[1] ** 2:.4f} + {y[2] ** 2:.4f} + {y[3] ** 2:.4f} = **{K['chi2']:.3f}**",
        f"divided by 4 − 1 = 3: {K['chi2'] / 3:.2f}",
    )
    b.p(
        "For a large sample this ratio should be near 1. Much more than 1 means errors that are too small, much less means errors that are too large. Four supernovae are too few to judge. The same χ² is used in chapter @ab@ to find α and β."
    )

    b.h2("Repairing the errors of one supernova")
    x = K["bad"]
    BB, w, V = K["B"], K["w3"], K["V3"]
    lab = ["m_B", "x_1", "c"]
    b.p(
        f"Published numbers are rounded, and sometimes that makes them impossible. A real case is {x['name']} in Pantheon+. Its nine cells (10^{{−6}}):"
    )
    b.table([["as published", *lab], *[[lab[i], *[u(BB[i, j]) for j in range(3)]] for i in range(3)]], [3.6, 4, 4, 4])
    b.p(
        f"m_B and c are correlated by {BB[0, 2] / np.sqrt(BB[0, 0] * BB[2, 2]):.4f}, more than 1. The eigenvalues are {', '.join(u(v) for v in w)}, one of them negative. With α and β the light curve would have a variance of "
        f"{u(K['var_before'])}, which is impossible. The tool sets the negative eigenvalue to almost zero and puts the matrix together again from its eigenvectors v:"
    )
    b.eq(
        "repaired = Σ_{k} max(λ_{k}, 0) · v_{k} · v_{k}^{T}",
        "the nearest possible matrix; "
        + "; ".join(f"λ = {u(w[k])}: v = ({', '.join(g(q, 3) for q in V[:, k])})" for k in (1, 2)),
    )
    b.table(
        [["repaired", *lab], *[[lab[i], *[u(K["fixed"][i, j]) for j in range(3)]] for i in range(3)]], [3.6, 4, 4, 4]
    )
    b.p(
        f"The variance of the light curve is now {u(K['var_after'])}. The report names every supernova that was repaired."
    )
    b.h2("Repairing a whole matrix")
    Xm, wx = K["X"], K["wx"]
    b.p(
        "The same is done with a complete matrix that fails the checks. An impossible example: 1 agrees strongly with 2, and 2 with 3, but 1 is opposed to 3:"
    )
    b.table(
        [
            ["10^{−6} mag²", "given: 1", "2", "3", "repaired: 1", "2", "3"],
            *[[str(i + 1), *[u(v, 0) for v in Xm[i]], *[u(v, 0) for v in K["fx"][i]]] for i in range(3)],
        ],
        [2.6, 2.2, 2.2, 2.2, 2.2, 2.2, 2.2],
    )
    b.p(
        f"Its eigenvalues are {', '.join(u(v, 0) for v in wx)}. After the repair none is negative. The matrix changed by {100 * K['change']:.0f} %, and the report says so. A change of more than a tiny fraction means that the input is wrong and should be looked at."
    )


def where(b, D):
    W, C = D["files"], D["four"]["C"]
    b.chapter("Where to find the cell in the files")
    b.p(
        f"Every run writes its results into a folder. The cell (18965, 18965) of chapter @table@ is in row 3 and column 3 of a 4 × 4 matrix. Its value is {C[2, 2]:.6f}. This is where it stands:"
    )
    b.table(
        [
            ["File", "How to find the cell"],
            [
                "`covariance_total.cov`",
                f"The first line is N = {W['first']}. Then one value in each line, row by row. Row 3, column 3 is line 1 + 2 · 4 + 3 = {W['line']}: `{W['text']}`",
            ],
            ["`covariance_total.csv`", "A table with the names in the first row and the first column. Opens in Excel."],
            [
                "`covariance.npz`",
                'For Python: `np.load("covariance.npz")["cov_total"][2, 2]` (Python counts from 0). The statistical and systematic parts are in the same file.',
            ],
            ["`covariance.fits`", "The same matrices as FITS images, with the table of the supernovae."],
            ["`covariance_mB_x1_c.npz`", "Matrix 1 in its six parts."],
            ["`covariance_per_supernova.csv`", "The 3 × 3 part of Matrix 1 for each supernova."],
            [
                "`hubble_table.csv`",
                "The distances. The order of its rows is the order of the rows and columns of every matrix.",
            ],
            [
                "`provenance.json`",
                "The settings, the versions of the programs and a fingerprint (SHA-256) of every input file, so that the run can be repeated.",
            ],
        ],
        [5.2, 10.4],
    )


def summary(b, D):
    V, F, T, M = D["four"]["V"], D["salt"], D["direct"], D["dist"]
    b.chapter("The same cell under every method", part="Summary")
    b.p("One line for each option of chapters @table@ to @paper@, for the same two real supernovae (10^{−6} mag²):")
    label = {
        "base": "standard settings",
        "sigma_int per survey": "scatter 0.08 for this survey",
        "velocity on its own": "motion added to the redshift error",
        "survey error model": "error model of the survey",
        "error floor": "minimum error 0.02",
        "calibration per survey": "calibration 0.005 for this survey",
        "calibration with colour": "calibration that changes the colour",
        "published alpha, beta": "errors of published α, β",
        "absolute brightness": "error of the true brightness 0.02",
        "position of the host step": "position of the host-mass step",
        "column of shifts": "column of shifts",
        "matrix from a file": "matrix from a file, scale 1.5",
        "supplied systematic matrix": "matrix next to the table",
        "derivatives": "derivatives (Union3)",
        "six blocks": "six matrices (JLA)",
        "3N x 3N matrix": "3N × 3N matrix (JLA)",
    }
    b.table(
        [["Method", "C(18965, 18965)", "change", "C(6057, 18965)", "change"]]
        + [
            [
                t,
                u(V[k]["own"]),
                u(V[k]["own"] - V["base"]["own"]) if k != "base" else "",
                u(V[k]["pair"]),
                u(V[k]["pair"] - V["base"]["pair"]) if k != "base" else "",
            ]
            for k, t in label.items()
        ],
        [5.6, 2.8, 2.2, 2.8, 2.2],
        pad=2.2,
    )
    b.p("The other ways into the tool, with their own supernovae:")
    b.table(
        [
            ["Method", "Supernova", "Distance", "Diagonal cell", "A cell beside it"],
            ["light curves, SALT", F["one"], f"{F['mu']:.3f}", u(F["own"]), u(F["off"], 2)],
            ["light curves, direct method", T["one"], f"{T['r'].mu:.3f}", u(T["own"]), u(T["pair"], 2)],
            [
                "own filter curves",
                D["filters"]["name"],
                f"{D['filters']['mus'][0]:.3f}",
                u(D["filters"]["cells"][0]),
                "",
            ],
            ["distances without column names", M["a"]["name"], f"{M['a']['mu']:.3f}", u(M["own"]), u(M["pair"], 2)],
        ],
        [5, 2.8, 2.4, 2.8, 2.8],
    )


def test_results():
    """(passed, failed, rows of the table of tests); stops if a number in the table is not in validation/results.csv."""
    with open(ROOT / "validation" / "results.csv", encoding="utf-8-sig", newline="") as f:
        results = list(csv.DictReader(f))
    count = Counter(r["result"] for r in results)
    rows = [
        # method, compared with, result, the check it comes from, what its evidence must contain
        (
            "m_B, x_1, c → matrix",
            "JLA, 740 supernovae: recipe of the team",
            "all 740 × 740 cells agree",
            "JLA: every entry",
            ["740x740, largest difference 5.0e-15"],
        ),
        (
            "derivatives (Union3)",
            "2087 supernovae: separate calculation",
            "all 4,355,569 cells agree",
            "Union3: every entry",
            ["4,355,569 entries, largest difference 0.0e+00"],
        ),
        (
            "error model of the survey",
            "published matrix of Pantheon+ (1590)",
            "errors × 0.985; shared cells correlate 0.995",
            "Pantheon+: full matrix",
            ["0.985", "0.9953"],
        ),
        (
            "fit of α and β",
            "JLA: 0.141 ± 0.006 and 3.101 ± 0.075",
            "0.141 ± 0.006 and 3.103 ± 0.081",
            "JLA: α, β",
            ["0.1413 ± 0.0064", "3.103 ± 0.081"],
        ),
        (
            "distances with fitted α, β",
            "150 simulated surveys",
            "(true error)² / Matrix 2 = 0.981 ± 0.010",
            "fitted again in every",
            ["0.981 ± 0.010", "0.963 if"],
        ),
        (
            "light-curve fit, SALT",
            "40 simulated supernovae",
            "mean error of m_B, x_1, c: 0.004 or less",
            "Fit recovers the true",
            ["mb: mean offset +0.000", "x1: mean offset +0.004", "c: mean offset +0.001"],
        ),
        (
            "direct method",
            "60 simulated supernovae",
            "mean error 0.004 mag; spread 0.92 (ideal: 1)",
            "Distance, shape and dust",
            ["+0.0035 mag", "0.92"],
        ),
        (
            "direct method",
            "67 real supernovae of CfA3 and Pantheon+",
            "scatter 0.084 mag (0.131 with outliers)",
            "Real CfA3 light curves: direct",
            ["67 in common", "0.084", "0.131"],
        ),
        (
            "own filter curves",
            "12 simulated supernovae",
            "colour to 0.003 mag; wrong curves: 0.085",
            "invented filters",
            ["12 supernovae", "colour 0.003", "0.085"],
        ),
        (
            "shared errors",
            "100,000 simulated surveys",
            "measured variance / Matrix 2 = 0.9995",
            "100,000 simulated",
            ["0.9995"],
        ),
        (
            "scatter fitted per survey",
            "true values 0.06, 0.12, 0.20 mag",
            "found 0.068, 0.118, 0.203 mag",
            "Fitting the intrinsic",
            ["0.068", "0.118", "0.203"],
        ),
        (
            "heliocentric redshifts",
            "1701 published pairs of redshifts",
            "largest difference 0.00001",
            "Heliocentric redshifts",
            ["1701", "largest 1.0e-05"],
        ),
        (
            "joining a published sample",
            "Pantheon+ and 401 new supernovae",
            "all 2102 × 2102 cells agree",
            "New supernovae added",
            ["2102x2102", "1.2e-08"],
        ),
        ("file formats", "the same table in 15 formats", "the same matrix every time", "", []),
    ]
    for *_, check, needles in rows:
        proof = next((r["evidence"] for r in results if check in r["check"]), "")
        if missing := [n for n in needles if n not in proof]:
            raise SystemExit(f"the table of tests says {missing}, but the check '{check}' has: {proof}")
    if sum(r["check"].startswith("Format: ") for r in results) != 15:
        raise SystemExit("the table of tests says 15 formats")
    return count["PASS"], count["FAIL"], [r[:3] for r in rows]


def tests(b, D):
    passed, failed, rows = test_results()
    b.chapter("How the methods were tested")
    b.p(
        "The calculations above show that the tool does what the formulas say. Whether the formulas are right is a different question. It was tested with published results and with simulated surveys, where the truth is known. "
        f"The last complete run had **{passed + failed} checks: {passed} passed, {failed} failed**."
    )
    b.table([["Method", "Compared with", "Result"], *rows], [3.9, 5.9, 6.0], size=8.8)
    b.p(
        "All checks with their evidence are in `validation/validation_report.html`, the automatic tests in `validation/TEST_REPORT.md`, and the known limits in `docs/VERIFICATION.md`."
    )
    b.h2("What the tool does not do")
    b.bl(
        [
            "It does not measure the Hubble constant or any other property of the universe. It gives the distances and the matrix that such a measurement needs.",
            "The standard sizes of the shared errors (calibration 0.01 mag and so on) are typical published values. A new telescope must measure its own.",
            "It applies a correction for faint supernovae that a survey misses when the table has one. It does not work this correction out; that needs simulations of the survey.",
        ]
    )
    b.h2("Where the formulas come from")
    b.table(
        [
            ["Formula", "Source"],
            [
                "Matrix 1 → Matrix 2, six matrices, lensing 0.055 z",
                "Betoule et al. 2014 (JLA), arXiv:1401.4064, Sec. 5.5",
            ],
            [
                "shared errors as shift times shift; error model of the survey; standard α and β",
                "Brout et al. 2022 (Pantheon+), arXiv:2202.04077, Sec. 2.2 and Table 2",
            ],
            ["SALT3 model", "Kenworthy et al. 2021, ApJ 923, 265"],
            ["MLCS2k2 model", "Jha, Riess and Kirshner 2007, ApJ 659, 122"],
            ["motion of the Sun", "Planck Collaboration 2020, A&A 641, A1"],
            ["nearest possible matrix", "Higham 1988, Linear Algebra Appl. 103, 103"],
        ],
        [7.6, 8],
    )


def build(D: dict, out: Path) -> None:
    b = Pages(flow=True)
    start(b, D)
    order = dict(
        cell=what_a_cell_is, map=all_methods, basics=basics, points=salt_fit, m1=matrix_one, ab=alpha_beta, m2=matrix_two,
        filters=new_telescope, direct=direct_fit, direct2=direct_matrix, table=salt_table, dist=distance_table, own=own_errors,
        shared=shared_errors, outside=from_outside, paper=published, merge=merging, checks=checks, files=where, same=summary,
        tests=tests,
    )  # fmt: skip
    for name, number in CH.items():
        order[name](b, D)
        if b.ch_no != number:
            raise SystemExit(f"chapter {name} has the number {b.ch_no}, the text says {number}")
    bad = glyph_check(b.texts)
    if bad:
        raise SystemExit(f"characters the fonts cannot draw: {bad}")
    Doc(str(out), "sncov, cell by cell", header="sncov, cell by cell").multiBuild(b.grouped())
    print("wrote", out)


def salt_model(D: dict) -> None:
    """The fitted SALT model of the example, for the figure."""
    import sncosmo

    r = D["salt"]["r"]
    m = sncosmo.Model("salt3")
    m.set(z=r.z, t0=r.t0, x0=r.x0 / 10 ** (0.4 * 0.27), x1=r.x1, c=r.c)
    D["salt"]["model_obj"] = m


if __name__ == "__main__":
    data = cc.collect(print)
    salt_model(data)
    build(data, ROOT / "docs" / "sncov_cell_by_cell.pdf")
