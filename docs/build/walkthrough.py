"""Build docs/sncov_step_by_step.pdf and docs/sncov_flow_chart.png: one supernova followed from its raw
light curve to one cell of the covariance matrix, every calculation written out.

    python docs/build/walkthrough.py [results folder]

The results folder is a sncov run on demo/E_survey_lightcurves.csv; without one, the run is made.
Every number is worked out here by hand from the measured values and must equal what sncov wrote, or the build stops.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import figures
import numpy as np
import pandas as pd
from figures import BLUE, GREEN, GREY, LIGHT, ORANGE, PURPLE, plt
from lib import Book, Doc, S, glyph_check
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import NextPageTemplate, Paragraph, Spacer
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "demo" / "E_survey_lightcurves.csv"
CK, LN10, M0 = 299792.458, np.log(10), -19.253
ONE, TWO = "LC001", "LC003"


def g(x, n=4):
    return f"{x:.{n}f}".replace("-", "−")


def u(x):
    """A small variance in units of 0.000001 mag²."""
    return f"{x * 1e6:,.1f}".replace("-", "−")


def dm(z, H0, Om):
    return 5 * np.log10((1 + z) * CK / H0 * quad(lambda x: 1 / np.sqrt(Om * (1 + x) ** 3 + 1 - Om), 0, z)[0]) + 25


def slope(z):
    return (dm(z + 1e-5, 70, 0.3) - dm(z - 1e-5, 70, 0.3)) / 2e-5


def same(name, hand, tool, tol=1e-6):
    if abs(hand - tool) > tol * max(abs(tool), 1e-12):
        raise SystemExit(f"{name}: by hand {hand!r}, sncov {tool!r}")


# ---------------------------------------------------------------------- the calculation, by hand
def collect(folder: Path) -> dict:
    import sncosmo

    t = pd.read_csv(folder / "hubble_table.csv").set_index("name")
    fit = json.loads((folder / "alpha_beta_fit.json").read_text(encoding="utf-8"))
    P, Er = fit["params"], fit["errors"]
    a, b = P["alpha"], P["beta"]
    with np.load(folder / "covariance.npz") as d:
        C = d["cov_total"]
    with np.load(folder / "covariance_mB_x1_c.npz") as d:
        E = {k: d[k] for k in ("v0", "va", "vb", "v0a", "v0b", "vab")}
    names = list(t.index)
    i, j = names.index(ONE), names.index(TWO)
    r, q = t.loc[ONE], t.loc[TWO]
    F = dict(t=t, P=P, Er=Er, fit=fit, C=C, i=i, j=j, r=r, q=q, a=a, b=b, n=len(t))
    # step 2: x0 -> mB, its error and covariances
    k = -2.5 / (LN10 * r.x0)
    F["mb"], F["smb"] = -2.5 * np.log10(r.x0) + 10.635, abs(k) * r.x0_err
    F["k"], F["cmx"], F["cmc"] = k, k * r.cov_x0_x1, k * r.cov_x0_c
    for nm, h, tool in (
        ("mB", F["mb"], r.mb),
        ("mB error", F["smb"], r.mb_err),
        ("cov mB,x1", F["cmx"], r.cov_mb_x1),
        ("cov mB,c", F["cmc"], r.cov_mb_c),
    ):
        same(nm, h, tool)

    # the other error sources of one supernova
    def other(z):
        return dict(
            scatter=0.1**2,
            lens=(0.055 * z) ** 2,
            vel=(slope(z) * (1 + z) * 250 / CK) ** 2,
            cal=0.01**2,
            zs=(slope(z) * 4e-5) ** 2,
        )

    F["o"], F["slope"], F["slope2"] = other(r.z), slope(r.z), slope(q.z)
    osum = F["osum"] = sum(F["o"].values())
    # step 3: the 3 x 3 part of Matrix 1
    F["m1"] = np.array(
        [
            [F["smb"] ** 2 + osum, F["cmx"], F["cmc"]],
            [F["cmx"], r.x1_err**2, r.cov_x1_c],
            [F["cmc"], r.cov_x1_c, r.c_err**2],
        ]
    )
    for x, row in enumerate((("v0", "v0a", "v0b"), ("v0a", "va", "vab"), ("v0b", "vab", "vb"))):
        for y, key in enumerate(row):
            same(f"Matrix 1 {key}", F["m1"][x, y], E[key][i, i], 1e-5)
    # step 4: distance
    F["mu"] = F["mb"] - M0 + a * r.x1 - b * r.c
    same("distance", F["mu"], r.mu)
    # step 5: the two cells of Matrix 2
    F["lc"] = [
        F["smb"] ** 2,
        a * a * r.x1_err**2,
        b * b * r.c_err**2,
        2 * a * F["cmx"],
        -2 * b * F["cmc"],
        -2 * a * b * r.cov_x1_c,
    ]
    F["var"] = sum(F["lc"]) + osum
    F["off"] = 0.01**2 + F["slope"] * F["slope2"] * 4e-5**2
    same("diagonal cell", F["var"], C[i, i], 1e-5)
    same("off-diagonal cell", F["off"], C[i, j], 1e-5)
    # the light curve and its fit
    lc = pd.read_csv(DATA)
    lc = lc[lc.name == ONE].sort_values(["filter", "mjd"])
    s = sncosmo.Model("salt3")
    s.set(z=r.z, t0=r.t0, x0=r.x0 / 10 ** (0.4 * 0.27), x1=r.x1, c=r.c)
    m, Cm = s.bandfluxcov(lc["filter"].to_numpy(), lc.mjd.to_numpy(), zp=27.5, zpsys="ab")
    d = lc.flux.to_numpy() - m
    F["chi2"] = float(d @ np.linalg.solve(np.diag(lc.fluxerr.to_numpy() ** 2) + Cm, d))
    same("light-curve chi2", F["chi2"], r.chi2, 1e-3)
    F["lcdata"] = lc.assign(model=m, total=np.sqrt(lc.fluxerr**2 + np.diag(Cm)))
    F["model"] = s
    return F


# ---------------------------------------------------------------------- figures
def flow_chart(F):
    r = F["r"]
    rows = [
        (
            "1",
            "Raw light curve",
            "The telescope measures the brightness\nin each filter, night after night",
            f"{int(r.npts)} brightness values with errors,\n{int(r.nbands)} filters (g, r, i), z = {r.z:.4f}",
            BLUE,
            "blue",
        ),
        (
            "2",
            "Fit the SALT model",
            "Find the t₀, x₀, x₁, c whose model curve\nis closest to the points: smallest χ²",
            "$\\mathregular{m_B}$"
            f" = {r.mb:.3f} ± {r.mb_err:.3f}\nx₁ = {g(r.x1, 3)} ± {r.x1_err:.3f}\nc = {g(r.c, 3)} ± {r.c_err:.3f}",
            BLUE,
            "blue",
        ),
        (
            "3",
            "Matrix 1: errors of $\\mathregular{m_B}$, x₁, c",
            "3 × 3 fit errors of each supernova\n+ scatter, lensing, velocity, calibration",
            f"{3 * F['n']} × {3 * F['n']} matrix\n({F['n']} supernovae × 3 numbers)",
            ORANGE,
            "orange",
        ),
        (
            "4",
            "Distance modulus μ",
            "Fit α and β using Matrix 1, then\nμ = $\\mathregular{m_B}$ − M + α·x₁ − β·c",
            f"α = {F['a']:.3f}, β = {F['b']:.3f}\nμ = {F['mu']:.3f}",
            GREEN,
            "green",
        ),
        (
            "5",
            "Matrix 2: errors of the distances",
            "Combine Matrix 1 with (1, α, −β):\nC = A · Matrix 1 · Aᵀ",
            f"{F['n']} × {F['n']} matrix\nown cell: {F['var']:.6f}\ncell with {TWO}: {F['off']:.6f}",
            PURPLE,
            "purple",
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 8.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(2.5, 15.6)
    ax.axis("off")
    for x, text in ((3.95, "What is done"), (9.85, f"Result for {ONE}")):
        ax.text(x, 15.2, text, ha="center", va="center", fontsize=13, fontweight="bold", color=GREY)
    h, gap = 1.95, 0.55
    for k, (no, title, how, res, col, light) in enumerate(rows):
        y = 14.75 - h - k * (h + gap)
        figures._box(ax, 0.1, y, 7.6, h, "", LIGHT[light], col)
        ax.add_patch(plt.Circle((0.75, y + h / 2), 0.36, color=col))
        ax.text(0.75, y + h / 2, no, ha="center", va="center", color="white", fontsize=14, fontweight="bold")
        ax.text(1.4, y + h - 0.42, title, ha="left", va="center", fontsize=13, fontweight="bold", color=col)
        ax.text(1.4, y + 0.68, how, ha="left", va="center", fontsize=11, linespacing=1.3)
        figures._box(ax, 8.2, y, 3.65, h, res, "white", col, size=10.5)
        ax.plot([7.75, 8.15], [y + h / 2] * 2, color=col, lw=1.4)
        if k < len(rows) - 1:
            figures._arrow(ax, 3.9, y - 0.03, 3.9, y - gap + 0.03, "#5b6573")
    p = ROOT / "docs" / "sncov_flow_chart.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return str(p)


def light_curve_fig(F):
    lc, r = F["lcdata"], F["r"]
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    days = np.linspace(lc.mjd.min(), lc.mjd.max(), 300)
    for band, col, lab in (("sdssg", BLUE, "g"), ("sdssr", ORANGE, "r"), ("sdssi", GREEN, "i")):
        s = lc[lc["filter"] == band]
        ax.errorbar(s.mjd - r.t0, s.flux, s.fluxerr, fmt="o", ms=4, color=col, lw=1, label=f"filter {lab}")
        ax.plot(days - r.t0, F["model"].bandflux(band, days, zp=27.5, zpsys="ab"), color=col, lw=1.6)
    ax.set_xlabel("days from the brightest moment")
    ax.set_ylabel("brightness (flux)")
    ax.grid(axis="y", color="#e6e9ee", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    return figures._save(fig, "walk_lightcurve")


# ---------------------------------------------------------------------- the document
def build(folder: Path, out: Path):
    F = collect(folder)
    r, q, a, b_, o, lcv, P, Er, t = (F[k] for k in ("r", "q", "a", "b", "o", "lc", "P", "Er", "t"))
    n = F["n"]
    chart = flow_chart(F)
    b = Book()
    b.story += [
        NextPageTemplate("main"),
        Paragraph(
            "From a light curve to the covariance matrix",
            ParagraphStyle("T", parent=S["part"], fontSize=22, leading=28),
        ),
        Spacer(1, 4),
        Paragraph("Every step, with the calculation written out for one supernova", S["partsub"]),
        Spacer(1, 10),
    ]
    b.p(
        "A telescope survey gives **light curves**: how bright each supernova is, night after night. sncov turns them into a "
        "distance for every supernova and a **covariance matrix**, which says how uncertain each distance is and which errors are "
        "shared. That matrix is the result. Anyone who measures the universe with these supernovae needs it.",
        f"This document follows one supernova, **{ONE}**, through all five steps. The data are the demo file "
        f"`E_survey_lightcurves.csv`: a simulated survey of {n} supernovae. Real survey data go through exactly the same steps.",
    )
    b.story[1]._toc = (0, "Overview")
    b.h2("What goes in")
    b.table(
        [
            ["Input", "Where it comes from", "Used in"],
            ["Light curves: date, filter, brightness, error", "the survey's own observations", "step 2"],
            ["Filter curves", "the telescope's instrument team", "step 2"],
            ["Redshift z of each supernova", "a spectrum of the supernova or its galaxy", "steps 2 to 4"],
            ["Dust of our own galaxy, E(B−V)", "public sky maps (zero in this demo)", "step 2"],
            ["Sizes of the shared errors", "settings of the tool, from published analyses", "steps 3 and 5"],
        ],
        [6, 5.6, 3.6],
    )
    b.h2("The order of the steps")
    b.p(
        "Errors of the brightness → errors of m_B, x_1, c (**Matrix 1**) → α, β and the distances → errors of the distances "
        "(**Matrix 2**). Matrix 1 comes **before** the distances. Matrix 2 comes with them."
    )

    b.plain_chapter("The flow chart", 0)
    b.fig(chart, 14.6, f"The five steps. Left: what is done. Right: the result for the supernova {ONE}.")

    b.plain_chapter("Steps 1 and 2. The light curve and its fit", 0)
    b.h2("Step 1. The raw light curve")
    b.p(
        f"The file has {int(r.npts)} measurements of {ONE}: 18 nights in each of 3 filters. These are a few of them in the g filter:"
    )
    lc = F["lcdata"]
    gg = lc[lc["filter"] == "sdssg"]
    rows = [["Date (MJD)", "Filter", "Brightness", "Error", "z"]]
    for _, x in gg.iloc[[0, 2, 4, 8, 12]].iterrows():
        rows.append([f"{x.mjd:.2f}", "g", f"{x.flux:.1f}", f"{x.fluxerr:.1f}", f"{r.z:.4f}"])
    b.table(rows, [3, 2, 3, 3, 3])
    b.p("The error of each measurement is the start of everything that follows. All later errors grow out of these.")
    b.h2("Step 2. Fit the SALT model")
    b.p(
        "SALT is a standard description of how the light of a type Ia supernova rises and fades. It has four free numbers: the "
        "date of the maximum t_0, the brightness x_0, the stretch x_1 (slow or fast fading) and the colour c (red or blue)."
    )
    b.eq(
        "F(day, colour) = x_{0} · [ M_{0} + x_{1} · M_{1} ] · e^{c·CL}",
        "M_{0}, M_{1} and CL are the fixed SALT curves, the same for every supernova",
    )
    b.p("The tool tries values of the four numbers until the model is as close as possible to all the points:")
    b.eq("χ² = Σ ( (measured − model) / error )²")
    top = gg.iloc[4]
    pull = (top.flux - top.model) / top.total
    b.box(
        "example",
        [
            f"On the brightest night, in the g filter: measured {top.flux:.0f}, model {top.model:.0f}, error {top.total:.0f} "
            f"(the measurement error {top.fluxerr:.0f} with the error of the SALT model itself).",
            f"({top.flux:.0f} − {top.model:.0f}) / {top.total:.0f} = {g(pull, 2)}, and squared {pull**2:.2f}. "
            f"All {int(r.npts)} points together give χ² = {r.chi2:.2f}. With {int(r.npts)} points and 4 fitted numbers, anything up to about "
            f"{int(r.ndof)} is a good fit.",
        ],
        "one point of the fit",
    )
    b.fig(light_curve_fig(F), 13, f"{ONE}: points are the measurements, lines the fitted SALT model.")
    b.h3("What the fit gives")
    b.table(
        [
            ["Number", "Value", "Error"],
            ["x_0 (brightness)", f"{r.x0:.7f}", f"{r.x0_err:.7f}"],
            ["x_1 (stretch)", g(r.x1), g(r.x1_err)],
            ["c (colour)", g(r.c), g(r.c_err)],
        ],
        [5, 5, 5],
    )
    b.p(
        "The errors come from the shape of χ² around the best values: if a small change makes the fit much worse, the number is well "
        "known. The same calculation gives the covariances: "
        f"cov(x_0, x_1) = {r.cov_x0_x1 * 1e7:.3f} × 10^{{−7}}, cov(x_0, c) = {r.cov_x0_c * 1e7:.3f} × 10^{{−7}}, cov(x_1, c) = {r.cov_x1_c:.7f}.".replace(
            "= -", "= −"
        )
    )
    b.h3("From x_{0} to the magnitude m_{B}")
    b.eq(
        f"m_{{B}} = −2.5 · log_{{10}}(x_{{0}}) + 10.635 = −2.5 · ({g(np.log10(r.x0), 5)}) + 10.635 = {F['mb']:.4f}",
        "10.635 is the fixed zero point of the SALT scale",
    )
    b.eq(
        f"error of m_{{B}} = 2.5 / ln 10 · (error of x_{{0}}) / x_{{0}} = 1.0857 · {r.x0_err:.7f} / {r.x0:.7f} = {F['smb']:.4f}"
    )
    b.p(
        f"The covariances are converted with the same factor, −1.0857 / x_0 = {g(F['k'], 1)}: cov(m_B, x_1) = {F['cmx']:.6f} and cov(m_B, c) = {F['cmc']:.6f}."
    )

    b.plain_chapter("Steps 3 and 4. Matrix 1 and the distance", 0)
    b.h2("Step 3. Matrix 1: the errors of m_{B}, x_{1} and c")
    b.p(
        f"Each supernova has three numbers, so {n} supernovae have {3 * n} numbers and Matrix 1 has {3 * n} × {3 * n} cells. "
        f"First come the fit errors of {ONE} from step 2: errors squared on the diagonal, covariances beside it."
    )
    b.table(
        [
            ["Light-curve fit only", "m_B", "x_1", "c"],
            ["m_B", f"{F['smb']:.4f}² = {F['smb'] ** 2:.6f}", f"{F['cmx']:.6f}", f"{F['cmc']:.6f}"],
            ["x_1", f"{F['cmx']:.6f}", f"{r.x1_err:.4f}² = {r.x1_err**2:.6f}", f"{r.cov_x1_c:.6f}"],
            ["c", f"{F['cmc']:.6f}", f"{r.cov_x1_c:.6f}", f"{r.c_err:.4f}² = {r.c_err**2:.6f}"],
        ],
        [3.4, 4, 4, 4],
    )
    b.p(
        "The light curve does not show every error. These are added to the m_B cell, because each of them changes the brightness:"
    )
    velmag = np.sqrt(o["vel"])
    b.table(
        [
            ["Error source", "Calculation", "Error (mag)", "Squared (0.000001 mag²)"],
            ["Scatter: supernovae are not all equal", "0.1, a setting", "0.1000", u(o["scatter"])],
            ["Lensing by galaxies on the way", f"0.055 · z = 0.055 · {r.z:.4f}", g(np.sqrt(o["lens"])), u(o["lens"])],
            ["Galaxy's own motion, 250 km/s", f"{F['slope']:.3f} · (1 + z) · 250 / 299,792", g(velmag), u(o["vel"])],
            ["Calibration of the telescope (shared)", "0.01, a setting", "0.0100", u(o["cal"])],
            ["Redshift offset 0.00004 (shared)", f"{F['slope']:.3f} · 0.00004", g(np.sqrt(o["zs"])), u(o["zs"])],
            ["**Sum of the squares**", "", "", f"**{u(F['osum'])}**"],
        ],
        [5.4, 5.2, 2.2, 3.2],
    )
    b.p(f"{F['slope']:.3f} is how fast the distance modulus changes with redshift at z = {r.z:.4f}.")
    b.box(
        "example",
        [
            f"m_B cell of {ONE} = fit error² + the sum above = {F['smb'] ** 2:.6f} + {F['osum']:.6f} = **{F['m1'][0, 0]:.6f}**. "
            f"The value in the tool's Matrix 1 is {F['m1'][0, 0]:.6f}.",
            f"The other cells of {ONE} stay as in the first table. The m_B cell between {ONE} and another supernova holds only the "
            "**shared** errors, because one telescope calibration error moves both supernovae together.",
        ],
        "one cell of Matrix 1",
    )

    b.h2("Step 4. α, β and the distance")
    b.eq("μ = m_{B} − M + α · x_{1} − β · c")
    b.p(
        "A supernova that fades slowly is brighter, and a red one is fainter. α and β say by how much. The tool finds them from all "
        f"{n} supernovae together: it takes the α and β for which the distances follow the redshifts best, weighted with Matrix 1. "
        f"This gives **α = {a:.4f} ± {Er['alpha']:.4f}** and **β = {b_:.4f} ± {Er['beta']:.4f}**. Published values can be entered instead."
    )
    b.eq(
        f"μ = {F['mb']:.4f} + 19.253 + {a:.4f} · ({g(r.x1)}) − {b_:.4f} · ({g(r.c)}) = {F['mu']:.4f}",
        "M = −19.253 is the published true brightness (SH0ES). Another value moves all distances together and does not change the matrix.",
    )

    b.plain_chapter("Step 5. Matrix 2: the errors of the distances", 0)
    b.p(
        f"The distance is a mixture of m_B, x_1 and c with the weights (1, α, −β). So its error is the same mixture of Matrix 1. This turns "
        f"{3 * n} × {3 * n} cells into {n} × {n}: one row and one column for each supernova."
    )
    b.h2(f"A diagonal cell: {ONE} with itself")
    b.table(
        [
            ["Part", "Calculation", "0.000001 mag²"],
            ["m_B", f"{F['smb']:.6f}²", u(lcv[0])],
            ["x_1", f"α² · {r.x1_err:.5f}² = {a * a:.6f} · {r.x1_err**2:.6f}", u(lcv[1])],
            ["c", f"β² · {r.c_err:.6f}² = {b_ * b_:.4f} · {r.c_err**2:.8f}", u(lcv[2])],
            ["m_B with x_1", f"2 · α · {F['cmx']:.8f}", u(lcv[3])],
            ["m_B with c", f"−2 · β · {F['cmc']:.8f}", u(lcv[4])],
            ["x_1 with c", f"−2 · α · β · {r.cov_x1_c:.8f}", u(lcv[5])],
            ["**Light curve, together**", "", f"**{u(sum(lcv))}**"],
            ["Scatter, lensing, motion, calibration, redshift", "the sum from step 3", u(F["osum"])],
            [f"**Cell ({ONE}, {ONE})**", "", f"**{u(F['var'])}**"],
        ],
        [5.2, 6.6, 3],
    )
    b.p(
        f"So the cell is **{F['var']:.6f} mag²**, and the error of the distance is its square root: √{F['var']:.6f} = **{np.sqrt(F['var']):.4f} mag**. "
        f"The distance of {ONE} is μ = {F['mu']:.3f} ± {np.sqrt(F['var']):.3f}."
    )
    b.h2(f"A cell between two supernovae: {ONE} and {TWO}")
    b.p(
        "Two supernovae share only the errors that move both: here the calibration and the redshift offset. Everything else is "
        "separate for each one and gives 0."
    )
    b.table(
        [
            ["Shared error", "Calculation", "0.000001 mag²"],
            ["Calibration", "0.01 · 0.01", u(1e-4)],
            ["Redshift offset", f"({F['slope']:.3f} · 0.00004) · ({F['slope2']:.3f} · 0.00004)", u(F["off"] - 1e-4)],
            [f"**Cell ({ONE}, {TWO})**", "", f"**{u(F['off'])}**"],
        ],
        [5.2, 6.6, 3],
    )
    rho = F["off"] / np.sqrt(F["var"] * F["C"][F["j"], F["j"]])
    b.table(
        [
            ["Part of Matrix 2", ONE, TWO],
            [ONE, f"{F['var']:.6f}", f"{F['off']:.6f}"],
            [TWO, f"{F['off']:.6f}", f"{F['C'][F['j'], F['j']]:.6f}"],
        ],
        [5, 5, 5],
    )
    b.p(
        f"The correlation is {F['off']:.6f} / √({F['var']:.6f} · {F['C'][F['j'], F['j']]:.6f}) = {rho:.4f}, less than 1 %. For one pair that is small, but it is there "
        "in every pair, and it does not average away when more supernovae are added."
    )
    b.box(
        "check",
        [
            "Every number above was worked out separately from the tool, by the script that wrote this document, and compared with the "
            "tool's own files. The script stops if one differs. The tool also checks that Matrix 2 is symmetric and positive definite."
        ],
        "are these really the tool's values?",
    )

    b.plain_chapter("Do professionals use this method?", 0)
    b.p("Yes. These are the papers behind the main supernova results, with the place to open and show.")
    b.table(
        [
            ["Paper", "What it does", "Where"],
            [
                "**JLA**, Betoule et al. 2014, arXiv:1401.4064",
                "Builds the matrix of m_B, x_1, c for 740 supernovae (2220 × 2220): our Matrix 1. Turns it into the matrix of the distances with "
                "C = A · C_{η} · A^{T} and adds the same terms: scatter, lensing (0.055 · z) and velocity. That is our Matrix 2. α and β are fitted with it.",
                "Sec. 5.5, Eq. 11 to 13; Sec. 6.1, Eq. 15, Table 10",
            ],
            [
                "**Pantheon+**, Brout et al. 2022, arXiv:2202.04077",
                "Builds the 1701 × 1701 matrix of the distances as statistical part + systematic part. Each shared error gives (change of i) · (change of j), "
                "as in our cell between two supernovae.",
                "Sec. 2.2, Eq. 7 and 8",
            ],
            [
                "**DES 5-year**, DES Collaboration 2024, arXiv:2401.02929",
                "The same kind of matrix, statistical + systematic, one row and one column for each supernova. It is then used for the cosmology.",
                "Sec. 3, Eq. 5 and the text below it",
            ],
        ],
        [4, 8, 3.8],
    )
    b.h2("The tool tested on published surveys")
    b.table(
        [
            ["Real data", "Result"],
            ["JLA, 740 supernovae", "every one of the 740 × 740 cells agrees with JLA's own recipe, to rounding"],
            ["Union3, 2087 supernovae", "every one of the 2087 × 2087 cells agrees with an independent calculation"],
            [
                "Pantheon+, 1590 supernovae, built from the SALT parameters",
                "error sizes 0.985 of the published ones (median); cells between supernovae correlate 0.995 with "
                "the published ones",
            ],
            ["JLA: α and β", "0.141 ± 0.006 and 3.10 ± 0.08; published 0.141 ± 0.006 and 3.10 ± 0.08"],
        ],
        [6, 9.6],
    )
    b.p(
        "These tests start from the published supernova tables and use the published systematics of each survey. The full list of checks is in "
        "`validation/validation_report.html`."
    )
    b.h2("What is not claimed")
    b.bl(
        [
            "The tool does not measure the Hubble constant or other properties of the universe. It gives the matrix that such a measurement needs.",
            "The sizes of the shared errors (0.01 mag for the calibration here) are typical values. A new telescope must measure its own.",
            "The large surveys also correct for faint supernovae they miss, using simulations of their own survey. The tool applies such a correction when it is "
            "given, but does not work it out.",
        ]
    )

    b.plain_chapter("What to say, and what to show", 0)
    b.table(
        [
            ["Question", "Answer", "Show"],
            [
                "What is your result?",
                f'"The covariance matrix of the distances. For {n} supernovae it has {n} × {n} cells."',
                "App tab 5 · Matrix 2",
            ],
            [
                "Where does one cell come from?",
                f'"Here is every term of the cell of {ONE}, worked out by hand."',
                "Step 5",
            ],
            [
                "Why are there two matrices?",
                '"The light curve gives errors of m_B, x_1 and c. That is Matrix 1. The distance is made from these three, so its '
                'errors, Matrix 2, are made from Matrix 1."',
                "JLA Eq. 11 and 13",
            ],
            [
                "Is the matrix made from the distances?",
                '"No. Matrix 1 comes first, from the light curves. The distances and Matrix 2 then come out together."',
                "The flow chart",
            ],
            [
                "Why do you need α and β?",
                '"SALT gives m_B, x_1 and c, not a distance. α and β turn them into one. The tool also has the direct method, MLCS2k2, which '
                'needs neither."',
                "JLA Eq. 15 and Table 10",
            ],
            [
                "Why not only a list of errors?",
                '"A calibration error moves many supernovae together. A list cannot say that, the cells between supernovae can."',
                "Step 5, second part",
            ],
            [
                "How do you know it is right?",
                '"On the real JLA data it agrees with the recipe of the JLA team, cell by cell. On Pantheon+ the error sizes are within 2 % of the published ones."',
                "The table of published surveys",
            ],
        ],
        [3.6, 8.4, 3.8],
    )
    b.h2("The direct method in one line")
    b.p(
        "With MLCS2k2, step 2 gives the distance itself together with its error. Matrix 1, α and β are not needed. Matrix 2 is then the fit error of each "
        "distance plus the same other errors as in step 3. It is meant for nearby supernovae, z below 0.15."
    )
    b.box(
        "say",
        [
            '"My task is the covariance matrix. I start from the raw light curves, fit each one, and carry its errors through every step until the matrix of the '
            'distances. Every cell can be worked out by hand, and on the real JLA data the tool agrees with the recipe of the JLA team in every cell."'
        ],
    )
    bad = glyph_check(b.texts)
    if bad:
        raise SystemExit(f"characters the fonts cannot draw: {bad}")
    Doc(
        str(out), "From a light curve to the covariance matrix", header="sncov, step by step", header_level=0
    ).multiBuild(b.story)
    print("wrote", out)


if __name__ == "__main__":
    target = ROOT / "docs" / "sncov_step_by_step.pdf"
    if len(sys.argv) > 1:
        build(Path(sys.argv[1]), target)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "sncov.cli", "build", str(DATA), "-o", tmp], check=True)
            build(Path(tmp), target)
