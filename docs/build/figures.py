"""Figures for the visual guide (Matplotlib). All data come from facts.collect()."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from sncov.cosmo import distance_modulus

OUT = Path(__file__).resolve().parent / "fig"
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#1f5fa8", "#d9822b", "#1b8a5a", "#c0392b", "#6b3fa0", "#5b6573"
LIGHT = {
    "blue": "#e8f0fa",
    "orange": "#fbeedd",
    "green": "#e6f4ec",
    "red": "#fbe9e7",
    "purple": "#f1ebf8",
    "grey": "#f1f3f5",
}
plt.rcParams.update(
    {
        "font.family": "Calibri",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _save(fig, name):
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return str(p)


# ------------------------------------------------------------------ diagrams
def _box(ax, x, y, w, h, text, fc, ec, size=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.4))
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        wrap=True,
    )


def _arrow(ax, x1, y1, x2, y2, color=GREY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color))


def flow_overview():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11), ax.set_ylim(0, 6.2), ax.axis("off")
    _box(ax, 0.1, 4.7, 2.3, 1.1, "Level A\nraw light curves\n(brightness vs time)", LIGHT["blue"], BLUE)
    _box(ax, 0.1, 2.9, 2.3, 1.1, "Level B\nSALT parameters\n(m_B, x1, c)", LIGHT["green"], GREEN)
    _box(ax, 0.1, 1.1, 2.3, 1.1, "Level C\ndistances\n(μ ± σ)", LIGHT["orange"], ORANGE)
    _box(ax, 3.0, 4.7, 2.0, 1.1, "fit the SALT\nmodel to each\nlight curve", "white", BLUE)
    _arrow(ax, 2.4, 5.25, 3.0, 5.25, BLUE)
    _arrow(ax, 4.0, 4.7, 4.0, 3.75, BLUE)
    _box(ax, 3.0, 2.75, 2.0, 1.0, "quality cuts\n+ Tripp distance\nμ = m_B − M + αx1 − βc", "white", GREEN, 9.5)
    _arrow(ax, 2.4, 3.45, 3.0, 3.3, GREEN)
    _box(ax, 3.0, 1.1, 2.0, 1.0, "keep μ and its\nquoted error", "white", ORANGE)
    _arrow(ax, 2.4, 1.65, 3.0, 1.6, ORANGE)
    _box(
        ax,
        5.6,
        1.6,
        2.2,
        2.9,
        "build the matrix\n\nC = C_stat + C_sys\n\nstatistical: each SN's\nown errors\nsystematic: errors\nshared by many SNe",
        LIGHT["purple"],
        PURPLE,
        10,
    )
    _arrow(ax, 5.0, 3.25, 5.6, 3.25, GREEN)
    _arrow(ax, 5.0, 1.6, 5.6, 2.1, ORANGE)
    _box(ax, 8.4, 3.55, 2.4, 0.95, "validate\n(5 checks, repair if needed)", "white", PURPLE, 10)
    _box(ax, 8.4, 2.35, 2.4, 0.95, "consistency check\nχ²/dof ≈ 1 ?", "white", PURPLE, 10)
    _box(
        ax,
        8.4,
        0.6,
        2.4,
        1.5,
        "RESULTS\ndistances μ (N)\nmatrix C (N × N)\nreport, tables, provenance",
        LIGHT["grey"],
        GREY,
        10,
    )
    _arrow(ax, 7.8, 3.6, 8.4, 4.0, PURPLE)
    _arrow(ax, 9.6, 3.55, 9.6, 3.3, PURPLE)
    _arrow(ax, 9.6, 2.35, 9.6, 2.1, PURPLE)
    ax.text(
        5.5,
        6.0,
        "Every level ends at the same place: one table of distances and one covariance matrix",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=GREY,
    )
    return _save(fig, "flow_overview")


def candle():
    fig, ax = plt.subplots(figsize=(8, 3.3))
    d = np.linspace(1, 10, 200)
    ax.plot(d, 100 / d**2, color=BLUE, lw=2.2)
    for x in (2, 4, 8):
        ax.plot(x, 100 / x**2, "o", color=ORANGE, ms=9)
        ax.annotate(
            f"{x}× farther\n→ {100 / x**2:.0f}% as bright", (x, 100 / x**2), (x + 0.25, 100 / x**2 + 12), fontsize=9.5
        )
    ax.set_xlabel("distance (in units of the nearest lamp)")
    ax.set_ylabel("brightness seen (%)")
    ax.set_title("A lamp of known power: the dimmer it looks, the farther it is (brightness falls as 1/distance²)")
    return _save(fig, "candle")


def lightcurve(A):
    raw = A["raw"]
    name = A["fits"]["name"].iloc[0]
    d = raw[raw["name"] == name]
    fit = A["fits"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = {"sdssg": GREEN, "sdssr": RED, "sdssi": PURPLE}
    try:
        import sncosmo

        model = sncosmo.Model(source="salt3")
        # the reported x0 is on the SNANA scale (×10^(0.4·0.27)); undo that to draw the sncosmo model
        model.set(z=fit["z"], t0=fit["t0"], x0=fit["x0"] / 10 ** (0.4 * 0.27), x1=fit["x1"], c=fit["c"])
        tt = np.linspace(d["mjd"].min() - 3, d["mjd"].max() + 3, 300)
    except Exception:
        model = None
    for band, g in d.groupby("filter"):
        c = cols.get(band, GREY)
        ax.errorbar(g["mjd"] - fit["t0"], g["flux"], g["fluxerr"], fmt="o", ms=5, color=c, label=f"{band[-1]} filter")
        if model is not None:
            ax.plot(tt - fit["t0"], model.bandflux(band, tt, zp=27.5, zpsys="ab"), color=c, lw=1.6, alpha=0.8)
    ax.axvline(0, color=GREY, ls=":", lw=1)
    ax.text(0.5, ax.get_ylim()[1] * 0.95, "peak (t0)", color=GREY, fontsize=9.5)
    ax.set_xlabel("days from peak (MJD − t0)")
    ax.set_ylabel("flux (zero point 27.5, AB)")
    ax.set_title(f"Demo supernova {name}: measured points (dots) and the fitted SALT3 model (lines)")
    ax.legend(frameon=False)
    return _save(fig, "lightcurve")


def stretch_colour():
    import sncosmo

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    t = np.linspace(-15, 45, 300)
    for x1, col in ((-2, BLUE), (0, GREY), (2, ORANGE)):
        m = sncosmo.Model(source="salt3")
        m.set(z=0.05, t0=0, x0=1e-3, x1=x1, c=0)
        f = m.bandflux("bessellb", t, zp=27.5, zpsys="ab")
        axes[0].plot(t, f / f.max(), color=col, lw=2, label=f"x1 = {x1:+d}")
    axes[0].set_title("Stretch x1: how long the explosion lasts")
    axes[0].set_xlabel("days from peak")
    axes[0].set_ylabel("brightness (peak of x1=0 → 1)")
    axes[0].legend(frameon=False)
    for c, col in ((-0.1, BLUE), (0.0, GREY), (0.1, RED)):
        m = sncosmo.Model(source="salt3")
        m.set(z=0.05, t0=0, x0=1e-3, x1=0, c=c)
        ref = sncosmo.Model(source="salt3")
        ref.set(z=0.05, t0=0, x0=1e-3, x1=0, c=0)
        f = m.bandflux("bessellb", t, zp=27.5, zpsys="ab")
        f0 = ref.bandflux("bessellb", t, zp=27.5, zpsys="ab").max()
        axes[1].plot(t, f / f0, color=col, lw=2, label=f"c = {c:+.1f}")
    axes[1].set_title("Colour c: redder (c > 0) looks dimmer")
    axes[1].set_xlabel("days from peak")
    axes[1].legend(frameon=False)
    return _save(fig, "stretch_colour")


def tripp_waterfall(f):
    t, i = f["t"], 0
    a, b, M = f["alpha"], f["beta"], f["M"]
    bias = float(t["biascor"][i]) if "biascor" in t else 0.0
    mb, x1, c = float(t["mb"][i]), float(t["x1"][i]), float(t["c"][i])
    small = [("+ α·x1", a * x1), ("− β·c", -b * c), ("− bias corr.", -bias)]
    mu = mb - M + sum(v for _, v in small)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    a1.bar([0, 1, 2], [mb, -M, mu], color=[BLUE, GREEN, PURPLE], width=0.6)
    for k, (v, s) in enumerate(((mb, f"{mb:.4f}"), (-M, f"+{-M:.3f}"), (mu, f"{mu:.4f}"))):
        a1.text(k, v + 0.6, s, ha="center", fontsize=10)
    a1.set_xticks([0, 1, 2], ["m_B (measured\nbrightness)", "− M\n(= +19.253)", "μ\n(distance modulus)"])
    a1.set_ylim(0, mu + 4)
    a1.set_ylabel("magnitudes")
    a1.set_title("The big steps")
    vals = [v * 1000 for _, v in small]
    a2.bar(range(3), vals, color=[GREEN if v >= 0 else RED for v in vals], width=0.6)
    for k, v in enumerate(vals):
        a2.text(k, v + (3 if v >= 0 else -9), f"{v:+.1f}", ha="center", fontsize=10)
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set_xticks(range(3), [s for s, _ in small])
    a2.set_ylabel("milli-magnitudes (0.001 mag)")
    a2.set_ylim(min(vals) - 20, max(vals) + 20)
    a2.set_title("The small corrections (zoomed in)")
    fig.suptitle(f"Tripp relation for the real supernova {f['names'][0]}", fontweight="bold")
    return _save(fig, "tripp")


def lc_terms(f):
    t, i, a, b = f["t"], 0, f["alpha"], f["beta"]
    terms = [
        ("σ²(m_B)", t["mb_err"][i] ** 2),
        ("α²σ²(x1)", a**2 * t["x1_err"][i] ** 2),
        ("β²σ²(c)", b**2 * t["c_err"][i] ** 2),
        ("+2α·cov(m_B,x1)", 2 * a * t["cov_mb_x1"][i]),
        ("−2β·cov(m_B,c)", -2 * b * t["cov_mb_c"][i]),
        ("−2αβ·cov(x1,c)", -2 * a * b * t["cov_x1_c"][i]),
    ]
    total = sum(v for _, v in terms)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ys = [v for _, v in terms] + [total]
    labs = [n for n, _ in terms] + ["total σ²_lc"]
    cols = [GREEN if v >= 0 else RED for v in ys[:-1]] + [PURPLE]
    ax.bar(range(len(ys)), ys, color=cols, width=0.62)
    for k, v in enumerate(ys):
        ax.text(k, v + (0.0004 if v >= 0 else -0.0011), f"{v:+.6f}", ha="center", fontsize=9)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(range(len(ys)), labs, fontsize=9.5)
    ax.set_ylabel("mag²")
    ax.set_title(f"Light-curve error of {f['names'][0]}: green adds, red takes away (links between m_B, x1, c)")
    return _save(fig, "lc_terms")


def stat_stack(f):
    names = [
        f"{n}\n({f['survey_names'].get(s, s)}, z={z:.3f})"
        for n, s, z in zip(f["names"], f["surveys"], f["t"]["z"], strict=True)
    ]
    comps = list(f["stat"].items())
    cols = [BLUE, GREY, GREEN, ORANGE, PURPLE, RED]
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(names))
    for (k, v), c in zip(comps, cols[: len(comps)], strict=True):
        ax.bar(range(len(names)), v, bottom=bottom, color=c, label=k.replace("_", " "), width=0.6)
        bottom += v
    for k, v in enumerate(bottom):
        ax.text(k, v + 0.0004, f"{v:.6f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(len(names)), names, fontsize=9.5)
    ax.set_ylabel("error² (mag²)")
    ax.set_title("Statistical error² of each supernova = the sum of its own error sources (the diagonal of C_stat)")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_ylim(0, bottom.max() * 1.35)
    return _save(fig, "stat_stack")


def _annot_heat(ax, M, labels, fmt="{:.2e}", cmap="Blues", vmin=None, vmax=None, title=""):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(
                j,
                i,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(v) > 0.6 * (vmax if vmax else np.abs(M).max()) else "black",
            )
    ax.set_xticks(range(len(labels)), labels, fontsize=9, rotation=30)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_title(title, fontsize=11)
    return im


def sys_vectors(f):
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    names = f["names"]
    sys = [(n, v) for n, _, vecs, _ in f["sys"] for v in vecs[:1]]
    # calibration has one vector per survey: show the total shift each SN gets from its own survey
    calib = next(s for s in f["sys"] if s[0] == "calibration")
    rows = [("calibration\n(own survey)", np.sum(calib[2], axis=0))] + [
        (n.replace("_", " "), v) for n, _, vecs, _ in f["sys"] if n != "calibration" for v in vecs
    ]
    w = 0.8 / len(names)
    cols = [BLUE, GREEN, ORANGE, PURPLE]
    for k, n in enumerate(names):
        ax.bar(np.arange(len(rows)) + (k - 1.5) * w, [r[1][k] for r in rows], width=w, color=cols[k], label=n)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5)
    ax.set_ylabel("Δμ for a 1σ shift (mag)")
    ax.set_title("Systematics: how much each supernova's distance moves when one common cause shifts by 1σ")
    ax.legend(frameon=False, fontsize=9, ncol=4)
    del sys
    return _save(fig, "sys_vectors")


def assembly(f):
    lab = f["names"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    vmax = f["C"].max()
    _annot_heat(axes[0], f["C_stat"], lab, "{:.5f}", vmax=vmax, title="C_stat (own errors)")
    _annot_heat(
        axes[1],
        f["C_sys"] * 1e6,
        lab,
        "{:.1f}",
        cmap="RdBu_r",
        vmin=-200,
        vmax=200,
        title="C_sys × 10⁻⁶ (shared errors)",
    )
    _annot_heat(axes[2], f["C"], lab, "{:.6f}", vmax=vmax, title="C = C_stat + C_sys")
    fig.text(0.355, 0.5, "+", fontsize=26, ha="center", va="center")
    fig.text(0.66, 0.5, "=", fontsize=26, ha="center", va="center")
    return _save(fig, "assembly")


def correlation_fig(f):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = _annot_heat(
        ax, f["corr"], f["names"], "{:.4f}", cmap="RdBu_r", vmin=-1, vmax=1, title="Correlation ρ = C_ij / (σ_i σ_j)"
    )
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, "correlation4")


def validation_flow():
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.set_xlim(0, 11), ax.set_ylim(0, 3.3), ax.axis("off")
    steps = [
        "V1 finite\nno blanks or ∞",
        "V2 symmetric\nC_ij = C_ji",
        "V3 positive\ndiagonal",
        "V4 positive-\ndefinite\n(eigenvalues > 0)",
        "V5 Cholesky\nC = L Lᵀ works",
    ]
    for k, s in enumerate(steps):
        x = 0.15 + k * 2.0
        _box(ax, x, 1.7, 1.7, 1.3, s, LIGHT["green"], GREEN, 10)
        if k:
            _arrow(ax, x - 0.3, 2.35, x, 2.35, GREEN)
    _box(
        ax,
        3.0,
        0.1,
        5.0,
        1.0,
        "any check fails → nearest valid matrix (Higham repair),\nchange reported; all pass → Validation passed",
        LIGHT["grey"],
        GREY,
        10,
    )
    return _save(fig, "validation_flow")


def combos():
    """Error² of SN1, SN2, sum, difference and the ⅔ mix for a good and a broken 2×2 matrix."""

    def var(C, a, b):
        return a * a * C[0, 0] + b * b * C[1, 1] + 2 * a * b * C[0, 1]

    good = np.array([[0.04, 0.01], [0.01, 0.09]])
    bad = np.array([[0.04, 0.07], [0.07, 0.09]])
    mixes = [("SN1", 1, 0), ("SN2", 0, 1), ("SN1 + SN2", 1, 1), ("SN1 − SN2", 1, -1), ("SN1 − ⅔·SN2", 1, -2 / 3)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, C, title in (
        (axes[0], good, "good matrix (shared = 0.01)"),
        (axes[1], bad, "impossible matrix (shared = 0.07)"),
    ):
        v = [var(C, a, b) for _, a, b in mixes]
        ax.bar(range(len(v)), v, color=[GREEN if x > 0 else RED for x in v], width=0.6)
        for k, x in enumerate(v):
            ax.text(k, x + (0.006 if x >= 0 else -0.02), f"{x:+.4f}", ha="center", fontsize=9.5)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(range(len(v)), [m[0] for m in mixes], fontsize=9.5)
        ax.set_title(title)
    axes[0].set_ylabel("error² of the mix (mag²)")
    return _save(fig, "combos")


def cholesky_pieces():
    C = np.array([[0.04, 0.01, 0.02], [0.01, 0.0925, 0.02], [0.02, 0.02, 0.075]])
    L = np.linalg.cholesky(C)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    cols = [BLUE, ORANGE, GREEN]
    for i in range(3):
        left = 0
        for j in range(i + 1):
            w = L[i, j] ** 2
            ax.barh(i, w, left=left, color=cols[j], height=0.55, edgecolor="white")
            if w > 0.008:
                ax.text(
                    left + w / 2, i, f"{L[i, j]:.2f}² = {w:.4f}", ha="center", va="center", fontsize=9, color="white"
                )
            left += w
        ax.text(left + 0.001, i, f"  total {C[i, i]}", va="center", fontsize=9.5)
    ax.set_yticks(range(3), ["SN1", "SN2", "SN3"])
    ax.invert_yaxis()
    ax.set_xlabel("error² (mag²)")
    ax.set_title("Cholesky splits each error² into independent sources: blue = source 1, orange = 2, green = 3")
    ax.set_xlim(0, 0.105)
    return _save(fig, "cholesky")


def condition_curve():
    rho = np.linspace(0, 0.9999, 500)
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.semilogy(rho, (1 + rho) / (1 - rho), color=BLUE, lw=2)
    for r in (0.17, 0.9, 0.99):
        c = (1 + r) / (1 - r)
        ax.plot(r, c, "o", color=ORANGE)
        ax.annotate(f"ρ = {r} → {c:.1f}", (r, c), (r - 0.32, c * 2.2), fontsize=9.5)
    ax.set_xlabel("correlation ρ of two supernovae")
    ax.set_ylabel("condition number")
    ax.set_title("Two near-twin supernovae make the matrix hard to invert: condition = (1 + ρ)/(1 − ρ)")
    return _save(fig, "condition")


def model_lines():
    z = np.geomspace(0.01, 2, 200)
    ref = distance_modulus(z, None, 70.0, 0.3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for om, c in ((0.0, BLUE), (0.3, GREY), (0.349, PURPLE), (1.0, RED)):
        mu = distance_modulus(z, None, 70.0, om)
        axes[0].plot(z, mu, color=c, lw=1.8, label=f"Ωm = {om}")
        axes[1].plot(z, mu - ref, color=c, lw=1.8, label=f"Ωm = {om}")
    axes[0].set_xscale("log"), axes[1].set_xscale("log")
    axes[0].set_xlabel("redshift z"), axes[1].set_xlabel("redshift z")
    axes[0].set_ylabel("predicted μ (mag)")
    axes[1].set_ylabel("difference from Ωm = 0.3 (mag)")
    axes[0].set_title("The model line for different matter densities")
    axes[1].set_title("Ωm bends only the far end of the line")
    axes[1].legend(frameon=False, fontsize=9)
    return _save(fig, "model_lines")


def hubble(B):
    t, fit = B["t"], B["fit"]
    z, mu, s = t["z"].to_numpy(), t["mu"].to_numpy(), B["sig"]
    zz = np.geomspace(z.min() * 0.9, z.max() * 1.1, 300)
    line = distance_modulus(zz, None, 70.0, fit.params["Om0"]) + fit.params["dM"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    surveys = t["survey"].astype(str)
    cols = [BLUE, ORANGE, GREEN, PURPLE]
    for k, sv in enumerate(sorted(surveys.unique())):
        m = (surveys == sv).to_numpy()
        a1.errorbar(z[m], mu[m], s[m], fmt="o", ms=3, lw=0.6, color=cols[k % 4], label=sv, alpha=0.8)
        a2.errorbar(z[m], fit.residuals[m], s[m], fmt="o", ms=3, lw=0.6, color=cols[k % 4], alpha=0.8)
    a1.plot(zz, line, color="black", lw=1.6, label=f"best fit, Ωm = {fit.params['Om0']:.3f}")
    a2.axhline(0, color="black", lw=1.2)
    a1.set_xscale("log")
    a1.set_ylabel("distance modulus μ")
    a2.set_ylabel("residual\n(dot − line)")
    a2.set_xlabel("redshift z")
    a1.legend(frameon=False, fontsize=9)
    a1.set_title("Hubble diagram of demo level B (401 SNe): dots with error bars, the fitted line, and the gaps")
    return _save(fig, "hubble")


def chi2_scan(B):
    g, s, fit = B["grid"], B["scan"], B["fit"]
    best, err = fit.params["Om0"], fit.errors["Om0"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(g, s, color=BLUE, lw=2)
    ax.axhline(s.min() + 1, color=ORANGE, ls="--", lw=1.2)
    ax.axvspan(best - err, best + err, color=LIGHT["orange"])
    ax.axvline(best, color=PURPLE, lw=1.2)
    ax.text(
        best,
        s.min() + 24,
        f"minimum: Ωm = {best:.3f}\nχ² = {fit.chi2:.1f}",
        fontsize=10,
        ha="center",
        bbox=dict(fc="white", ec="none", alpha=0.9),
    )
    ax.text(g[2], s.min() + 1.8, "χ²(min) + 1  → the ± range", color=ORANGE, fontsize=9.5)
    ax.set_xlabel("Ωm tried")
    ax.set_ylabel("χ² (best dM for each Ωm)")
    ax.set_ylim(s.min() - 3, s.min() + 40)
    ax.set_title("The fit tries Ωm values and keeps the lowest χ²; the ± is where χ² rises by 1")
    return _save(fig, "chi2_scan")


def pulls(B):
    p = B["pulls"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(p, bins=np.linspace(-4, 4, 33), density=True, color=LIGHT["blue"], edgecolor=BLUE)
    x = np.linspace(-4, 4, 300)
    ax.plot(x, np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi), color=ORANGE, lw=2, label="expected if errors are honest")
    inside = np.mean(np.abs(p) < 1) * 100
    ax.set_xlabel("pull = (dot − line) ÷ error")
    ax.set_ylabel("share of supernovae")
    ax.set_title(f"Pulls of the 401 demo SNe: {inside:.0f}% lie within ±1 error (68% expected)")
    ax.legend(frameon=False)
    return _save(fig, "pulls")


def budget(B):
    b = B["budget"].sort_values("rms_sigma_mag")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(
        b["component"].str.replace("_", " "),
        b["rms_sigma_mag"],
        color=[BLUE if k == "statistical" else ORANGE for k in b["kind"]],
    )
    for y, v in enumerate(b["rms_sigma_mag"]):
        ax.text(v + 0.001, y, f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlabel("typical (RMS) contribution to σμ (mag)")
    ax.set_title("Error budget of demo level B: blue = statistical, orange = systematic")
    return _save(fig, "budget")


def median_fig(B):
    s = np.sort(B["sig"])
    med = np.median(s)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(np.arange(1, len(s) + 1), s, color=BLUE, lw=2)
    ax.axhline(med, color=ORANGE, ls="--")
    ax.axvline(len(s) / 2 + 0.5, color=ORANGE, ls=":")
    ax.text(len(s) * 0.02, med + 0.025, f"median = {med:.3f} mag (the middle supernova)", color=ORANGE, fontsize=10)
    ax.set_xlabel("supernovae sorted from smallest to largest error")
    ax.set_ylabel("total error σμ (mag)")
    ax.set_title(f"Median σμ: line up all {len(s)} errors and take the middle one")
    return _save(fig, "median")


def merge_blocks():
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.set_xlim(0, 10), ax.set_ylim(0, 10), ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 4), 6, 6, fc=LIGHT["blue"], ec=BLUE, lw=1.5))
    ax.add_patch(plt.Rectangle((6, 0), 4, 4, fc=LIGHT["green"], ec=GREEN, lw=1.5))
    ax.add_patch(plt.Rectangle((6, 4), 4, 6, fc=LIGHT["orange"], ec=ORANGE, lw=1.5))
    ax.add_patch(plt.Rectangle((0, 0), 6, 4, fc=LIGHT["orange"], ec=ORANGE, lw=1.5))
    ax.text(3, 7, "published matrix\n(kept as it is)", ha="center", va="center", fontsize=10.5)
    ax.text(8, 2, "new SNe\n(built by sncov)", ha="center", va="center", fontsize=10.5)
    ax.text(8, 7, "cross block X\nshared\nsystematics", ha="center", va="center", fontsize=10)
    ax.text(3, 2, "Xᵀ", ha="center", va="center", fontsize=12)
    ax.set_title("Merging: one bigger matrix", fontsize=11)
    return _save(fig, "merge")


def make_all(F):
    out = {
        "flow": flow_overview(),
        "candle": candle(),
        "lightcurve": lightcurve(F["A"]),
        "stretch": stretch_colour(),
        "tripp": tripp_waterfall(F["four"]),
        "lc_terms": lc_terms(F["four"]),
        "stat_stack": stat_stack(F["four"]),
        "sys_vectors": sys_vectors(F["four"]),
        "assembly": assembly(F["four"]),
        "corr4": correlation_fig(F["four"]),
        "validation_flow": validation_flow(),
        "combos": combos(),
        "cholesky": cholesky_pieces(),
        "condition": condition_curve(),
        "model_lines": model_lines(),
        "hubble": hubble(F["B"]),
        "chi2_scan": chi2_scan(F["B"]),
        "pulls": pulls(F["B"]),
        "budget": budget(F["B"]),
        "median": median_fig(F["B"]),
        "merge": merge_blocks(),
    }
    return out
