"""Publication-quality diagnostic figures (matplotlib, headless).

Colour roles follow a validated, colour-blind-safe palette:
categorical slots blue / orange / aqua, a single-hue blue sequential ramp for
magnitudes (covariance) and a blue <-> red diverging ramp with a neutral grey
midpoint for signed quantities (correlation).
"""

from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .cosmo import distance_modulus
from .validation import correlation

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"

SEQ = LinearSegmentedColormap.from_list(
    "sncov_seq", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIV = LinearSegmentedColormap.from_list(
    "sncov_div", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f3a5a4", "#e34948", "#9c1f1f"]
)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _fig(w=7.5, h=4.5, **kw):
    # constrained layout is computed once at draw time; saving with bbox_inches="tight"
    # would render every figure twice
    kw.setdefault("layout", "constrained")
    fig = plt.figure(figsize=(w, h), facecolor=SURFACE, **kw)
    return fig


def hubble_diagram(z, mu, err, fit=None, zhel=None, H0: float = 70.0, title: str = "Hubble diagram"):
    z = np.asarray(z, float)
    mu = np.asarray(mu, float)
    err = np.asarray(err, float)
    fig = _fig(7.5, 6.0)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.3])
    ax = fig.add_subplot(gs[0])
    axr = fig.add_subplot(gs[1], sharex=ax)
    Om0, dM, w0 = 0.3, 0.0, -1.0
    if fit is not None:
        Om0 = fit.params["Om0"]
        dM = fit.params["dM"]
        w0 = fit.params.get("w0", -1.0)
    else:
        dM = float(np.median(mu - distance_modulus(z, zhel, H0, Om0)))
    model = distance_modulus(z, zhel, H0, Om0, w0) + dM
    zz = np.geomspace(max(z.min() * 0.8, 1e-3), z.max() * 1.15, 300)
    for a in (ax, axr):
        _style(a)
    ax.errorbar(
        z,
        mu,
        yerr=err,
        fmt="o",
        ms=3.5,
        color=S1,
        ecolor=S1,
        elinewidth=0.6,
        alpha=0.75,
        mec=SURFACE,
        mew=0.4,
        label="supernovae",
        zorder=3,
    )
    lab = "model" if fit is None else f"best fit ({fit.model}, Ωm = {Om0:.3f})"
    ax.plot(zz, distance_modulus(zz, None, H0, Om0, w0) + dM, color=S2, lw=2, label=lab, zorder=4)
    ax.set_ylabel("distance modulus μ [mag]")
    ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    ax.set_title(title, loc="left", fontsize=12)
    plt.setp(ax.get_xticklabels(), visible=False)
    axr.errorbar(
        z,
        mu - model,
        yerr=err,
        fmt="o",
        ms=3,
        color=S1,
        ecolor=S1,
        elinewidth=0.5,
        alpha=0.6,
        mec=SURFACE,
        mew=0.3,
        zorder=3,
    )
    axr.axhline(0, color=S2, lw=1.5)
    axr.set_ylabel("residual")
    axr.set_xlabel("redshift z")
    return fig


def matrix_image(C, z=None, kind: str = "correlation", title: Optional[str] = None):
    """Heat map of the covariance ('covariance') or correlation ('correlation')
    matrix, SNe ordered by redshift."""
    C = np.asarray(C, float)
    order = np.argsort(z) if z is not None else np.arange(C.shape[0])
    M = C[np.ix_(order, order)]
    fig = _fig(6.4, 5.4)
    ax = fig.add_subplot(111)
    ax.set_facecolor(SURFACE)
    if kind == "correlation":
        M = correlation(M)
        im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
        cl = "correlation coefficient ρ"
    else:
        vmax = np.percentile(np.abs(M), 99.5) or np.max(np.abs(M))
        im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=vmax, interpolation="nearest")
        cl = "covariance [mag²]"
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cl, color=INK2, fontsize=9)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_xlabel("SN index (sorted by z)", color=INK)
    ax.set_ylabel("SN index (sorted by z)", color=INK)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        title or ("Correlation matrix" if kind == "correlation" else "Covariance matrix"),
        loc="left",
        fontsize=12,
        color=INK,
    )
    return fig


def error_budget(budget_df, title: str = "Error budget (RMS per supernova)"):
    df = budget_df.sort_values("rms_sigma_mag")
    fig = _fig(7.5, 0.42 * len(df) + 1.4)
    ax = fig.add_subplot(111)
    _style(ax)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    colors = [S1 if k == "statistical" else S2 for k in df["kind"]]
    y = np.arange(len(df))
    ax.barh(y, df["rms_sigma_mag"], color=colors, height=0.62, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.set_yticks(y, df["component"].str.replace("_", " "))
    for yi, v in zip(y, df["rms_sigma_mag"], strict=True):
        ax.text(v, yi, f"  {v:.4f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("RMS σ_μ contribution [mag]")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=S1, label="statistical"), Patch(color=S2, label="systematic")],
        frameon=False,
        fontsize=9,
        labelcolor=INK2,
        loc="lower right",
    )
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_xlim(0, df["rms_sigma_mag"].max() * 1.25 if len(df) else 1)
    return fig


def errors_vs_z(z, err_stat, err_sys, title: str = "Diagonal uncertainty vs redshift"):
    fig = _fig(7.5, 4.2)
    ax = fig.add_subplot(111)
    _style(ax)
    ax.scatter(z, err_stat, s=14, color=S1, edgecolor=SURFACE, linewidth=0.4, label="statistical", zorder=3)
    ax.scatter(z, err_sys, s=14, color=S2, edgecolor=SURFACE, linewidth=0.4, label="systematic", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("redshift z")
    ax.set_ylabel("σ_μ [mag]")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    ax.set_title(title, loc="left", fontsize=12)
    return fig


def eigen_spectrum(C, title: str = "Eigenvalue spectrum"):
    w = np.sort(np.linalg.eigvalsh(0.5 * (C + C.T)))[::-1]
    fig = _fig(7.5, 3.8)
    ax = fig.add_subplot(111)
    _style(ax)
    ax.plot(np.arange(1, w.size + 1), np.clip(w, 1e-300, None), color=S1, lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("eigenvalue [mag²]")
    ax.set_title(title, loc="left", fontsize=12)
    return fig


def save(fig, path, dpi: int = 150):
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return path
