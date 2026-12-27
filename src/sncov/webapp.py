"""The pages of the web application (Streamlit). Started with ``sncov app``; app.py calls :func:`main` for every page run."""

from __future__ import annotations

import copy
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from sncov import __version__
from sncov.config import Config
from sncov.pipeline import PipelineError, run
from sncov.readers import LoadedMatrix, dust_missing, load, rows_left_out
from sncov.schema import DataLevel, what_is_missing
from sncov.validation import correlation
from sncov.workfolder import new_folder

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
DIV = [
    [0.0, "#104281"],
    [0.17, "#3987e5"],
    [0.33, "#9ec5f4"],
    [0.5, "#f0efec"],
    [0.67, "#f3a5a4"],
    [0.83, "#e34948"],
    [1.0, "#9c1f1f"],
]
SEQ = [
    [0.0, "#fcfcfb"],
    [0.15, "#cde2fb"],
    [0.3, "#9ec5f4"],
    [0.45, "#6da7ec"],
    [0.6, "#3987e5"],
    [0.75, "#256abf"],
    [0.9, "#184f95"],
    [1.0, "#0d366b"],
]
PARAM_COLS = ["name", "survey", "z", "mb", "mb_err", "x1", "x1_err", "c", "c_err", "cov_mb_x1", "cov_mb_c", "cov_x1_c"]
PALETTE = [S1, S2, S3, "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
KEY_FIELDS = [
    "name",
    "survey",
    "z",
    "zhel",
    "zerr",
    "mb",
    "mb_err",
    "x0",
    "x0_err",
    "x1",
    "x1_err",
    "c",
    "c_err",
    "cov_mb_x1",
    "cov_mb_c",
    "cov_x1_c",
    "mu",
    "mu_err",
    "host_logmass",
    "mwebv",
    "biascor",
    "time",
    "band",
    "flux",
    "fluxerr",
    "mag",
    "magerr",
    "zp",
]

M1 = "Light-curve parameter covariance matrix"  # Matrix 1, C_eta: errors of m_B, x1, c
M2 = "Distance modulus covariance matrix"  # Matrix 2, C_mu: errors of mu
TABS = [
    "1 · Light curves",
    "2 · m_B, x1, c",
    "3 · Matrix 1",
    "4 · Distances",
    "5 · Matrix 2",
    "Checks",
    "Downloads",
    "Help",
]
START = {"A": "raw light curves", "B": "light-curve parameters (m_B, x1, c)", "C": "distance moduli (μ)"}


# ---------------------------------------------------------------- helpers
def _workdir() -> Path:
    """The folder of this session. It is deleted when the session ends."""
    if "workdir" not in st.session_state:
        st.session_state.workdir = new_folder()
    return Path(st.session_state.workdir.name)


def _save_uploads(files, sub: str):
    """Write the uploaded files to a folder of this session and return their paths, in the same order."""
    d = _workdir() / sub
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files or []:
        name = Path(f.name).name  # strip any directory components
        p, k = d / name, 2
        while p in paths:  # two files with one name (night1/lc.csv, night2/lc.csv): keep both
            p, k = d / f"{Path(name).stem} ({k}){Path(name).suffix}", k + 1
        p.write_bytes(f.getbuffer())
        paths.append(p)
    return paths


def _plotly_layout(fig, height=480):
    # No in-figure title: Plotly's toolbar sits in the same strip and covers long
    # titles on narrow screens. Titles are drawn by _chart() as page text instead.
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=36, b=10),
        font=dict(family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False, automargin=True)
    return fig


def _chart(fig, title: str, height: int = 480, caption: str = ""):
    """Title as page text, then the chart (full width of its container)."""
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)
    st.plotly_chart(_plotly_layout(fig, height), width="stretch", config={"displaylogo": False})


def _zip_dir(d: Path, dest: Path) -> Path:
    """Zip every file of `d` into `dest` (written next to `d`, never inside it).

    Written once per build in the background: zipping a large sample (Union3: ~300 MB of
    matrices) takes tens of seconds, far too long to repeat on every rerun of the page."""
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:  # matrices barely compress
        for p in sorted(d.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(d))
    tmp.replace(dest)
    return dest


def _size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def _reader(p: Path):
    """Read the file only when its download button is clicked, not on every rerun."""
    return lambda: p.read_bytes()


# ---------------------------------------------------------------- sidebar: configuration
def sidebar_config():
    """Settings panel.  Returns (config, place for the download button, key tag of the loaded config)."""
    st.sidebar.title("Settings")
    up = st.sidebar.file_uploader("Load a YAML config (optional)", type=["yaml", "yml"], key="cfgup")
    base = Config()
    if up is not None:
        try:
            base = Config.from_dict(yaml.safe_load(up.getvalue()) or {})
            st.sidebar.success("config loaded")
        except Exception as e:
            st.sidebar.error(f"invalid config: {e}")
    cfg = copy.deepcopy(base)
    # Part of the widget keys below: a newly loaded file must replace the values on screen,
    # otherwise Streamlit keeps the old ones for widgets with the same key.
    tag = hashlib.sha256(base.to_yaml().encode()).hexdigest()[:10]
    s, u = cfg.standardization, cfg.uncertainties

    with st.sidebar.expander("Absolute magnitude and scatter"):
        st.caption("μ = m_B − M + α·x1 − β·c + δ_host − δ_bias. α and β are chosen in **1 · Light curves**.")
        s.M = st.number_input("M (absolute magnitude)", value=float(s.M), step=0.01, format="%.4f")
        is_fit = isinstance(s.sigma_int, str)
        fit_sig = st.checkbox(
            "Fit σ_int per sample",
            value=is_fit,
            help="Sets each sample's intrinsic scatter so its Hubble residuals have χ²/dof = 1 "
            "(standard Pantheon+/JLA practice). Use when samples differ in scatter, e.g. Union3.",
        )
        if fit_sig:
            s.sigma_int = "fit"
            st.caption("σ_int is fitted for each sample when you build.")
        else:
            per = {k: v for k, v in s.sigma_int.items() if k != "default"} if isinstance(s.sigma_int, dict) else {}
            si = s.sigma_int.get("default", 0.1) if isinstance(s.sigma_int, dict) else (0.1 if is_fit else s.sigma_int)
            si = st.number_input(
                "σ_int (intrinsic scatter, mag)" + (", other surveys" if per else ""),
                value=float(si),
                step=0.01,
                format="%.3f",
            )
            if per:
                st.caption(
                    "From the config file, per survey: " + ", ".join(f"{k} {float(v):.3f}" for k, v in per.items())
                )
            s.sigma_int = {"default": si, **per} if per else si
        s.gamma = st.number_input("γ host-mass step (mag, 0 = off)", value=float(s.gamma), step=0.01, format="%.3f")
        s.mass_step = st.number_input("mass-step location log M*", value=float(s.mass_step), step=0.1)
    with st.sidebar.expander("Statistical error model"):
        u.sigma_vpec_kms = st.number_input("σ_v peculiar velocity (km/s)", value=float(u.sigma_vpec_kms), step=10.0)
        u.lensing_coeff = st.number_input(
            "lensing coefficient (σ = c·z)", value=float(u.lensing_coeff), step=0.005, format="%.3f"
        )
        u.use_redshift_error = st.checkbox("propagate redshift errors", value=u.use_redshift_error)
        u.level_c_err_is_total = st.checkbox(
            "distance tables: μ errors are already total", value=u.level_c_err_is_total
        )
        u.use_survey_error_model = st.checkbox(
            "use the survey's own error model (COVSCALE, COVADD)",
            value=u.use_survey_error_model,
            help="For Pantheon+ and DES tables: replaces σ_int and lensing with the survey's per-supernova values.",
        )
        cfg.duplicates.enabled = st.checkbox(
            "correlate duplicate SNe (same SN, several surveys)", value=cfg.duplicates.enabled
        )
    with st.sidebar.expander("Quality cuts"):
        c = cfg.cuts
        c.enabled = st.checkbox("apply SALT quality cuts", value=c.enabled)
        c.x1_abs_max = st.number_input("|x1| max", value=float(c.x1_abs_max))
        c.c_min, c.c_max = st.slider("colour range", -1.0, 1.0, (float(c.c_min), float(c.c_max)), 0.05)
        c.z_min = st.number_input("z min", value=float(c.z_min), step=0.005, format="%.3f")
    with st.sidebar.expander("Systematics"):
        st.caption("Each contributes Δμ Δμᵀ. Entries needing absent columns are skipped and reported.")
        new = []
        for spec in cfg.systematics:
            spec = dict(spec)
            on = st.checkbox(
                spec.get("name", spec.get("type")),
                value=spec.get("enabled", True),
                help=spec.get("doc", ""),
                key=f"sys_on_{tag}_{spec.get('name')}",
            )
            spec["enabled"] = on
            key = "fraction" if "fraction" in spec else "sigma" if "sigma" in spec else None
            if key and on:
                spec[key] = st.number_input(
                    f"  {key}", value=float(spec[key]), format="%.6g", key=f"sys_{tag}_{spec.get('name')}_{key}"
                )
            new.append(spec)
        cfg.systematics = new
    with st.sidebar.expander("Fit of α and β"):
        f = cfg.fit
        f.enabled = st.checkbox(
            "fit α and β with the matrix",
            value=f.enabled,
            help="Uses the covariance matrix of m_B, x1, c, rebuilt for every trial α, β. Off: the values "
            "entered on the first page are used.",
        )
        f.z_min = st.number_input(
            "lowest redshift used to find α and β",
            value=float(f.z_min),
            step=0.005,
            format="%.3f",
            help="Closer supernovae have their own motion, which hides the distance. They stay in the matrix.",
        )
    with st.sidebar.expander("Light-curve fitting (raw photometry)"):
        lc = cfg.lightcurve
        models = list(dict.fromkeys(["salt3", "salt2", "salt3-nir", lc.model]))
        lc.model = st.selectbox("SALT model", models, index=models.index(lc.model))
        prefixes = list(dict.fromkeys(["sdss", "des", "lsst", "ztf", "ps1", "megacampsf", lc.band_prefix]))
        lc.band_prefix = st.selectbox(
            "single-letter band system", prefixes, index=prefixes.index(lc.band_prefix), help="'g' becomes e.g. 'desg'"
        )
        bm = st.text_area(
            "band map (raw = sncosmo name, one per line)",
            value="\n".join(f"{k} = {v}" for k, v in lc.band_map.items()),
            placeholder="g = desg\nB = bessellb",
        )
        lc.band_map = {a.split("=")[0].strip(): a.split("=")[1].strip() for a in bm.splitlines() if "=" in a}
        lc.mw_dust = st.checkbox("Milky Way dust (MWEBV)", value=lc.mw_dust)
    save = st.sidebar.container()  # filled by main(), when the choices on the first page are known
    st.sidebar.caption(f"sncov {__version__}")
    return cfg, save, tag


def _alpha_beta_choice(cfg: Config, tag: str) -> None:
    """The two ways to get alpha and beta: fitted from the uploaded supernovae, or published values."""
    s, f = cfg.standardization, cfg.fit
    was = 0 if f.fit_alpha_beta is not False and f.use_fitted_alpha_beta else 1
    how = st.radio(
        "How to get α and β",
        [0, 1],
        index=was,
        horizontal=True,
        key=f"ab_how_{tag}",
        format_func=["Fit them from these supernovae", "Use published values"].__getitem__,
        help="α and β correct the brightness for stretch and colour: μ = m_B − M + α·x1 − β·c. "
        "Not used when starting from distances.",
    )
    if how != was:  # a config file may fit them only for comparison: keep that
        f.fit_alpha_beta, f.use_fitted_alpha_beta = ("auto", True) if how == 0 else (False, False)
    c1, c2 = st.columns(2)
    word = "starting value" if how == 0 else "published value"
    s.alpha = c1.number_input(
        f"α (stretch), {word}", value=float(s.alpha), step=0.005, format="%.4f", key=f"alpha_{tag}"
    )
    s.beta = c2.number_input(f"β (colour), {word}", value=float(s.beta), step=0.05, format="%.4f", key=f"beta_{tag}")
    if how == 0:
        st.caption(f"Needs {f.min_sn} or more supernovae. With fewer, the two values above are used.")
        return
    c1, c2 = st.columns(2)
    s.alpha_err = c1.number_input(
        "error of α (0 = leave out)",
        min_value=0.0,
        value=float(s.alpha_err),
        step=0.001,
        format="%.4f",
        key=f"alpha_err_{tag}",
    )
    s.beta_err = c2.number_input(
        "error of β (0 = leave out)",
        min_value=0.0,
        value=float(s.beta_err),
        step=0.01,
        format="%.4f",
        key=f"beta_err_{tag}",
    )
    st.caption(
        "Best for a small first sample. Published examples: JLA 0.141 ± 0.006 and 3.101 ± 0.075; Pantheon+ "
        "0.148 ± 0.004 and 3.09 ± 0.04. The errors move all distances together, so they enter Matrix 2 as a shared error."
    )


def _method_choice(cfg: Config, tag: str) -> None:
    """The two ways from light curves to distances: SALT (then alpha, beta) or a direct fit."""
    lc = cfg.lightcurve
    names = {
        "salt": "SALT (m_B, x1, c, then the distance)",
        "direct": "Direct (the distance straight from the light curve)",
    }
    lc.method = st.radio(
        "Method",
        list(names),
        index=list(names).index(lc.method),
        horizontal=True,
        key=f"method_{tag}",
        format_func=names.get,
        help="Only for raw light curves. Build once with each method to see both "
        "results side by side in 4 · Distances.",
    )
    st.caption(
        "Builds Matrix 1 and Matrix 2. The usual method of today's large surveys."
        if lc.method == "salt"
        else "Uses MLCS2k2 (Jha, Riess & Kirshner 2007). No m_B, x1, c, no α, β and no Matrix 1; Matrix 2 is built from the "
        "errors of the distances. For nearby supernovae (redshift below about 0.15). The first use downloads the model (95 MB)."
    )


def _filter_curves(files, cfg: Config) -> None:
    """Read the uploaded filter curves into the settings and show them."""
    from sncov.filters import effective_wavelength, load_filter_file, merge_filters

    own = cfg.lightcurve.filters
    for u in files or []:
        try:
            merge_filters(own, load_filter_file(u.name, u.getvalue()))
        except Exception as e:
            st.error(f"**{u.name}** — cannot read this filter curve: {e}")
    if own:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "filter": k,
                        "centre (Å)": round(effective_wavelength(c)),
                        "from (Å)": round(c["wave"][0]),
                        "to (Å)": round(c["wave"][-1]),
                        "highest transmission": max(c["trans"]),
                    }
                    for k, c in own.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Check that the centres are right: the wavelength unit (Å, nm or µm) is recognised from the numbers."
        )


def _filter_check(cfg: Config, lcs) -> None:
    """Say which bands of the data use the telescope's own curves, and which do not."""
    lc = cfg.lightcurve
    if not lc.filters or not lcs:
        return
    bands = sorted({b for x in lcs for b in x.bands})
    mine = [b for b in bands if lc.band_map.get(b, b) in lc.filters]
    rest = [b for b in bands if b not in mine]
    if mine:
        st.success("Your own filter curves are used for: " + ", ".join(mine))
    if rest:
        st.warning(
            "No uploaded curve for: " + ", ".join(rest) + ". Built-in filters are tried for these. The curve must "
            "have the same name as in the light curves (capital letters matter), or be linked in the side panel: "
            "Light-curve fitting → band map."
        )


# ---------------------------------------------------------------- main
def _start(res) -> str:
    """Where the analysis started: A raw light curves, B light-curve parameters, C distances."""
    return "A" if res.lc_fits is not None else res.level.value


def _tiles(items):
    """Row of small cards: (label, value, note)."""
    st.markdown(
        "<div class='sncov-tiles'>"
        + "".join(
            f"<div class='sncov-tile'><div class='l'>{a}</div><div class='v'>{b}</div><div class='s'>{n}</div></div>"
            for a, b, n in items
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def _steps(res, method="salt"):
    """The analysis from start to end, with what has been done."""
    direct = (res.method if res is not None else method) == "direct"
    first = {None: 0, "A": 0, "B": 1, "C": 3}[_start(res) if res is not None else None]
    steps = [
        ("Light curves", "brightness against time"),
        ("m_B, x1, c", "peak brightness, stretch and colour, from the SALT fit"),
        ("Matrix 1", "errors of m_B, x1, c"),
        ("Distances μ", "with α and β, fitted or published"),
        ("Matrix 2", "errors of the distances"),
    ]
    if direct:
        steps[1] = ("Direct fit", "distance, shape and dust, from the MLCS2k2 fit")
        steps[3] = ("Distances μ", "straight from the fit, no α, β")
    html = ""
    for i, (a, b) in enumerate(steps):
        # starting from distances: Matrix 1 (step 3) is not needed; the start itself is step `first`
        state = "" if res is None else " · not needed" if i < first or (direct and i == 2) else " · done ✓"
        html += (
            f"<div class='sncov-tile'{' style=opacity:.5' if 'not' in state else ''}><div class='l'>Step {i + 1}{state}</div>"
            f"<div class='v' style='font-size:19px'>{a}</div><div class='s'>{b}</div></div>"
        )
    st.markdown(f"<div class='sncov-tiles'>{html}</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="SN Covariance Toolkit", page_icon="✦", layout="wide", initial_sidebar_state="collapsed"
    )
    cfg, save, tag = sidebar_config()
    st.markdown(
        "<style>.sncov-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:8px 0 16px}"
        ".sncov-tile{border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:12px 14px}"
        ".sncov-tile .l{font-size:13px;opacity:.7}"
        ".sncov-tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.3}"
        ".sncov-tile .s{font-size:12px;opacity:.7}</style>",
        unsafe_allow_html=True,
    )
    st.header("Supernova Distance Covariance Toolkit")
    st.caption("From a survey's own light curves to the distances and their covariance matrix.")

    res = st.session_state.get("result")
    t_up, t_par, t_m1, t_mu, t_m2, t_chk, t_dl, t_help = st.tabs(TABS)

    with t_up:
        steps_box = st.container()  # filled last: a build in this run changes it
        st.subheader("Upload the light curves")
        files = st.file_uploader(
            "Raw light curves: time, band, flux or magnitude, with errors. Any number of files, "
            "any common format, zip allowed",
            accept_multiple_files=True,
            key="data",
        )
        meta = st.file_uploader(
            "Supernova information (optional): name, redshift, Milky Way dust, host mass",
            accept_multiple_files=True,
            key="meta",
            help="Only needed when the light-curve files do not already hold the redshifts.",
        )
        with st.expander("Your telescope's filter curves (optional)"):
            st.markdown(
                "Needed for a telescope whose filters are not built in (SDSS, DES, LSST, ZTF, Pan-STARRS and others "
                "are). One file per filter with two columns, **wavelength** and **transmission**, named like the "
                "band in the light curves: `g.dat`, `r.dat`. Or one table with the columns filter, wavelength, "
                "transmission. Use the total response: filter, detector and optics together."
            )
            _filter_curves(st.file_uploader("Filter curves", accept_multiple_files=True, key="filters"), cfg)
        with st.expander("No raw light curves? Start from a later step"):
            st.markdown(
                "Published samples often give only the results of the first steps. Upload them here and the "
                "analysis starts from there:\n"
                "- **Light-curve parameters** (z, m_B, x1, c with errors): starts at step 3\n"
                "- **Distance moduli** (z, μ with errors, with or without a matrix): starts at step 4"
            )
            other = st.file_uploader(
                "Parameters or distances, and their covariance matrix if there is one",
                accept_multiple_files=True,
                key="data_other",
            )
            supplied = st.selectbox(
                "An uploaded N×N matrix is…",
                ["auto", "total", "systematic", "ignore"],
                help="auto: total for distances, systematic for light-curve parameters",
            )
        with st.expander("Combine with a published sample (optional)"):
            st.caption(
                "Adds your supernovae to a published table and matrix, "
                "e.g. Pantheon+SH0ES.dat and Pantheon+SH0ES_STAT+SYS.cov."
            )
            b1, b2 = st.columns(2)
            base_tab = b1.file_uploader("published table", key="btab")
            base_cov = b2.file_uploader("published matrix", key="bcov")
            if (base_tab is None) != (base_cov is None):
                st.warning("Both files are needed: the table and its matrix.")
            st.caption(
                "The published distances were made with published α and β, so your distances use the values from the "
                "settings below too, and not values fitted to your supernovae."
            )
        paths = _save_uploads(files, "data") + _save_uploads(other, "data_other")
        mpaths = _save_uploads(meta, "meta")
        overrides = dict(cfg.columns)

        detected = []
        if paths:
            st.subheader("Your files")
            for p in paths:
                try:
                    items = load(p, overrides=cfg.columns, prefer=cfg.prefer_level)
                except Exception as e:
                    st.error(f"**{p.name}** — cannot read: {e}")
                    continue
                detected.extend(items)
                for j, it in enumerate(items):
                    if isinstance(it, LoadedMatrix):
                        st.info(f"**{p.name}** — {it.fmt}: {it.matrix.shape[0]}×{it.matrix.shape[1]} matrix")
                        continue
                    lvl = it.level
                    icon = "✅" if lvl is not DataLevel.UNKNOWN else "⚠️"
                    n = len(it.lightcurves) if lvl is DataLevel.LIGHTCURVE else len(it.df)
                    with st.expander(
                        f"{icon} **{p.name}** — {it.fmt} · {START.get(lvl.value, 'not recognised')} · "
                        f"{n} {'light curves' if lvl is DataLevel.LIGHTCURVE else 'rows'}",
                        expanded=lvl is DataLevel.UNKNOWN,
                    ):
                        if lvl is DataLevel.UNKNOWN:
                            st.warning(
                                f"Columns not recognised. Missing {what_is_missing(it.df)}. "
                                "Say below which column holds what."
                            )
                        for note in it.notes:
                            st.caption("• " + note)
                        src_cols = (
                            ["—"]
                            + [str(c) for c in it.mapping.keys()]
                            + [str(c) for c in it.df.columns if c not in it.mapping.values()]
                        )
                        inv = {v: k for k, v in it.mapping.items()}
                        cols = st.columns(4)
                        shown = [
                            f
                            for f in KEY_FIELDS
                            if lvl is DataLevel.UNKNOWN or inv.get(f, "—") != "—" or f in it.df.columns
                        ]
                        for i, fld in enumerate(shown):
                            cur = inv.get(fld, "—")
                            choice = cols[i % 4].selectbox(
                                fld,
                                src_cols,
                                index=src_cols.index(cur) if cur in src_cols else 0,
                                key=f"map_{p.parent.name}_{p.name}_{j}_{fld}",
                            )  # zip: several tables
                            if choice != "—" and choice != cur:
                                overrides[fld] = choice
                        if lvl is DataLevel.LIGHTCURVE:
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "name": lc.name,
                                            "points": len(lc.data),
                                            "bands": ", ".join(lc.bands),
                                            "z": lc.meta.get("z", lc.meta.get("zhel")),
                                        }
                                        for lc in it.lightcurves
                                    ]
                                ),
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.dataframe(it.df.head(50), width="stretch", hide_index=True)
        cfg.columns = overrides
        curves = [lc for it in detected if not isinstance(it, LoadedMatrix) for lc in it.lightcurves]
        _filter_check(cfg, curves)
        if left_out := rows_left_out(curves):
            st.info(left_out)
        if cfg.lightcurve.mw_dust and not mpaths and (no_dust := dust_missing(curves)):
            st.warning(no_dust)  # with an information table, the result says which values are still missing

        st.subheader("From light curves to distances")
        _method_choice(cfg, tag)
        if cfg.lightcurve.method == "salt" or any(
            not isinstance(it, LoadedMatrix) and it.level is DataLevel.SALT for it in detected
        ):
            _alpha_beta_choice(cfg, tag)
        save.download_button("Download this config (YAML)", cfg.to_yaml(), "sncov_config.yaml", "text/yaml")

        with st.expander("Build options"):
            cosmo_model = st.selectbox(
                "Model for the consistency check",
                ["LCDM", "wCDM", "none"],
                help="The check compares the distances with a standard model of the Universe, to test "
                "whether the errors have the right size. none: skips it.",
            )
            want_csv = st.checkbox(
                "Also write CSV matrix",
                value=False,
                help="N×N with SN names; large and slow for big samples. .cov, .npz and .fits are always written.",
            )
            st.caption("All other settings are in the side panel (» at the top left).")
        go_btn = st.button(
            "Build covariance matrix",
            type="primary",
            disabled=not paths,
            width="stretch",
            help="Runs every step, from the light curves to Matrix 2",
        )

        if go_btn:
            import time

            from sncov.timing import format_seconds

            bar = st.progress(0.0, text="starting")
            base = None
            if base_tab is not None and base_cov is not None:
                base = _save_uploads([base_tab], "base") + _save_uploads([base_cov], "base")
            try:
                t_start = time.perf_counter()
                res = run(
                    paths,
                    cfg,
                    metadata=mpaths,
                    base=base,
                    supplied_matrix=supplied,
                    fit_cosmo=cosmo_model != "none",
                    cosmo_model=cosmo_model if cosmo_model != "none" else "LCDM",
                    progress=lambda m, f: bar.progress(min(max(f or 0.0, 0.0), 1.0) * 0.9, text=m),
                )
                out = _workdir() / "output"
                old = st.session_state.get("report_thread")
                if old is not None and old.is_alive():
                    old.join(timeout=60)  # never delete files a previous report is writing
                if out.exists():
                    import shutil

                    shutil.rmtree(out)
                zip_path = _workdir() / "sncov_results.zip"
                zip_path.unlink(missing_ok=True)
                bar.progress(0.93, text="writing matrices and tables")
                res.export_data(out, formats=("cov", "npz", "fits", "csv") if want_csv else ("cov", "npz", "fits"))
                res.wall_seconds = time.perf_counter() - t_start
                # figures + HTML report are not needed to show results: finish them in the background
                import threading

                # "keep": the folder is not deleted before this is done, even if the page is closed
                def _finish(r=res, o=out, z=zip_path, keep=st.session_state.workdir):
                    try:
                        r.export_report(o)
                    except Exception as exc:  # reported in the Downloads tab
                        r.report_error = str(exc)
                    try:  # zip last, so it contains the figures and the report
                        _zip_dir(o, z)
                    except Exception as exc:
                        r.zip_error = str(exc)

                th = threading.Thread(target=_finish, name="sncov-report", daemon=True)
                th.start()
                st.session_state.report_thread = th
                st.session_state.result = res
                st.session_state.lightcurves = [
                    lc for it in detected if not isinstance(it, LoadedMatrix) for lc in it.lightcurves
                ]
                st.session_state.outdir = str(out)
                _remember(res, paths + mpaths)
                bar.progress(1.0, text="done")
                msg = f"Built a {res.covariance.n}×{res.covariance.n} covariance matrix"
                if res.merged is not None:
                    nm = res.merged.n_base + res.merged.n_new
                    msg += f" and merged it with the published sample into a {nm}×{nm} matrix"
                where = (
                    "Now go through the steps above, starting with **2 · m_B, x1, c**."
                    if _start(res) == "A"
                    else "Open **3 · Matrix 1**."
                    if _start(res) == "B"
                    else "Open **4 · Distances**."
                )
                st.success(msg + f" in **{format_seconds(res.wall_seconds)}**. {where}")
            except PipelineError as e:
                st.error(str(e))
            except Exception as e:
                st.exception(e)

        res = st.session_state.get("result")
        with steps_box:
            _steps(res, cfg.lightcurve.method)

    def page(tab, show, *needs):
        with tab:
            if res is None:
                st.info("Nothing here yet. Upload your data in **1 · Light curves** and build.")
            elif show is show_matrix1 and res.method == "direct":
                st.info(
                    "The direct method has no Matrix 1: it does not use m_B, x1 and c. The errors of the distances are in "
                    "**5 · Matrix 2**. To get Matrix 1, choose **SALT** in **1 · Light curves** and build again."
                )
            elif needs and _start(res) not in needs:
                st.info(f"This step was not needed: you started from {START[_start(res)]}.")
            else:
                show(res)

    page(t_par, show_parameters, "A", "B")
    page(t_m1, show_matrix1, "A", "B")
    page(t_mu, show_distances)
    page(t_m2, show_matrix2)
    page(t_chk, show_checks)
    with t_dl:
        if res is None:
            st.info("Nothing to download yet.")
        else:
            th = st.session_state.get("report_thread")
            busy = th is not None and th.is_alive()
            if busy:
                st.info(
                    "⏳ The figures, the HTML report and the zip of everything are still being prepared "
                    "in the background (large samples take up to a minute). The files below are ready now."
                )
                if st.button("Refresh downloads"):
                    st.rerun()
            elif getattr(res, "report_error", None):
                st.warning(f"The figures/report could not be written: {res.report_error}")
            elif "figures & report" in res.timings:
                from sncov.timing import format_seconds

                st.caption(
                    f"Figures and report finished in the background in "
                    f"{format_seconds(res.timings['figures & report'])}."
                )
            show_downloads(
                Path(st.session_state.outdir), _workdir() / "sncov_results.zip", busy, getattr(res, "zip_error", None)
            )
    with t_help:
        show_help()


def _remember(res, paths) -> None:
    """Keep the distances of each method for the same files, to compare the two."""
    if _start(res) != "A":
        return
    sig = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in paths)).hexdigest()
    old = st.session_state.get("by_method")
    keep = old if old and old["files"] == sig else {"files": sig}
    keep[res.method] = dict(
        table=res.covariance.table[["name", "z", "mu", "mu_err_total"]].copy(),
        n=res.covariance.n,
        z_max=res.config.lightcurve.direct_z_max,
    )
    st.session_state.by_method = keep


def _compare_methods() -> None:
    """SALT and direct distances of the same supernovae side by side."""
    both = st.session_state.get("by_method") or {}
    if "salt" not in both or "direct" not in both:
        return
    a, b = both["salt"], both["direct"]
    m = a["table"].drop_duplicates("name").merge(b["table"].drop_duplicates("name"), on="name", suffixes=("", "_d"))
    if len(m) < 3:
        return
    st.subheader("SALT and direct method compared")
    diff = m["mu_d"] - m["mu"]
    valid = m["z"] <= b["z_max"]
    if valid.sum() < 3:  # too few supernovae in the range of the direct method
        valid[:] = True
    shift = float(np.median(diff[valid]))
    err = lambda x: f"typical error {x['table']['mu_err_total'].median():.3f} mag"
    _tiles(
        [
            ("Distances with SALT", f"{a['n']}", err(a)),
            ("Distances direct", f"{b['n']}", err(b)),
            (
                "Scatter between the two",
                f"{float(np.std(diff[valid], ddof=1)):.3f}",
                f"mag, {valid.sum()} supernovae in both" + ("" if valid.all() else f" with z ≤ {b['z_max']:g}"),
            ),
        ]
    )
    fig = go.Figure(
        go.Scatter(
            x=m["z"],
            y=diff - shift,
            mode="markers",
            text=m["name"],
            marker=dict(size=7, color=S1),
            hovertemplate="%{text}<br>z = %{x:.4f}<br>difference %{y:.3f} mag<extra></extra>",
        )
    )
    fig.add_hline(y=0, line=dict(color="#52514e", width=1))
    if m["z"].max() > b["z_max"]:
        fig.add_vline(x=b["z_max"], line=dict(color="#52514e", width=1, dash="dash"))
    fig.update_xaxes(type="log", title="redshift z")
    fig.update_yaxes(title="μ direct − μ SALT [mag]")
    _chart(
        fig,
        "Difference of the two distances",
        340,
        f"The common shift of {shift:+.3f} mag is taken off: the two methods have different zero points."
        + (
            f" Right of the dashed line (z = {b['z_max']:g}) the direct method drifts away: use SALT there."
            if m["z"].max() > b["z_max"]
            else ""
        ),
    )


def show_direct_fit(res):
    """Step 2 with the direct method: the light curves with their MLCS2k2 fit."""
    fits = res.lc_fits.reset_index(drop=True)
    failed = 0 if res.lc_failures is None else len(res.lc_failures)
    st.subheader("Direct fit: distance, shape and dust")
    st.caption(
        "The MLCS2k2 model is fitted to every light curve and gives the distance modulus **μ** itself, together with "
        "the light-curve shape **Δ** (above 0: fades fast and is faint) and the dimming by dust in the host galaxy, "
        f"**A_V**. {len(fits)} light curves fitted, {failed} failed."
    )
    if fits.empty:
        return
    i = st.selectbox(
        "Supernova",
        range(len(fits)),
        format_func=lambda k: f"{fits['name'][k]} · z = {float(fits['z'][k]):.4f}",
        key="lc_pick",
    )
    row = fits.loc[i]
    _tiles(
        [
            ("Distance modulus μ", f"{row['mu']:.3f}", f"± {row['mu_err']:.3f} mag, from the fit alone"),
            ("Shape Δ", f"{row['mlcs_delta']:.3f}", f"± {row['mlcs_delta_err']:.3f}"),
            ("Host dust A_V", f"{row['mlcs_av']:.3f}", f"± {row['mlcs_av_err']:.3f} mag"),
            (
                "Quality of the fit",
                f"{row['chi2'] / row['ndof']:.2f}" if row["ndof"] else "—",
                "χ²/dof: about 1 or below is good",
            ),
        ]
    )
    _light_curve_plot(res, fits, i, "MLCS2k2")
    B = np.array(
        [
            [row["mu_err"] ** 2, row["cov_mu_delta"], row["cov_mu_av"]],
            [row["cov_mu_delta"], row["mlcs_delta_err"] ** 2, row["cov_delta_av"]],
            [row["cov_mu_av"], row["cov_delta_av"], row["mlcs_av_err"] ** 2],
        ]
    )
    lab = ["μ", "Δ", "A_V"]
    st.markdown("**This supernova's own matrix**")
    df = pd.DataFrame(B, index=lab, columns=lab)
    st.dataframe(df.style.format("{:.5f}"), width="stretch")
    st.caption("Covariance of the three fitted numbers. The first one, the squared error of μ, goes into Matrix 2.")
    st.download_button(
        "Download this matrix (CSV)",
        df.to_csv(float_format="%.10e"),
        f"{_sn_file(i, row['name'])}_direct.csv",
        "text/csv",
        on_click="ignore",
        icon=":material/download:",
        key="direct_dl",
    )
    _fit_tables(res, fits, failed)


def show_parameters(res):
    """Step 2: the light curves with their SALT fit, and the fitted parameters."""
    if res.method == "direct":
        show_direct_fit(res)
        return
    st.subheader("Light-curve parameters: m_B, x1, c")
    if _start(res) == "B":
        st.caption("You started from these values, so there are no light curves to show.")
        t = res.covariance.table
        st.dataframe(t[[c for c in PARAM_COLS if c in t.columns]], hide_index=True, width="stretch")
        return
    fits = res.lc_fits.reset_index(drop=True)
    front = [c for c in PARAM_COLS if c in fits.columns]
    fits = fits[front + [c for c in fits.columns if c not in front]]
    failed = 0 if res.lc_failures is None else len(res.lc_failures)
    st.caption(
        "The SALT model is fitted to every light curve. **m_B** is the peak brightness, **x1** how slowly the "
        "supernova fades (stretch) and **c** its colour. "
        f"{len(fits)} light curves fitted, {failed} failed."
    )
    i = st.selectbox(
        "Supernova",
        range(len(fits)),
        format_func=lambda k: f"{fits['name'][k]} · z = {float(fits['z'][k]):.4f}",
        key="lc_pick",
    )
    row = fits.loc[i]
    _tiles(
        [
            ("m_B", f"{row['mb']:.3f}", f"± {row['mb_err']:.3f} mag"),
            ("x1", f"{row['x1']:.3f}", f"± {row['x1_err']:.3f}"),
            ("c", f"{row['c']:.3f}", f"± {row['c_err']:.3f}"),
            (
                "Quality of the fit",
                f"{row['chi2'] / row['ndof']:.2f}" if row["ndof"] else "—",
                "χ²/dof: about 1 or below is good",
            ),
        ]
    )
    _light_curve_plot(res, fits, i, "SALT")
    _fit_tables(res, fits, failed)


def _light_curve_plot(res, fits, i, model):
    """Data and fitted curves of supernova number i of the table of fits."""
    row = fits.loc[i]
    # the same name can appear twice (one supernova, two surveys): take the matching occurrence
    same = [lc for lc in st.session_state.get("lightcurves", []) if str(lc.name) == str(row["name"])]
    k = int((fits["name"][:i].astype(str) == str(row["name"])).sum())
    if same:
        try:
            from sncov.lightcurve import fitted_curves

            curves = fitted_curves(same[min(k, len(same) - 1)], row.to_dict(), res.config.lightcurve)
        except Exception as exc:  # a plot must never hide the results
            st.caption(f"The light curve cannot be drawn: {exc}")
        else:
            fig = go.Figure()
            for j, b in enumerate(curves):
                col = PALETTE[j % len(PALETTE)]
                fig.add_trace(
                    go.Scatter(
                        x=b["time"] - row["t0"],
                        y=b["flux"],
                        mode="markers",
                        name=b["band"],
                        legendgroup=b["band"],
                        marker=dict(size=7, color=col),
                        error_y=dict(array=b["fluxerr"], thickness=1, width=0),
                        hovertemplate="day %{x:.1f}<br>flux %{y:.4g}<extra>" + b["band"] + "</extra>",
                    )
                )
                if b["f_model"] is not None:
                    fig.add_trace(
                        go.Scatter(
                            x=b["t_model"] - row["t0"],
                            y=b["f_model"],
                            mode="lines",
                            showlegend=False,
                            legendgroup=b["band"],
                            line=dict(color=col, width=2),
                            hoverinfo="skip",
                        )
                    )
            fig.update_xaxes(title="days from peak brightness")
            fig.update_yaxes(title="flux (zero point 27.5)")
            _chart(fig, f"Light curve of {row['name']}: points are the data, lines the {model} fit", 440)


def _fit_tables(res, fits, failed):
    """All fits, the failed light curves and the ones removed by the cuts."""
    with st.expander(f"All fitted parameters ({len(fits)} supernovae)", expanded=True):
        st.dataframe(fits, hide_index=True, width="stretch")
    if failed:
        with st.expander(f"Light curves that could not be fitted ({failed})"):
            st.dataframe(res.lc_failures, hide_index=True, width="stretch")
    if len(res.removed):
        with st.expander(f"Removed by quality cuts ({len(res.removed)})"):
            st.dataframe(res.removed, hide_index=True, width="stretch")


def show_distances(res):
    """Step 4: alpha and beta, one worked example, all distances, Hubble diagram."""
    t, M = res.covariance.table, res.config.standardization.M
    st.subheader("Distance moduli μ")
    ab = getattr(res, "alpha_beta", None)
    if ab:
        pf = res.ab_fit
        fitted = ab["source"] == "fitted"

        def err(k):
            return f"± {pf.errors[k]:.3f}, found from your data" if fitted else "the value you entered, not fitted"

        st.caption(
            (
                "Matrix 1 tells how reliable each measurement is. Using it, the fit finds the α and β that make the "
                "supernovae agree best. They then give every distance: "
                if fitted
                else "α and β were not fitted: the values entered in **1 · Light curves** give every distance: "
            )
            + "**μ = m_B − M + α·x1 − β·c**"
        )
        _tiles(
            [
                ("α (stretch)", f"{ab['alpha']:.3f}", err("alpha")),
                ("β (colour)", f"{ab['beta']:.3f}", err("beta")),
                ("M used here", f"{M:.3f}", "only shifts all distances together"),
            ]
        )
        for note in pf.notes if fitted else []:
            st.caption(note[0].upper() + note[1:] + ".")
        if all(c in t.columns for c in ("mb", "x1", "c")):
            names = t["name"].astype(str).to_numpy()
            i = st.selectbox("Work out one distance", range(len(t)), format_func=lambda k: names[k], key="mu_pick")
            r = t.iloc[i]
            base = r["mb"] - M + ab["alpha"] * r["x1"] - ab["beta"] * r["c"]
            extra = r["mu"] - base  # host-mass step and bias correction, when used

            def n(v):
                return f"({v:.4f})" if v < 0 else f"{v:.4f}"

            st.markdown(
                f"μ = {n(r['mb'])} − {n(M)} + {ab['alpha']:.4f} × {n(r['x1'])} − {ab['beta']:.4f} × {n(r['c'])}"
                + (f" + {n(extra)} (host mass and bias correction)" if abs(extra) > 5e-5 else "")
                + f" = **{r['mu']:.3f} ± {r['mu_err_total']:.3f} mag**"
            )
    elif res.method == "direct":
        st.caption(
            "The MLCS2k2 fit gives every distance straight from its light curve: no α, β. The errors shown here include "
            "all sources, not only the fit. The zero point common to all distances is arbitrary."
        )
    else:
        st.caption("You started from distances, so they are used as they are.")
    from sncov.cosmo import distance_modulus

    fit = res.cosmology
    Om0 = fit.params["Om0"] if fit else res.config.fiducial.Om0
    w0 = fit.params.get("w0", -1.0) if fit else -1.0
    dM = (
        fit.params["dM"]
        if fit
        else float(np.median(t["mu"] - distance_modulus(t["z"], None, res.config.fiducial.H0, Om0)))
    )
    zz = np.geomspace(max(t["z"].min() * 0.8, 1e-3), t["z"].max() * 1.15, 300)
    fig = go.Figure()
    surveys = t["survey"].astype(str).reset_index(drop=True) if "survey" in t.columns else pd.Series(["all"] * len(t))
    count = surveys.value_counts()
    if len(count) > len(PALETTE):  # one colour for each of the largest, the others together
        big = count.index[: len(PALETTE) - 1]
        surveys = surveys.where(surveys.isin(big), f"{len(count) - len(big)} smaller surveys")
    for i, s in enumerate(pd.unique(surveys)):
        sel = (surveys == s).to_numpy()
        fig.add_trace(
            go.Scatter(
                x=t["z"][sel],
                y=t["mu"][sel],
                mode="markers",
                name=str(s),
                error_y=dict(array=t["mu_err_total"][sel], thickness=0.8, width=0),
                marker=dict(size=7, color=PALETTE[i], line=dict(width=1, color="#fcfcfb")),
                text=t["name"][sel],
                hovertemplate="%{text}<br>z = %{x:.4f}<br>μ = %{y:.3f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=zz,
            y=distance_modulus(zz, None, res.config.fiducial.H0, Om0, w0) + dM,
            mode="lines",
            name="best fit" if fit else "fiducial",
            line=dict(color="#52514e", width=2),
        )
    )
    fig.update_xaxes(type="log", title="redshift z")
    fig.update_yaxes(title="distance modulus μ [mag]")
    _chart(fig, "Distance modulus against redshift, coloured by survey", 520)
    with st.expander(f"All distances ({len(t)} supernovae)"):
        st.dataframe(t, hide_index=True, width="stretch")
    _compare_methods()


def show_matrix2(res):
    """Step 5: the covariance of the distances."""
    cov, t = res.covariance, res.covariance.table
    order = np.argsort(t["z"].to_numpy())
    st.subheader(f"Matrix 2: {M2}")
    ab = getattr(res, "alpha_beta", None)
    st.caption(
        f"The {cov.n}×{cov.n} matrix C_μ. The diagonal holds the squared error of each distance; the rest shows which "
        "distances share the same errors. "
        + (
            f"Calculated from Matrix 1 with α = {ab['alpha']:.4f} and β = {ab['beta']:.4f} "
            + ("(found from your data)." if ab["source"] == "fitted" else "(the values you entered).")
            if ab
            else "Built from the error of each direct distance, plus the errors shared between supernovae."
            if res.method == "direct"
            else ""
        )
    )
    options = (
        ["total", "statistical", "systematic"]
        + [f"stat: {k}" for k in cov.stat_components]
        + [f"sys: {s.name}" for s in cov.systematics if s.applied and s.matrix is not None]
    )
    c1, c2 = st.columns([2, 1])
    which = c1.selectbox("Matrix", options)
    kind = c2.radio("Show", ["correlation", "covariance"], horizontal=True, key="m2_kind")
    M = {"total": cov.cov, "statistical": cov.cov_stat, "systematic": cov.cov_sys}.get(which)
    if M is None:
        name = which.split(": ", 1)[1]
        M = (
            cov.stat_components.get(name)
            if which.startswith("stat")
            else next(s.matrix for s in cov.systematics if s.name == name)
        )
    M = M[np.ix_(order, order)]
    names = t["name"].to_numpy()[order]
    step = max(1, int(np.ceil(len(M) / 1200)))
    Ms = M[::step, ::step]
    # Unique text labels on category axes: numeric names (e.g. DES IDs) would otherwise be put on
    # a number line, shrinking the matrix into a corner, and repeated names would merge cells.
    ns = [f"{i * step} · {nm}" for i, nm in enumerate(names[::step])]
    if kind == "correlation":
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = np.nan_to_num(correlation(Ms)) if np.all(np.diag(Ms) > 0) else Ms / max(np.abs(Ms).max(), 1e-300)
        fig = go.Figure(
            go.Heatmap(
                z=Z,
                x=ns,
                y=ns,
                colorscale=DIV,
                zmin=-1,
                zmax=1,
                colorbar=dict(title="ρ"),
                hovertemplate="%{y} × %{x}<br>ρ = %{z:.3f}<extra></extra>",
            )
        )
    else:
        fig = go.Figure(
            go.Heatmap(
                z=Ms,
                x=ns,
                y=ns,
                colorscale=SEQ,
                zmin=0,
                zmax=float(np.percentile(np.abs(Ms), 99.5)) or None,
                colorbar=dict(title="mag²"),
                hovertemplate="%{y} × %{x}<br>C = %{z:.3e} mag²<extra></extra>",
            )
        )
    # square cells, whatever the screen width
    fig.update_yaxes(
        type="category",
        autorange="reversed",
        showticklabels=False,
        scaleanchor="x",
        scaleratio=1,
        constrain="domain",
        constraintoward="top",
    )
    fig.update_xaxes(type="category", showticklabels=False, constrain="domain", constraintoward="left")
    _chart(
        fig,
        f"{which.capitalize()} — {kind}, supernovae sorted by redshift",
        600,
        f"display decimated by {step} for speed; downloads contain the full matrix" if step > 1 else "",
    )

    show_window(res)
    st.subheader("Error budget")
    b = cov.error_budget().sort_values("rms_sigma_mag")
    fig = go.Figure(
        go.Bar(
            x=b["rms_sigma_mag"],
            y=b["component"].str.replace("_", " "),
            orientation="h",
            marker=dict(
                color=[S1 if k == "statistical" else S2 for k in b["kind"]], line=dict(width=2, color="#fcfcfb")
            ),
            hovertemplate="%{y}: %{x:.4f} mag<extra></extra>",
        )
    )
    fig.update_xaxes(title="RMS σμ contribution [mag]")
    _chart(fig, "RMS contribution per supernova (blue = statistical, orange = systematic)", 80 + 32 * len(b))
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "systematic": s.name,
                    "type": s.type,
                    "applied": s.applied,
                    "rms σ [mag]": round(s.rms_mag, 5),
                    "note": s.note or s.doc,
                }
                for s in cov.systematics
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    if res.merged is not None:
        mr = res.merged
        st.subheader("Merged with published sample")
        st.write(
            f"{mr.n_base} base + {mr.n_new} new SNe → {mr.n_base + mr.n_new}×{mr.n_base + mr.n_new} matrix. "
            f"{mr.validation.summary()}"
        )
        st.write("Cross-sample systematics: " + (", ".join(mr.cross_terms) or "none"))


def show_checks(res):
    """Is the matrix right?  Validation, consistency check, notes, log."""
    cov, t, v = res.covariance, res.covariance.table, res.covariance.validation
    from sncov.timing import format_seconds

    wall = getattr(res, "wall_seconds", None) or sum(res.timings.values())
    st.subheader("Is the matrix correct?")
    _tiles(
        [
            ("Matrix 2", "passed ✓" if v.passed else "failed ✕", "symmetric · positive-definite" if v.passed else ""),
            ("Supernovae", f"{cov.n}", f"{len(res.removed)} removed by cuts" if len(res.removed) else "none removed"),
            ("Median σμ (total)", f"{np.median(t['mu_err_total']):.3f}", "mag"),
            ("Condition number", f"{v.condition_number:.2e}", "λmax / λmin"),
            ("Started from", {"A": "Step 1", "B": "Step 3", "C": "Step 4"}[_start(res)], START[_start(res)]),
            ("Build time", format_seconds(wall), "incl. writing the matrices"),
        ]
    )
    if not v.passed:
        st.error(" · ".join(v.messages))
    show_consistency(res)
    for n in cov.notes:
        if not n.startswith("fitted σ_int"):
            st.caption("• " + n)
    if getattr(res, "scatter_fit", None) is not None:
        sf = res.scatter_fit
        with st.expander(f"Fitted intrinsic scatter per sample ({len(sf.values)} samples)", expanded=True):
            st.caption(
                "Each sample's σ_int is set so its Hubble residuals have χ²/dof = 1. "
                + (f"At the upper bound (usually outliers): {', '.join(sf.at_bound)}." if sf.at_bound else "")
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {"sample": k, "SNe": sf.counts.get(k, 0), "σ_int [mag]": round(v, 4)}
                        for k, v in sorted(sf.values.items(), key=lambda kv: -sf.counts.get(kv[0], 0))
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    if cov.duplicates:
        with st.expander(f"Duplicate supernovae ({len(cov.duplicates)})"):
            st.write([" = ".join(d) for d in cov.duplicates])
    with st.expander("Where the time went"):
        rows = [
            {"step": k, "seconds": round(s, 3), "share": f"{100 * s / max(wall, 1e-9):.0f}%"}
            for k, s in res.timings.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("Run log & provenance"):
        st.code("\n".join(res.log))
        st.json(res.provenance)


def _matrix_options(cov):
    opts = {"total": cov.cov, "statistical": cov.cov_stat, "systematic": cov.cov_sys}
    opts.update({f"stat: {k}": v for k, v in cov.stat_components.items()})
    opts.update({f"sys: {s.name}": s.matrix for s in cov.systematics if s.applied and s.matrix is not None})
    return opts


def _matrix3(B) -> pd.DataFrame:
    lab = ["m_B", "x1", "c"]
    return pd.DataFrame(np.asarray(B), index=lab, columns=lab)


def _sn_file(i: int, name) -> str:
    """File name of one supernova: numbered, since one supernova can appear twice (two surveys)."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))
    return f"{i + 1:04d}_{safe}"


def _matrices_zip(e) -> bytes:
    """Every supernova's 3x3 matrices as small CSV files, made only when the button is clicked."""
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, name in enumerate(e.table["name"]):
            if e.lc_blocks is not None:
                z.writestr(
                    f"light_curve/{_sn_file(i, name)}.csv", _matrix3(e.lc_blocks[i]).to_csv(float_format="%.10e")
                )
            z.writestr(f"all_errors/{_sn_file(i, name)}.csv", _matrix3(e.covariance([i])).to_csv(float_format="%.10e"))
    return buf.getvalue()


def show_matrix1(res):
    """Step 3: the covariance of the measured light-curve parameters, the input of the alpha, beta fit."""
    e = getattr(res, "eta_cov", None)
    st.subheader(f"Matrix 1: {M1}")
    if e is None:
        st.info("Not available for this run.")
        return
    order = np.argsort(e.table["z"].to_numpy())
    st.caption(
        f"The errors of m_B, x1 and c of all {e.n} supernovae and how they are linked ({3 * e.n}×{3 * e.n}, called C_η "
        "in the JLA papers). No α, β or distance is in it yet: it is used to find them."
    )
    k = min(e.n, 30)  # few enough to see every supernova's cells
    pick = order[np.unique(np.linspace(0, e.n - 1, k).round().astype(int))]
    names = e.table["name"].astype(str).to_numpy()
    lab = [f"{q} · {j} · {names[i]}" for q in ("m_B", "x1", "c") for j, i in enumerate(pick)]
    fig = go.Figure(
        go.Heatmap(
            z=e.correlation(pick),
            x=lab,
            y=lab,
            colorscale=DIV,
            zmin=-1,
            zmax=1,
            colorbar=dict(title="ρ"),
            hovertemplate="%{y} × %{x}<br>ρ = %{z:.3f}<extra></extra>",
        )
    )
    m = len(pick)
    ticks = dict(tickmode="array", tickvals=[lab[m // 2 + b * m] for b in range(3)], ticktext=["m_B", "x1", "c"])
    fig.update_yaxes(
        type="category",
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1,
        constrain="domain",
        constraintoward="top",
        **ticks,
    )
    fig.update_xaxes(type="category", constrain="domain", constraintoward="left", **ticks)
    for b in (1, 2):
        fig.add_hline(y=b * m - 0.5, line=dict(color="#52514e", width=1))
        fig.add_vline(x=b * m - 0.5, line=dict(color="#52514e", width=1))
    _chart(
        fig,
        "Correlation of m_B, x1 and c — each block sorted by redshift",
        560,
        f"{m} of {e.n} supernovae shown; covariance_mB_x1_c.npz holds all of them" if m < e.n else "",
    )
    st.subheader("Each supernova's own matrix")
    st.caption(
        "Every supernova has a 3×3 covariance matrix of its m_B, x1 and c. Choose one to see and download it, "
        f"or take all {e.n} together."
    )
    i = st.selectbox(
        "Supernova", range(e.n), format_func=lambda j: f"{names[j]} · z = {e.table['z'].iloc[j]:.4f}", key="m1_pick"
    )
    p = e.table.iloc[i]
    st.markdown(f"**{names[i]}**: m_B = {p['mb']:.3f}, x1 = {p['x1']:.3f}, c = {p['c']:.3f}")

    def block(col, title, B, note, kind):
        with col:
            st.markdown(title)
            df = _matrix3(B)
            st.dataframe(df.style.format("{:.5f}"), width="stretch")
            st.caption(note)
            st.download_button(
                "Download this matrix (CSV)",
                df.to_csv(float_format="%.10e"),
                f"{_sn_file(i, names[i])}_{kind}.csv",
                "text/csv",
                on_click="ignore",
                icon=":material/download:",
                key=f"m1_dl_{kind}",
            )

    cols = st.columns(2)
    if e.lc_blocks is not None:
        block(
            cols[0],
            "From its light curve alone",
            e.lc_blocks[i],
            "Diagonal: each error squared. The rest: how the errors move together.",
            "light_curve",
        )
    block(
        cols[1],
        "In Matrix 1, with all error sources",
        e.covariance([i]),
        "Adds calibration and dust, and in the m_B part intrinsic scatter, lensing and velocities.",
        "all_errors",
    )

    st.markdown(f"**All {e.n} supernovae**")
    table = e.per_supernova()
    with st.expander("See them in one table"):
        st.caption(
            "One row per supernova with the 6 numbers of its matrix. var = squared error, cov = covariance; "
            "lc = from the light curve alone, all = in Matrix 1 with all error sources."
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format="%.6f") for k in table.columns if k.startswith(("lc_", "all_"))
            },
        )
    with st.container(horizontal=True):
        st.download_button(
            "Download all in one table (CSV)",
            lambda: table.to_csv(index=False, float_format="%.10e"),
            "covariance_per_supernova.csv",
            "text/csv",
            on_click="ignore",
            icon=":material/download:",
            key="m1_dl_table",
        )
        st.download_button(
            "Download all as separate files (zip)",
            lambda: _matrices_zip(e),
            "supernova_matrices.zip",
            "application/zip",
            on_click="ignore",
            icon=":material/folder_zip:",
            key="m1_dl_zip",
        )


def show_consistency(res):
    """The goodness-of-fit test of the matrix, and how to read it."""
    fit = res.cosmology
    st.subheader("Consistency check")
    if fit is None:
        st.caption("Not run.")
        return
    ok_chi = fit.chi2_ok
    om_free = "Om0" not in fit.fixed
    ok_om = (not om_free) or (0.2 <= fit.params["Om0"] <= 0.45)
    c = st.columns(3)
    c[0].markdown(
        f"**χ²/dof** &nbsp; {fit.chi2:.1f} / {fit.ndof} = **{fit.chi2_red:.3f}** "
        f"{'✓' if ok_chi else '⚠'}  \n<small>expected 1 ± {fit.chi2_tolerance:.2f} for {fit.ndof} dof</small>",
        unsafe_allow_html=True,
    )
    if om_free:
        c[1].markdown(
            f"**Ωm** &nbsp; {fit.params['Om0']:.3f} ± {fit.errors['Om0']:.3f} {'✓' if ok_om else '⚠'}"
            + (f"  ·  **w** {fit.params['w0']:.2f} ± {fit.errors['w0']:.2f}" if "w0" in fit.params else "")
        )
    else:
        c[1].markdown(f"**Ωm** &nbsp; {fit.params['Om0']:.2f} (held fixed)")
    c[2].markdown(f"**model** &nbsp; {fit.model}")
    if fit.reason:
        st.info(fit.reason[0].upper() + fit.reason[1:] + ".")
    st.caption(
        "Fits the Hubble diagram using the full covariance (χ² = rᵀC⁻¹r). This is a test of the matrix, "
        "not a cosmological measurement. If the errors are correctly sized, χ²/dof ≈ 1. Much above 1 means the "
        "errors are underestimated or a column is wrong. Much below 1 means they are overestimated "
        "(e.g. a term counted twice). Ωm far from ~0.3 points to a mapping or sign problem. "
        "The offset dM is the common zero point of all distances."
    )
    if not ok_chi or not ok_om:
        st.warning(
            "The fit is outside the expected range. Check the column mapping, the σ_int setting and "
            "the notes above before using this matrix."
        )


def show_window(res):
    """Movable window (max 10 x 10) showing the actual matrix values."""
    from sncov.viewer import MAX_WINDOW, clamp_start, matrix_window, order_index

    cov, t = res.covariance, res.covariance.table
    n = cov.n
    st.markdown("**Read the numbers**")
    st.caption(
        f"Inspect the numbers of the {n}×{n} matrix through a window of up to "
        f"{MAX_WINDOW}×{MAX_WINDOW}. Rows and columns can start at different places to look at "
        "off-diagonal blocks."
    )
    opts = _matrix_options(cov)
    a, b, c, d = st.columns([2, 1.3, 1.3, 1])
    which = a.selectbox("Matrix", list(opts), key="win_matrix")
    kind = b.radio("Values", ["covariance", "correlation"], horizontal=True, key="win_kind")
    by = c.radio("Order", ["input", "redshift"], horizontal=True, key="win_order")
    size = d.number_input("Window size", 1, min(MAX_WINDOW, n), min(MAX_WINDOW, n), key="win_size")
    order = order_index(t["z"].to_numpy(), n, "z" if by == "redshift" else "input")
    names_sorted = t["name"].astype(str).to_numpy()[order]

    for k in ("win_row", "win_col"):  # keep positions valid when size/order change
        if k in st.session_state:
            st.session_state[k] = clamp_start(st.session_state[k], size, n)

    e, f, g = st.columns([1.7, 1, 1.3])
    jump = e.selectbox(
        "Jump to supernova", ["—"] + list(names_sorted), key="win_jump", help="Centres the window on this supernova"
    )
    # apply a *new* jump once, before the row/column widgets are drawn in this run
    target = (jump, by, size)
    if jump != "—" and st.session_state.get("win_jump_applied") != target:
        pos = int(np.where(names_sorted == jump)[0][0])
        st.session_state.win_row = st.session_state.win_col = clamp_start(pos - size // 2, size, n)
        st.session_state.win_jump_applied = target
    row0 = f.number_input("First row", 0, max(n - size, 0), step=1, key="win_row")
    diag = g.checkbox(
        "Diagonal block",
        value=True,
        key="win_diag",
        help="Columns start where rows start. Untick to view an off-diagonal block.",
    )
    col0 = row0 if diag else g.number_input("First column", 0, max(n - size, 0), step=1, key="win_col")

    W = matrix_window(opts[which], t["name"], row0, col0, size, kind, order)
    z_sorted = t["z"].to_numpy()[order]
    r, cc = W.attrs["row_range"], W.attrs["col_range"]
    # position prefix keeps labels unique (duplicate SNe share a name)
    # short labels (position keeps them unique: duplicate SNe share a name); z goes in the hover
    ylab = [f"{r[0] + i} · {nm}" for i, nm in enumerate(W.index)]
    xlab = [f"{cc[0] + j} · {nm}" for j, nm in enumerate(W.columns)]
    vals = W.to_numpy()
    zrow = np.array([[z_sorted[r[0] + i]] * vals.shape[1] for i in range(vals.shape[0])])

    if kind == "correlation":
        zmin, zmax, scale, unit = -1.0, 1.0, 1.0, "ρ (dimensionless)"
        fmt = "{:.3f}"
    else:
        m = float(np.max(np.abs(vals))) or 1.0
        zmin, zmax = -m, m
        # print the real values in mag² (3 significant figures), so the screen matches the downloaded files
        scale, unit = 1.0, "mag²"
        fmt = "{:.3g}"
    text = [[fmt.format(v * scale) for v in row] for row in vals]
    fig = go.Figure(
        go.Heatmap(
            z=vals,
            x=xlab,
            y=ylab,
            customdata=zrow,
            colorscale=DIV,
            zmin=zmin,
            zmax=zmax,
            zmid=0,
            xgap=2,
            ygap=2,
            showscale=False,
            hovertemplate="row %{y} (z=%{customdata:.3f})<br>col %{x}<br>value = %{z:.6e}<extra></extra>",
        )
    )
    # value printed in every cell: light text on strong (dark) cells, dark text on light cells
    fig.update_layout(
        annotations=[
            dict(
                x=xlab[j],
                y=ylab[i],
                text=text[i][j],
                showarrow=False,
                font=dict(size=11, color="#ffffff" if abs(vals[i, j]) > 0.55 * abs(zmax) else "#0b0b0b"),
            )
            for i in range(vals.shape[0])
            for j in range(vals.shape[1])
        ]
    )
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    fig.update_xaxes(side="bottom", tickangle=-45, tickfont=dict(size=10))
    title = f"{which} — {kind} in {unit}, rows {r[0]}–{r[1]} × columns {cc[0]}–{cc[1]}"
    _chart(fig, title, 160 + 46 * size)
    if kind == "covariance":
        st.caption(
            f"Values are the real covariances in {unit} (3 significant figures, the same numbers as in the "
            "downloaded files); hover a cell for the full value. Colour is scaled "
            "to the largest |value| in the window (blue negative, red positive). The diagonal (variances σ²) "
            "usually dominates; switch to correlation to see the off-diagonal structure."
        )
    with st.expander("Values as a table"):
        # position-prefixed labels: a supernova observed twice would give duplicate column names
        shown = W.set_axis(ylab, axis=0).set_axis(xlab, axis=1)
        st.dataframe(shown.style.format("{:.6e}" if kind == "covariance" else "{:.6f}"), width="stretch")
        st.download_button(
            "Download this window (CSV)",
            W.to_csv(float_format="%.10e"),
            f"window_{which.replace(': ', '_')}_{kind}_r{r[0]}_c{cc[0]}.csv",
            "text/csv",
            key="win_dl",
        )


def show_downloads(out: Path, zip_path: Path, busy: bool = False, zip_error: str | None = None):
    files = sorted(p for p in out.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    # Buttons read their file only when clicked (deferred data) and don't rerun the page
    # (on_click="ignore"): a rerun would replace the download link while the browser is fetching it.
    if zip_path.exists() and not busy:
        st.download_button(
            f"Download everything (zip, {_size(zip_path.stat().st_size)})",
            _reader(zip_path),
            "sncov_results.zip",
            "application/zip",
            type="primary",
            icon=":material/download:",
            on_click="ignore",
            key="dl_zip",
        )
    elif zip_error:
        st.warning(f"The zip could not be written ({zip_error}). Download the files one by one below.")
    else:
        st.button("Preparing the zip of everything…", type="primary", disabled=True, key="dl_zip_wait")
    st.caption(
        f"{len(files)} files, {_size(total)} in total. Matrices in .cov / .npz / .fits"
        + (" / .csv" if any(p.suffix == ".csv" and p.stem.startswith("covariance") for p in files) else "")
        + ", the Hubble table, error budget, validation & provenance JSON, the exact config and an HTML report."
        + (" Large files take a moment to start downloading." if total > 50e6 else "")
        + " All of them are deleted when you close this page: download what you need."
    )
    cols = st.columns(3)
    for i, p in enumerate(files):
        cols[i % 3].download_button(
            f"{p.relative_to(out).as_posix()} · {_size(p.stat().st_size)}",
            _reader(p),
            p.name,
            on_click="ignore",
            key=f"dl_{p}",
        )


def show_help():
    st.markdown(r"""
### The analysis, step by step
1. **Light curves**: the brightness of each supernova against time, from the survey.
2. **m_B, x1, c**: the SALT model is fitted to each light curve and gives peak brightness, stretch and colour.
3. **Matrix 1, light-curve parameter covariance matrix** ($C_\eta$): the errors of m_B, x1 and c.
4. **Distances**: α and β are found using Matrix 1, then every distance modulus μ.
5. **Matrix 2, distance modulus covariance matrix** ($C_\mu$): the errors of μ, $C_\mu = C_\text{stat} + C_\text{sys}$.

**Two methods from light curves to distances.** The steps above are the SALT method. The direct method (MLCS2k2) fits the
distance itself, so it skips Matrix 1 and α, β: light curves → distances → Matrix 2. Choose in step 1.

### Formulas

**Distances** (SALT2/SALT3 Tripp relation): $\mu = m_B - M + \alpha x_1 - \beta c + \delta_\text{host} - \delta_\text{bias}$

**Statistical** (diagonal, plus duplicate-SN off-diagonals):
$\sigma^2_{\mu,i} = \mathbf a^T \Sigma_i \mathbf a + \sigma_\text{int}^2 + (0.055 z)^2 + \left(\tfrac{d\mu}{dz}\right)^2\left[\sigma_z^2 + \left(\tfrac{(1+z)\sigma_v}{c}\right)^2\right]$,
with $\mathbf a = (1, \alpha, -\beta)$ and $\Sigma_i$ the covariance of $(m_B, x_1, c)$.

**Systematic**: for each source *k*, shift it by 1σ, record each SN's change $\Delta\mu_k$ and add $\Delta\mu_k \Delta\mu_k^T$.

**Errors of α and β**: when they are fitted to the same supernovae, their error comes from errors that are already in
Matrix 2, so it is not added again. For published values, enter their errors in step 1: they are then added as a systematic.

### Accepted inputs
| Start from | Content | Formats |
|---|---|---|
| step 1 | raw light curves (time, band, flux/mag) | CSV/TSV/text, SNANA `.DAT`, SNANA HEAD+PHOT FITS, FITS tables, zip of files |
| step 3 | SALT fits (z, mB or x0, x1, c, errors, covariances) | CSV, whitespace text, SNANA FITRES, JLA `lcparams`, FITS, ECSV, VOTable, IPAC `.tbl`, HDF5, Excel, Parquet, JSON |
| step 4 | distances (z, μ, σμ) | as step 3, incl. Pantheon+ `.dat`, DES `HD.csv`, header-less Union2.1 |
| matrices | covariance | Pantheon `.cov`, square text, `.npy`, `.npz`, FITS image (JLA C_eta 3N×3N also accepted) |

Column names are recognised automatically (`zHD`/`zcmb`/`z`, `MU`/`mu`, `mBERR`/`dmb`, …) and can be overridden per file.
""")
