"""sncov web interface (Streamlit).

Run with:  sncov app      (or)  streamlit run src/sncov/app.py
"""
from __future__ import annotations

import copy
import hashlib
import tempfile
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
from sncov.readers import LoadedMatrix, load
from sncov.schema import DataLevel, missing_for
from sncov.validation import correlation

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
DIV = [[0.0, "#104281"], [0.17, "#3987e5"], [0.33, "#9ec5f4"], [0.5, "#f0efec"],
       [0.67, "#f3a5a4"], [0.83, "#e34948"], [1.0, "#9c1f1f"]]
SEQ = [[0.0, "#fcfcfb"], [0.15, "#cde2fb"], [0.3, "#9ec5f4"], [0.45, "#6da7ec"],
       [0.6, "#3987e5"], [0.75, "#256abf"], [0.9, "#184f95"], [1.0, "#0d366b"]]
KEY_FIELDS = ["name", "survey", "z", "zhel", "zerr", "mb", "mb_err", "x0", "x0_err", "x1", "x1_err", "c", "c_err",
              "cov_mb_x1", "cov_mb_c", "cov_x1_c", "mu", "mu_err", "host_logmass", "mwebv", "biascor",
              "time", "band", "flux", "fluxerr", "mag", "magerr", "zp"]

st.set_page_config(page_title="SN Covariance Toolkit", page_icon="✦", layout="wide")


# ---------------------------------------------------------------- helpers
def _workdir() -> Path:
    if "workdir" not in st.session_state:
        st.session_state.workdir = tempfile.mkdtemp(prefix="sncov_")
    return Path(st.session_state.workdir)


def _save_uploads(files, sub: str):
    d = _workdir() / sub
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files or []:
        p = d / Path(f.name).name          # strip any directory components
        p.write_bytes(f.getbuffer())
        paths.append(p)
    return paths


def _plotly_layout(fig, height=480):
    # No in-figure title: Plotly's toolbar sits in the same strip and covers long
    # titles on narrow screens. Titles are drawn by _chart() as page text instead.
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10),
                      font=dict(family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left"))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False, automargin=True)
    return fig


def _chart(fig, title: str, height: int = 480, caption: str = ""):
    """Title as page text, then the chart (full width of its container)."""
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)
    st.plotly_chart(_plotly_layout(fig, height), width="stretch",
                    config={"displaylogo": False})


def _zip_dir(d: Path, dest: Path) -> Path:
    """Zip every file of `d` into `dest` (written next to `d`, never inside it).

    Written once per build in the background: zipping a large sample (Union3: ~300 MB of
    matrices) takes tens of seconds, far too long to repeat on every rerun of the page."""
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:   # matrices barely compress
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
def sidebar_config() -> Config:
    st.sidebar.title("Configuration")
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

    with st.sidebar.expander("Standardisation (Tripp relation)", expanded=True):
        st.caption("μ = m_B − M + α·x1 − β·c + δ_host − δ_bias. α and β are starting values: with 20 or more "
                   "supernovae (levels A, B) they are fitted from the data.")
        s.alpha = st.number_input("α (stretch)", value=float(s.alpha), step=0.005, format="%.4f")
        s.beta = st.number_input("β (colour)", value=float(s.beta), step=0.05, format="%.4f")
        s.M = st.number_input("M (absolute magnitude)", value=float(s.M), step=0.01, format="%.4f")
        is_fit = isinstance(s.sigma_int, str)
        fit_sig = st.checkbox("Fit σ_int per sample", value=is_fit,
                              help="Sets each sample's intrinsic scatter so its Hubble residuals have χ²/dof = 1 "
                                   "(standard Pantheon+/JLA practice). Use when samples differ in scatter, e.g. Union3.")
        if fit_sig:
            s.sigma_int = "fit"
            st.caption("σ_int is fitted for each sample when you build.")
        else:
            per = {k: v for k, v in s.sigma_int.items() if k != "default"} if isinstance(s.sigma_int, dict) else {}
            si = s.sigma_int.get("default", 0.1) if isinstance(s.sigma_int, dict) else (0.1 if is_fit else s.sigma_int)
            si = st.number_input("σ_int (intrinsic scatter, mag)" + (", other surveys" if per else ""),
                                 value=float(si), step=0.01, format="%.3f")
            if per:
                st.caption("From the config file, per survey: " + ", ".join(f"{k} {float(v):.3f}" for k, v in per.items()))
            s.sigma_int = {"default": si, **per} if per else si
        s.gamma = st.number_input("γ host-mass step (mag, 0 = off)", value=float(s.gamma), step=0.01, format="%.3f")
        s.mass_step = st.number_input("mass-step location log M*", value=float(s.mass_step), step=0.1)
    with st.sidebar.expander("Statistical error model"):
        u.sigma_vpec_kms = st.number_input("σ_v peculiar velocity (km/s)", value=float(u.sigma_vpec_kms), step=10.0)
        u.lensing_coeff = st.number_input("lensing coefficient (σ = c·z)", value=float(u.lensing_coeff), step=0.005, format="%.3f")
        u.use_redshift_error = st.checkbox("propagate redshift errors", value=u.use_redshift_error)
        u.level_c_err_is_total = st.checkbox("distance tables: μ errors are already total", value=u.level_c_err_is_total)
        u.use_survey_error_model = st.checkbox(
            "use the survey's own error model (COVSCALE, COVADD)", value=u.use_survey_error_model,
            help="For Pantheon+ and DES tables: replaces σ_int and lensing with the survey's per-supernova values.")
        cfg.duplicates.enabled = st.checkbox("correlate duplicate SNe (same SN, several surveys)", value=cfg.duplicates.enabled)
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
            on = st.checkbox(spec.get("name", spec.get("type")), value=spec.get("enabled", True),
                             help=spec.get("doc", ""), key=f"sys_on_{tag}_{spec.get('name')}")
            spec["enabled"] = on
            key = "fraction" if "fraction" in spec else "sigma" if "sigma" in spec else None
            if key and on:
                spec[key] = st.number_input(f"  {key}", value=float(spec[key]), format="%.6g",
                                            key=f"sys_{tag}_{spec.get('name')}_{key}")
            new.append(spec)
        cfg.systematics = new
    with st.sidebar.expander("Parameter fit (H0, Ωm, α, β)"):
        f = cfg.fit
        f.enabled = st.checkbox("fit the parameters with the matrix", value=f.enabled,
                                help="Fits α and β (levels A and B), M, H0, Ωm and, for wCDM, w, using the "
                                     "covariance matrix rebuilt for every trial α, β.")
        f.fit_alpha_beta = "auto" if st.checkbox("fit α and β (levels A, B)", value=f.fit_alpha_beta != False) else False  # noqa: E712
        f.use_fitted_alpha_beta = st.checkbox(
            "build the final μ and matrix with the fitted α, β", value=f.use_fitted_alpha_beta,
            help="On: the data decide α and β. Off: the exported distances and matrix keep the α and β "
                 "entered under Standardisation.")
        methods = ["auto", "calibrators", "M_prior", "none"]
        f.H0 = st.selectbox("how H0 is measured", methods, index=methods.index(f.H0) if f.H0 in methods else 0,
                            help="Supernovae fix only M + 5 log10 H0. H0 needs calibrator SNe with independent "
                                 "distances (columns IS_CALIBRATOR + CEPH_DIST) or a prior on M.")
        use_p = st.checkbox("use a prior on M", value=bool(f.M_prior))
        if use_p:
            mp = f.M_prior or [-19.253, 0.027]
            a = st.number_input("M prior: mean", value=float(mp[0]), step=0.01, format="%.3f")
            b = st.number_input("M prior: σ", value=float(mp[1]), step=0.005, format="%.3f")
            f.M_prior = [a, b]
            st.caption("Default: SH0ES, M = −19.253 ± 0.027 (Riess+2022, SNANA magnitude scale).")
        else:
            f.M_prior = None
        f.z_min = st.number_input("lowest redshift of Hubble-flow SNe", value=float(f.z_min), step=0.005, format="%.3f")
    with st.sidebar.expander("Light-curve fitting (raw photometry)"):
        lc = cfg.lightcurve
        models = list(dict.fromkeys(["salt3", "salt2", "salt3-nir", lc.model]))
        lc.model = st.selectbox("SALT model", models, index=models.index(lc.model))
        prefixes = list(dict.fromkeys(["sdss", "des", "lsst", "ztf", "ps1", "megacampsf", lc.band_prefix]))
        lc.band_prefix = st.selectbox("single-letter band system", prefixes, index=prefixes.index(lc.band_prefix), help="'g' becomes e.g. 'desg'")
        bm = st.text_area("band map (raw = sncosmo name, one per line)",
                          value="\n".join(f"{k} = {v}" for k, v in lc.band_map.items()),
                          placeholder="g = desg\nB = bessellb")
        lc.band_map = {a.split("=")[0].strip(): a.split("=")[1].strip() for a in bm.splitlines() if "=" in a}
        lc.mw_dust = st.checkbox("Milky Way dust (MWEBV)", value=lc.mw_dust)
    st.sidebar.download_button("Download this config (YAML)", cfg.to_yaml(), "sncov_config.yaml", "text/yaml")
    st.sidebar.caption(f"sncov {__version__}")
    return cfg


# ---------------------------------------------------------------- main
def main():
    cfg = sidebar_config()
    st.title("Supernova Distance Covariance Toolkit")
    st.caption("Upload supernova data in any common format — raw light curves, SALT fit parameters or "
               "distance moduli — and build a validated statistical + systematic covariance matrix.")

    t_up, t_res, t_dl, t_help = st.tabs(["1 · Data", "2 · Results", "3 · Downloads", "Method & formats"])

    with t_up:
        c1, c2 = st.columns([3, 2])
        with c1:
            files = st.file_uploader("Supernova data (any number of files, any format; zip archives allowed)",
                                     accept_multiple_files=True, key="data")
        with c2:
            meta = st.file_uploader("Light-curve metadata (optional): name, z, mwebv, host mass…",
                                    accept_multiple_files=True, key="meta")
            with st.expander("Merge with a published sample (optional)"):
                st.caption("e.g. Pantheon+SH0ES.dat + Pantheon+SH0ES_STAT+SYS.cov")
                base_tab = st.file_uploader("base table", key="btab")
                base_cov = st.file_uploader("base covariance", key="bcov")
        paths = _save_uploads(files, "data")
        mpaths = _save_uploads(meta, "meta")
        overrides = dict(cfg.columns)

        detected = []
        if paths:
            st.subheader("Detected inputs")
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
                    with st.expander(f"{icon} **{p.name}** — {it.fmt} · {lvl.label} · "
                                     f"{n} {'light curves' if lvl is DataLevel.LIGHTCURVE else 'rows'}",
                                     expanded=lvl is DataLevel.UNKNOWN):
                        if lvl is DataLevel.UNKNOWN:
                            st.warning("Columns not recognised. Missing for level B: "
                                       f"{missing_for(it.df, DataLevel.SALT)}; level C: "
                                       f"{missing_for(it.df, DataLevel.DISTANCE)}. Map them below.")
                        src_cols = ["—"] + [str(c) for c in it.mapping.keys()] + \
                            [str(c) for c in it.df.columns if c not in it.mapping.values()]
                        inv = {v: k for k, v in it.mapping.items()}
                        cols = st.columns(4)
                        shown = [f for f in KEY_FIELDS if lvl is DataLevel.UNKNOWN
                                 or inv.get(f, "—") != "—" or f in it.df.columns]
                        for i, fld in enumerate(shown):
                            cur = inv.get(fld, "—")
                            choice = cols[i % 4].selectbox(fld, src_cols, index=src_cols.index(cur) if cur in src_cols else 0,
                                                           key=f"map_{p.name}_{j}_{fld}")  # a zip can hold several tables
                            if choice != "—" and choice != cur:
                                overrides[fld] = choice
                        if lvl is DataLevel.LIGHTCURVE:
                            st.dataframe(pd.DataFrame([{"name": lc.name, "points": len(lc.data),
                                                        "bands": ", ".join(lc.bands),
                                                        "z": lc.meta.get("z", lc.meta.get("zhel"))}
                                                       for lc in it.lightcurves]), hide_index=True, width="stretch")
                        else:
                            st.dataframe(it.df.head(50), width="stretch", hide_index=True)
        cfg.columns = overrides

        opt1, opt2, opt3 = st.columns(3)
        supplied = opt1.selectbox("A supplied N×N matrix is…", ["auto", "total", "systematic", "ignore"],
                                  help="auto: total for distance tables, systematic for SALT tables")
        cosmo_model = opt2.selectbox("Consistency-check fit", ["LCDM", "wCDM", "none"], help="Fits the Hubble diagram with the matrix to test it (χ²/dof ≈ 1). Not a cosmology result.")
        want_csv = opt1.checkbox("Also write CSV matrix", value=False,
                                 help="N×N with SN names; large and slow for big samples. .cov, .npz and .fits are always written.")
        go_btn = opt3.button("Build covariance matrix", type="primary", disabled=not paths, width="stretch")

        if go_btn:
            import time
            from sncov.timing import format_seconds
            bar = st.progress(0.0, text="starting")
            base = None
            if base_tab is not None and base_cov is not None:
                base = _save_uploads([base_tab], "base") + _save_uploads([base_cov], "base")
            try:
                t_start = time.perf_counter()
                res = run(paths, cfg, metadata=mpaths, base=base, supplied_matrix=supplied,
                          fit_cosmo=cosmo_model != "none", cosmo_model=cosmo_model if cosmo_model != "none" else "LCDM",
                          progress=lambda m, f: bar.progress(min(max(f or 0.0, 0.0), 1.0) * 0.9, text=m))
                out = _workdir() / "output"
                old = st.session_state.get("report_thread")
                if old is not None and old.is_alive():
                    old.join(timeout=60)          # never delete files a previous report is writing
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

                def _finish(r=res, o=out, z=zip_path):
                    try:
                        r.export_report(o)
                    except Exception as exc:          # reported in the Downloads tab
                        r.report_error = str(exc)
                    try:                              # zip last, so it contains the figures and the report
                        _zip_dir(o, z)
                    except Exception as exc:
                        r.zip_error = str(exc)
                th = threading.Thread(target=_finish, name="sncov-report", daemon=True)
                th.start()
                st.session_state.report_thread = th
                st.session_state.result = res
                st.session_state.outdir = str(out)
                bar.progress(1.0, text="done")
                msg = f"Built a {res.covariance.n}×{res.covariance.n} covariance matrix"
                if res.merged is not None:
                    nm = res.merged.n_base + res.merged.n_new
                    msg += f" and merged it with the published sample into a {nm}×{nm} matrix"
                st.success(msg + f" in **{format_seconds(res.wall_seconds)}**. Open the Results tab.")
            except PipelineError as e:
                st.error(str(e))
            except Exception as e:
                st.exception(e)

    res = st.session_state.get("result")
    with t_res:
        if res is None:
            st.info("Build a covariance matrix first.")
        else:
            show_results(res)
    with t_dl:
        if res is None:
            st.info("Nothing to download yet.")
        else:
            th = st.session_state.get("report_thread")
            busy = th is not None and th.is_alive()
            if busy:
                st.info("⏳ The figures, the HTML report and the zip of everything are still being prepared "
                        "in the background (large samples take up to a minute). The files below are ready now.")
                if st.button("Refresh downloads"):
                    st.rerun()
            elif getattr(res, "report_error", None):
                st.warning(f"The figures/report could not be written: {res.report_error}")
            elif "figures & report" in res.timings:
                from sncov.timing import format_seconds
                st.caption(f"Figures and report finished in the background in "
                           f"{format_seconds(res.timings['figures & report'])}.")
            show_downloads(Path(st.session_state.outdir), _workdir() / "sncov_results.zip", busy,
                           getattr(res, "zip_error", None))
    with t_help:
        show_help()


def show_results(res):
    cov, t, v = res.covariance, res.covariance.table, res.covariance.validation
    tiles = [("Supernovae", f"{cov.n}", f"{len(res.removed)} removed by cuts" if len(res.removed) else "no cuts applied"),
             ("Validation", "passed ✓" if v.passed else "failed ✕", "symmetric · positive-definite" if v.passed else ""),
             ("Median σμ (total)", f"{np.median(t['mu_err_total']):.3f}", "mag"),
             ("Condition number", f"{v.condition_number:.2e}", "λmax / λmin"),
             ("Data level", res.level.value, res.level.label.split(" - ")[-1])]
    from sncov.timing import format_seconds
    wall = getattr(res, "wall_seconds", None) or sum(res.timings.values())
    tiles.append(("Build time", format_seconds(wall), "measured, incl. writing the matrices"))
    st.markdown(
        "<style>.sncov-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:8px 0 16px}"
        ".sncov-tile{border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:12px 14px}"
        ".sncov-tile .l{font-size:13px;opacity:.7}"
        ".sncov-tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.3}"
        ".sncov-tile .s{font-size:12px;opacity:.7}</style><div class='sncov-tiles'>"
        + "".join(f"<div class='sncov-tile'><div class='l'>{a}</div><div class='v'>{b}</div><div class='s'>{c}</div></div>"
                  for a, b, c in tiles) + "</div>", unsafe_allow_html=True)
    if not v.passed:
        st.error(" · ".join(v.messages))
    for n in cov.notes:
        if not n.startswith("fitted σ_int"):
            st.caption("• " + n)
    with st.expander("Where the time went"):
        rows = [{"step": k, "seconds": round(s, 3), "share": f"{100 * s / max(wall, 1e-9):.0f}%"}
                for k, s in res.timings.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if getattr(res, "scatter_fit", None) is not None:
        sf = res.scatter_fit
        with st.expander(f"Fitted intrinsic scatter per sample ({len(sf.values)} samples)", expanded=True):
            st.caption("Each sample's σ_int is set so its Hubble residuals have χ²/dof = 1. "
                       + (f"At the upper bound (usually outliers): {', '.join(sf.at_bound)}." if sf.at_bound else ""))
            st.dataframe(pd.DataFrame([{"sample": k, "SNe": sf.counts.get(k, 0), "σ_int [mag]": round(v, 4)}
                                       for k, v in sorted(sf.values.items(), key=lambda kv: -sf.counts.get(kv[0], 0))]),
                         hide_index=True, width="stretch")

    order = np.argsort(t["z"].to_numpy())
    # Full-width sections (stacked) so nothing is squeezed on laptops/projectors.
    # In the order of the analysis: (mB, x1, c) covariance -> fitted parameters -> covariance of mu.
    show_eta_covariance(res, order)
    show_parameter_fit(res)
    st.subheader("Covariance matrix of the distance moduli μ")
    ab = getattr(res, "alpha_beta", None)
    if ab:
        st.caption(f"Calculated from the (m_B, x1, c) covariance with α = {ab['alpha']:.4f}, β = {ab['beta']:.4f} "
                   + ("(fitted from these data)." if ab["source"] == "fitted" else "(from the settings, not fitted)."))
    options = ["total", "statistical", "systematic"] + [f"stat: {k}" for k in cov.stat_components] + \
        [f"sys: {s.name}" for s in cov.systematics if s.applied and s.matrix is not None]
    c1, c2 = st.columns([2, 1])
    which = c1.selectbox("Matrix", options)
    kind = c2.radio("Show", ["correlation", "covariance"], horizontal=True)
    M = {"total": cov.cov, "statistical": cov.cov_stat, "systematic": cov.cov_sys}.get(which)
    if M is None:
        name = which.split(": ", 1)[1]
        M = cov.stat_components.get(name) if which.startswith("stat") else \
            next(s.matrix for s in cov.systematics if s.name == name)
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
        fig = go.Figure(go.Heatmap(z=Z, x=ns, y=ns, colorscale=DIV, zmin=-1, zmax=1,
                                   colorbar=dict(title="ρ"),
                                   hovertemplate="%{y} × %{x}<br>ρ = %{z:.3f}<extra></extra>"))
    else:
        fig = go.Figure(go.Heatmap(z=Ms, x=ns, y=ns, colorscale=SEQ, zmin=0,
                                   zmax=float(np.percentile(np.abs(Ms), 99.5)) or None,
                                   colorbar=dict(title="mag²"),
                                   hovertemplate="%{y} × %{x}<br>C = %{z:.3e} mag²<extra></extra>"))
    # square cells, whatever the screen width
    fig.update_yaxes(type="category", autorange="reversed", showticklabels=False, scaleanchor="x", scaleratio=1,
                     constrain="domain", constraintoward="top")
    fig.update_xaxes(type="category", showticklabels=False, constrain="domain", constraintoward="left")
    _chart(fig, f"{which.capitalize()} — {kind}, supernovae sorted by redshift", 600,
           f"display decimated by {step} for speed; downloads contain the full matrix" if step > 1 else "")

    st.subheader("Hubble diagram")
    from sncov.cosmo import distance_modulus
    fit = res.cosmology
    Om0 = fit.params["Om0"] if fit else res.config.fiducial.Om0
    w0 = fit.params.get("w0", -1.0) if fit else -1.0
    dM = fit.params["dM"] if fit else float(np.median(t["mu"] - distance_modulus(t["z"], None, res.config.fiducial.H0, Om0)))
    zz = np.geomspace(max(t["z"].min() * 0.8, 1e-3), t["z"].max() * 1.15, 300)
    fig = go.Figure()
    surveys = t["survey"].astype(str) if "survey" in t.columns else pd.Series(["all"] * len(t))
    palette = [S1, S2, S3, "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    for i, s in enumerate(pd.unique(surveys)[:8]):
        sel = (surveys == s).to_numpy()
        fig.add_trace(go.Scatter(x=t["z"][sel], y=t["mu"][sel], mode="markers", name=str(s),
                                 error_y=dict(array=t["mu_err_total"][sel], thickness=0.8, width=0),
                                 marker=dict(size=7, color=palette[i], line=dict(width=1, color="#fcfcfb")),
                                 text=t["name"][sel],
                                 hovertemplate="%{text}<br>z = %{x:.4f}<br>μ = %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=zz, y=distance_modulus(zz, None, res.config.fiducial.H0, Om0, w0) + dM,
                             mode="lines", name="best fit" if fit else "fiducial", line=dict(color="#52514e", width=2)))
    fig.update_xaxes(type="log", title="redshift z")
    fig.update_yaxes(title="distance modulus μ [mag]")
    _chart(fig, "Distance modulus against redshift, coloured by survey", 520)
    show_consistency(res)
    show_window(res)

    st.subheader("Error budget")
    b = cov.error_budget().sort_values("rms_sigma_mag")
    fig = go.Figure(go.Bar(x=b["rms_sigma_mag"], y=b["component"].str.replace("_", " "), orientation="h",
                           marker=dict(color=[S1 if k == "statistical" else S2 for k in b["kind"]],
                                       line=dict(width=2, color="#fcfcfb")),
                           hovertemplate="%{y}: %{x:.4f} mag<extra></extra>"))
    fig.update_xaxes(title="RMS σμ contribution [mag]")
    _chart(fig, "RMS contribution per supernova (blue = statistical, orange = systematic)", 80 + 32 * len(b))
    st.dataframe(pd.DataFrame([{"systematic": s.name, "type": s.type, "applied": s.applied,
                                "rms σ [mag]": round(s.rms_mag, 5), "note": s.note or s.doc}
                               for s in cov.systematics]), hide_index=True, width="stretch")

    with st.expander(f"Hubble-diagram table ({cov.n} rows)"):
        st.dataframe(t, hide_index=True, width="stretch")
    if len(res.removed):
        with st.expander(f"Removed by quality cuts ({len(res.removed)})"):
            st.dataframe(res.removed, hide_index=True, width="stretch")
    if res.lc_fits is not None:
        with st.expander(f"Light-curve fits ({len(res.lc_fits)} ok, "
                         f"{0 if res.lc_failures is None else len(res.lc_failures)} failed)"):
            st.dataframe(res.lc_fits, hide_index=True, width="stretch")
            if res.lc_failures is not None and len(res.lc_failures):
                st.dataframe(res.lc_failures, hide_index=True, width="stretch")
    if cov.duplicates:
        with st.expander(f"Duplicate supernovae ({len(cov.duplicates)})"):
            st.write([" = ".join(d) for d in cov.duplicates])
    if res.merged is not None:
        mr = res.merged
        st.subheader("Merged with published sample")
        st.write(f"{mr.n_base} base + {mr.n_new} new SNe → {mr.n_base + mr.n_new}×{mr.n_base + mr.n_new} matrix. "
                 f"{mr.validation.summary()}")
        st.write("Cross-sample systematics: " + (", ".join(mr.cross_terms) or "none"))
    with st.expander("Run log & provenance"):
        st.code("\n".join(res.log))
        st.json(res.provenance)


def _matrix_options(cov):
    opts = {"total": cov.cov, "statistical": cov.cov_stat, "systematic": cov.cov_sys}
    opts.update({f"stat: {k}": v for k, v in cov.stat_components.items()})
    opts.update({f"sys: {s.name}": s.matrix for s in cov.systematics if s.applied and s.matrix is not None})
    return opts


def show_eta_covariance(res, order):
    """The covariance of the measured light-curve parameters: the input of the alpha, beta fit."""
    e = getattr(res, "eta_cov", None)
    if e is None:
        return
    st.subheader("Covariance of m_B, x1 and c")
    st.caption("The first matrix: errors of the light-curve parameters and how they are linked. It does not depend "
               "on α and β; it is used to fit them. The m_B part also holds the terms that act on brightness "
               "directly (intrinsic scatter, lensing, velocities).")
    k = min(e.n, 30)               # few enough to see every supernova's cells
    pick = order[np.unique(np.linspace(0, e.n - 1, k).round().astype(int))]
    names = e.table["name"].astype(str).to_numpy()
    lab = [f"{q} · {j} · {names[i]}" for q in ("m_B", "x1", "c") for j, i in enumerate(pick)]
    fig = go.Figure(go.Heatmap(z=e.correlation(pick), x=lab, y=lab, colorscale=DIV, zmin=-1, zmax=1,
                               colorbar=dict(title="ρ"), hovertemplate="%{y} × %{x}<br>ρ = %{z:.3f}<extra></extra>"))
    m = len(pick)
    ticks = dict(tickmode="array", tickvals=[lab[m // 2 + b * m] for b in range(3)], ticktext=["m_B", "x1", "c"])
    fig.update_yaxes(type="category", autorange="reversed", scaleanchor="x", scaleratio=1, constrain="domain",
                     constraintoward="top", **ticks)
    fig.update_xaxes(type="category", constrain="domain", constraintoward="left", **ticks)
    for b in (1, 2):
        fig.add_hline(y=b * m - 0.5, line=dict(color="#52514e", width=1))
        fig.add_vline(x=b * m - 0.5, line=dict(color="#52514e", width=1))
    _chart(fig, "Correlation of m_B, x1 and c — each block sorted by redshift", 560,
           f"{m} of {e.n} supernovae shown; covariance_mB_x1_c.npz holds all of them" if m < e.n else "")


def show_parameter_fit(res):
    """The fitted parameters: H0, Omega_m (w), alpha, beta, M, each with its error."""
    pf = getattr(res, "param_fit", None)
    st.subheader("Parameter fit")
    if pf is None:
        st.caption("Not run (switch it on in the sidebar under *Parameter fit*).")
        return
    show = [(k, lab) for k, lab in (("H0", "H0 [km/s/Mpc]"), ("Om0", "Ωm"), ("w0", "w"), ("alpha", "α"),
                                    ("beta", "β"), ("M", "M")) if k in pf.params]
    html = ""
    for k, lab in show:                       # same tiles as the summary (st.metric cuts long values off)
        fmt = "{:.2f}" if k == "H0" else "{:.3f}"
        err = "held fixed" if k in pf.fixed else f"± {fmt.format(pf.errors.get(k, float('nan')))}"
        html += (f"<div class='sncov-tile'><div class='l'>{lab}</div><div class='v'>{fmt.format(pf.params[k])}</div>"
                 f"<div class='s' style='font-size:15px'>{err}</div></div>")
    st.markdown(f"<div class='sncov-tiles'>{html}</div>", unsafe_allow_html=True)
    if pf.h0_method == "calibrators":
        how = (f"H0 is measured from {pf.n_calibrators} calibrator supernovae with independent "
               "(e.g. Cepheid) distances.")
    elif pf.h0_method == "M prior":
        mp = res.config.fit.M_prior
        how = f"H0 is measured with the prior M = {mp[0]} ± {mp[1]}."
    else:
        how = ("H0 is not measured: supernovae alone fix only M + 5 log₁₀ H0. Add calibrator supernovae "
               "(IS_CALIBRATOR, CEPH_DIST) or a prior on M in the sidebar; M is shown for H0 = 70.")
    st.caption(f"{pf.model}, {pf.n_sn} supernovae, χ²/dof = {pf.chi2:.1f} / {pf.ndof} = {pf.chi2_red:.3f}. {how} "
               + ("α and β are fitted together with the cosmology: the covariance matrix is rebuilt from the "
                  "(m_B, x1, c) blocks for every trial α, β. " if "alpha" in pf.params and "alpha" not in pf.fixed else "")
               + "Errors include the correlations between all parameters.")
    for n in pf.notes:
        st.caption("• " + n)
    if pf.correlation is not None and len(pf.corr_names) > 1:
        with st.expander("Correlations between the parameters"):
            lab = [{"Om0": "Ωm", "w0": "w", "alpha": "α", "beta": "β"}.get(k, k) for k in pf.corr_names]
            st.dataframe(pd.DataFrame(np.round(pf.correlation, 3), index=lab, columns=lab), width="stretch")


def show_consistency(res):
    """Explain the cosmology fit as what it is: a goodness-of-fit test of the matrix."""
    fit = res.cosmology
    st.subheader("Consistency check")
    if fit is None:
        st.caption("Not run.")
        return
    ok_chi = fit.chi2_ok
    om_free = "Om0" not in fit.fixed
    ok_om = (not om_free) or (0.2 <= fit.params["Om0"] <= 0.45)
    c = st.columns(3)
    c[0].markdown(f"**χ²/dof** &nbsp; {fit.chi2:.1f} / {fit.ndof} = **{fit.chi2_red:.3f}** "
                  f"{'✓' if ok_chi else '⚠'}  \n<small>expected 1 ± {fit.chi2_tolerance:.2f} for {fit.ndof} dof</small>",
                  unsafe_allow_html=True)
    if om_free:
        c[1].markdown(f"**Ωm** &nbsp; {fit.params['Om0']:.3f} ± {fit.errors['Om0']:.3f} {'✓' if ok_om else '⚠'}"
                      + (f"  ·  **w** {fit.params['w0']:.2f} ± {fit.errors['w0']:.2f}" if "w0" in fit.params else ""))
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
        "The offset dM absorbs the H0–M degeneracy.")
    if not ok_chi or not ok_om:
        st.warning("The fit is outside the expected range. Check the column mapping, the σ_int setting and "
                   "the notes above before using this matrix.")


def show_window(res):
    """Movable window (max 10 x 10) showing the actual matrix values."""
    from sncov.viewer import MAX_WINDOW, clamp_start, matrix_window, order_index

    cov, t = res.covariance, res.covariance.table
    n = cov.n
    st.subheader("Matrix values")
    st.caption(f"Inspect the numbers of the {n}×{n} matrix through a window of up to "
               f"{MAX_WINDOW}×{MAX_WINDOW}. Rows and columns can start at different places to look at "
               "off-diagonal blocks.")
    opts = _matrix_options(cov)
    a, b, c, d = st.columns([2, 1.3, 1.3, 1])
    which = a.selectbox("Matrix", list(opts), key="win_matrix")
    kind = b.radio("Values", ["covariance", "correlation"], horizontal=True, key="win_kind")
    by = c.radio("Order", ["input", "redshift"], horizontal=True, key="win_order")
    size = d.number_input("Window size", 1, min(MAX_WINDOW, n), min(MAX_WINDOW, n), key="win_size")
    order = order_index(t["z"].to_numpy(), n, "z" if by == "redshift" else "input")
    names_sorted = t["name"].astype(str).to_numpy()[order]

    for k in ("win_row", "win_col"):          # keep positions valid when size/order change
        if k in st.session_state:
            st.session_state[k] = clamp_start(st.session_state[k], size, n)

    e, f, g = st.columns([1.7, 1, 1.3])
    jump = e.selectbox("Jump to supernova", ["—"] + list(names_sorted), key="win_jump",
                       help="Centres the window on this supernova")
    # apply a *new* jump once, before the row/column widgets are drawn in this run
    target = (jump, by, size)
    if jump != "—" and st.session_state.get("win_jump_applied") != target:
        pos = int(np.where(names_sorted == jump)[0][0])
        st.session_state.win_row = st.session_state.win_col = clamp_start(pos - size // 2, size, n)
        st.session_state.win_jump_applied = target
    row0 = f.number_input("First row", 0, max(n - size, 0), step=1, key="win_row")
    diag = g.checkbox("Diagonal block", value=True, key="win_diag", help="Columns start where rows start. Untick to view an off-diagonal block.")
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
    fig = go.Figure(go.Heatmap(
        z=vals, x=xlab, y=ylab, customdata=zrow, colorscale=DIV, zmin=zmin, zmax=zmax, zmid=0,
        xgap=2, ygap=2, showscale=False,
        hovertemplate="row %{y} (z=%{customdata:.3f})<br>col %{x}<br>value = %{z:.6e}<extra></extra>"))
    # value printed in every cell: light text on strong (dark) cells, dark text on light cells
    fig.update_layout(annotations=[
        dict(x=xlab[j], y=ylab[i], text=text[i][j], showarrow=False,
             font=dict(size=11, color="#ffffff" if abs(vals[i, j]) > 0.55 * abs(zmax) else "#0b0b0b"))
        for i in range(vals.shape[0]) for j in range(vals.shape[1])])
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    fig.update_xaxes(side="bottom", tickangle=-45, tickfont=dict(size=10))
    title = f"{which} — {kind} in {unit}, rows {r[0]}–{r[1]} × columns {cc[0]}–{cc[1]}"
    _chart(fig, title, 160 + 46 * size)
    if kind == "covariance":
        st.caption(f"Values are the real covariances in {unit} (3 significant figures, the same numbers as in the "
                   "downloaded files); hover a cell for the full value. Colour is scaled "
                   "to the largest |value| in the window (blue negative, red positive). The diagonal (variances σ²) "
                   "usually dominates; switch to correlation to see the off-diagonal structure.")
    with st.expander("Values as a table"):
        # position-prefixed labels: a supernova observed twice would give duplicate column names
        shown = W.set_axis(ylab, axis=0).set_axis(xlab, axis=1)
        st.dataframe(shown.style.format("{:.6e}" if kind == "covariance" else "{:.6f}"), width="stretch")
        st.download_button("Download this window (CSV)", W.to_csv(float_format="%.10e"),
                           f"window_{which.replace(': ', '_')}_{kind}_r{r[0]}_c{cc[0]}.csv", "text/csv",
                           key="win_dl")


def show_downloads(out: Path, zip_path: Path, busy: bool = False, zip_error: str | None = None):
    files = sorted(p for p in out.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    # Buttons read their file only when clicked (deferred data) and don't rerun the page
    # (on_click="ignore"): a rerun would replace the download link while the browser is fetching it.
    if zip_path.exists() and not busy:
        st.download_button(f"Download everything (zip, {_size(zip_path.stat().st_size)})", _reader(zip_path),
                           "sncov_results.zip", "application/zip", type="primary", icon=":material/download:",
                           on_click="ignore", key="dl_zip")
    elif zip_error:
        st.warning(f"The zip could not be written ({zip_error}). Download the files one by one below.")
    else:
        st.button("Preparing the zip of everything…", type="primary", disabled=True, key="dl_zip_wait")
    st.caption(f"{len(files)} files, {_size(total)} in total. Matrices in .cov / .npz / .fits"
               + (" / .csv" if any(p.suffix == ".csv" and p.stem.startswith("covariance") for p in files) else "")
               + ", the Hubble table, error budget, validation & provenance JSON, the exact config and an HTML report."
               + (" Large files take a moment to start downloading." if total > 50e6 else ""))
    cols = st.columns(3)
    for i, p in enumerate(files):
        cols[i % 3].download_button(f"{p.relative_to(out).as_posix()} · {_size(p.stat().st_size)}", _reader(p),
                                    p.name, on_click="ignore", key=f"dl_{p}")


def show_help():
    st.markdown(r"""
### What the tool computes
For *N* supernovae it builds the *N × N* covariance of the distance moduli, $C = C_\text{stat} + C_\text{sys}$.

**Distances** (SALT2/SALT3 Tripp relation): $\mu = m_B - M + \alpha x_1 - \beta c + \delta_\text{host} - \delta_\text{bias}$

**Statistical** (diagonal, plus duplicate-SN off-diagonals):
$\sigma^2_{\mu,i} = \mathbf a^T \Sigma_i \mathbf a + \sigma_\text{int}^2 + (0.055 z)^2 + \left(\tfrac{d\mu}{dz}\right)^2\left[\sigma_z^2 + \left(\tfrac{(1+z)\sigma_v}{c}\right)^2\right]$,
with $\mathbf a = (1, \alpha, -\beta)$ and $\Sigma_i$ the covariance of $(m_B, x_1, c)$.

**Systematic**: for each source *k*, shift it by 1σ, record each SN's change $\Delta\mu_k$ and add $\Delta\mu_k \Delta\mu_k^T$.

### Accepted inputs
| Level | Content | Formats |
|---|---|---|
| A | raw light curves (time, band, flux/mag) | CSV/TSV/text, SNANA `.DAT`, SNANA HEAD+PHOT FITS, FITS tables, zip of files |
| B | SALT fits (z, mB or x0, x1, c, errors, covariances) | CSV, whitespace text, SNANA FITRES, JLA `lcparams`, FITS, ECSV, VOTable, IPAC `.tbl`, Excel, Parquet, JSON |
| C | distances (z, μ, σμ) | as B, incl. Pantheon+ `.dat`, DES `HD.csv`, header-less Union2.1 |
| matrices | covariance | Pantheon `.cov`, square text, `.npy`, `.npz`, FITS image (JLA C_eta 3N×3N also accepted) |

Column names are recognised automatically (`zHD`/`zcmb`/`z`, `MU`/`mu`, `mBERR`/`dmb`, …) and can be overridden per file.
""")


# Streamlit runs this file as "__main__".  Parallel light-curve workers re-import it
# under another name on Windows/macOS and must not render the page.
if __name__ == "__main__":
    main()
