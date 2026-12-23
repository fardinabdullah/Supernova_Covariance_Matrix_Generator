"""End-to-end orchestration: inputs -> (light-curve fits) -> cuts -> covariance of (mB, x1, c)
-> fit of alpha, beta and cosmology -> distances and their covariance -> validation -> (merge) -> (cosmology check) -> exports + provenance."""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from . import __version__
from .config import Config
from .cosmo import CosmoFit, fit_cosmology
from .covariance import CovarianceResult, build_covariance
from .merge import MergeResult, merge
from .quality import apply_cuts, required_errors
from .readers import LightCurve, Loaded, LoadedMatrix, LoadedTable, load
from .schema import DataLevel, missing_for
from .standardize import ensure_mb, compute_mu, lc_variance, repair_blocks, salt_cov_blocks
from .validation import validate
from .timing import StageTimer

Progress = Optional[Callable[[str, float], None]]


class PipelineError(RuntimeError):
    pass


@dataclass
class RunResult:
    config: Config
    inputs: List[str]
    level: DataLevel
    covariance: CovarianceResult
    removed: pd.DataFrame
    lc_fits: Optional[pd.DataFrame] = None
    lc_failures: Optional[pd.DataFrame] = None
    merged: Optional[MergeResult] = None
    cosmology: Optional[CosmoFit] = None
    provenance: Dict = field(default_factory=dict)
    log: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)     # seconds per stage
    scatter_fit: Optional[object] = None                        # ScatterFit when sigma_int: fit
    eta_cov: Optional[object] = None                            # EtaCovariance: the matrix before alpha, beta (levels A, B)
    param_fit: Optional[object] = None                          # ParameterFitResult: H0, Omega_m, w, alpha, beta, M
    alpha_beta: Dict = field(default_factory=dict)              # α, β of the final μ and matrix: {alpha, beta, source}
    wall_seconds: Optional[float] = None                        # total wall time incl. export (set by the app)

    @property
    def build_seconds(self) -> float:
        return float(sum(v for k, v in self.timings.items() if k != "export"))

    def export(self, outdir, formats: Sequence[str] = ("cov", "npz", "fits"),
               report: bool = True, figures: bool = True) -> Dict[str, Path]:
        """Write all products.  Data files first ('export'), then figures and the
        HTML report ('figures & report'); each part is timed separately."""
        files = self.export_data(outdir, formats)
        if report or figures:
            files.update(self.export_report(outdir, report=report, figures=figures))
        return files

    def export_data(self, outdir, formats: Sequence[str] = ("cov", "npz", "fits")) -> Dict[str, Path]:
        """Matrices, tables, validation, provenance and config (no figures)."""
        import time
        from .report import export_run
        t0 = time.perf_counter()
        files = export_run(self, outdir, formats=formats, report=False, figures=False)
        self._finish_timing("export", time.perf_counter() - t0, files)
        return files

    def export_report(self, outdir, report: bool = True, figures: bool = True) -> Dict[str, Path]:
        """Figures (PNG) and the self-contained HTML report.  Safe to run in a
        background thread after export_data()."""
        import time
        from .report import export_run
        t0 = time.perf_counter()
        files = export_run(self, outdir, formats=(), report=report, figures=figures)
        self._finish_timing("figures & report", time.perf_counter() - t0, files)
        return {k: v for k, v in files.items() if k in ("report",) or str(v).endswith(".png")} or files

    def _finish_timing(self, stage: str, seconds: float, files: Dict[str, Path]) -> None:
        from .export import write_json
        self.timings[stage] = seconds
        self.provenance["timings_s"] = {k: round(v, 4) for k, v in self.timings.items()}
        self.provenance["total_s"] = round(sum(self.timings.values()), 4)
        if "provenance" in files:   # rewrite so it includes this stage's time
            write_json(files["provenance"], {**self.provenance, "log": self.log})


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> Dict[str, str]:
    import importlib
    out = {"sncov": __version__, "python": platform.python_version()}
    for m in ("numpy", "scipy", "pandas", "astropy", "sncosmo"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:
            out[m] = "not installed"
    return out


def _attach_metadata(lcs: List[LightCurve], meta: pd.DataFrame) -> int:
    """Fill missing redshift etc. of light curves from a metadata table (by name)."""
    if "name" not in meta.columns:
        return 0
    m = meta.set_index(meta["name"].astype(str).str.strip().str.lower())
    n = 0
    for lc in lcs:
        key = lc.name.strip().lower()
        if key not in m.index:
            continue
        row = m.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for col in ("z", "zhel", "zerr", "vpec_err", "mwebv", "ra", "dec", "survey", "host_logmass", "host_logmass_err",
                    "is_calibrator", "calibrator_mu", "calibrator_mu_err"):
            if col in row.index and col not in lc.meta and pd.notna(row[col]):
                lc.meta[col] = row[col]
        n += 1
    return n


def _lc_workers(cfg: Config, n_lc: int) -> int:
    from .lightcurve import n_workers
    return n_workers(cfg.lightcurve, n_lc) if n_lc else 1


def _salt_to_distance(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Convert a level-B table to level C (used when B and C inputs are mixed)."""
    df = ensure_mb(df, cfg.standardization.mb_x0_offset)
    out = df.copy()
    out["mu"] = compute_mu(df, cfg.standardization)
    var = lc_variance(repair_blocks(salt_cov_blocks(df))[0], cfg.standardization.alpha, cfg.standardization.beta)
    s = cfg.standardization.sigma_int
    sig_int = float(s.get("default", 0.1)) if isinstance(s, dict) else (0.10 if isinstance(s, str) else float(s))
    z = df["z"].to_numpy(float)
    out["mu_err"] = np.sqrt(var + sig_int ** 2 + (cfg.uncertainties.lensing_coeff * z) ** 2)
    # a blank error stays blank, so that the row is removed and reported by the cuts
    errs = df[required_errors(df, DataLevel.SALT)].to_numpy(float)
    out.loc[~np.all(np.isfinite(errs) & (errs > 0), axis=1), "mu_err"] = np.nan
    return out


def run(inputs: Sequence[Union[str, Path, Loaded]], config: Optional[Config] = None,
        metadata: Optional[Sequence[Union[str, Path]]] = None,
        base: Optional[Sequence[Union[str, Path]]] = None,
        supplied_matrix: str = "auto",
        fit_cosmo: bool = True, cosmo_model: str = "LCDM",
        progress: Progress = None) -> RunResult:
    """Run the full pipeline.

    Parameters
    ----------
    inputs : files (or already-loaded objects) holding the new supernovae;
        may include light curves, SALT tables, distance tables and matrices.
    metadata : optional tables (name, z, mwebv, host_logmass, ...) used to fill
        in light-curve metadata.
    base : optional ``[table, covariance]`` of a published compilation to merge
        with (e.g. Pantheon+SH0ES.dat + Pantheon+SH0ES_STAT+SYS.cov).
    supplied_matrix : what to do with an N x N matrix found among ``inputs``:
        ``"total"`` (use it as the full covariance), ``"systematic"`` (add it to
        the computed matrix), ``"ignore"``, or ``"auto"`` (total for level C,
        systematic for level B).  A 3N x 3N matrix with level-B data is always
        treated as the JLA-style covariance of (mB, x1, c).
    """
    cfg = config or Config()
    log: List[str] = []
    say = lambda msg, frac=None: (log.append(msg), progress and progress(msg, frac))
    timer = StageTimer()

    # 1 ---------------------------------------------------------------- load
    _t_read = timer.stage("read")
    _t_read.__enter__()
    loaded: List[Loaded] = []
    files: List[Path] = []
    for item in inputs:
        if isinstance(item, (LoadedTable, LoadedMatrix)):
            loaded.append(item)
            continue
        p = Path(item)
        files.append(p)
        got = load(p, overrides=cfg.columns, prefer=cfg.prefer_level)
        loaded.extend(got)
        for g in got:
            say(f"loaded {g.summary()}", 0.05)
    meta_tables = []
    for mp in metadata or []:
        files.append(Path(mp))
        meta_tables += [t.df for t in load(mp, overrides=cfg.columns) if isinstance(t, LoadedTable)]

    tables = [x for x in loaded if isinstance(x, LoadedTable)]
    matrices = [x for x in loaded if isinstance(x, LoadedMatrix)]
    # A published N x N matrix shipped with a table that also carries published
    # distances (e.g. Pantheon+SH0ES.dat + STAT+SYS.cov) belongs to those
    # distances: use level C, otherwise its errors would be counted twice.
    if cfg.prefer_level == "auto" and supplied_matrix in ("auto", "total"):
        sizes = {m.matrix.shape[0] for m in matrices}
        for t in tables:
            if t.level is DataLevel.SALT and len(t.df) in sizes and \
                    ("mu" in t.df.columns or "mb_corr" in t.df.columns):
                t.level = DataLevel.DISTANCE
                say(f"{Path(t.source).name}: published distances + matching {len(t.df)}x{len(t.df)} matrix "
                    "-> using the distances with that matrix (level C)")
    lc_tabs = [t for t in tables if t.level is DataLevel.LIGHTCURVE]
    b_tabs = [t for t in tables if t.level is DataLevel.SALT]
    c_tabs = [t for t in tables if t.level is DataLevel.DISTANCE]
    unknown = [t for t in tables if t.level is DataLevel.UNKNOWN]
    if lc_tabs:
        meta_tables += [t.df for t in unknown + c_tabs if "z" in t.df.columns]
        if c_tabs and not b_tabs:
            c_tabs = []  # those were metadata for the light curves
    elif unknown and not (b_tabs or c_tabs):
        t = unknown[0]
        raise PipelineError(
            f"could not recognise the columns of {Path(t.source).name}. Found: {list(t.df.columns)}. "
            f"Missing for level B: {missing_for(t.df, DataLevel.SALT)}; for level C: "
            f"{missing_for(t.df, DataLevel.DISTANCE)}. Use a column mapping (config 'columns').")
    _t_read.__exit__(None, None, None)

    # 2 ------------------------------------------------- light-curve fitting
    lc_fits = lc_fail = None
    _t_lc = timer.stage("light-curve fit") if lc_tabs else None
    if _t_lc:
        _t_lc.__enter__()
    if lc_tabs:
        from .lightcurve import fit_all
        lcs = [lc for t in lc_tabs for lc in t.lightcurves]
        for mt in meta_tables:
            _attach_metadata(lcs, mt)
        say(f"fitting {len(lcs)} light curve(s) with {cfg.lightcurve.model}", 0.1)
        cb = (lambda i, n, name: progress(f"fitting {name} ({i}/{n})", 0.1 + 0.6 * i / max(n, 1))) if progress else None
        lc_fits, lc_fail = fit_all(lcs, cfg.lightcurve, cfg.standardization.mb_x0_offset, cb)
        say(f"light-curve fits: {len(lc_fits)} succeeded, {len(lc_fail)} failed", 0.7)
        if len(lc_fits):
            b_tabs.append(LoadedTable(lc_fits, DataLevel.SALT, "light-curve fits", "SALT fit"))
    if _t_lc:
        _t_lc.__exit__(None, None, None)

    # 3 ------------------------------------------------- combine to one table
    frames = []
    if b_tabs and c_tabs:
        say("both SALT-parameter and distance tables supplied: SALT rows converted to distances")
        frames = [_salt_to_distance(t.df, cfg) for t in b_tabs] + [t.df for t in c_tabs]
        level = DataLevel.DISTANCE
    elif b_tabs:
        frames, level = [t.df for t in b_tabs], DataLevel.SALT
    elif c_tabs:
        frames, level = [t.df for t in c_tabs], DataLevel.DISTANCE
    else:
        raise PipelineError("no usable supernova data found in the inputs"
                            + (" (all light-curve fits failed)" if lc_tabs else ""))
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "name" not in df.columns:
        df["name"] = [f"SN{i:05d}" for i in range(len(df))]
    df["name"] = df["name"].astype(str)
    df["_row"] = np.arange(len(df))
    if level is DataLevel.SALT:
        df = ensure_mb(df, cfg.standardization.mb_x0_offset)
    n_input = len(df)

    # 4 ------------------------------------------------------------- cuts
    with timer.stage("quality cuts"):
        # errors may come from a supplied matrix instead of the table (see step 5)
        sizes = {m.matrix.shape[0] for m in matrices}
        errors_supplied = ((3 * n_input in sizes) if level is DataLevel.SALT
                           else (n_input in sizes and supplied_matrix in ("auto", "total")))
        kept, removed = apply_cuts(df, cfg.cuts, level, need_errors=not errors_supplied)
    say(f"quality cuts: kept {len(kept)} of {n_input}, removed {len(removed)}", 0.75)
    if len(kept) < 2:
        raise PipelineError(f"only {len(kept)} supernova(e) survive the cuts; cannot build a covariance")
    orig = kept["_row"].to_numpy()

    # 5 ----------------------------------------------------- supplied matrices
    eta = None
    supplied_total = None
    extra_sys: Dict[str, np.ndarray] = {}
    for m in matrices:
        k = m.matrix.shape[0]
        if level is DataLevel.SALT and k == 3 * n_input:
            idx = np.ravel(np.column_stack([3 * orig, 3 * orig + 1, 3 * orig + 2]))
            eta = m.matrix[np.ix_(idx, idx)]
            say(f"using {m.summary()} as JLA-style (mB, x1, c) covariance")
        elif k == n_input:
            mode = supplied_matrix if supplied_matrix != "auto" else \
                ("total" if level is DataLevel.DISTANCE else "systematic")
            sub = m.matrix[np.ix_(orig, orig)]
            if mode == "total":
                supplied_total = sub
                say(f"using {m.summary()} as the total covariance")
            elif mode == "systematic":
                extra_sys[f"supplied:{Path(m.source).name}"] = sub
                say(f"adding {m.summary()} as a systematic covariance")
        else:
            say(f"ignored {m.summary()}: size does not match {n_input} input rows")

    # 6 ---------------------------------------------------------- covariance
    from .scatter import fit_sigma_int, wants_fit
    table_in = kept.drop(columns=["_row"])
    build = lambda c: build_covariance(table_in, level, c, eta_cov=eta, orig_index=orig, extra_sys=extra_sys)
    scatter = None
    has_int_term = level is DataLevel.SALT or not cfg.uncertainties.level_c_err_is_total
    if wants_fit(cfg) and has_int_term and supplied_total is None:
        say("fitting intrinsic scatter per sample (chi2/dof = 1 for each sample)", 0.78)
        with timer.stage("σ_int fit"):
            _cfg_used, scatter, cov = fit_sigma_int(table_in, level, cfg, build)
        cov.notes.append(scatter.summary())
        say(scatter.summary(), 0.84)
    else:
        if wants_fit(cfg):
            say("sigma_int: fit not applied - the quoted errors already include intrinsic scatter "
                "(level C) or a supplied total matrix is used")
        say("building covariance matrix", 0.8)
        with timer.stage("covariance & validation"):
            cov = build(cfg)
            if supplied_total is not None:
                cov = _replace_total(cov, supplied_total, cfg)
    say(f"validation: {cov.validation.summary()}", 0.85)

    # 7 ----------- (mB, x1, c) covariance -> fit of alpha, beta, H0, ... -> final mu and matrix
    # Order: the covariance of the measured mB, x1, c comes first; it is used to fit alpha and beta;
    # only then are the distances and their covariance final.  The first build above supplies the terms.
    etac = pfit = None
    std0 = cfg.standardization
    cfg_used = cfg                      # the settings the final matrix is built with
    ab = {"alpha": float(std0.alpha), "beta": float(std0.beta), "source": "settings"}
    if level is DataLevel.SALT and supplied_total is None:
        from .etacov import build_eta_covariance
        with timer.stage("(mB, x1, c) covariance"):
            etac = build_eta_covariance(cov, cfg, eta_cov=eta)
        say(f"(mB, x1, c) covariance blocks: reproduce the distance covariance to {etac.max_rel_diff:.1e} (relative)")
        for nt in etac.notes:
            say(nt)
    if cfg.fit.enabled and cov.validation.cholesky_ok and cov.n >= 3:
        from .paramfit import fit_parameters, redshift_terms
        try:
            say("fitting the parameters with the covariance matrix", 0.86)
            with timer.stage("parameter fit"):
                pfit = fit_parameters(cov.table, cov.cov, cfg.fit, cfg.standardization, cfg.fiducial,
                                      eta=etac, model=cosmo_model if cosmo_model in ("LCDM", "wCDM") else None,
                                      redshift_cov=None if supplied_total is not None else redshift_terms(cov),
                                      total_supplied=supplied_total is not None)
            say(f"parameter fit: {pfit.summary()}", 0.88)
            for nt in pfit.notes:
                say(f"  {nt}")
        except Exception as e:  # report, never fail the matrix build
            say(f"parameter fit failed: {type(e).__name__}: {e}")
    if cfg.fit.use_fitted_alpha_beta and etac is not None and pfit is not None:
        why = _why_not_usable(pfit)
        if why:
            say(f"distances and matrix keep α = {std0.alpha:g}, β = {std0.beta:g} from the settings: {why}")
        else:
            c2 = copy.deepcopy(_cfg_used if scatter is not None else cfg)     # a fitted σ_int is kept
            c2.standardization.alpha = pfit.params["alpha"]
            c2.standardization.beta = pfit.params["beta"]
            with timer.stage("rebuild with fitted α, β"):
                cov2 = build(c2)
                eta2 = build_eta_covariance(cov2, c2, eta_cov=eta)
            if cov2.validation.passed or not cov.validation.passed:
                if scatter is not None:
                    cov2.notes.append(scatter.summary())
                cov, etac, cfg_used = cov2, eta2, c2
                ab = {"alpha": pfit.params["alpha"], "beta": pfit.params["beta"], "source": "fitted"}
                say(f"distances and matrix rebuilt with the fitted α = {ab['alpha']:.4f}, β = {ab['beta']:.4f} "
                    f"(settings: {std0.alpha:g}, {std0.beta:g})", 0.9)
                say(f"validation: {cov.validation.summary()}")
            else:
                say("the matrix rebuilt with the fitted α, β did not pass validation: α, β from the settings are kept")

    # 8 --------------------------------------------------------------- merge
    merged = None
    _t_merge = timer.stage("merge") if base else None
    if _t_merge:
        _t_merge.__enter__()
    if base:
        bt = [x for p in base for x in load(p, overrides=cfg.columns, prefer="C") if isinstance(x, LoadedTable)]
        bm = [x for p in base for x in load(p) if isinstance(x, LoadedMatrix)]
        files += [Path(p) for p in base]
        if not bt or not bm:
            raise PipelineError("merge needs a base table and a base covariance matrix")
        merged = merge(bt[0].df, bm[0].matrix, cov, cfg_used, base_label=Path(bt[0].source).stem)
        say(f"merged with base sample: {merged.n_base} + {merged.n_new} SNe; "
            f"cross terms from {merged.cross_terms or 'none'}", 0.9)
    if _t_merge:
        _t_merge.__exit__(None, None, None)

    # 9 ----------------------------------------------------------- cosmology
    cosmo = None
    if fit_cosmo and cov.validation.cholesky_ok and cov.n >= 5:
        t = cov.table
        zmax = float(t["z"].max())
        # Om0 needs many SNe over a wide redshift range; otherwise hold it fixed and
        # use chi2/dof alone as the test of the error sizes
        fix, why = None, ""
        if cov.n < 20 or zmax < 0.3:
            fix = cfg.fiducial.Om0
            why = (f"only {cov.n} SNe" if cov.n < 20 else f"maximum redshift {zmax:.2f} < 0.3") + \
                  f": Ωm cannot be constrained, held at {fix}; χ²/dof still tests the error sizes"
        try:
            with timer.stage("consistency check"):
                cosmo = fit_cosmology(t["z"], t["mu"], cov.cov, t["zhel"] if "zhel" in t.columns else None,
                                      model=cosmo_model, H0=cfg.fiducial.H0, fix_Om0=fix, reason=why)
            say(f"cosmology check: {cosmo.summary()}", 0.95)
        except Exception as e:  # never fail a run because of the sanity fit
            say(f"cosmology check skipped: {e}")

    with timer.stage("provenance"):
        hashes = [{"file": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)} for p in files if p.exists()]
    prov = {
        "tool": "sncov", "version": __version__,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.platform(),
        "software": _versions(),
        "inputs": hashes,
        "data_level": level.label,
        "n_input": n_input, "n_used": cov.n, "n_removed": len(removed),
        "timings_s": {k: round(v, 4) for k, v in timer.stages.items()},
        "build_s": round(timer.total, 4),
    }
    if scatter is not None:
        prov["fitted_sigma_int"] = {"per_sample": {k: round(v, 5) for k, v in scatter.values.items()},
                                    "default": round(scatter.default, 5)}
    say(f"built in {timer.summary()}", 1.0)
    if level is DataLevel.SALT:
        prov["alpha_beta_used"] = ab
    if pfit is not None:
        prov["parameter_fit"] = pfit.to_dict()
    return RunResult(cfg, [str(p) for p in files], level, cov, removed, lc_fits, lc_fail, merged, cosmo, prov, log,
                     timings=dict(timer.stages), scatter_fit=scatter, eta_cov=etac, param_fit=pfit,
                     alpha_beta=ab if level is DataLevel.SALT else {})


def _why_not_usable(pf) -> str:
    """Empty when the fitted alpha and beta can be used for the distances, else the reason."""
    if not all(k in pf.params and k not in pf.fixed for k in ("alpha", "beta")):
        return "they were not fitted"
    if not pf.success or not all(np.isfinite(pf.errors.get(k, np.nan)) and pf.errors[k] > 0 for k in ("alpha", "beta")):
        return "the fit did not converge"
    return ""


def _replace_total(cov: CovarianceResult, M: np.ndarray, cfg: Config) -> CovarianceResult:
    from .validation import nearest_psd
    rep = validate(M)
    notes = cov.notes + ["supplied matrix used as the total covariance (computed components shown for reference)"]
    repair = None
    if not rep.passed and cfg.psd_repair and rep.finite:
        M, repair = nearest_psd(M)
        rep = validate(M)
    t = cov.table.copy()
    t["mu_err_total"] = np.sqrt(np.diag(M))
    return CovarianceResult(t, cov.level, {"supplied_total": M}, [], M, np.zeros_like(M), M, rep, repair,
                            cov.duplicates, notes)
