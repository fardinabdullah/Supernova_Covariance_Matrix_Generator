"""End-to-end orchestration: inputs -> (light-curve fits) -> cuts -> covariance
-> validation -> (merge) -> (cosmology check) -> exports + provenance."""
from __future__ import annotations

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
from .quality import apply_cuts
from .readers import LightCurve, Loaded, LoadedMatrix, LoadedTable, load
from .schema import DataLevel, missing_for
from .standardize import ensure_mb, compute_mu, lc_variance, repair_blocks, salt_cov_blocks
from .validation import validate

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

    def export(self, outdir, formats: Sequence[str] = ("cov", "npz", "fits", "csv"),
               report: bool = True, figures: bool = True) -> Dict[str, Path]:
        from .report import export_run
        return export_run(self, outdir, formats=formats, report=report, figures=figures)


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
        for col in ("z", "zhel", "zerr", "mwebv", "ra", "dec", "survey", "host_logmass", "host_logmass_err"):
            if col in row.index and col not in lc.meta and pd.notna(row[col]):
                lc.meta[col] = row[col]
        n += 1
    return n


def _salt_to_distance(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Convert a level-B table to level C (used when B and C inputs are mixed)."""
    df = ensure_mb(df, cfg.standardization.mb_x0_offset)
    out = df.copy()
    out["mu"] = compute_mu(df, cfg.standardization)
    var = lc_variance(repair_blocks(salt_cov_blocks(df))[0], cfg.standardization.alpha, cfg.standardization.beta)
    s = cfg.standardization.sigma_int
    sig_int = float(s.get("default", 0.1)) if isinstance(s, dict) else float(s)
    z = df["z"].to_numpy(float)
    out["mu_err"] = np.sqrt(var + sig_int ** 2 + (cfg.uncertainties.lensing_coeff * z) ** 2)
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

    # 1 ---------------------------------------------------------------- load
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

    # 2 ------------------------------------------------- light-curve fitting
    lc_fits = lc_fail = None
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
    kept, removed = apply_cuts(df, cfg.cuts, level)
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
    say("building covariance matrix", 0.8)
    cov = build_covariance(kept.drop(columns=["_row"]), level, cfg, eta_cov=eta, orig_index=orig,
                           extra_sys=extra_sys)
    if supplied_total is not None:
        cov = _replace_total(cov, supplied_total, cfg)
    say(f"validation: {cov.validation.summary()}", 0.85)

    # 7 --------------------------------------------------------------- merge
    merged = None
    if base:
        bt = [x for p in base for x in load(p, overrides=cfg.columns, prefer="C") if isinstance(x, LoadedTable)]
        bm = [x for p in base for x in load(p) if isinstance(x, LoadedMatrix)]
        files += [Path(p) for p in base]
        if not bt or not bm:
            raise PipelineError("merge needs a base table and a base covariance matrix")
        merged = merge(bt[0].df, bm[0].matrix, cov, cfg, base_label=Path(bt[0].source).stem)
        say(f"merged with base sample: {merged.n_base} + {merged.n_new} SNe; "
            f"cross terms from {merged.cross_terms or 'none'}", 0.9)

    # 8 ----------------------------------------------------------- cosmology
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
            cosmo = fit_cosmology(t["z"], t["mu"], cov.cov, t["zhel"] if "zhel" in t.columns else None,
                                  model=cosmo_model, H0=cfg.fiducial.H0, fix_Om0=fix, reason=why)
            say(f"cosmology check: {cosmo.summary()}", 0.95)
        except Exception as e:  # never fail a run because of the sanity fit
            say(f"cosmology check skipped: {e}")

    prov = {
        "tool": "sncov", "version": __version__,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.platform(),
        "software": _versions(),
        "inputs": [{"file": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)} for p in files if p.exists()],
        "data_level": level.label,
        "n_input": n_input, "n_used": cov.n, "n_removed": len(removed),
    }
    say("done", 1.0)
    return RunResult(cfg, [str(p) for p in files], level, cov, removed, lc_fits, lc_fail, merged, cosmo, prov, log)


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
