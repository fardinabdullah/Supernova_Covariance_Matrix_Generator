"""End-to-end orchestration.  :func:`run` performs these steps, each in a function of its own:

  1. read the files and recognise the data level          _read
  2. fit the light curves (level A)                       _fit_light_curves
  3. put all supernovae into one table                    _one_table
  4. quality cuts                                         quality.apply_cuts
  5. decide what a supplied matrix is                     _assign_matrices
  6. Matrix 1, the covariance of (mB, x1, c)              _build_matrices
  7. alpha and beta, the distances and Matrix 2           _build_matrices
  8. merge with a published sample (optional)             _merge_with
  9. consistency check of the matrix (optional)           _consistency_check

The result holds the matrices, every intermediate table, a log and the provenance (input checksums,
software versions, settings), and writes all products with :meth:`RunResult.export`."""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from . import __version__
from .config import Config
from .cosmo import CosmoFit, fit_cosmology
from .covariance import CovarianceResult, build_covariance, salt_to_distance
from .etacov import EtaCovariance, build_eta_covariance
from .export import DEFAULT_FORMATS, check_formats, write_json
from .merge import MergeResult, merge
from .paramfit import AlphaBetaFit, fit_alpha_beta
from .quality import apply_cuts, plain_name
from .readers import (
    LightCurve,
    Loaded,
    LoadedMatrix,
    LoadedTable,
    cmb_redshift,
    dust_missing,
    is_blank,
    load,
    rows_left_out,
)
from .scatter import ScatterFit, fit_sigma_int, wants_fit
from .schema import DataLevel, what_is_missing
from .standardize import ensure_mb
from .timing import StageTimer
from .validation import nearest_psd, validate

Progress = Optional[Callable[[str, float], None]]


class PipelineError(RuntimeError):
    """The run cannot go on; the message says what to change."""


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
    notes: List[str] = field(default_factory=list)  # decided or left out while reading; also in covariance.notes
    timings: Dict[str, float] = field(default_factory=dict)  # seconds per stage
    scatter_fit: Optional[ScatterFit] = None  # when sigma_int: fit
    eta_cov: Optional[EtaCovariance] = None  # Matrix 1, before alpha, beta (levels A, B)
    ab_fit: Optional[AlphaBetaFit] = None  # alpha, beta with errors
    method: str = "salt"  # how light curves become distances: salt | direct
    alpha_beta: Dict = field(default_factory=dict)  # α, β of the final μ and matrix: {alpha, beta, source}
    wall_seconds: Optional[float] = None  # total wall time incl. export (set by the app)

    @property
    def build_seconds(self) -> float:
        return float(sum(v for k, v in self.timings.items() if k != "export"))

    def export(
        self, outdir, formats: Sequence[str] = DEFAULT_FORMATS, report: bool = True, figures: bool = True
    ) -> Dict[str, Path]:
        """Write all products.  Data files first ('export'), then figures and the
        HTML report ('figures & report'); each part is timed separately."""
        files = self.export_data(outdir, formats)
        if report or figures:
            files.update(self.export_report(outdir, report=report, figures=figures))
        return files

    def export_data(self, outdir, formats: Sequence[str] = DEFAULT_FORMATS) -> Dict[str, Path]:
        """Matrices, tables, validation, provenance and config (no figures)."""
        import time

        from .report import check_output, clear_results, export_run

        t0 = time.perf_counter()
        formats = check_formats(formats)
        check_output(outdir, self.inputs)
        clear_results(outdir)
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
        self.timings[stage] = seconds
        self.provenance["timings_s"] = {k: round(v, 4) for k, v in self.timings.items()}
        self.provenance["total_s"] = round(sum(self.timings.values()), 4)
        if "provenance" in files:  # rewrite so it includes this stage's time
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
    """Fill missing redshift etc. of light curves from an information table (by name); returns how many it lists."""
    if "name" not in meta.columns:
        return 0
    m = meta.set_index(meta["name"].map(plain_name))
    n = 0
    for lc in lcs:
        key = plain_name(lc.name)
        if key not in m.index:
            continue
        row = m.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for col in (
            "z",
            "zhel",
            "zerr",
            "vpec_err",
            "mwebv",
            "ra",
            "dec",
            "survey",
            "host_logmass",
            "host_logmass_err",
        ):
            if col in row.index and col not in lc.meta and pd.notna(row[col]):
                lc.meta[col] = row[col]
        n += 1
    return n


def _cmb_redshifts(lcs: List[LightCurve], say) -> None:
    """Give light curves that only have a heliocentric redshift the cosmological one."""
    need = [lc for lc in lcs if "z" not in lc.meta and _is_number(lc.meta.get("zhel"))]
    if not need:
        return
    col = lambda k: [float(lc.meta[k]) if _is_number(lc.meta.get(k)) else np.nan for lc in need]
    z, note = cmb_redshift(col("zhel"), col("ra"), col("dec"))
    for lc, value in zip(need, z, strict=True):
        lc.meta["z"] = float(value)
    say(note, note=True)


def _is_number(v) -> bool:
    try:
        return v is not None and bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------------------------------------------
# The steps of a run, in the order in which run() calls them
# ----------------------------------------------------------------------------------------------------------
#: σ_int and (α, β) need each other: both fits are repeated until no σ_int changes by more than this [mag]
SIGMA_INT_TOLERANCE = 0.002
MAX_PASSES = 6


@dataclass
class _Inputs:
    """What the files hold, sorted by data level."""

    light_curves: List[LoadedTable] = field(default_factory=list)
    salt: List[LoadedTable] = field(default_factory=list)
    distances: List[LoadedTable] = field(default_factory=list)
    matrices: List[LoadedMatrix] = field(default_factory=list)
    metadata: List[pd.DataFrame] = field(default_factory=list)


def _as_list(files) -> list:
    """The files as a list; a single one may be given without brackets."""
    if files is None:
        return []
    return [files] if isinstance(files, (str, Path, LoadedTable, LoadedMatrix)) else list(files)


def _load_new_files(
    paths: Sequence[Union[str, Path, Loaded]], cfg: Config, files: Dict[Path, str], say, prefer: str
) -> List[Loaded]:
    """Read files, leaving out one that was already read under another name (``files`` maps path -> SHA-256)."""
    out: List[Loaded] = []
    for item in paths:
        if isinstance(item, (LoadedTable, LoadedMatrix)):
            out.append(item)
            continue
        p = Path(item)
        if not p.exists():
            raise PipelineError(f"file not found: {p}")
        digest = _sha256(p)
        twin = next((q for q, d in files.items() if d == digest), None)
        if twin is not None:  # used twice, every supernova would count as observed twice
            say(f"{p.name}: left out, it holds exactly the same data as {twin.name}", note=True)
            continue
        files[p] = digest
        got = load(p, overrides=cfg.columns, prefer=prefer)
        for g in got:
            say(f"loaded {g.summary()}", 0.05)
            for note in g.notes:
                say(f"{Path(g.source).name}: {note}", note=True)
        out += got
    return out


def _read(inputs, metadata, cfg: Config, supplied_matrix: str, files: Dict[Path, str], say) -> _Inputs:
    """Step 1: read every file and sort the content into light curves, SALT tables, distances and matrices."""
    loaded = _load_new_files(inputs, cfg, files, say, cfg.prefer_level)
    extra = _load_new_files(metadata, cfg, files, say, "auto")
    tables = [x for x in loaded if isinstance(x, LoadedTable)]
    found = _Inputs(
        matrices=[x for x in loaded if isinstance(x, LoadedMatrix)],
        metadata=[t.df for t in extra if isinstance(t, LoadedTable)],
    )
    # A published N x N matrix shipped with a table that also carries published
    # distances (e.g. Pantheon+SH0ES.dat + STAT+SYS.cov) belongs to those
    # distances: use level C, otherwise its errors would be counted twice.
    if cfg.prefer_level == "auto" and supplied_matrix in ("auto", "total"):
        sizes = {m.matrix.shape[0] for m in found.matrices}
        for t in tables:
            if t.level is DataLevel.SALT and len(t.df) in sizes and ("mu" in t.df.columns or "mb_corr" in t.df.columns):
                t.level = DataLevel.DISTANCE
                say(
                    f"{Path(t.source).name}: published distances + matching {len(t.df)}x{len(t.df)} matrix "
                    "-> using the distances with that matrix (level C)"
                )
    found.light_curves = [t for t in tables if t.level is DataLevel.LIGHTCURVE]
    found.salt = [t for t in tables if t.level is DataLevel.SALT]
    found.distances = [t for t in tables if t.level is DataLevel.DISTANCE]
    unknown = [t for t in tables if t.level is DataLevel.UNKNOWN]
    if found.light_curves:
        found.metadata += [t.df for t in unknown + found.distances if {"z", "zhel"} & set(t.df.columns)]
        unknown = [t for t in unknown if not {"z", "zhel"} & set(t.df.columns)]
        if found.distances and not found.salt:
            found.distances = []  # those were metadata for the light curves
    elif unknown and not (found.salt or found.distances):
        t = unknown[0]
        raise PipelineError(
            f"could not recognise the columns of {Path(t.source).name}. Found: {', '.join(map(str, t.df.columns))}. "
            f"Missing {what_is_missing(t.df)}. If a column has another name, say which one it is: --map time=HJD, "
            "or columns: in the settings file"
        )
    for t in unknown:
        say(f"{Path(t.source).name}: not used, its columns were not recognised", note=True)
    return found


def _fit_light_curves(
    found: _Inputs, cfg: Config, merging: bool, say, progress: Progress
) -> Tuple[Config, pd.DataFrame, pd.DataFrame]:
    """Step 2 (level A only): fit every light curve; the results join the SALT tables or the distances."""
    from .lightcurve import fit_all

    lcs = [lc for t in found.light_curves for lc in t.lightcurves]
    for table in found.metadata:
        n = _attach_metadata(lcs, table)
        say(f"information table: lists {n} of the {len(lcs)} light curves by name", note=n < len(lcs))
    _cmb_redshifts(lcs, say)
    for note in (rows_left_out(lcs), dust_missing(lcs) if cfg.lightcurve.mw_dust else ""):
        if note:
            say(note, note=True)
    direct = cfg.lightcurve.method == "direct"
    if direct and (found.salt or found.distances):
        raise PipelineError(
            "the direct method's distances have their own zero point and cannot be mixed with a table "
            "of parameters or distances: build them separately, or use the SALT method"
        )
    if direct and merging:
        raise PipelineError(
            "the direct method's distances have their own zero point and cannot be merged with a "
            "published sample: use the SALT method for merging"
        )
    say(
        f"fitting {len(lcs)} light curve(s) with "
        + ("MLCS2k2: distances straight from the light curves" if direct else cfg.lightcurve.model),
        0.1,
    )
    cb = (lambda i, n, name: progress(f"fitting {name} ({i}/{n})", 0.1 + 0.6 * i / max(n, 1))) if progress else None
    fits, failures = fit_all(lcs, cfg.lightcurve, cfg.standardization.mb_x0_offset, cb)
    say(f"light-curve fits: {len(fits)} succeeded, {len(failures)} failed", 0.7)
    if len(failures) and not len(fits):
        reasons = failures["message"].value_counts()
        raise PipelineError(f"no light curve could be fitted; the most frequent reason: {reasons.index[0].strip()}")
    if direct:
        # the fit gives the measurement error only: scatter, lensing and velocities are added in step 6
        cfg = copy.deepcopy(cfg)
        cfg.uncertainties.level_c_err_is_total = False
    if len(fits):
        if direct:
            found.distances = [LoadedTable(fits, DataLevel.DISTANCE, "light-curve fits", "direct distance fit")]
        else:
            found.salt.append(LoadedTable(fits, DataLevel.SALT, "light-curve fits", "SALT fit"))
    return cfg, fits, failures


def _one_table(found: _Inputs, cfg: Config, say) -> Tuple[pd.DataFrame, DataLevel]:
    """Step 3: put all supernovae into one table, at the level that all of them have."""
    if found.salt and found.distances:
        say(
            "both SALT-parameter and distance tables supplied: SALT rows converted to distances with "
            f"α = {cfg.standardization.alpha:g}, β = {cfg.standardization.beta:g} from the settings",
            note=True,
        )
        converted: List[str] = []
        frames = [salt_to_distance(t.df, cfg, converted) for t in found.salt] + [t.df for t in found.distances]
        for note in converted:
            say(note, note=True)
        level = DataLevel.DISTANCE
    elif found.salt:
        frames, level = [t.df for t in found.salt], DataLevel.SALT
    elif found.distances:
        frames, level = [t.df for t in found.distances], DataLevel.DISTANCE
    else:
        raise PipelineError("no usable supernova data found in the inputs")
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "name" not in df.columns:
        df["name"] = [f"SN{i:05d}" for i in range(len(df))]
    blank = is_blank(df["name"])
    df["name"] = df["name"].astype(object).where(~blank, [f"unnamed_row{i + 1}" for i in range(len(df))]).astype(str)
    if blank.any():  # equal names mean the same supernova: blank ones must differ
        say(
            f"{int(blank.sum())} supernova(e) without a name: called unnamed_row1, unnamed_row2, ... after their row",
            note=True,
        )
    df["_row"] = np.arange(len(df))
    if level is DataLevel.SALT:
        df = ensure_mb(df, cfg.standardization.mb_x0_offset)
    return df, level


@dataclass
class _Supplied:
    """Matrices that came with the data, cut to the supernovae in use."""

    eta: Optional[np.ndarray] = None  # 3N x 3N covariance of (mB, x1, c)
    total: Optional[np.ndarray] = None  # N x N, replaces the computed matrix
    systematic: Dict[str, np.ndarray] = field(default_factory=dict)  # N x N, added to the computed matrix


def _assign_matrices(
    matrices: List[LoadedMatrix], level: DataLevel, n_input: int, rows: np.ndarray, supplied_matrix: str, say
) -> _Supplied:
    """Step 5: decide what each supplied matrix is, from its size and the data level."""
    out = _Supplied()
    for m in matrices:
        k = m.matrix.shape[0]
        if level is DataLevel.SALT and k == 3 * n_input:
            idx = np.ravel(np.column_stack([3 * rows, 3 * rows + 1, 3 * rows + 2]))
            out.eta = m.matrix[np.ix_(idx, idx)]
            say(f"using {m.summary()} as JLA-style (mB, x1, c) covariance")
        elif k == n_input:
            mode = (
                supplied_matrix
                if supplied_matrix != "auto"
                else ("total" if level is DataLevel.DISTANCE else "systematic")
            )
            sub = m.matrix[np.ix_(rows, rows)]
            if mode == "total":
                out.total = sub
                say(f"using {m.summary()} as the total covariance")
            elif mode == "systematic":
                out.systematic[f"supplied:{Path(m.source).name}"] = sub
                say(f"adding {m.summary()} as a systematic covariance")
        else:
            say(f"ignored {m.summary()}: size does not match {n_input} input rows", note=True)
    return out


@dataclass
class _Matrices:
    """Result of steps 6 and 7."""

    cov: CovarianceResult  # Matrix 2 with the final distances
    settings: Config  # the settings it was built with (fitted α, β, σ_int filled in)
    alpha_beta: Dict  # {alpha, beta, source}
    eta: Optional[EtaCovariance] = None  # Matrix 1
    ab_fit: Optional[AlphaBetaFit] = None
    scatter: Optional[ScatterFit] = None


def _build_matrices(
    table: pd.DataFrame,
    level: DataLevel,
    cfg: Config,
    given: _Supplied,
    rows: np.ndarray,
    merging: bool,
    say,
    timer: StageTimer,
) -> _Matrices:
    """Steps 6 and 7: σ_int, Matrix 1, α and β, the distances and Matrix 2.

    The covariance of the measured mB, x1, c comes first; it is used to fit α and β; only then are the
    distances and their covariance final.  With ``sigma_int: fit`` the scatter depends on α, β and the other
    way round, so both fits are repeated until they agree."""

    def build(c: Config, fitted: bool = False) -> CovarianceResult:
        return build_covariance(
            table, level, c, eta_cov=given.eta, orig_index=rows, extra_sys=given.systematic, alpha_beta_fitted=fitted
        )

    std = cfg.standardization
    ab = {"alpha": float(std.alpha), "beta": float(std.beta), "source": "settings"}
    fit_scatter = (
        wants_fit(cfg)
        and given.total is None
        and (level is DataLevel.SALT or not cfg.uncertainties.level_c_err_is_total)
    )
    if wants_fit(cfg) and not fit_scatter:
        say(
            "sigma_int: fit not applied - the quoted errors already include intrinsic scatter "
            "(level C) or a supplied total matrix is used",
            note=True,
        )

    now, scatter, fitted = cfg, None, False
    if fit_scatter:
        say("fitting intrinsic scatter per sample (chi2/dof = 1 for each sample)", 0.78)
        with timer.stage("σ_int fit"):
            now, scatter, cov = fit_sigma_int(table, now, build)
        say(scatter.summary(), 0.84)
    else:
        say("building covariance matrix", 0.8)
        with timer.stage("covariance & validation"):
            cov = build(now)
            if given.total is not None:
                cov = _replace_total(cov, given.total, cfg)
    say(f"validation: {cov.validation.summary()}", 0.85)
    if level is not DataLevel.SALT or given.total is not None:
        _note_scatter(cov, scatter)
        return _Matrices(cov, now, ab if level is DataLevel.SALT else {}, scatter=scatter)

    def matrix1(c: CovarianceResult, settings: Config) -> EtaCovariance:
        with timer.stage("(mB, x1, c) covariance"):
            return build_eta_covariance(c, settings, eta_cov=given.eta)

    eta = matrix1(cov, now)
    say(f"(mB, x1, c) covariance blocks: reproduce the distance covariance to {eta.max_rel_diff:.1e} (relative)")
    for note in eta.notes:
        say(note)
    ab_fit = _fit_alpha_beta(eta, now, cov, say, timer)
    why_not = _why_not_usable(ab_fit, cfg, merging)
    if ab_fit is not None and why_not:
        say(f"distances and matrix keep α = {std.alpha:g}, β = {std.beta:g} from the settings: {why_not}")
    if ab_fit is not None and not why_not:
        # rebuild with the fitted values; where σ_int is fitted too, repeat until it stays the same
        for number in range(1, MAX_PASSES + 1):
            new = copy.deepcopy(now)
            new.standardization.alpha, new.standardization.beta = ab_fit.params["alpha"], ab_fit.params["beta"]
            with timer.stage("rebuild with fitted α, β"):
                if fit_scatter:
                    before = scatter
                    new, scatter, cov_new = fit_sigma_int(table, new, lambda c: build(c, True), start=scatter)
                    change = max(abs(v - before.values[k]) for k, v in scatter.values.items())
                else:
                    cov_new, change = build(new, True), 0.0
            if not cov_new.validation.passed and cov.validation.passed:
                say("the matrix rebuilt with the fitted α, β did not pass validation: α, β from the settings are kept")
                break
            now, cov, eta, fitted = new, cov_new, matrix1(cov_new, new), True
            if change <= SIGMA_INT_TOLERANCE:
                break
            say(f"σ_int changed by up to {change:.3f} mag with the new α, β: fitting α, β again (pass {number + 1})")
            again = _fit_alpha_beta(eta, now, cov, say, timer)
            if again is None or _why_not_usable(again, cfg, merging):
                break
            ab_fit = again
        else:
            cov.notes.append(f"σ_int and α, β did not settle in {MAX_PASSES} rounds; the last values are used")
    if fitted:
        ab = {"alpha": float(now.standardization.alpha), "beta": float(now.standardization.beta), "source": "fitted"}
        say(
            f"distances and matrix rebuilt with the fitted α = {ab['alpha']:.4f}, β = {ab['beta']:.4f} "
            f"(settings: {std.alpha:g}, {std.beta:g})",
            0.9,
        )
        say(f"validation: {cov.validation.summary()}")
    _note_scatter(cov, scatter)
    return _Matrices(cov, now, ab, eta, ab_fit, scatter)


def _note_scatter(cov: CovarianceResult, scatter: Optional[ScatterFit]) -> None:
    if scatter is not None:
        cov.notes.append(scatter.summary())


def _fit_alpha_beta(
    eta: EtaCovariance, cfg: Config, cov: CovarianceResult, say, timer: StageTimer
) -> Optional[AlphaBetaFit]:
    """α and β from Matrix 1; None (with the reason in the log) when they cannot be fitted."""
    if not cfg.fit.enabled or cfg.fit.fit_alpha_beta is False or not cov.validation.cholesky_ok:
        return None
    try:
        say("fitting α and β with the covariance matrix", 0.86)
        with timer.stage("α, β fit"):
            fit = fit_alpha_beta(eta, cfg.fit, cfg.standardization, cfg.fiducial)
    except Exception as e:  # report, never fail the matrix build
        say(f"α and β not fitted, the values from the settings are used: {e}")
        cov.notes.append(f"α and β could not be fitted ({e}); the values from the settings are used")
        return None
    say(f"α, β fit: {fit.summary()}", 0.88)
    for note in fit.notes:
        say(f"  {note}")
    return fit


def _why_not_usable(fit: Optional[AlphaBetaFit], cfg: Config, merging: bool) -> str:
    """Empty when the fitted α and β are to be used for the distances, else the reason."""
    if fit is None:
        return "they were not fitted"
    if not cfg.fit.use_fitted_alpha_beta:
        return "use_fitted_alpha_beta is off"
    if merging and cfg.fit.fit_alpha_beta == "auto":
        return (
            "the published distances of the other sample were made with published values, and both samples "
            "must use the same (fit_alpha_beta: true uses the fitted ones all the same)"
        )
    if not fit.success or not all(
        np.isfinite(fit.errors.get(k, np.nan)) and fit.errors[k] > 0 for k in ("alpha", "beta")
    ):
        return "the fit did not converge"
    return ""


def _merge_with(
    base: Sequence[Union[str, Path]], cov: CovarianceResult, settings: Config, cfg: Config, files: Dict[Path, str], say
) -> MergeResult:
    """Step 8: append the new supernovae to a published table and matrix."""
    for p in base:
        if not Path(p).exists():
            raise PipelineError(f"file not found: {p}")
    tables = [x for p in base for x in load(p, overrides=cfg.columns, prefer="C") if isinstance(x, LoadedTable)]
    matrices = [x for p in base for x in load(p) if isinstance(x, LoadedMatrix)]
    files.update({Path(p): _sha256(Path(p)) for p in base})
    if not tables or not matrices:
        raise PipelineError("merge needs a base table and a base covariance matrix")
    merged = merge(tables[0].df, matrices[0].matrix, cov, settings, base_label=Path(tables[0].source).stem)
    say(
        f"merged with base sample: {merged.n_base} + {merged.n_new} SNe; "
        f"cross terms from {merged.cross_terms or 'none'}",
        0.9,
    )
    return merged


def _consistency_check(
    cov: CovarianceResult, cfg: Config, model: str, direct: bool, say, timer: StageTimer
) -> Optional[CosmoFit]:
    """Step 9: do the distances scatter around a smooth curve as much as their errors say?

    Ωm needs many supernovae over a wide redshift range; otherwise it is held fixed and χ²/dof alone
    is the test of the error sizes."""
    if not cov.validation.cholesky_ok or cov.n < 5:
        return None
    t = cov.table
    zmax = float(t["z"].max())
    fix, why = None, ""
    if cov.n < 20 or zmax < 0.3:
        fix = cfg.fiducial.Om0
        why = (
            f"only {cov.n} SNe" if cov.n < 20 else f"maximum redshift {zmax:.2f} < 0.3"
        ) + f": Ωm cannot be constrained, held at {fix}; χ²/dof still tests the error sizes"
    elif direct:
        fix = cfg.fiducial.Om0
        why = f"direct distances drift at higher redshift, so Ωm is held at {fix}; χ²/dof still tests the error sizes"
    try:
        with timer.stage("consistency check"):
            fit = fit_cosmology(
                t["z"],
                t["mu"],
                cov.cov,
                t["zhel"] if "zhel" in t.columns else None,
                model=model,
                H0=cfg.fiducial.H0,
                fix_Om0=fix,
                reason=why,
                hold_Om0=cfg.fiducial.Om0,
            )
    except Exception as e:  # never fail a run because of this check
        say(f"consistency check skipped: {e}")
        return None
    say(f"consistency check: {fit.summary()}" + (f" ({fit.reason})" if fit.reason else ""), 0.95)
    return fit


def run(
    inputs: Union[str, Path, Loaded, Sequence[Union[str, Path, Loaded]]],
    config: Optional[Config] = None,
    metadata: Union[str, Path, Sequence[Union[str, Path]], None] = None,
    base: Optional[Sequence[Union[str, Path]]] = None,
    supplied_matrix: str = "auto",
    fit_cosmo: bool = True,
    cosmo_model: str = "LCDM",
    progress: Progress = None,
) -> RunResult:
    """Run the full pipeline.

    Parameters
    ----------
    inputs : a file or a list of files (or already-loaded objects) holding the new supernovae;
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
    fit_cosmo, cosmo_model : whether to run the consistency check of the matrix, and with
        which model of the universe (``"LCDM"`` or ``"wCDM"``).
    """
    cfg = config or Config()
    bad = cfg.problems()
    if bad:
        raise PipelineError("wrong setting(s): " + "; ".join(bad))
    if supplied_matrix not in ("auto", "total", "systematic", "ignore"):
        raise PipelineError(f"supplied_matrix must be auto, total, systematic or ignore, not {supplied_matrix!r}")
    inputs, metadata, base = _as_list(inputs), _as_list(metadata), _as_list(base)
    log: List[str] = []
    notes: List[str] = []  # the messages that the user must see with the result, not only in the log
    timer = StageTimer()
    files: Dict[Path, str] = {}  # every file read, with its SHA-256

    def say(msg: str, frac: Optional[float] = None, note: bool = False) -> None:
        log.append(msg)
        if note:
            notes.append(msg)
        if progress:
            progress(msg, frac)

    with timer.stage("read"):  # 1
        found = _read(inputs, metadata, cfg, supplied_matrix, files, say)
    lc_fits = lc_fail = None
    direct = False  # distances straight from the light curves (no alpha, beta)
    if found.light_curves:  # 2
        with timer.stage("light-curve fit"):
            cfg, lc_fits, lc_fail = _fit_light_curves(found, cfg, bool(base), say, progress)
        direct = cfg.lightcurve.method == "direct"
    df, level = _one_table(found, cfg, say)  # 3
    n_input = len(df)

    with timer.stage("quality cuts"):  # 4
        # errors may come from a supplied matrix instead of the table (see step 5)
        sizes = {m.matrix.shape[0] for m in found.matrices}
        errors_supplied = (
            (3 * n_input in sizes)
            if level is DataLevel.SALT
            else (n_input in sizes and supplied_matrix in ("auto", "total"))
        )
        kept, removed = apply_cuts(df, cfg.cuts, level, need_errors=not errors_supplied)
    say(f"quality cuts: kept {len(kept)} of {n_input}, removed {len(removed)}", 0.75)
    if len(kept) < 2:
        raise PipelineError(f"only {len(kept)} supernova(e) survive the cuts; cannot build a covariance")

    rows = kept["_row"].to_numpy()
    given = _assign_matrices(found.matrices, level, n_input, rows, supplied_matrix, say)  # 5
    m = _build_matrices(kept.drop(columns=["_row"]), level, cfg, given, rows, bool(base), say, timer)  # 6, 7
    cov = m.cov
    cov.notes[:0] = notes
    if direct and (cov.table["z"] > cfg.lightcurve.direct_z_max).any():
        n_far = int((cov.table["z"] > cfg.lightcurve.direct_z_max).sum())
        cov.notes.append(
            f"{n_far} SN(e) lie beyond z = {cfg.lightcurve.direct_z_max:g}, where MLCS2k2 distances drift by "
            "0.1 to 0.2 mag against SALT. Use SALT for far supernovae"
        )
        say(cov.notes[-1])

    merged = None
    if base:  # 8
        with timer.stage("merge"):
            merged = _merge_with(base, cov, m.settings, cfg, files, say)
    cosmo = _consistency_check(cov, cfg, cosmo_model, direct, say, timer) if fit_cosmo else None  # 9

    prov = {
        "tool": "sncov",
        "version": __version__,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.platform(),
        "software": _versions(),
        "inputs": [{"file": p.name, "bytes": p.stat().st_size, "sha256": d} for p, d in files.items()],
        "data_level": level.label,
        **(
            {"light_curve_method": "direct (MLCS2k2)" if direct else f"SALT ({cfg.lightcurve.model})"}
            if found.light_curves
            else {}
        ),
        "n_input": n_input,
        "n_used": cov.n,
        "n_removed": len(removed),
        "timings_s": {k: round(v, 4) for k, v in timer.stages.items()},
        "build_s": round(timer.total, 4),
    }
    if m.scatter is not None:
        prov["fitted_sigma_int"] = {
            "per_sample": {k: round(v, 5) for k, v in m.scatter.values.items()},
            "default": round(m.scatter.default, 5),
        }
    if m.alpha_beta:
        prov["alpha_beta_used"] = m.alpha_beta
    if m.ab_fit is not None:
        prov["alpha_beta_fit"] = m.ab_fit.to_dict()
    say(f"built in {timer.summary()}", 1.0)
    return RunResult(
        cfg,
        [str(p) for p in files],
        level,
        cov,
        removed,
        lc_fits,
        lc_fail,
        merged,
        cosmo,
        prov,
        log,
        timings=dict(timer.stages),
        scatter_fit=m.scatter,
        eta_cov=m.eta,
        ab_fit=m.ab_fit,
        method="direct" if direct else "salt",
        alpha_beta=m.alpha_beta,
        notes=notes,
    )


def _replace_total(cov: CovarianceResult, M: np.ndarray, cfg: Config) -> CovarianceResult:
    """The supplied matrix in place of the computed one (published distances with their own matrix)."""
    rep = validate(M)
    notes = cov.notes + ["supplied matrix used as the total covariance (computed components shown for reference)"]
    repair = None
    if not rep.passed and cfg.psd_repair and rep.finite:
        M, repair = nearest_psd(M)
        rep = validate(M)
    t = cov.table.copy()
    t["mu_err_total"] = np.sqrt(np.diag(M))
    return CovarianceResult(
        t, cov.level, {"supplied_total": M}, [], M, np.zeros_like(M), M, rep, repair, cov.duplicates, notes
    )
