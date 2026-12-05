"""Covariance-matrix construction: C = C_stat + C_sys.

Statistical part (per SN i, all in mag^2):

    C_lc,ii    = a^T Sigma_i a,  a = (1, alpha, -beta), Sigma_i = Cov(mB, x1, c)
    C_int,ii   = sigma_int^2                       (intrinsic scatter)
    C_lens,ii  = (0.055 z_i)^2                     (weak lensing)
    C_vpec,ii  = (dmu/dz * (1+z_i) sigma_v / c)^2  (peculiar velocities)
    C_z,ii     = (dmu/dz * sigma_z,i)^2            (redshift measurement)
    C_bias,ii  = sigma_biascor,i^2                 (bias-correction error)
    With ``use_survey_error_model`` the survey's own per-SN columns are used:
    C_lc,ii -> COVSCALE_i * C_lc,ii  and  COVADD_i replaces C_int, C_lens, C_bias
    (Brout+2022 sec. 3; the columns come from the survey's simulations).

    C_dup,ij   = shared int + lens + vpec terms for the same SN in two surveys

Systematic part: see :mod:`sncov.systematics`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .cosmo import C_KMS, dmu_dz
from .quality import duplicate_groups, duplicate_summary
from .schema import DataLevel
from .standardize import compute_mu, ensure_mb, eta_to_mu_cov, lc_variance, repair_blocks, salt_cov_blocks
from .systematics import SystematicResult, evaluate_all
from .validation import ValidationReport, nearest_psd, validate


@dataclass
class CovarianceResult:
    table: pd.DataFrame
    level: DataLevel
    stat_components: Dict[str, np.ndarray]
    systematics: List[SystematicResult]
    cov_stat: np.ndarray
    cov_sys: np.ndarray
    cov: np.ndarray
    validation: ValidationReport
    repair: Optional[dict] = None
    duplicates: List[List[str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.cov.shape[0]

    @property
    def names(self) -> List[str]:
        return self.table["name"].astype(str).tolist()

    def error_budget(self) -> pd.DataFrame:
        """RMS diagonal contribution (mag) of every component, and its share of the
        total variance.  Purely off-diagonal components (duplicates) have no
        diagonal and are listed in the notes instead."""
        rows = []
        tot = float(np.mean(np.diag(self.cov)))
        for k, M in self.stat_components.items():
            v = float(np.mean(np.diag(M)))
            if v == 0.0:
                continue
            rows.append(("statistical", k, np.sqrt(max(v, 0)), v / tot))
        for s in self.systematics:
            if s.applied and s.matrix is not None:
                v = float(np.mean(np.diag(s.matrix)))
                rows.append(("systematic", s.name, np.sqrt(max(v, 0)), v / tot))
        return pd.DataFrame(rows, columns=["kind", "component", "rms_sigma_mag", "variance_fraction"])


def _sigma_int(df: pd.DataFrame, sigma_int) -> np.ndarray:
    n = len(df)
    if isinstance(sigma_int, str):          # "fit" before fitting: neutral starting value
        return np.full(n, 0.10)
    if isinstance(sigma_int, dict):
        default = float(sigma_int.get("default", 0.1))
        if "survey" not in df.columns:
            return np.full(n, default)
        return np.array([float(sigma_int.get(str(s), default)) for s in df["survey"].astype(str)])
    return np.full(n, float(sigma_int))


def build_statistical(df: pd.DataFrame, level: DataLevel, cfg: Config,
                      eta_cov: Optional[np.ndarray] = None) -> (Dict[str, np.ndarray], List[List[str]], List[str]):
    std, unc = cfg.standardization, cfg.uncertainties
    n = len(df)
    z = df["z"].to_numpy(float)
    notes: List[str] = []
    comps: Dict[str, np.ndarray] = {}
    dmdz = dmu_dz(z, cfg.fiducial.H0, cfg.fiducial.Om0)
    sig_int = _sigma_int(df, std.sigma_int)
    sig_lens = unc.lensing_coeff * z
    # per-SN peculiar-velocity error (e.g. Pantheon+ VPECERR, from flow models)
    # when supplied, otherwise the global dispersion
    sv = np.full(n, unc.sigma_vpec_kms, dtype=float)
    if "vpec_err" in df.columns:
        given = df["vpec_err"].to_numpy(float)
        ok = np.isfinite(given) & (given > 0)
        sv[ok] = given[ok]
        if ok.any():
            notes.append(f"per-SN peculiar-velocity errors used for {int(ok.sum())} SN(e) (vpec_err column)")
    sig_vpec = np.abs(dmdz) * (1 + z) * sv / C_KMS
    add_model_terms = True
    survey_model = unc.use_survey_error_model and level is DataLevel.SALT
    if survey_model:
        missing = [c for c in ("err_scale", "err_add") if c not in df.columns]
        if missing:
            raise ValueError("use_survey_error_model needs the survey's error columns "
                             f"(COVSCALE and COVADD); missing: {', '.join(missing)}")
        scale, add = df["err_scale"].to_numpy(float), df["err_add"].to_numpy(float)
        bad_rows = ~(np.isfinite(scale) & np.isfinite(add) & (scale > 0) & (add >= 0))
        if bad_rows.any():
            raise ValueError(f"use_survey_error_model: {int(bad_rows.sum())} SN(e) have invalid COVSCALE/COVADD values")
        sig_int, sig_lens = np.sqrt(add), np.zeros(n)
        notes.append("survey error model: light-curve variance x COVSCALE, plus COVADD in place of "
                     "sigma_int, lensing and bias-correction errors")
    elif level is DataLevel.SALT and {"err_scale", "err_add"} <= set(df.columns):
        notes.append("the table has the survey's own per-SN error model (COVSCALE, COVADD), which is not used; "
                     "set uncertainties.use_survey_error_model: true to match the published errors")

    if level is DataLevel.SALT:
        if eta_cov is not None:
            comps["light_curve"] = eta_to_mu_cov(eta_cov, std.alpha, std.beta)
            notes.append("light-curve term from supplied 3N x 3N eta covariance (JLA style)")
        else:
            blank = [f"{c} ({int(df[c].isna().sum())})" for c in ("cov_mb_x1", "cov_mb_c", "cov_x1_c")
                     if c in df.columns and df[c].isna().any()]
            if blank:
                notes.append(f"blank covariances taken as zero: {', '.join(blank)}")
            blocks, bad = repair_blocks(salt_cov_blocks(df))
            if bad.size:
                names = df["name"].astype(str).to_numpy()[bad] if "name" in df.columns else bad
                notes.append(f"{bad.size} SN(e) had an invalid (non-positive-definite) (mB, x1, c) covariance "
                             f"in the input - usually rounding of printed values; repaired to the nearest valid "
                             f"matrix: {', '.join(map(str, names[:15]))}{' ...' if bad.size > 15 else ''}")
            comps["light_curve"] = np.diag(lc_variance(blocks, std.alpha, std.beta))
        if survey_model:
            comps["light_curve"] = comps["light_curve"] * np.sqrt(np.outer(scale, scale))
    else:
        err = df["mu_err"].to_numpy(float) if "mu_err" in df.columns else df["mb_corr_err"].to_numpy(float)
        comps["distance_error"] = np.diag(err ** 2)
        if unc.level_c_err_is_total:
            add_model_terms = False
            notes.append("level C: quoted mu errors treated as total statistical error "
                         "(no extra intrinsic/lensing/velocity terms added)")

    if add_model_terms:
        comps["survey_scatter" if survey_model else "intrinsic"] = np.diag(sig_int ** 2)
        if unc.lensing_coeff > 0 and not survey_model:
            comps["lensing"] = np.diag(sig_lens ** 2)
        has_zerr = unc.use_redshift_error and "zerr" in df.columns
        zerr = df["zerr"].to_numpy(float) if has_zerr else np.zeros(n)
        no_zerr = ~np.isfinite(zerr)
        zerr = np.where(no_zerr, 0.0, zerr)
        incl = unc.zerr_includes_vpec
        if isinstance(incl, str):
            incl = has_zerr and not no_zerr.all() and float(np.median(zerr[~no_zerr])) * C_KMS > 100.0
        if has_zerr and incl:
            notes.append("redshift errors already include the peculiar-velocity uncertainty "
                         f"(median {np.median(zerr[~no_zerr]) * C_KMS if not no_zerr.all() else 0:.0f} km/s); "
                         "no separate velocity term added")
            zerr = np.where(no_zerr, (1 + z) * sv / C_KMS, zerr)      # keep the velocity error where the cell is blank
        elif unc.sigma_vpec_kms > 0:
            comps["peculiar_velocity"] = np.diag(sig_vpec ** 2)
        if has_zerr:
            comps["redshift_error"] = np.diag((dmdz * zerr) ** 2)
        if no_zerr.any():
            notes.append(f"{int(no_zerr.sum())} SN(e) have a blank zerr: "
                         + ("the velocity error is used instead" if incl else "redshift error taken as zero"))
        if "biascor_err" in df.columns and not survey_model:
            comps["bias_correction_error"] = np.diag(np.nan_to_num(df["biascor_err"].to_numpy(float)) ** 2)
    if unc.floor > 0:
        comps["error_floor"] = np.diag(np.full(n, unc.floor ** 2))

    # duplicates: same physical SN measured more than once
    groups = duplicate_groups(df, cfg.duplicates)
    dups = duplicate_summary(groups, df["name"] if "name" in df.columns else range(n))
    if dups:
        D = np.zeros((n, n))
        shared = np.vstack([sig_int, sig_lens, sig_vpec])
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            for a in idx:
                for b in idx:
                    if a != b:
                        D[a, b] = float(np.sum(shared[:, a] * shared[:, b]))
        comps["duplicates"] = D
        notes.append(f"{len(dups)} supernova(e) observed more than once; shared intrinsic, lensing and "
                     "velocity errors added as off-diagonal covariance")
    return comps, dups, notes


def build_covariance(df: pd.DataFrame, level: DataLevel, cfg: Config,
                     eta_cov: Optional[np.ndarray] = None,
                     orig_index: Optional[np.ndarray] = None,
                     extra_sys: Optional[Dict[str, np.ndarray]] = None) -> CovarianceResult:
    """Build the full covariance for a cleaned table (post-cuts).

    ``extra_sys`` maps a name to an already-computed N x N systematic matrix
    (in the same row order as ``df``) that is added to C_sys."""
    if level not in (DataLevel.SALT, DataLevel.DISTANCE):
        raise ValueError(f"covariance needs level B or C data, got {level.label}")
    df = df.reset_index(drop=True).copy()
    notes: List[str] = []
    if level is DataLevel.SALT:
        df = ensure_mb(df, cfg.standardization.mb_x0_offset)
        df["mu"] = compute_mu(df, cfg.standardization)
    else:
        if "mu" not in df.columns and "mb_corr" in df.columns:
            df["mu"] = df["mb_corr"].astype(float) - cfg.standardization.M
            notes.append(f"mu derived from m_b_corr with M = {cfg.standardization.M}")
        if "mu_err" not in df.columns and "mb_corr_err" in df.columns:
            df["mu_err"] = df["mb_corr_err"]

    comps, dups, n2 = build_statistical(df, level, cfg, eta_cov)
    notes += n2
    C_stat = sum(comps.values())
    systs = evaluate_all(df, level, cfg, orig_index)
    for name, M in (extra_sys or {}).items():
        systs.append(SystematicResult(name, "matrix", np.asarray(M, float), note="supplied with the input data"))
    C_sys = np.zeros_like(C_stat)
    for s in systs:
        if s.applied and s.matrix is not None:
            C_sys = C_sys + s.matrix
    C = C_stat + C_sys
    C = 0.5 * (C + C.T)

    rep = validate(C)
    repair = None
    if not rep.passed and cfg.psd_repair and rep.finite:
        C, repair = nearest_psd(C)
        notes.append(f"matrix repaired to nearest positive-definite matrix "
                     f"({repair['eigenvalues_clipped']} eigenvalue(s) clipped, "
                     f"relative change {repair['relative_change']:.2e})")
        rep = validate(C)

    df["mu_err_stat"] = np.sqrt(np.diag(C_stat))
    df["mu_err_sys"] = np.sqrt(np.clip(np.diag(C_sys), 0, None))
    df["mu_err_total"] = np.sqrt(np.diag(C))
    return CovarianceResult(table=df, level=level, stat_components=comps, systematics=systs,
                            cov_stat=C_stat, cov_sys=C_sys, cov=C, validation=rep, repair=repair,
                            duplicates=dups, notes=notes)
