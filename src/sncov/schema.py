"""Canonical data schema and the column-alias dictionary.

Every supernova catalogue names its columns differently (``zHD`` / ``zcmb`` /
``z``; ``MU`` / ``MU_SH0ES`` / ``mu``; ...).  All readers translate incoming
columns into the *canonical* names defined here, so the rest of the toolkit
never needs to know where the data came from.

Data levels
-----------
A  raw photometry (light curves): time, band, flux, flux error
B  light-curve fit parameters: z, mB (or x0), x1, c and their covariances
C  distances: z, mu, mu_err
"""
from __future__ import annotations

import enum
import re
from typing import Dict, Iterable, List, Mapping, Optional

import pandas as pd


class DataLevel(str, enum.Enum):
    LIGHTCURVE = "A"   # raw photometry
    SALT = "B"         # SALT2/SALT3 fit parameters
    DISTANCE = "C"     # distance moduli
    UNKNOWN = "?"

    @property
    def label(self) -> str:
        return {
            "A": "Level A - raw light curves",
            "B": "Level B - SALT light-curve parameters",
            "C": "Level C - distance moduli (Hubble diagram)",
            "?": "Unknown",
        }[self.value]


# ---------------------------------------------------------------------------
# Canonical column names -> known aliases (matched case-insensitively, after
# stripping non-alphanumerics).  Order matters: the first alias that is found
# wins, so put the most specific / preferred names first.
# ---------------------------------------------------------------------------
ALIASES: Dict[str, List[str]] = {
    # identification
    "name": ["CID", "SNID", "name", "snname", "sn_name", "sn", "ID", "objid", "object", "target"],
    "survey": ["IDSURVEY", "survey", "set", "surveyid", "sample", "telescope"],
    "ra": ["RA", "ra", "radeg", "ra_deg", "HOST_RA"],
    "dec": ["DEC", "DECL", "dec", "decdeg", "dec_deg", "HOST_DEC"],
    # redshift
    "z": ["zHD", "zCMB", "zcmb", "z_cmb", "z", "redshift", "zHUBBLE", "zfinal", "REDSHIFT_FINAL"],
    "zhel": ["zHEL", "zhel", "z_hel", "zhelio", "REDSHIFT_HELIO"],
    "zerr": ["zHDERR", "zCMBERR", "dz", "zerr", "z_err", "e_z", "sigma_z", "REDSHIFT_FINAL_ERR"],
    "vpec": ["VPEC", "vpec", "v_pec"],
    "vpec_err": ["VPECERR", "VPEC_ERR", "vpec_err", "dvpec"],
    # SALT parameters
    "mb": ["mB", "mb", "m_b", "mbstar", "mB_fit", "bmag"],
    "mb_err": ["mBERR", "dmb", "mb_err", "e_mb", "sigma_mb", "mberror"],
    "x0": ["x0"],
    "x0_err": ["x0ERR", "dx0", "x0_err", "e_x0"],
    "x1": ["x1", "salt_x1"],
    "x1_err": ["x1ERR", "dx1", "x1_err", "e_x1", "sigma_x1", "dstretch"],
    "c": ["c", "color", "colour", "salt_c"],
    "c_err": ["cERR", "dcolor", "dcolour", "dc", "c_err", "e_c", "sigma_c", "color_err"],
    "cov_mb_x1": ["COV_mB_x1", "COV_x1_mB", "cov_m_s", "cov_mb_x1", "covmbx1"],
    "cov_mb_c": ["COV_mB_c", "COV_c_mB", "cov_m_c", "cov_mb_c", "covmbc"],
    "cov_x1_c": ["COV_x1_c", "COV_c_x1", "cov_s_c", "cov_x1_c", "covx1c"],
    "cov_x0_x1": ["COV_x1_x0", "COV_x0_x1", "cov_x0_x1"],
    "cov_x0_c": ["COV_c_x0", "COV_x0_c", "cov_x0_c"],
    "fitprob": ["FITPROB", "fitprob", "fit_prob", "prob"],
    "t0": ["PKMJD", "t0", "tmax", "peakmjd", "DAYMAX"],
    "t0_err": ["PKMJDERR", "t0_err", "dt0", "e_t0", "DAYMAXERR"],
    # host / environment
    "host_logmass": ["HOST_LOGMASS", "logmass", "log_mass", "host_mass", "logmstar", "3rdvar", "thirdvar", "hostmass"],
    "host_logmass_err": ["HOST_LOGMASS_ERR", "d3rdvar", "logmass_err", "host_mass_err"],
    "mwebv": ["MWEBV", "mwebv", "ebv_mw", "ebvmw", "E(B-V)"],
    # bias correction (SNANA BBC)
    "biascor": ["biasCor_mu", "biasCor_m_b", "biascor_mu", "biascor", "bias_correction", "delta_bias"],
    "biascor_err": ["biasCorErr_mu", "biasCorErr_m_b", "biascor_err"],
    "err_scale": ["biasCor_m_b_COVSCALE", "biasCor_muCOVSCALE", "err_scale"],   # multiplies the light-curve variance
    "err_add": ["biasCor_m_b_COVADD", "biasCor_muCOVADD", "err_add"],           # per-SN scatter variance [mag^2]
    # distances
    "mu": ["MU", "MU_SH0ES", "mu", "distmod", "dist_mod", "mu_obs", "mu_bbc", "DM"],
    "mu_err": ["MUERR_FINAL", "MUERR", "MU_SH0ES_ERR_DIAG", "dmu", "mu_err", "sigma_mu", "e_mu", "muerr", "dDM"],
    "mb_corr": ["m_b_corr", "mb_corr", "mbcorr", "m_b_corrected"],
    "mb_corr_err": ["m_b_corr_err_DIAG", "mb_corr_err", "m_b_corr_err"],
    # calibrators: SNe whose host has an independent distance (Cepheids, TRGB); needed to measure H0
    "is_calibrator": ["IS_CALIBRATOR", "iscalibrator", "calibrator"],
    "calibrator_mu": ["CEPH_DIST", "calibrator_mu", "mu_ceph", "mu_calibrator", "cepheid_mu"],
    "calibrator_mu_err": ["CEPH_DIST_ERR", "calibrator_mu_err", "mu_ceph_err", "cepheid_mu_err"],
    # light-curve photometry
    "time": ["MJD", "mjd", "time", "jd", "obsmjd", "obs_mjd"],
    "band": ["BAND", "FLT", "band", "filter", "flt", "passband", "bandpass"],
    "flux": ["FLUXCAL", "flux", "fluxcal"],
    "fluxerr": ["FLUXCALERR", "fluxerr", "flux_err", "fluxcalerr", "e_flux", "dflux", "sigma_flux"],
    "mag": ["MAG", "mag", "magnitude"],
    "magerr": ["MAGERR", "magerr", "mag_err", "e_mag", "dmag", "sigma_mag"],
    "zp": ["ZPT", "zp", "zeropoint", "zpt", "ZP"],
    "zpsys": ["zpsys", "magsys", "ZPSYS"],
}

#: Columns needed for each data level.
REQUIRED = {
    DataLevel.LIGHTCURVE: [("time",), ("band",), ("flux", "mag"), ("fluxerr", "magerr")],
    DataLevel.SALT: [("z",), ("mb", "x0"), ("x1",), ("c",), ("mb_err", "x0_err"), ("x1_err",), ("c_err",)],
    DataLevel.DISTANCE: [("z",), ("mu", "mb_corr"), ("mu_err", "mb_corr_err")],
}

#: Fixed layouts for well-known header-less files.
HEADERLESS_LAYOUTS = {
    # Union2.1: name, z, mu, sigma_mu, P(low-mass host)
    5: ["name", "z", "mu", "mu_err", "p_lowmass"],
    # name, z, mu, sigma_mu
    4: ["name", "z", "mu", "mu_err"],
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _alias_lookup() -> Dict[str, str]:
    """Normalised alias -> canonical name (first canonical claiming it wins)."""
    out: Dict[str, str] = {}
    for canon, aliases in ALIASES.items():
        for a in [canon, *aliases]:
            out.setdefault(_norm(a), canon)
    return out


def map_columns(columns: Iterable[str], overrides: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Return ``{source_column: canonical_name}`` for the recognised columns.

    ``overrides`` maps *canonical* -> *source* column and always wins.  When two
    source columns map to the same canonical name, the one whose alias appears
    earlier in :data:`ALIASES` is kept (e.g. ``zHD`` beats ``z``).
    """
    columns = list(columns)
    overrides = dict(overrides or {})
    mapping: Dict[str, str] = {}
    claimed: Dict[str, str] = {}

    for canon, src in overrides.items():
        if src in columns:
            mapping[src] = canon
            claimed[canon] = src

    norm_cols = {_norm(c): c for c in columns}
    for canon, aliases in ALIASES.items():
        if canon in claimed:
            continue
        for a in [*aliases, canon]:
            src = norm_cols.get(_norm(a))
            if src is not None and src not in mapping:
                mapping[src] = canon
                claimed[canon] = src
                break
    return mapping


def canonicalize(df: pd.DataFrame, overrides: Optional[Mapping[str, str]] = None) -> pd.DataFrame:
    """Rename recognised columns to canonical names; keep unknown columns as-is."""
    mapping = map_columns(df.columns, overrides)
    out = df.rename(columns=mapping)
    # drop exact duplicate column names that could appear after renaming
    out = out.loc[:, ~out.columns.duplicated()]
    out.attrs["column_mapping"] = mapping
    return out


def has_any(df: pd.DataFrame, options: Iterable[str]) -> bool:
    return any(o in df.columns for o in options)


def detect_level(df: pd.DataFrame, prefer: str = "auto") -> DataLevel:
    """Classify a canonicalised table into data level A, B or C."""
    def complete(level: DataLevel) -> bool:
        return all(has_any(df, group) for group in REQUIRED[level])

    if complete(DataLevel.LIGHTCURVE):
        return DataLevel.LIGHTCURVE
    b, c = complete(DataLevel.SALT), complete(DataLevel.DISTANCE)
    if prefer.upper() == "C" and c:
        return DataLevel.DISTANCE
    if prefer.upper() == "B" and b:
        return DataLevel.SALT
    if b:
        return DataLevel.SALT
    if c:
        return DataLevel.DISTANCE
    return DataLevel.UNKNOWN


def missing_for(df: pd.DataFrame, level: DataLevel) -> List[str]:
    """Human-readable list of requirement groups that are not satisfied."""
    return [" or ".join(g) for g in REQUIRED.get(level, []) if not has_any(df, g)]


#: canonical columns that are text; every other canonical column is numeric
TEXT_COLUMNS = {"name", "survey", "band", "zpsys"}


def to_numeric_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Force canonical numeric columns to float (unparseable -> NaN) and text
    columns to str, so pandas' dtype inference can never break the maths."""
    df = df.copy()
    for col in df.columns:
        if col in TEXT_COLUMNS:
            df[col] = df[col].astype(str).str.strip()
        elif col in ALIASES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df
