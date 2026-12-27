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

import numpy as np
import pandas as pd


class DataLevel(str, enum.Enum):
    LIGHTCURVE = "A"  # raw photometry
    SALT = "B"  # SALT2/SALT3 fit parameters
    DISTANCE = "C"  # distance moduli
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
    "err_scale": ["biasCor_m_b_COVSCALE", "biasCor_muCOVSCALE", "err_scale"],  # multiplies the light-curve variance
    "err_add": ["biasCor_m_b_COVADD", "biasCor_muCOVADD", "err_add"],  # per-SN scatter variance [mag^2]
    # distances
    "mu": ["MU", "MU_SH0ES", "mu", "distmod", "dist_mod", "mu_obs", "mu_bbc", "DM"],
    "mu_err": ["MUERR_FINAL", "MUERR", "MU_SH0ES_ERR_DIAG", "dmu", "mu_err", "sigma_mu", "e_mu", "muerr", "dDM"],
    "mb_corr": ["m_b_corr", "mb_corr", "mbcorr", "m_b_corrected"],
    "mb_corr_err": ["m_b_corr_err_DIAG", "mb_corr_err", "m_b_corr_err"],
    # light-curve photometry
    "time": ["MJD", "mjd", "time", "jd", "obsmjd", "obs_mjd", "MJD-OBS", "HJD", "BJD", "BJD_TDB", "JD-OBS", "obsjd"],
    "band": ["BAND", "FLT", "band", "filter", "flt", "passband", "bandpass", "filt"],
    "flux": ["FLUXCAL", "flux", "fluxcal"],
    "fluxerr": [
        "FLUXCALERR",
        "fluxerr",
        "flux_err",
        "fluxcalerr",
        "e_flux",
        "dflux",
        "sigma_flux",
        "flux_error",
        "flux_unc",
    ],
    "mag": ["MAG", "mag", "magnitude", "magpsf"],
    "magerr": ["MAGERR", "magerr", "mag_err", "e_mag", "dmag", "sigma_mag", "mag_error", "mag_unc", "sigmapsf"],
    "zp": ["ZPT", "zp", "zeropoint", "zpt", "ZP", "magzp"],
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


def what_is_missing(df: pd.DataFrame) -> str:
    """For a table that is not recognised: the columns that every kind of data still needs."""
    kinds = {
        DataLevel.LIGHTCURVE: "light curves",
        DataLevel.SALT: "light-curve parameters",
        DataLevel.DISTANCE: "distances",
    }
    return "; ".join(f"for {kind}: {', '.join(missing_for(df, level))}" for level, kind in kinds.items())


#: canonical columns that are text; every other canonical column is numeric
TEXT_COLUMNS = {"name", "survey", "band", "zpsys"}

#: Catalogues write -1, -9, -99, -999, 0 or 99 where they have no value.  This is the range that holds every real value of
#: a column: a number outside it is such a mark, is read as a blank cell and never enters a calculation.
#: The errors of distances are not listed: surveys such as DES quote errors of 10 mag and more on purpose, so that a
#: doubtful supernova has no weight.
POSSIBLE = {
    "ra": (-180, 360),
    "dec": (-90, 90),
    "z": (-0.1, 20),
    "zhel": (-0.1, 20),
    "zerr": (-0.5, 5),  # the JLA table has small negative ones
    "vpec_err": (0, 5000),  # km/s
    "mb": (3, 50),
    "mb_corr": (3, 50),
    "mu": (10, 60),
    "x1": (-90, 90),
    "c": (-5, 5),
    "x0": (0, 90),
    "x0_err": (0, 90),
    "mb_err": (0, 9),
    "x1_err": (0, 90),
    "c_err": (0, 9),
    "cov_mb_x1": (-5, 5),
    "cov_mb_c": (-5, 5),
    "cov_x1_c": (-5, 5),
    "cov_x0_x1": (-5, 5),
    "cov_x0_c": (-5, 5),
    "fitprob": (0, 1),
    "host_logmass": (1, 20),
    "mwebv": (-0.5, 50),
    "biascor": (-5, 5),
    "biascor_err": (0, 5),
    "err_scale": (0, 90),
    "err_add": (0, 9),
    "zp": (-60, 60),  # -48.6 for erg/s/cm2/Hz, 0 for maggies, 8.9 for Jy, 27.5 for FLUXCAL
}
#: Marks inside the range.  In a column that is not listed here, -1 and -9 are marks.  A stretch can be -1, no measured
#: redshift is exactly 0, and for a sky position both numbers count (no_position).
MARKS_INSIDE = {"z": (0,), "zhel": (0,), "x1": (-9,), "vpec_err": (999,), "ra": (), "dec": ()}


def possible(col: str, value):
    """The number, or NaN where it can only be a mark for "no value" (see :data:`POSSIBLE`)."""
    value = np.asarray(value, dtype=float)
    if col not in POSSIBLE:
        return value
    low, high = POSSIBLE[col]
    real = (value >= low) & (value <= high) & ~np.isin(value, MARKS_INSIDE.get(col, (-1, -9)))
    return np.where(real, value, np.nan)


def no_position(ra, dec):
    """True where there is no sky position: a number is missing, or both are exactly 0, -1 or -9."""
    return np.isnan(ra) | np.isnan(dec) | ((ra == dec) & np.isin(ra, (0, -1, -9)))


def _degrees(text, col: str) -> float:
    """A sky position written as 12:34:56.7 or 12h34m56.7s, in degrees; the right ascension is in hours."""
    from astropy.coordinates import Angle

    try:
        return float(Angle(text, unit="hourangle" if col == "ra" else "deg").degree)
    except ValueError:
        return np.nan


def to_numeric_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Force canonical numeric columns to float (unparseable -> NaN) and text
    columns to str, so pandas' dtype inference can never break the maths.
    ``attrs["marks"]`` counts the marks for "no value" that were read as blank."""
    df = df.copy()
    marks = {}
    for col in df.columns:
        if col in TEXT_COLUMNS:
            df[col] = df[col].astype(str).str.strip()
        elif col in ALIASES:
            number = pd.to_numeric(df[col], errors="coerce").astype(float)
            if col in ("ra", "dec"):
                text = number.isna() & df[col].notna()
                written = df.loc[text, col].astype(str)
                degrees = {t: _degrees(t, col) for t in written.unique()}  # a light curve repeats it in every row
                number[text] = [degrees[t] for t in written]
            df[col] = possible(col, number)
            marks[col] = int((number.notna() & df[col].isna()).sum())
    if {"ra", "dec"} <= set(df.columns):
        df.loc[no_position(df["ra"], df["dec"]), ["ra", "dec"]] = np.nan
    df.attrs["marks"] = {col: n for col, n in marks.items() if n}
    return df
