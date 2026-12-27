"""Quality cuts and duplicate-supernova detection."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .config import Cuts, Duplicates
from .schema import DataLevel


def required_errors(df: pd.DataFrame, level: DataLevel) -> List[str]:
    """Columns that must hold a positive measurement error for every supernova."""
    if level is DataLevel.SALT:
        return [c for c in ("mb_err", "x1_err", "c_err") if c in df.columns]
    return next(([c] for c in ("mu_err", "mb_corr_err") if c in df.columns), [])


def apply_cuts(
    df: pd.DataFrame, cuts: Cuts, level: DataLevel, need_errors: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply cosmology-grade quality cuts.  Returns (kept, removed) where
    ``removed`` has columns name, reason.  Cuts on a quantity are only applied
    when that column exists; rows with NaN in required inputs are always removed, and so
    are rows whose measurement error is blank, zero or negative: read as zero, such a
    row would count as perfectly measured.  ``need_errors=False`` skips the error check
    when a supplied matrix already holds the errors."""
    reasons = pd.Series([""] * len(df), index=df.index, dtype=object)

    def flag(mask, why):
        mask = np.asarray(mask, bool)
        idx = df.index[mask & (reasons == "").to_numpy()]
        reasons.loc[idx] = why

    req = ["z"] + (["mb", "x1", "c"] if level is DataLevel.SALT else ["mu"])
    for col in req:
        if col in df.columns:
            flag(~np.isfinite(pd.to_numeric(df[col], errors="coerce")), f"missing/invalid {col}")
    if need_errors:
        for col in required_errors(df, level):
            err = pd.to_numeric(df[col], errors="coerce")
            flag(~(np.isfinite(err) & (err > 0)), f"missing/invalid {col}")
    zz = pd.to_numeric(df["z"], errors="coerce")
    flag(zz <= 0, "z <= 0")

    if cuts.enabled:
        flag(zz < cuts.z_min, f"z < {cuts.z_min}")
        flag(zz > cuts.z_max, f"z > {cuts.z_max}")
        if level is DataLevel.SALT:
            flag(np.abs(df["x1"]) > cuts.x1_abs_max, f"|x1| > {cuts.x1_abs_max}")
            flag(df["c"] < cuts.c_min, f"c < {cuts.c_min}")
            flag(df["c"] > cuts.c_max, f"c > {cuts.c_max}")
            if "x1_err" in df.columns:
                flag(df["x1_err"] > cuts.x1_err_max, f"sigma_x1 > {cuts.x1_err_max}")
            if "t0_err" in df.columns:
                flag(df["t0_err"] > cuts.t0_err_max, f"sigma_t0 > {cuts.t0_err_max} d")
            if "fitprob" in df.columns:
                flag(df["fitprob"] < cuts.fitprob_min, f"fit probability < {cuts.fitprob_min}")

        if "mlcs_av" in df.columns:  # distances fitted here with the direct method
            flag(df["mlcs_av"] > cuts.av_max, f"A_V > {cuts.av_max}")
            flag(df["mlcs_delta"] > cuts.delta_max, f"Delta > {cuts.delta_max}")
            flag(df["t0_err"] > cuts.t0_err_max, f"sigma_t0 > {cuts.t0_err_max} d")
            flag(df["fitprob"] < cuts.fitprob_min, f"fit probability < {cuts.fitprob_min}")

    bad = reasons != ""
    removed = pd.DataFrame(
        {"name": df.loc[bad, "name"] if "name" in df.columns else df.index[bad], "reason": reasons[bad]}
    ).reset_index(drop=True)
    return df.loc[~bad].copy(), removed


def _angsep_arcsec(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) * 3600.0


def plain_name(name) -> str:
    """The name without the prefix of the official ones: SN 2016coj, AT2016coj and 2016coj are one supernova."""
    return re.sub(r"^(sn|at)\s*(?=(19|20)\d\d\s?[a-z])", "", str(name).strip().lower())


def _peak_dates(df: pd.DataFrame) -> np.ndarray:
    """Date of the maximum as MJD; NaN where it is unknown or counted from another day."""
    if "t0" not in df.columns:
        return np.full(len(df), np.nan)
    t0 = pd.to_numeric(df["t0"], errors="coerce").to_numpy(float)
    t0 = np.where(t0 > 2_400_000, t0 - 2_400_000.5, t0)  # Julian Date
    return np.where((t0 > 30_000) & (t0 < 100_000), t0, np.nan)


def duplicate_groups(df: pd.DataFrame, cfg: Duplicates, apart: Optional[List[Tuple[int, int]]] = None) -> np.ndarray:
    """Group id per row; rows sharing an id are the same supernova, unique supernovae get unique ids.

    Rows belong together when they have the same name, or lie at the same position and redshift.  Both can
    mislead: two surveys may number their supernovae 1, 2, 3, and a galaxy can have two supernovae.  Pairs whose
    peak dates (or, with the same name, redshifts) contradict it are kept separate and added to ``apart``."""
    n = len(df)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    if not cfg.enabled or n < 2:
        return parent
    z, t0 = pd.to_numeric(df["z"], errors="coerce").to_numpy(float), _peak_dates(df)
    contradicting: Set[Tuple[int, int]] = set()

    def link(i, j, max_dz):
        # an unknown date (NaN) contradicts nothing: the comparison is False
        if abs(z[i] - z[j]) > max_dz or abs(t0[i] - t0[j]) > cfg.max_dt_days:
            contradicting.add((min(i, j), max(i, j)))
        else:
            union(i, j)

    if cfg.match_by_name and "name" in df.columns:
        rows: Dict[str, List[int]] = {}
        for i, name in enumerate(map(plain_name, df["name"])):
            for j in rows.setdefault(name, []):
                link(j, i, cfg.max_dz_same_name)
            rows[name].append(i)
    if {"ra", "dec"}.issubset(df.columns):
        ra = pd.to_numeric(df["ra"], errors="coerce").to_numpy()
        dec = pd.to_numeric(df["dec"], errors="coerce").to_numpy()
        order = np.argsort(dec)
        tol_deg = cfg.match_radius_arcsec / 3600.0
        for a in range(n):
            i = order[a]
            if not np.isfinite(dec[i]):
                continue
            for b in range(a + 1, n):
                j = order[b]
                if dec[j] - dec[i] > tol_deg:
                    break
                if (
                    abs(z[i] - z[j]) <= cfg.max_dz
                    and _angsep_arcsec(ra[i], dec[i], ra[j], dec[j]) <= cfg.match_radius_arcsec
                ):
                    link(i, j, cfg.max_dz)
    if apart is not None:
        apart += [(int(i), int(j)) for i, j in sorted(contradicting) if find(i) != find(j)]
    return np.array([find(i) for i in range(n)])


def duplicate_summary(groups: np.ndarray, names) -> List[List[str]]:
    out = []
    names = list(map(str, names))
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if idx.size > 1:
            out.append([names[i] for i in idx])
    return out
