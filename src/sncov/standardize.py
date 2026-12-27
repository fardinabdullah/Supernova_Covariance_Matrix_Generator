"""SALT light-curve parameters -> distance moduli (Tripp relation).

    mu_i = mB_i - M + alpha * x1_i - beta * c_i + delta_host,i - delta_bias,i

and the per-supernova 3x3 covariance of (mB, x1, c).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Standardization
from .schema import possible

LN10 = np.log(10.0)


def ensure_mb(df: pd.DataFrame, offset: float = 10.635) -> pd.DataFrame:
    """Derive mB and/or its errors and covariances from x0.

    mB = -2.5 log10(x0) + offset  =>  d mB / d x0 = -2.5 / (ln10 * x0)
    so  sigma_mB = |d mB/d x0| sigma_x0,  cov(mB, p) = (d mB/d x0) cov(x0, p).

    Only quantities that are absent are derived: catalogues such as Pantheon+
    give mB and mBERR but quote the covariances against x0 (COV_x1_x0,
    COV_c_x0); those are converted here so they are never silently dropped.
    """
    if "x0" not in df.columns:
        return df
    df = df.copy()
    x0 = df["x0"].astype(float)
    x0 = x0.where(x0 > 0)  # 0 is no brightness
    d = -2.5 / (LN10 * x0)
    if "mb" not in df.columns:
        df["mb"] = possible("mb", -2.5 * np.log10(x0) + offset)
    if "x0_err" in df.columns and "mb_err" not in df.columns:
        df["mb_err"] = possible("mb_err", np.abs(d) * df["x0_err"].astype(float))
    if "cov_x0_x1" in df.columns and "cov_mb_x1" not in df.columns:
        df["cov_mb_x1"] = d * df["cov_x0_x1"].astype(float)
    if "cov_x0_c" in df.columns and "cov_mb_c" not in df.columns:
        df["cov_mb_c"] = d * df["cov_x0_c"].astype(float)
    return df


def host_correction(logmass, gamma: float, step: float = 10.0, tau: float = 0.0) -> np.ndarray:
    """delta_host = gamma * (S(logM) - 1/2), S = sigmoid((logM - step)/tau) or Heaviside.

    SNe in hosts with unknown mass get zero correction."""
    logmass = np.asarray(logmass, dtype=float)
    if tau and tau > 0:
        s = 1.0 / (1.0 + np.exp(-(logmass - step) / tau))
    else:
        s = (logmass > step).astype(float)
    out = gamma * (s - 0.5)
    return np.where(np.isfinite(logmass), out, 0.0)


def compute_mu(df: pd.DataFrame, std: Standardization, **override) -> np.ndarray:
    """Distance modulus for every row.  Any Standardization field can be
    overridden by keyword (used to evaluate systematic shifts)."""
    p = {
        k: override.get(k, getattr(std, k))
        for k in ("alpha", "beta", "M", "gamma", "mass_step", "mass_tau", "use_biascor")
    }
    mu = df["mb"].to_numpy(float) - p["M"] + p["alpha"] * df["x1"].to_numpy(float) - p["beta"] * df["c"].to_numpy(float)
    if p["gamma"] and "host_logmass" in df.columns:
        mu = mu + host_correction(df["host_logmass"], p["gamma"], p["mass_step"], p["mass_tau"])
    if p["use_biascor"] and "biascor" in df.columns:
        mu = mu - np.nan_to_num(df["biascor"].to_numpy(float))
    return mu


def salt_cov_blocks(df: pd.DataFrame) -> np.ndarray:
    """Per-SN covariance of (mB, x1, c) as an (N, 3, 3) array.
    Missing off-diagonal terms are taken as zero."""
    n = len(df)
    S = np.zeros((n, 3, 3))
    get = lambda c: np.nan_to_num(df[c].to_numpy(float)) if c in df.columns else np.zeros(n)
    S[:, 0, 0] = get("mb_err") ** 2
    S[:, 1, 1] = get("x1_err") ** 2
    S[:, 2, 2] = get("c_err") ** 2
    S[:, 0, 1] = S[:, 1, 0] = get("cov_mb_x1")
    S[:, 0, 2] = S[:, 2, 0] = get("cov_mb_c")
    S[:, 1, 2] = S[:, 2, 1] = get("cov_x1_c")
    return S


def repair_blocks(blocks: np.ndarray, eps: float = 1e-12):
    """Make every per-SN 3x3 covariance positive semi-definite.

    Catalogue values are rounded when printed, which can leave a block with
    |rho| > 1 (e.g. a few Pantheon+ rows).  Such a block gives a *negative*
    light-curve variance a^T S a and poisons the whole matrix.  Invalid blocks
    are replaced by their nearest PSD matrix (eigenvalues clipped at
    eps * trace); valid blocks are left untouched.

    Returns (repaired blocks, indices of the repaired SNe)."""
    w, V = np.linalg.eigh(blocks)
    floor = eps * np.trace(blocks, axis1=1, axis2=2)[:, None]
    bad = np.where(np.any(w < -floor, axis=1))[0]
    if bad.size:
        wc = np.clip(w[bad], np.maximum(floor[bad], 0.0), None)
        blocks = blocks.copy()
        blocks[bad] = np.einsum("nij,nj,nkj->nik", V[bad], wc, V[bad])
    return blocks, bad


def lc_variance(blocks: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """sigma^2_mu,lc = a^T Sigma a  with  a = (1, alpha, -beta), i.e.

    s_mB^2 + a^2 s_x1^2 + b^2 s_c^2 + 2a C(mB,x1) - 2b C(mB,c) - 2ab C(x1,c)
    """
    a = np.array([1.0, alpha, -beta])
    return np.einsum("i,nij,j->n", a, blocks, a)


def eta_to_mu_cov(C_eta: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Propagate a full 3N x 3N covariance of eta = (mB1,x11,c1, mB2,...) (JLA
    ordering) to the N x N distance covariance: C_mu = A C_eta A^T."""
    n3 = C_eta.shape[0]
    if n3 % 3:
        raise ValueError("C_eta must be 3N x 3N")
    n = n3 // 3
    A = np.zeros((n, n3))
    idx = np.arange(n)
    A[idx, 3 * idx] = 1.0
    A[idx, 3 * idx + 1] = alpha
    A[idx, 3 * idx + 2] = -beta
    return A @ C_eta @ A.T
