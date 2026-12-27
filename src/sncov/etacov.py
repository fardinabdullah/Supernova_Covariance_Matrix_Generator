"""The covariance matrix before alpha and beta are chosen.

A distance needs the standardisation coefficients alpha and beta,

    mu_i = mB_i - M + alpha x1_i - beta c_i + delta_i ,

so a distance covariance C_mu is only valid for the alpha, beta used to build it.
To *find* alpha and beta from the same supernovae, the fit needs the covariance of the
measured light-curve parameters eta = (mB, x1, c) instead and recomputes C_mu for
every trial alpha, beta.  Written as six N x N blocks
(the form published by JLA, Betoule et al. 2014):

    C_mu(alpha, beta) = V0 + alpha^2 Va + beta^2 Vb + 2 alpha V0a - 2 beta V0b - 2 alpha beta Vab

    V0  = Cov(mB, mB)   Va  = Cov(x1, x1)   Vb  = Cov(c, c)
    V0a = Cov(mB, x1)   V0b = Cov(mB, c)    Vab = Cov(x1, c)      (cross blocks symmetrised)

Every term of the sncov error model goes into these blocks:

* light-curve fit errors: each SN's 3 x 3 covariance on the diagonals (or a supplied 3N x 3N matrix);
* systematics that act on the light-curve parameters (calibration, Milky Way dust, Union3-style
  derivatives): their (mB, x1, c) shifts e_k give e_k e_k^T in the matching blocks;
* everything that shifts mu directly (intrinsic scatter, lensing, velocities, redshift errors,
  bias-correction errors, redshift and host-mass systematics, supplied N x N matrices) goes into V0;
* errors of alpha and beta (``alpha_err``, ``beta_err``) are left out: here alpha and beta are still free.

At the configured alpha and beta the blocks reproduce the distance covariance exactly
(checked when the blocks are built and reported in ``max_rel_diff``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .standardize import compute_mu, repair_blocks, salt_cov_blocks
from .systematics import AB_KEYS, combine_ab


@dataclass
class EtaCovariance:
    blocks: Dict[str, np.ndarray]  # v0, va, vb, v0a, v0b, vab  (N x N, mag^2)
    table: pd.DataFrame  # name, z, zhel, mb, x1, c, mu_offset
    alpha: float  # values the distance covariance was built with
    beta: float
    M: float
    dropped: List[str] = field(default_factory=list)  # systematics replaced by fitting alpha, beta
    max_rel_diff: float = 0.0  # |C(alpha, beta) - C_mu| / max|C_mu| at the build values
    notes: List[str] = field(default_factory=list)
    lc_blocks: Optional[np.ndarray] = None  # N x 3 x 3: each SN's (mB, x1, c) covariance from its light curve alone

    @property
    def n(self) -> int:
        return self.blocks["v0"].shape[0]

    def cov(self, alpha: float, beta: float) -> np.ndarray:
        """Distance covariance for any alpha, beta [mag^2]."""
        return combine_ab(self.blocks, alpha, beta)

    def mu(self, alpha: float, beta: float, M: float) -> np.ndarray:
        """Distances for any alpha, beta, M (host-mass and bias corrections as configured)."""
        t = self.table
        return (
            t["mb"].to_numpy(float)
            - M
            + alpha * t["x1"].to_numpy(float)
            - beta * t["c"].to_numpy(float)
            + t["mu_offset"].to_numpy(float)
        )

    def covariance(self, index=None) -> np.ndarray:
        """Covariance matrix of (mB, x1, c) for the chosen SNe (3k x 3k): first all mB, then all x1, then all c."""
        i = np.arange(self.n) if index is None else np.asarray(index)
        g = {k: self.blocks.get(k, np.zeros((self.n, self.n)))[np.ix_(i, i)] for k in AB_KEYS}
        return np.block(
            [[g["v0"], g["v0a"], g["v0b"]], [g["v0a"].T, g["va"], g["vab"]], [g["v0b"].T, g["vab"].T, g["vb"]]]
        )

    def correlation(self, index=None) -> np.ndarray:
        """Correlation matrix of (mB, x1, c), in the same order as :meth:`covariance`."""
        C = self.covariance(index)
        s = np.sqrt(np.clip(np.diag(C), 0, None))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nan_to_num(C / np.outer(s, s))

    def per_supernova(self) -> pd.DataFrame:
        """One row per supernova: the six numbers of its own 3 x 3 (mB, x1, c) covariance, from its light
        curve alone (``lc_``) and as it stands in this matrix with every error source (``all_``)."""
        out = self.table[["name", "z", "mb", "x1", "c"]].copy()
        entries = (
            ("var_mb", 0, 0),
            ("var_x1", 1, 1),
            ("var_c", 2, 2),
            ("cov_mb_x1", 0, 1),
            ("cov_mb_c", 0, 2),
            ("cov_x1_c", 1, 2),
        )
        if self.lc_blocks is not None:
            for name, p, q in entries:
                out[f"lc_{name}"] = self.lc_blocks[:, p, q]
        for (name, _, _), k in zip(entries, AB_KEYS, strict=True):
            out[f"all_{name}"] = np.diag(self.blocks[k]) if k in self.blocks else 0.0
        return out

    def save(self, path) -> Path:
        """One .npz with the six blocks, the light-curve parameters and the names."""
        path = Path(path)
        t = self.table
        extra = {c: t[c].to_numpy(float) for c in ("zhel",) if c in t.columns}
        np.savez_compressed(
            path,
            **self.blocks,
            names=np.array(t["name"].astype(str).tolist(), dtype="U"),
            z=t["z"].to_numpy(float),
            mb=t["mb"].to_numpy(float),
            x1=t["x1"].to_numpy(float),
            c=t["c"].to_numpy(float),
            mu_offset=t["mu_offset"].to_numpy(float),
            built_with=np.array([self.alpha, self.beta, self.M]),
            **extra,
        )
        return path

    @classmethod
    def load(cls, path) -> "EtaCovariance":
        with np.load(path, allow_pickle=False) as d:
            blocks = {k: d[k] for k in AB_KEYS if k in d}
            cols = {k: d[k] for k in ("names", "z", "zhel", "mb", "x1", "c", "mu_offset") if k in d}
            a, b, M = (float(x) for x in d["built_with"])
        t = pd.DataFrame(cols).rename(columns={"names": "name"})
        return cls(blocks, t, a, b, M)


def _sym(Y: np.ndarray) -> np.ndarray:
    return 0.5 * (Y + Y.T)


def _add_eta_outer(V: Dict[str, np.ndarray], vecs: List[np.ndarray]) -> None:
    """Add the (mB, x1, c) shifts e_k (each N x 3) of a systematic as sum_k e_k e_k^T, split into the six
    blocks.  All K shifts are stacked, so each block is one matrix product (N x K)(K x N)."""
    E = np.stack([np.nan_to_num(np.asarray(e, float)) for e in vecs], axis=2)  # N x 3 x K
    m, x, c = E[:, 0, :], E[:, 1, :], E[:, 2, :]
    V["v0"] += m @ m.T
    V["va"] += x @ x.T
    V["vb"] += c @ c.T
    V["v0a"] += _sym(m @ x.T)
    V["v0b"] += _sym(m @ c.T)
    V["vab"] += _sym(x @ c.T)


def build_eta_covariance(cov, cfg, eta_cov: Optional[np.ndarray] = None) -> EtaCovariance:
    """Split a level-B distance covariance (:class:`CovarianceResult`) into the six alpha/beta blocks."""
    std, unc = cfg.standardization, cfg.uncertainties
    df = cov.table
    n = len(df)
    V = {k: np.zeros((n, n)) for k in AB_KEYS}
    notes: List[str] = []

    # light-curve fit errors (scaled by the survey's COVSCALE when that error model is used)
    s = np.ones(n)
    if unc.use_survey_error_model and "err_scale" in df.columns:
        s = df["err_scale"].to_numpy(float)
    if eta_cov is not None:
        X = eta_cov
        lc = np.stack([X[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] for i in range(n)])
        S2 = np.sqrt(np.outer(s, s))
        V["v0"] += X[0::3, 0::3] * S2
        V["va"] += X[1::3, 1::3] * S2
        V["vb"] += X[2::3, 2::3] * S2
        V["v0a"] += _sym(X[0::3, 1::3]) * S2
        V["v0b"] += _sym(X[0::3, 2::3]) * S2
        V["vab"] += _sym(X[1::3, 2::3]) * S2
    else:
        B, _ = repair_blocks(salt_cov_blocks(df))
        lc = B
        B = B * s[:, None, None]
        idx = np.arange(n)
        for k, (p, q) in zip(AB_KEYS, ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)), strict=True):
            V[k][idx, idx] += B[:, p, q]

    # every other statistical term shifts mu directly
    for name, M in cov.stat_components.items():
        if name != "light_curve":
            V["v0"] += M

    dropped, check_minus = [], np.zeros((n, n))
    for sy in cov.systematics:
        if not sy.applied or sy.matrix is None:
            continue
        if sy.ab_blocks is not None:
            for k, M in sy.ab_blocks.items():
                V[k] += M
        elif sy.alpha_beta_shift:
            dropped.append(sy.name)
            check_minus += sy.matrix
        elif sy.eta_vectors is not None:
            _add_eta_outer(V, sy.eta_vectors)
        else:
            V["v0"] += sy.matrix
    if dropped:
        notes.append(f"left out when alpha and beta are fitted (they become fit parameters): {', '.join(dropped)}")

    # the blocks must give back the distance covariance at the build values
    target = cov.cov_stat + cov.cov_sys - check_minus
    rec = combine_ab(V, std.alpha, std.beta)
    rel = float(np.max(np.abs(rec - target)) / max(float(np.max(np.abs(target))), 1e-300))
    if cov.repair is not None:
        notes.append(
            "the distance covariance was repaired to be positive definite; the blocks hold the unrepaired terms"
        )

    t = pd.DataFrame({"name": df["name"].astype(str).to_numpy(), "z": df["z"].to_numpy(float)})
    if "zhel" in df.columns:
        t["zhel"] = df["zhel"].to_numpy(float)
    for col in ("mb", "x1", "c"):
        t[col] = df[col].to_numpy(float)
    base = df["mb"].to_numpy(float) - std.M + std.alpha * df["x1"].to_numpy(float) - std.beta * df["c"].to_numpy(float)
    t["mu_offset"] = compute_mu(df, std) - base  # host-mass step and bias correction
    return EtaCovariance(V, t, std.alpha, std.beta, std.M, dropped, rel, notes, lc)
