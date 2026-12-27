"""Fit of alpha and beta with the covariance matrix of (mB, x1, c).

alpha and beta turn the light-curve parameters into a distance, so they are needed before the distances and
their covariance matrix are final.  They are the values that minimise

    chi2 = r^T C(alpha, beta)^-1 r,     r_i = mB_i - M + alpha x1_i - beta c_i + delta_i - mu_th(z_i; Omega_m)

with C(alpha, beta) rebuilt from the six (mB, x1, c) blocks for every trial.  M (the common zero point) and
Omega_m (the shape of the distance-redshift relation) are left free only so that they cannot bias alpha and
beta; they are by-products, not measurements.  M enters linearly and is solved exactly for each trial.  As in
JLA-style analyses the ln det C term is not added to chi2.

The search itself is in ``minimise.py``.  The errors contain all correlations, M included.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import daxpy

from .cosmo import distance_modulus
from .etacov import EtaCovariance
from .minimise import LIMITS, Trial, expected_distances, make_trial, search

#: second starting point when the search fails from the values of the settings
TYPICAL = {"alpha": 0.14, "beta": 3.1}


@dataclass
class AlphaBetaFit:
    params: Dict[str, float]  # alpha, beta
    errors: Dict[str, float]
    nuisance: Dict[str, float]  # M and Om0 of the best fit
    nuisance_errors: Dict[str, float]  # 0 for a value held fixed
    chi2: float
    ndof: int
    n_sn: int
    correlation: float  # between alpha and beta
    notes: List[str] = field(default_factory=list)
    success: bool = True

    @property
    def chi2_red(self) -> float:
        return self.chi2 / max(self.ndof, 1)

    def summary(self) -> str:
        p, e = self.params, self.errors
        return (
            f"alpha = {p['alpha']:.4g} ± {e['alpha']:.2g}, beta = {p['beta']:.4g} ± {e['beta']:.2g}; "
            f"chi2/dof = {self.chi2:.1f}/{self.ndof} = {self.chi2_red:.3f}; {self.n_sn} SNe"
        )

    def table(self):
        import pandas as pd

        return pd.DataFrame(
            [(lab, self.params[k], self.errors[k]) for k, lab in (("alpha", "α"), ("beta", "β"))],
            columns=["parameter", "value", "error"],
        )

    def to_dict(self) -> dict:
        return {
            "params": self.params,
            "errors": self.errors,
            "correlation": self.correlation,
            "nuisance": self.nuisance,
            "nuisance_errors": self.nuisance_errors,
            "chi2": self.chi2,
            "ndof": self.ndof,
            "chi2_red": self.chi2_red,
            "n_sn": self.n_sn,
            "notes": self.notes,
        }


class _Blocks:
    """The six blocks of (mB, x1, c), prepared for many trials.

    Blocks that are zero are skipped and diagonal ones (light-curve errors only) are kept as vectors."""

    def __init__(self, blocks: Dict[str, np.ndarray]):
        n = next(iter(blocks.values())).shape[0]
        self.v0 = np.ascontiguousarray(blocks.get("v0", np.zeros((n, n))), float)
        self.terms = {}
        for k in ("va", "vb", "v0a", "v0b", "vab"):
            B = blocks.get(k)
            if B is None or not np.any(B):
                continue
            d = np.diag(B)
            diagonal = np.count_nonzero(B) <= n and np.array_equal(B, np.diag(d))
            self.terms[k] = d.copy() if diagonal else np.ascontiguousarray(B, float)

    def matrix(self, a: float, b: float) -> np.ndarray:
        """C(a, b) = V0 + a^2 Va + b^2 Vb + 2a V0a - 2b V0b - 2ab Vab"""
        n = len(self.v0)
        flat = self.v0.copy().reshape(-1)
        size = {"va": a * a, "vb": b * b, "v0a": 2 * a, "v0b": -2 * b, "vab": -2 * a * b}
        for k, B in self.terms.items():
            if B.ndim == 1:
                flat[:: n + 1] += size[k] * B
            else:
                flat = daxpy(B.reshape(-1), flat, a=size[k])  # in place: flat += size * B
        return flat.reshape(n, n)

    def times(self, k: str, v: np.ndarray) -> np.ndarray:
        """One block times a vector."""
        B = self.terms.get(k)
        return np.zeros_like(v) if B is None else B * v if B.ndim == 1 else B @ v


class _Chi2:
    """chi2 as a function of alpha, beta and Omega_m, with M always at its best value."""

    def __init__(self, eta: EtaCovariance, idx: np.ndarray, std, fiducial):
        t = eta.table
        col = {k: t[k].to_numpy(float)[idx] for k in ("z", "zhel", "mb", "x1", "c", "mu_offset") if k in t.columns}
        self.z, self.zhel, self.H0 = col["z"], col.get("zhel"), fiducial.H0
        self.y0, self.x1, self.c = col["mb"] - std.M + col["mu_offset"], col["x1"], col["c"]
        every = idx.size == len(t)
        self.V = _Blocks(eta.blocks if every else {k: v[np.ix_(idx, idx)] for k, v in eta.blocks.items()})

    def expected(self, Om0: float) -> np.ndarray:
        return distance_modulus(self.z, self.zhel, self.H0, Om0, -1.0)

    def trial(self, p: Dict[str, float], free_Om0: bool) -> Trial:
        a, b = p["alpha"], p["beta"]
        # C is symmetric: its transpose is the same matrix in the order LAPACK wants, so no copy is made
        factor = cho_factor(self.V.matrix(a, b).T, lower=True, overwrite_a=True, check_finite=False)
        names = ["Om0"] if free_Om0 else []
        theory, d1, d2 = expected_distances(self.expected, {"Om0": p["Om0"]}, names)
        blocks = {}

        def dCs(s):  # derivatives of C(alpha, beta), times s
            blocks.update({k: self.V.times(k, s) for k in ("va", "vb", "v0a", "v0b", "vab")})
            v = blocks
            return {
                "alpha": 2 * (a * v["va"] + v["v0a"] - b * v["vab"]),
                "beta": 2 * (b * v["vb"] - v["v0b"] - a * v["vab"]),
            }

        def rest(s):  # second derivatives of C, between s and s, and of the expected distances
            own = {("alpha", "alpha"): -2 * s @ blocks["va"], ("beta", "beta"): -2 * s @ blocks["vb"]}
            return {**own, ("alpha", "beta"): 2 * s @ blocks["vab"], **{k: -2 * s @ v for k, v in d2.items()}}

        return make_trial(
            self.y0 + a * self.x1 - b * self.c - theory,
            lambda v: cho_solve(factor, v, check_finite=False),
            {"alpha": self.x1, "beta": -self.c, **{k: -v for k, v in d1.items()}},
            dCs,
            rest,
        )

    def smallest(self, start: Dict[str, float], free_Om0: bool):
        names = ["alpha", "beta"] + ["Om0"] * free_Om0
        return search(lambda p: self.trial(p, free_Om0), start, names)


def fit_alpha_beta(eta: EtaCovariance, fcfg, std, fiducial) -> AlphaBetaFit:
    """Fit alpha and beta to the supernovae of ``eta``.

    fcfg : :class:`sncov.config.AlphaBetaSettings`;  std, fiducial : standardisation and fiducial settings
    """
    z = eta.table["z"].to_numpy(float)
    notes: List[str] = []
    idx = np.where(z > fcfg.z_min)[0]
    n = idx.size
    if n < len(z):
        notes.append(
            f"{len(z) - n} SN(e) below z = {fcfg.z_min} not used to find α and β: their own "
            "motion hides the distance. They are in the matrix"
        )
    if n < max(fcfg.min_sn, 5):
        raise ValueError(f"only {n} supernovae above z = {fcfg.z_min}; {max(fcfg.min_sn, 5)} are needed")
    chi2 = _Chi2(eta, idx, std, fiducial)
    limited = lambda k, v: min(max(v, LIMITS[k][0] + 1e-3), LIMITS[k][1] - 1e-3)
    start = {k: limited(k, v) for k, v in (("alpha", std.alpha), ("beta", std.beta), ("Om0", fiducial.Om0))}
    # Omega_m can be found only from distant supernovae.  If it runs to a limit all the same, it is held
    far = z[idx].max() >= 0.3
    for free_Om0 in (True, False) if far else (False,):
        for first in (start, {**start, **TYPICAL}):
            best, last, ok = chi2.smallest(first, free_Om0)
            if ok:
                break
        if ok:
            break
    if last is None:
        raise ValueError("the covariance matrix of (m_B, x1, c) is not positive definite")
    if far and not free_Om0:
        notes.append(f"these supernovae cannot tell Ωm, so it is held at {start['Om0']:g} while α and β are found")
    err = dict(zip(["alpha", "beta"] + ["Om0"] * free_Om0 + ["M"], last.errors, strict=True))
    P = last.covariance
    return AlphaBetaFit(
        {k: best[k] for k in ("alpha", "beta")},
        {k: err[k] for k in ("alpha", "beta")},
        {"M": float(std.M + last.shift), "Om0": best["Om0"]},
        {"M": err["M"], "Om0": err.get("Om0", 0.0)},
        last.chi2,
        n - len(err),
        n,
        float(P[0, 1] / (err["alpha"] * err["beta"])),
        notes,
        ok,
    )
