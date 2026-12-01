"""Cosmological distances, derivatives and a sanity-check cosmology fit."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import integrate, optimize

C_KMS = 299792.458  # speed of light [km/s]
LN10 = np.log(10.0)


def _E(z, Om0: float, w0: float = -1.0) -> np.ndarray:
    """Dimensionless Hubble rate H(z)/H0 for flat wCDM (radiation neglected)."""
    z = np.asarray(z, dtype=float)
    return np.sqrt(Om0 * (1 + z) ** 3 + (1 - Om0) * (1 + z) ** (3 * (1 + w0)))


def comoving_distance(z, H0: float = 70.0, Om0: float = 0.3, w0: float = -1.0) -> np.ndarray:
    """Line-of-sight comoving distance [Mpc] (flat).  Vectorised via a fine
    cumulative trapezoid grid + interpolation (accurate to <1e-6 relative)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    zmax = max(float(np.nanmax(z)), 1e-6) * 1.001
    grid = np.concatenate([[0.0], np.geomspace(1e-6, zmax, 4000)])
    integrand = 1.0 / _E(grid, Om0, w0)
    dc = integrate.cumulative_trapezoid(integrand, grid, initial=0.0)
    return np.interp(z, grid, dc) * C_KMS / H0


def distance_modulus(z, zhel=None, H0: float = 70.0, Om0: float = 0.3, w0: float = -1.0) -> np.ndarray:
    """mu = 5 log10(d_L / 10 pc), d_L = (1 + z_hel) * D_C(z_HD) (flat universe)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    zh = z if zhel is None else np.atleast_1d(np.asarray(zhel, dtype=float))
    zh = np.where(np.isfinite(zh), zh, z)
    dl = (1.0 + zh) * comoving_distance(z, H0, Om0, w0)
    return 5.0 * np.log10(dl) + 25.0


def dmu_dz(z, H0: float = 70.0, Om0: float = 0.3, w0: float = -1.0) -> np.ndarray:
    """Analytic derivative of the distance modulus with respect to redshift.

    d_L = (1+z) D_C,  dD_C/dz = c / (H0 E(z))
    => d mu / dz = 5/ln10 * [ 1/(1+z) + c / (H0 E(z) D_C(z)) ]
    At low z this tends to the familiar 5/(z ln10).
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    dc = comoving_distance(z, H0, Om0, w0)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 5.0 / LN10 * (1.0 / (1.0 + z) + C_KMS / (H0 * _E(z, Om0, w0) * dc))
    return val


# ---------------------------------------------------------------------------
# Sanity-check cosmology fit
# ---------------------------------------------------------------------------
@dataclass
class CosmoFit:
    model: str
    params: Dict[str, float]
    errors: Dict[str, float]
    chi2: float
    ndof: int
    success: bool
    message: str = ""
    residuals: Optional[np.ndarray] = field(default=None, repr=False)
    fixed: List[str] = field(default_factory=list)   # parameters held fixed (e.g. Om0 for small samples)
    reason: str = ""

    @property
    def chi2_red(self) -> float:
        return self.chi2 / max(self.ndof, 1)

    @property
    def chi2_tolerance(self) -> float:
        """Allowed |chi2/dof - 1|: the 3-sigma width of the reduced chi2
        distribution, sqrt(2/dof), but never tighter than 0.2."""
        return max(0.2, 3.0 * np.sqrt(2.0 / max(self.ndof, 1)))

    @property
    def chi2_ok(self) -> bool:
        return abs(self.chi2_red - 1.0) <= self.chi2_tolerance

    def summary(self) -> str:
        ps = ", ".join(f"{k} = {v:.4f} (fixed)" if k in self.fixed else
                       f"{k} = {v:.4f} ± {self.errors.get(k, float('nan')):.4f}" for k, v in self.params.items())
        return f"{self.model}: {ps}; chi2/dof = {self.chi2:.1f}/{self.ndof} = {self.chi2_red:.3f}"


def _num_hessian(f, x, h=1e-4):
    x = np.asarray(x, float)
    n = x.size
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n); ej = np.zeros(n)
            ei[i] = h; ej[j] = h
            fpp = f(x + ei + ej); fpm = f(x + ei - ej)
            fmp = f(x - ei + ej); fmm = f(x - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return H


def fit_cosmology(z, mu, cov, zhel=None, model: str = "LCDM", H0: float = 70.0,
                  fix_Om0: Optional[float] = None, reason: str = "") -> CosmoFit:
    """Fit flat LCDM (Om0) or flat wCDM (Om0, w0) plus a free magnitude offset
    dM (absorbs the H0-M degeneracy) by minimising chi2 = r^T C^-1 r.

    With ``fix_Om0`` only dM is fitted (analytically: dM = 1^T C^-1 d / 1^T C^-1 1).
    Used for small or low-redshift samples that cannot constrain Om0; chi2/dof
    is then still a valid test of the error sizes."""
    from scipy.linalg import cho_factor, cho_solve

    z = np.asarray(z, float); mu = np.asarray(mu, float)
    cho = cho_factor(cov, lower=True)
    if fix_Om0 is not None:
        d = mu - distance_modulus(z, zhel, H0, fix_Om0)
        one = np.ones_like(d)
        Ci1 = cho_solve(cho, one)
        dM = float(d @ Ci1 / (one @ Ci1))
        r = d - dM
        return CosmoFit(model=f"flat LCDM, Ωm fixed", params={"Om0": float(fix_Om0), "dM": dM},
                        errors={"Om0": 0.0, "dM": float(1.0 / np.sqrt(one @ Ci1))},
                        chi2=float(r @ cho_solve(cho, r)), ndof=len(z) - 1, success=True,
                        residuals=r, fixed=["Om0"], reason=reason)

    def chi2(p):
        Om0 = p[0]; dM = p[1]; w0 = p[2] if model.upper() == "WCDM" else -1.0
        if not (0.0 < Om0 < 1.0):
            return 1e30
        r = mu - distance_modulus(z, zhel, H0, Om0, w0) - dM
        return float(r @ cho_solve(cho, r))

    names = ["Om0", "dM"] + (["w0"] if model.upper() == "WCDM" else [])
    x0 = [0.3, float(np.mean(mu - distance_modulus(z, zhel, H0, 0.3)))] + ([-1.0] if len(names) == 3 else [])
    bounds = [(0.01, 0.99), (None, None)] + ([(-3.0, 0.5)] if len(names) == 3 else [])
    res = optimize.minimize(chi2, x0, method="L-BFGS-B", bounds=bounds)
    res = optimize.minimize(chi2, res.x, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 5000})
    try:
        H = _num_hessian(chi2, res.x) / 2.0
        covp = np.linalg.inv(H)
        errs = np.sqrt(np.clip(np.diag(covp), 0, None))
    except np.linalg.LinAlgError:
        errs = np.full(len(names), np.nan)
    Om0, dM = res.x[0], res.x[1]
    w0 = res.x[2] if len(names) == 3 else -1.0
    resid = mu - distance_modulus(z, zhel, H0, Om0, w0) - dM
    return CosmoFit(model="flat wCDM" if len(names) == 3 else "flat LCDM",
                    params=dict(zip(names, map(float, res.x))),
                    errors=dict(zip(names, map(float, errs))),
                    chi2=float(res.fun), ndof=len(z) - len(names),
                    success=bool(res.success), message=str(res.message), residuals=resid)
