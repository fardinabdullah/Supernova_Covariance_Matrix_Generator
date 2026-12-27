"""Cosmological distances, derivatives and the consistency check of the matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import integrate
from scipy.linalg import cho_factor, cho_solve

from .minimise import Trial, expected_distances, make_trial, search

C_KMS = 299792.458  # speed of light [km/s]
LN10 = np.log(10.0)

#: motion of the Sun against the cosmic microwave background: speed [km/s] and direction
#: (right ascension, declination, J2000 [deg]); Planck Collaboration 2020, A&A 641, A1
CMB_DIPOLE = (369.82, 167.942, -6.944)


def helio_to_cmb(zhel, ra, dec) -> np.ndarray:
    """Redshift in the rest frame of the cosmic microwave background from the heliocentric one.

    1 + z_cmb = (1 + z_hel) (1 + v cos(theta) / c), theta = angle between the supernova and the
    direction the Sun moves to.  At z = 0.02 leaving this out changes a distance by up to 0.13 mag."""
    v, ra0, dec0 = CMB_DIPOLE
    zhel, ra, dec = (np.asarray(x, dtype=float) for x in (zhel, ra, dec))
    a, d, a0, d0 = np.radians(ra), np.radians(dec), np.radians(ra0), np.radians(dec0)
    cos_theta = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    return (1.0 + zhel) * (1.0 + v * cos_theta / C_KMS) - 1.0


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
# Consistency check: does a standard model of the universe fit with these errors?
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
    fixed: List[str] = field(default_factory=list)  # parameters held fixed (e.g. Om0 for small samples)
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
        ps = ", ".join(
            f"{k} = {v:.4f} (fixed)" if k in self.fixed else f"{k} = {v:.4f} ± {self.errors.get(k, float('nan')):.4f}"
            for k, v in self.params.items()
        )
        return f"{self.model}: {ps}; chi2/dof = {self.chi2:.1f}/{self.ndof} = {self.chi2_red:.3f}"


def fit_cosmology(
    z,
    mu,
    cov,
    zhel=None,
    model: str = "LCDM",
    H0: float = 70.0,
    fix_Om0: Optional[float] = None,
    reason: str = "",
    hold_Om0: float = 0.3,
) -> CosmoFit:
    """Fit flat LCDM (Om0) or flat wCDM (Om0, w0) plus a free magnitude offset
    dM (absorbs the H0-M degeneracy) by minimising chi2 = r^T C^-1 r.

    With ``fix_Om0`` only dM is fitted (analytically: dM = 1^T C^-1 d / 1^T C^-1 1).
    Used for small or low-redshift samples that cannot constrain Om0; chi2/dof
    is then still a valid test of the error sizes.  When a free Om0 (or w0) runs to a
    limit, it is held at ``hold_Om0`` (and -1), and ``reason`` says so."""
    z = np.asarray(z, float)
    mu = np.asarray(mu, float)
    factor = cho_factor(cov, lower=True)
    solve = lambda v: cho_solve(factor, v)
    theory = lambda Om0, w0: distance_modulus(z, zhel, H0, Om0, w0)

    def trial(p: Dict[str, float], names: List[str]) -> Trial:
        mid, d1, d2 = expected_distances(theory, p, names)
        rest = lambda s: {k: -2 * s @ v for k, v in d2.items()}
        return make_trial(mu - mid, solve, {k: -v for k, v in d1.items()}, rest=rest)

    best, last, names = {"Om0": fix_Om0, "w0": -1.0}, None, []
    if fix_Om0 is None:
        names = ["Om0", "w0"] if model.upper() == "WCDM" else ["Om0"]
        best, last, ok = search(lambda p: trial(p, names), {"Om0": 0.3, "w0": -1.0}, names)
        if not ok:
            what = " and w" if len(names) == 2 else ""
            reason = (
                f"these supernovae cannot constrain Ωm{what}: the best value lies at a limit, so Ωm is held at "
                f"{hold_Om0:g}; χ²/dof still tests the error sizes"
            )
            best, last, names = {"Om0": hold_Om0, "w0": -1.0}, None, []
    if last is None:
        last = trial(best, [])
    err = dict(zip([*names, "dM"], last.errors, strict=True))
    order = ["Om0", "dM"] + ["w0"] * ("w0" in names)
    values = {**best, "dM": last.shift}
    return CosmoFit(
        model="flat wCDM" if "w0" in names else "flat LCDM" if names else "flat LCDM, Ωm fixed",
        params={k: float(values[k]) for k in order},
        errors={k: err.get(k, 0.0) for k in order},
        chi2=last.chi2,
        ndof=len(z) - len(names) - 1,
        success=True,
        residuals=mu - theory(best["Om0"], best["w0"]) - last.shift,
        fixed=[] if names else ["Om0"],
        reason=reason,
    )
