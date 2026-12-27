"""The smallest chi2, found with exact derivatives.

Both fits of the tool (alpha and beta; the consistency check) minimise chi2 = r^T C^-1 r, where r is the difference
between the measured and the expected distances.  With s = C^-1 r and h_p = dr/dp - (dC/dp) s the derivatives are

    dchi2/dp      = 2 s^T dr/dp - s^T (dC/dp) s
    d2chi2/dp dq  = 2 h_p^T C^-1 h_q - s^T (d2C/dp dq) s + 2 s^T d2r/dp dq

so the trust-region Newton method needs only about five trials.  That matters: a trial may include the Cholesky
factorisation of the full matrix.  One parameter, the common shift of all distances (M), enters r linearly; it is
solved exactly in every trial.  The covariance of the parameters is 2 (d2chi2)^-1 at the minimum, shift included.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize

#: values outside these limits are never tried
LIMITS = {"alpha": (-1.0, 1.0), "beta": (0.0, 10.0), "Om0": (0.01, 0.99), "w0": (-3.0, 0.5)}
#: about one error bar each: the search works in these units
UNIT = {"alpha": 0.01, "beta": 0.1, "Om0": 0.03, "w0": 0.1}
#: steps for the derivatives of the expected distances, which are smooth and cheap to calculate
STEP = {"Om0": 1e-3, "w0": 3e-3}


@dataclass
class Trial:
    """chi2 with its derivatives for the free parameters; the last one is always the common shift."""

    chi2: float
    shift: float
    first: np.ndarray
    second: np.ndarray

    @property
    def without_shift(self) -> np.ndarray:
        """Second derivatives when the shift always follows to its best value (Schur complement)."""
        H = self.second
        return H[:-1, :-1] - np.outer(H[:-1, -1], H[-1, :-1]) / H[-1, -1]

    @property
    def covariance(self) -> np.ndarray:
        """Covariance matrix of the parameters, the shift last; NaN when chi2 has no minimum here."""
        try:
            np.linalg.cholesky(self.second)
            return 2.0 * np.linalg.inv(self.second)
        except np.linalg.LinAlgError:
            return np.full_like(self.second, np.nan)

    @property
    def errors(self) -> List[float]:
        return np.sqrt(np.diag(self.covariance)).tolist()


def expected_distances(theory: Callable[..., np.ndarray], p: Dict[str, float], names: List[str]):
    """Expected distances with their first and second derivatives for ``names`` (central differences)."""
    moved = lambda **d: theory(**{k: v + d.get(k, 0.0) for k, v in p.items()})
    mid, first, second = moved(), {}, {}
    for i, k in enumerate(names):
        up, down = moved(**{k: STEP[k]}), moved(**{k: -STEP[k]})
        first[k] = (up - down) / (2 * STEP[k])
        second[k, k] = (up - 2 * mid + down) / STEP[k] ** 2
        for j in names[:i]:
            corner = lambda a, b, j=j, k=k: moved(**{j: a * STEP[j], k: b * STEP[k]})
            second[j, k] = (corner(1, 1) - corner(1, -1) - corner(-1, 1) + corner(-1, -1)) / (4 * STEP[j] * STEP[k])
    return mid, first, second


def make_trial(y, solve, dr, dCs=None, rest=None) -> Trial:
    """One trial from the distance differences ``y`` (before the shift) and ``solve(v) = C^-1 v``.

    dr : dr/dp for each free parameter;  dCs(s) : (dC/dp) s for the parameters the matrix depends on;
    rest(s) : the terms with second derivatives of C and r for pairs of parameters (all optional)"""
    one = np.ones(len(y))
    w = solve(one)
    shift = float(w @ y / w.sum())
    r = y - shift
    s = solve(r)
    dr = {**dr, "shift": -one}
    dCs = dCs(s) if dCs else {}
    free = list(dr)
    h = np.column_stack([dr[k] - dCs.get(k, 0.0) for k in free])
    second = 2.0 * h.T @ solve(h)
    for (i, j), v in (rest(s) if rest else {}).items():
        i, j = free.index(i), free.index(j)
        second[i, j] += v
        second[j, i] = second[i, j]
    first = np.array([s @ (2.0 * dr[k] - dCs.get(k, 0.0)) for k in free])
    return Trial(float(r @ s), shift, first, second)


def search(
    trial: Callable[[Dict[str, float]], Trial], start: Dict[str, float], names: List[str]
) -> Tuple[Dict[str, float], Optional[Trial], bool]:
    """Move ``names`` from ``start`` to the smallest chi2; the other values of ``start`` stay as they are.

    Returns the parameters, the last trial and True when it is a minimum inside the limits: the remaining
    distance, from the derivatives, is less than 0.001 of the error."""
    x0, unit, seen = np.array([start[k] for k in names]), np.array([UNIT[k] for k in names]), {}

    def params(u) -> Dict[str, float]:
        return {**start, **dict(zip(names, (x0 + unit * u).tolist(), strict=True))}

    def at(u) -> Optional[Trial]:
        key = tuple(u)
        if key not in seen:
            p = params(u)
            try:
                inside = all(LIMITS[k][0] < p[k] < LIMITS[k][1] for k in names)
                seen[key] = trial(p) if inside else None
            except np.linalg.LinAlgError:  # no valid matrix there
                seen[key] = None
        return seen[key]

    def value(u):
        t = at(u)
        return (1e30, np.zeros(len(u))) if t is None else (t.chi2, t.first[:-1] * unit)

    def curvature(u):
        t = at(u)
        return np.eye(len(u)) if t is None else t.without_shift * np.outer(unit, unit)

    options = {"gtol": 1e-4, "maxiter": 40, "initial_trust_radius": 2.0}
    res = optimize.minimize(
        value, np.zeros(len(names)), jac=True, hess=curvature, method="trust-exact", options=options
    )
    best = at(res.x)
    if best is None or not np.isfinite(best.errors).all():
        return params(res.x), best, False
    g = best.first[:-1]
    left = float(np.sqrt(g @ np.linalg.solve(best.without_shift, g) / 2.0))
    return params(res.x), best, left < 1e-3
