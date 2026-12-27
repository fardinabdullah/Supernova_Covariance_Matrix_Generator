"""Per-sample intrinsic-scatter fitting (sigma_int: fit).

Standard practice in frequentist SN analyses (Conley+2011, Betoule+2014,
Scolnic+2022): the intrinsic scatter of each sample is set so that the
Hubble residuals of that sample have chi^2 / N_dof = 1.  Union3 shows why it
matters - samples differ by a factor of three in scatter, and one global value
gave chi^2/dof = 2.2 instead of 1.0.

Algorithm (iterated until the values change by < 1e-3 mag):
  1. build the covariance with the current sigma_int values,
  2. fit the Hubble diagram (flat LCDM + offset) with the full covariance,
  3. for each sample s solve   sum_{i in s} r_i^2 / (v_i + sigma_s^2) = N_s - p_s
     where v_i is SN i's variance without intrinsic scatter and p_s is the
     sample's share of the fitted parameters; clip to the configured bounds.
Samples with fewer than ``min_per_sample`` SNe get the value of the full set.

When alpha and beta are fitted too, the pipeline repeats both fits in turn until
sigma_int stays the same: each needs the result of the other.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .config import Config
from .cosmo import fit_cosmology

if TYPE_CHECKING:  # pragma: no cover
    from .covariance import CovarianceResult


@dataclass
class ScatterFit:
    values: Dict[str, float]
    default: float
    iterations: int
    converged: bool
    at_bound: List[str] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        vals = ", ".join(
            f"{k} {v:.3f}" for k, v in sorted(self.values.items(), key=lambda kv: -self.counts.get(kv[0], 0))
        )
        s = f"fitted σ_int per sample ({self.iterations} iterations{'' if self.converged else ', not converged'}): {vals}"
        if self.at_bound:
            s += f". At the upper bound (often outliers): {', '.join(self.at_bound)}"
        return s


def wants_fit(cfg: Config) -> bool:
    if cfg.uncertainties.use_survey_error_model:
        return False  # the survey's COVADD column already is the scatter
    s = cfg.standardization.sigma_int
    return isinstance(s, str) and s.strip().lower() == "fit"


def _solve(res2: np.ndarray, var: np.ndarray, ndof: float, lo: float, hi: float) -> float:
    f = lambda s: float(np.sum(res2 / (var + s * s)) - ndof)
    if f(lo) <= 0:
        return lo
    if f(hi) >= 0:
        return hi
    return float(brentq(f, lo, hi, xtol=1e-5))


def fit_sigma_int(
    df: pd.DataFrame,
    cfg: Config,
    build: Callable[[Config], "CovarianceResult"],
    max_iter: int = 6,
    min_per_sample: int = 5,
    start: Optional[ScatterFit] = None,
) -> Tuple[Config, ScatterFit, "CovarianceResult"]:
    """Return (config with fitted per-sample sigma_int, fit summary, final covariance).

    ``build(cfg)`` must return a CovarianceResult for that configuration; ``start`` is an earlier
    fit whose values are used as the starting point (0.10 mag otherwise)."""
    std = cfg.standardization
    lo, hi = float(std.sigma_int_bounds[0]), float(std.sigma_int_bounds[1])
    groups = df["survey"].astype(str).to_numpy() if "survey" in df.columns else np.array(["all"] * len(df))
    names = list(pd.unique(groups))
    counts = {g: int(np.sum(groups == g)) for g in names}
    cur: Dict[str, float] = dict(start.values) if start else {g: 0.10 for g in names}
    default = start.default if start else 0.10
    work = copy.deepcopy(cfg)
    cov = None
    converged = False
    rounds = 0
    while rounds < max_iter:
        rounds += 1
        work.standardization.sigma_int = {"default": default, **cur}
        cov = build(work)
        t = cov.table
        z = t["z"].to_numpy(float)
        fix = cfg.fiducial.Om0 if (cov.n < 20 or z.max() < 0.3) else None
        zhel, fid = t["zhel"] if "zhel" in t.columns else None, cfg.fiducial
        fit = fit_cosmology(z, t["mu"], cov.cov, zhel, H0=fid.H0, fix_Om0=fix, hold_Om0=fid.Om0)
        r2 = np.asarray(fit.residuals, float) ** 2
        sig_now = np.array([work.standardization.sigma_int.get(g, default) for g in groups])
        var = np.clip(np.diag(cov.cov) - sig_now**2, 1e-12, None)
        npar = len(fit.params) - len(fit.fixed)
        new_default = _solve(r2, var, len(r2) - npar, lo, hi)
        new = {}
        for g in names:
            m = groups == g
            if counts[g] < min_per_sample:
                new[g] = new_default
            else:
                new[g] = _solve(r2[m], var[m], counts[g] - npar * counts[g] / len(r2), lo, hi)
        change = max(abs(new[g] - cur[g]) for g in names)
        cur, default = new, new_default
        if change < 1e-3:
            converged = True
            break
    work.standardization.sigma_int = {"default": default, **cur}
    cov = build(work)
    at_bound = [g for g in names if cur[g] >= hi - 1e-6 and counts[g] >= min_per_sample]
    return work, ScatterFit(cur, default, rounds, converged, at_bound, counts), cov
