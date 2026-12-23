"""Fit of the cosmological and standardisation parameters with the covariance matrix.

The distances and the model are compared with

    chi2 = r^T C^-1 r  (+ prior on M),     r = mu_obs - mu_model

* mu_obs  = mB - M + alpha x1 - beta c + delta  (levels A and B; C = C(alpha, beta), recomputed
            from the six (mB, x1, c) blocks for every trial alpha, beta), or the given distances
            shifted by the trial M (level C; C fixed).
* mu_model = 5 log10(d_L(z; H0, Omega_m, w) / 10 pc) for Hubble-flow supernovae and the
            independent distance (e.g. Cepheids) for calibrator supernovae.

Supernovae alone constrain only M + 5 log10(H0).  H0 is measured when calibrators are present
(their distances fix M) or when a prior on M is given; otherwise M is quoted for H0 = 70.

M and 5 log10(H0/70) enter linearly and are solved exactly for each trial of the other
parameters (generalised least squares); Omega_m, w, alpha and beta are found with the
Nelder-Mead simplex.  Errors come from the curvature (Hessian) of chi2 at the minimum, so they
include the correlations between all parameters.  As in JLA-style analyses the ln det C term is
not added to chi2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import optimize
from scipy.linalg import cho_factor, cho_solve

from .cosmo import distance_modulus
from .etacov import EtaCovariance, calibrator_columns

LN10 = np.log(10.0)
LABELS = {"H0": "H0 [km/s/Mpc]", "Om0": "Ωm", "w0": "w", "alpha": "α", "beta": "β", "M": "M"}


@dataclass
class ParameterFitResult:
    model: str
    params: Dict[str, float]
    errors: Dict[str, float]
    chi2: float
    ndof: int
    n_sn: int
    n_calibrators: int = 0
    h0_method: str = "none"                 # calibrators | M prior | none
    fixed: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    correlation: Optional[np.ndarray] = field(default=None, repr=False)
    corr_names: List[str] = field(default_factory=list)
    residuals: Optional[np.ndarray] = field(default=None, repr=False)
    used: Optional[np.ndarray] = field(default=None, repr=False)   # mask of the SNe used
    success: bool = True

    @property
    def chi2_red(self) -> float:
        return self.chi2 / max(self.ndof, 1)

    def summary(self) -> str:
        parts = []
        for k in ("H0", "Om0", "w0", "alpha", "beta", "M"):
            if k in self.params:
                v = self.params[k]
                parts.append(f"{k} = {v:.4g} (fixed)" if k in self.fixed else
                             f"{k} = {v:.4g} ± {self.errors.get(k, float('nan')):.2g}")
        h = "" if self.h0_method != "none" else " [H0 not measured: M given for H0 = 70]"
        return (f"{self.model}: " + ", ".join(parts) + h +
                f"; chi2/dof = {self.chi2:.1f}/{self.ndof} = {self.chi2_red:.3f}; {self.n_sn} SNe"
                + (f" ({self.n_calibrators} calibrators)" if self.n_calibrators else ""))

    def table(self):
        import pandas as pd
        rows = [(LABELS.get(k, k), v, (0.0 if k in self.fixed else self.errors.get(k, np.nan)),
                 "fixed" if k in self.fixed else "fitted") for k, v in self.params.items()]
        return pd.DataFrame(rows, columns=["parameter", "value", "error", "status"])

    def to_dict(self) -> dict:
        return {"model": self.model, "params": self.params, "errors": self.errors, "fixed": self.fixed,
                "chi2": self.chi2, "ndof": self.ndof, "chi2_red": self.chi2_red, "n_sn": self.n_sn,
                "n_calibrators": self.n_calibrators, "h0_method": self.h0_method, "notes": self.notes,
                "correlation": {"names": self.corr_names,
                                "matrix": None if self.correlation is None else self.correlation.tolist()}}


def _fast_combiner(blocks):
    """C(alpha, beta) = V0 + a^2 Va + b^2 Vb + 2a V0a - 2b V0b - 2ab Vab, without temporary N x N arrays.

    Blocks that are zero are skipped and diagonal ones (light-curve errors only) are kept as vectors, so a
    trial costs about one copy of V0 plus one in-place pass per full block."""
    from scipy.linalg.blas import daxpy
    n = next(iter(blocks.values())).shape[0]
    V0 = np.ascontiguousarray(blocks.get("v0", np.zeros((n, n))), float)
    terms = []
    for k in ("va", "vb", "v0a", "v0b", "vab"):
        B = blocks.get(k)
        if B is None or not np.any(B):
            continue
        d = np.diag(B)
        if np.count_nonzero(B) <= n and np.array_equal(B, np.diag(d)):
            terms.append((k, d.copy(), True))
        else:
            terms.append((k, np.ascontiguousarray(B, float).reshape(-1), False))
    coef = {"va": lambda a, b: a * a, "vb": lambda a, b: b * b, "v0a": lambda a, b: 2 * a,
            "v0b": lambda a, b: -2 * b, "vab": lambda a, b: -2 * a * b}
    diag_idx = np.arange(n)

    def combine(a, b):
        flat = V0.copy().reshape(-1)
        for k, B, is_diag in terms:
            if not is_diag:
                flat = daxpy(B, flat, a=coef[k](a, b))      # in place: flat += s * B
        out = flat.reshape(n, n)
        for k, B, is_diag in terms:
            if is_diag:
                out[diag_idx, diag_idx] += coef[k](a, b) * B
        return out
    return combine


def _num_hessian(f, x, steps):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n); ej = np.zeros(n)
            ei[i] = steps[i]; ej[j] = steps[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * steps[i] * steps[j])
    return H


def redshift_terms(cov) -> np.ndarray:
    """The part of a built covariance that comes from the redshifts: peculiar velocities, redshift errors
    and coherent redshift shifts.  It is the error of the distance *predicted* from z, so it does not apply
    to calibrators, which are compared with their independent distance."""
    comps, n = cov.stat_components, cov.n
    R = np.zeros((n, n))
    for k in ("peculiar_velocity", "redshift_error"):
        if k in comps:
            R += comps[k]
    for s in cov.systematics:
        if s.applied and s.matrix is not None and s.type == "redshift":
            R += s.matrix
    if "duplicates" in comps and ("intrinsic" in comps or "survey_scatter" in comps):
        # duplicates share intrinsic + lensing + velocity errors; the rest after the first two is velocity
        D = comps["duplicates"]
        sig = [np.sqrt(np.diag(comps[k])) for k in ("intrinsic", "survey_scatter", "lensing") if k in comps]
        R += np.where(D != 0, np.clip(D - sum(np.outer(s, s) for s in sig), 0, None), 0.0)
    return R


def _calibrator_correction(table, calib, cmu, redshift_cov, total_supplied, notes):
    """N x N matrix to add to C for the calibrators: minus the redshift terms, plus the error of the
    independent distances (shared by SNe in the same host, recognised by an identical distance)."""
    n = len(calib)
    dC = np.zeros((n, n))
    if not calib.any():
        return None
    if total_supplied:
        notes.append("the supplied total matrix is used unchanged for the calibrators (it must include the "
                     "errors of their independent distances)")
        return None
    if redshift_cov is not None:
        either = calib[:, None] | calib[None, :]
        dC -= np.where(either, redshift_cov, 0.0)
        notes.append("calibrators: velocity and redshift errors left out (they are compared with their "
                     "independent distance, not with their redshift)")
    err = np.zeros(n)
    if "calibrator_mu_err" in table.columns:
        e = np.asarray(table["calibrator_mu_err"], dtype=float)
        ok = calib & np.isfinite(e) & (e > 0)
        err[ok] = e[ok]
    if (calib & (err == 0)).any():
        notes.append(f"{int((calib & (err == 0)).sum())} calibrator(s) have no error on their independent distance "
                     "(column CEPH_DIST_ERR): the error of H0 is too small by that part")
    i = np.where(calib)[0]
    same = cmu[i][:, None] == cmu[i][None, :]
    dC[np.ix_(i, i)] += np.where(same, np.outer(err[i], err[i]), 0.0)
    return dC


def fit_parameters(table, cov: np.ndarray, fcfg, std, fiducial, eta: Optional[EtaCovariance] = None,
                   model: Optional[str] = None, redshift_cov: Optional[np.ndarray] = None,
                   total_supplied: bool = False) -> ParameterFitResult:
    """Fit H0, Omega_m (w) and, with ``eta``, alpha and beta.

    table : the Hubble-diagram table (z, zhel, mu, and calibrator columns if any)
    cov   : the distance covariance (used when alpha and beta are not fitted)
    redshift_cov : its redshift part (:func:`redshift_terms`), taken off for the calibrators
    total_supplied : ``cov`` is a published total matrix: calibrators are left as they are
    fcfg  : :class:`sncov.config.ParameterFit`;  std, fiducial : standardisation and fiducial settings
    """
    model = (model or fcfg.model).upper()
    wcdm = model == "WCDM"
    z = table["z"].to_numpy(float)
    zhel = table["zhel"].to_numpy(float) if "zhel" in table.columns else None
    notes: List[str] = []

    # ---------------------------------------------------------------- which SNe
    calib, cmu = calibrator_columns(table)
    want_cal = fcfg.H0 in ("auto", "calibrators")
    if calib is None or not want_cal:
        if fcfg.H0 == "calibrators":
            notes.append("H0 from calibrators requested, but the data have no calibrator distances "
                         "(columns IS_CALIBRATOR and CEPH_DIST)")
        calib = np.zeros(len(z), bool)
        cmu = np.full(len(z), np.nan)
    used = calib | (z > fcfg.z_min)
    n_cal = int(calib.sum())
    if (~used).any():
        notes.append(f"{int((~used).sum())} SN(e) below z = {fcfg.z_min} left out (not calibrators)")
    dC = _calibrator_correction(table, calib, cmu, redshift_cov, total_supplied, notes)
    idx = np.where(used)[0]
    z_u, zh_u = z[idx], (zhel[idx] if zhel is not None else None)
    cal_u = calib[idx]
    n = idx.size

    # ---------------------------------------------------------------- H0 method
    prior = None
    if n_cal >= 1:
        method = "calibrators"
        if fcfg.M_prior:
            notes.append("calibrators present: the M prior is not used")
    elif fcfg.H0 in ("auto", "M_prior") and fcfg.M_prior:
        method, prior = "M prior", (float(fcfg.M_prior[0]), float(fcfg.M_prior[1]))
    else:
        method = "none"
        if fcfg.H0 == "M_prior":
            notes.append("H0 from an M prior requested, but no M_prior was given")
    has_b = method != "none"

    # ---------------------------------------------------------------- free parameters
    fit_ab = eta is not None and (fcfg.fit_alpha_beta is True or fcfg.fit_alpha_beta == "auto")
    fixed: List[str] = []
    zmax = float(z_u[~cal_u].max()) if (~cal_u).any() else 0.0
    small = n < fcfg.min_sn
    nl = ["Om0"] + (["w0"] if wcdm else []) + (["alpha", "beta"] if fit_ab else [])
    start = {"Om0": fiducial.Om0, "w0": -1.0, "alpha": std.alpha, "beta": std.beta}
    if small or zmax < 0.3:
        for k in ("Om0", "w0"):
            if k in nl:
                nl.remove(k); fixed.append(k)
        notes.append((f"only {n} SNe" if small else f"maximum redshift {zmax:.2f} < 0.3")
                     + ": Ωm" + (" and w" if wcdm else "") + " held at the fiducial values")
    if small and fit_ab:
        nl = [k for k in nl if k not in ("alpha", "beta")]
        fixed += ["alpha", "beta"]
        notes.append(f"only {n} SNe: α and β held at the configured values")
    if not fit_ab and eta is None:
        notes.append("α and β are not fitted (distances were given, level C)" if "mb" not in table.columns
                     else "α and β are not fitted")
    elif not fit_ab:
        fixed += ["alpha", "beta"]

    # ---------------------------------------------------------------- pieces of chi2
    if eta is not None:
        mb, x1, c = (eta.table[k].to_numpy(float)[idx] for k in ("mb", "x1", "c"))
        off = eta.table["mu_offset"].to_numpy(float)[idx]
        sub = {k: v[np.ix_(idx, idx)] for k, v in eta.blocks.items()}
        if dC is not None:
            sub["v0"] = sub["v0"] + dC[np.ix_(idx, idx)]
        cov_of = _fast_combiner(sub)
        base_of = lambda a, b: mb - std.M + a * x1 - b * c + off
    else:
        # given distances; with m_b_corr (Pantheon+) the trial M is applied to it directly
        mu = (table["mb_corr"].to_numpy(float) - std.M if "mb_corr" in table.columns
              else table["mu"].to_numpy(float))[idx]
        Cf = (cov if dC is None else cov + dC)[np.ix_(idx, idx)]
        cov_of = lambda a, b: Cf
        base_of = lambda a, b: mu
    cache = {}

    def chol(a, b):
        key = (round(a, 12), round(b, 12)) if eta is not None else 0
        if key not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[key] = cho_factor(cov_of(a, b), lower=True, check_finite=False)
        return cache[key]

    def unpack(p):
        d = dict(start)
        d.update(zip(nl, p))
        return d

    hflow = (~cal_u).astype(float)
    # r = (base - m) - (theory_70 - b h)  =  y - X u,  u = (m, b):  m = M - M_ref,  b = 5 log10(H0/70),
    # h = 1 for Hubble-flow SNe (H0 enters their model) and 0 for calibrators
    X = np.column_stack([np.ones(n)] + ([-hflow] if has_b else []))

    def residual_base(d):
        th = distance_modulus(z_u, zh_u, 70.0, d["Om0"], d["w0"] if wcdm else -1.0)
        th = np.where(cal_u, cmu[idx], th)
        return base_of(d["alpha"], d["beta"]) - th

    def solve_linear(d):
        cf = chol(d["alpha"], d["beta"])
        y = residual_base(d)
        CiX = cho_solve(cf, X, check_finite=False)
        A = X.T @ CiX
        rhs = CiX.T @ y
        if prior is not None:
            A = A.copy(); A[0, 0] += 1 / prior[1] ** 2
            rhs = rhs.copy(); rhs[0] += (prior[0] - std.M) / prior[1] ** 2
        u = np.linalg.solve(A, rhs)
        return u, y, cf

    def chi2_full(d, u):
        y = residual_base(d)
        r = y - X @ u
        val = float(r @ cho_solve(chol(d["alpha"], d["beta"]), r, check_finite=False))
        if prior is not None:
            val += ((std.M + u[0] - prior[0]) / prior[1]) ** 2
        return val, r

    bounds = {"Om0": (0.01, 0.99), "w0": (-3.0, 0.5), "alpha": (-1.0, 1.0), "beta": (0.0, 10.0)}

    def profile(p):
        d = unpack(p)
        if any(not (bounds[k][0] < d[k] < bounds[k][1]) for k in nl):
            return 1e30
        try:
            u, _, _ = solve_linear(d)
            return chi2_full(d, u)[0]
        except (np.linalg.LinAlgError, ValueError):
            return 1e30

    success, msg = True, ""
    if nl:
        x0 = np.array([start[k] for k in nl])
        opts = {"xatol": 1e-6, "fatol": 1e-5, "maxiter": 4000, "adaptive": True}
        res = optimize.minimize(profile, x0, method="Nelder-Mead", options=opts)
        # restart from a small simplex around the minimum: guards against a collapsed simplex, cheaply
        small = {"Om0": 5e-3, "w0": 2e-2, "alpha": 2e-3, "beta": 3e-2}
        simplex = np.vstack([res.x] + [res.x + np.eye(len(nl))[i] * small[k] for i, k in enumerate(nl)])
        res = optimize.minimize(profile, res.x, method="Nelder-Mead", options={**opts, "initial_simplex": simplex})
        success, msg, pbest = bool(res.success), str(res.message), res.x
    else:
        pbest = np.array([])
    d = unpack(pbest)
    u, _, _ = solve_linear(d)
    chi2, r = chi2_full(d, u)

    # ---------------------------------------------------------------- errors from the Hessian
    lin = ["M"] + (["b"] if has_b else [])
    names = nl + lin
    xbest = np.concatenate([pbest, u])
    step = {"Om0": 2e-3, "w0": 5e-3, "alpha": 5e-4, "beta": 5e-3, "M": 2e-3, "b": 2e-3}

    def f_all(x):
        dd = unpack(x[:len(nl)])
        if any(not (bounds[k][0] < dd[k] < bounds[k][1]) for k in nl):
            return 1e30
        return chi2_full(dd, x[len(nl):])[0]

    try:
        H = _num_hessian(f_all, xbest, [step[k] for k in names]) / 2.0
        P = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        P = np.full((len(names), len(names)), np.nan)
    # report M and H0 instead of the internal offsets
    J = np.eye(len(names))
    vals = dict(zip(names, xbest))
    out_names = list(names)
    params = {k: float(d[k]) for k in nl}
    params["M"] = float(std.M + vals["M"])
    if has_b:
        H0 = 70.0 * 10 ** (vals["b"] / 5.0)
        J[-1, -1] = H0 * LN10 / 5.0
        out_names[-1] = "H0"
        params = {"H0": float(H0), **params}
    Pj = J @ P @ J.T
    err = np.sqrt(np.clip(np.diag(Pj), 0, None))
    errors = {k: float(e) for k, e in zip(out_names, err)}
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = Pj / np.outer(err, err)
    for k in fixed:
        params[k] = float(start[k])
    if not has_b:
        params["H0"] = 70.0
        fixed.append("H0")
    order = [k for k in ("H0", "Om0", "w0", "alpha", "beta", "M") if k in params]
    params = {k: params[k] for k in order}
    ndof = n + (1 if prior is not None else 0) - len(names)
    label = ("flat wCDM" if wcdm else "flat ΛCDM")
    resid = np.full(len(z), np.nan)
    resid[idx] = r
    return ParameterFitResult(label, params, errors, chi2, ndof, n, n_cal, method, fixed, notes,
                              corr, out_names, resid, used, success)
