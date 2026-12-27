"""Systematic-uncertainty covariance.

Every systematic k is described by how a 1-sigma change of some input shifts
each supernova's distance modulus, Delta mu_k (an N-vector).  Its covariance
contribution is the outer product

    C_sys,k = s_k^2 * Delta mu_k Delta mu_k^T

(Conley+2011, Betoule+2014, Brout+2022).  Independent sub-sources (e.g. the
zero point of each survey) contribute one vector each and are summed.

Supported ``type`` values
-------------------------
calibration  per-survey photometric zero-point offset (sigma [mag])
redshift     coherent redshift offset (sigma in z)
mwebv        Milky Way extinction scale error (fraction of E(B-V))
biascor      scale error of the selection-bias correction (fraction)
parameter    shift of a standardisation parameter (alpha, beta, gamma, mass_step, M)
column       per-SN shifts supplied in the data (delta column or shifted-mu column)
matrix       external N x N matrix file (in input row order) added as-is
eta_derivatives  per-SN 1-sigma shifts of (mB, x1, c), array (N, 3, K) in an .npz
             (Union3 d_mBx1c_dcalib, JLA-style calibration derivatives)
alpha_beta_blocks  six N x N blocks of the (mB, x1, c) covariance as published by JLA
             (files: {v0, va, vb, v0a, v0b, vab}), combined for the current alpha, beta
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .cosmo import dmu_dz
from .schema import DataLevel
from .standardize import compute_mu, host_correction

AB_KEYS = ("v0", "va", "vb", "v0a", "v0b", "vab")


def combine_ab(blocks: Dict[str, np.ndarray], alpha: float, beta: float) -> np.ndarray:
    """C_mu = V0 + a^2 Va + b^2 Vb + 2a V0a - 2b V0b - 2ab Vab   (Betoule+2014, JLA)."""
    g = lambda k: blocks.get(k, 0.0)
    return (
        g("v0")
        + alpha**2 * g("va")
        + beta**2 * g("vb")
        + 2 * alpha * g("v0a")
        - 2 * beta * g("v0b")
        - 2 * alpha * beta * g("vab")
    )


@dataclass
class SystematicResult:
    name: str
    type: str
    matrix: Optional[np.ndarray]
    vectors: List[np.ndarray] = field(default_factory=list)
    applied: bool = True
    note: str = ""
    doc: str = ""
    # the same shifts in (mB, x1, c), one (N, 3) array per vector, for systematics that act on the
    # light-curve parameters; None for shifts of mu itself.  Used to rebuild C for other alpha, beta.
    eta_vectors: Optional[List[np.ndarray]] = None
    alpha_beta_shift: bool = False  # a shift of alpha or beta: replaced by fitting them
    # JLA-style blocks {v0, va, vb, v0a, v0b, vab}: C = V0 + a^2 Va + b^2 Vb + 2a V0a - 2b V0b - 2ab Vab
    ab_blocks: Optional[Dict[str, np.ndarray]] = None

    @property
    def rms_mag(self) -> float:
        """RMS over SNe of the diagonal contribution sqrt(C_kk) [mag]."""
        if self.matrix is None:
            return 0.0
        return float(np.sqrt(np.mean(np.diag(self.matrix))))


def _skip(spec, why) -> SystematicResult:
    return SystematicResult(
        spec.get("name", spec.get("type", "?")),
        spec.get("type", "?"),
        None,
        applied=False,
        note=why,
        doc=spec.get("doc", ""),
    )


def _from_vectors(
    spec, vecs: List[np.ndarray], note: str = "", eta: Optional[List[np.ndarray]] = None
) -> SystematicResult:
    scale = float(spec.get("scale", 1.0))
    n = vecs[0].size
    M = np.zeros((n, n))
    for v in vecs:
        v = np.nan_to_num(np.asarray(v, float))
        M += np.outer(v, v)
    M *= scale**2
    eta = [scale * np.nan_to_num(np.asarray(e, float)) for e in eta] if eta is not None else None
    return SystematicResult(
        spec.get("name", spec["type"]), spec["type"], M, vecs, note=note, doc=spec.get("doc", ""), eta_vectors=eta
    )


def evaluate(
    spec: Dict[str, Any], df: pd.DataFrame, level: DataLevel, cfg: Config, orig_index: Optional[np.ndarray] = None
) -> SystematicResult:
    """Evaluate one systematic definition on the final (post-cut) table."""
    if not spec.get("enabled", True):
        return _skip(spec, "disabled in config")
    t = spec.get("type")
    std = cfg.standardization
    n = len(df)
    z = df["z"].to_numpy(float)

    if t == "calibration":
        sig_default = float(spec.get("sigma", 0.01))
        per = spec.get("surveys") or {}
        dmb, dc = float(spec.get("dmb_dzp", 1.0)), float(spec.get("dc_dzp", 0.0))
        k = dmb - std.beta * dc
        etaof = lambda v: np.column_stack([dmb * v, np.zeros(n), dc * v])  # shift of (mB, x1, c)
        if spec.get("per_survey", True) and "survey" in df.columns:
            surv = df["survey"].astype(str).to_numpy()
            vecs, etas = [], []
            for s in pd.unique(surv):
                sig = float(per.get(str(s), sig_default))
                vecs.append(sig * k * (surv == s).astype(float))
                etas.append(etaof(sig * (surv == s).astype(float)))
            return _from_vectors(spec, vecs, f"{len(vecs)} survey(s): " + ", ".join(map(str, pd.unique(surv))), etas)
        note = "no survey column: one common zero point for all SNe" if spec.get("per_survey", True) else ""
        return _from_vectors(spec, [sig_default * k * np.ones(n)], note, [etaof(sig_default * np.ones(n))])

    if t == "redshift":
        sig = float(spec.get("sigma", 4e-5))
        d = dmu_dz(z, cfg.fiducial.H0, cfg.fiducial.Om0)
        return _from_vectors(spec, [d * sig])

    if t == "mwebv":
        if "mwebv" not in df.columns:
            return _skip(spec, "no MWEBV column")
        frac = float(spec.get("fraction", 0.05))
        RB = float(spec.get("R_B", 4.1))
        ebv = df["mwebv"].to_numpy(float)
        # under-corrected extinction: mB fainter by R_B dE, colour redder by dE
        d = frac * np.nan_to_num(ebv)
        if "dmu_debv" in df.columns:  # direct method: shift of mu found by refitting each light curve
            return _from_vectors(spec, [d * df["dmu_debv"].to_numpy(float)], "from refitted light curves")
        return _from_vectors(spec, [d * (RB - std.beta)], eta=[np.column_stack([RB * d, np.zeros(n), d])])

    if t == "biascor":
        if "biascor" not in df.columns or not std.use_biascor:
            return _skip(spec, "no bias-correction column")
        frac = float(spec.get("fraction", 0.1))
        return _from_vectors(spec, [frac * df["biascor"].to_numpy(float)])

    if t == "parameter":
        par = spec.get("parameter")
        sig = float(spec.get("sigma", 0.0))
        if par in ("alpha", "beta") and level is not DataLevel.SALT:
            return _skip(spec, f"'{par}' shift needs SALT parameters (level B)")
        if par in ("gamma", "mass_step"):
            if "host_logmass" not in df.columns:
                return _skip(spec, "no host-mass column")
            g0 = std.gamma
            g1 = g0 + sig if par == "gamma" else g0
            s1 = std.mass_step + sig if par == "mass_step" else std.mass_step
            if par == "mass_step" and g0 == 0:
                return _skip(spec, "gamma = 0, mass-step location has no effect")
            lm = df["host_logmass"]
            v = host_correction(lm, g1, s1, std.mass_tau) - host_correction(lm, g0, std.mass_step, std.mass_tau)
            return _from_vectors(spec, [v])
        if par == "M" and level is not DataLevel.SALT:
            return _from_vectors(spec, [-sig * np.ones(n)])
        if par in ("alpha", "beta", "M"):
            v = compute_mu(df, std, **{par: getattr(std, par) + sig}) - compute_mu(df, std)
            r = _from_vectors(spec, [v])
            r.alpha_beta_shift = par in ("alpha", "beta")
            return r
        return _skip(spec, f"unknown parameter '{par}'")

    if t == "column":
        col = spec.get("column")
        shifted = spec.get("shifted_mu_column")
        if col and col in df.columns:
            return _from_vectors(spec, [df[col].to_numpy(float)])
        if shifted and shifted in df.columns:
            return _from_vectors(spec, [df[shifted].to_numpy(float) - df["mu"].to_numpy(float)])
        return _skip(spec, f"column '{col or shifted}' not found")

    if t == "eta_derivatives":
        # Per-SN 1-sigma shifts of eta = (mB, x1, c) for K systematics, array (N, 3, K)
        # (Union3/UNITY 'd_mBx1c_dcalib', or any pipeline's calibration derivatives).
        # Delta mu_k = d mB_k + alpha d x1_k - beta d c_k ;  C = sum_k Delta mu_k Delta mu_k^T
        if level is not DataLevel.SALT:
            return _skip(spec, "derivatives of (mB, x1, c) need SALT parameters (level B)")
        path = spec.get("file")
        if not path:
            return _skip(spec, "no 'file' given")
        with np.load(path, allow_pickle=False) as z:
            key = (
                spec.get("key")
                or next((k for k in ("d_eta", "d_mBx1c", "d_mBx1c_dcalib") if k in z), None)
                or next(k for k in z.keys() if z[k].ndim == 3)
            )
            D = np.asarray(z[key], float)
            names_k = [str(x) for x in z["names"]] if "names" in z else []
        if D.ndim != 3 or D.shape[1] != 3:
            return _skip(spec, f"array '{key}' has shape {D.shape}, expected (N, 3, K)")
        if orig_index is not None and D.shape[0] != n:
            if D.shape[0] <= int(np.max(orig_index)):
                return _skip(spec, f"derivatives cover {D.shape[0]} SNe but the input has more rows")
            D = D[orig_index]
        if D.shape[0] != n:
            return _skip(spec, f"derivatives cover {D.shape[0]} SNe, data has {n}")
        Mk = D[:, 0, :] + std.alpha * D[:, 1, :] - std.beta * D[:, 2, :]  # (N, K): Delta mu per systematic
        keep = np.any(Mk != 0, axis=0)
        Mk = Mk[:, keep]
        scale = float(spec.get("scale", 1.0))
        M = (scale**2) * (Mk @ Mk.T)
        Dk = D[:, :, keep]
        return SystematicResult(
            spec.get("name", "eta_derivatives"),
            t,
            M,
            [Mk[:, j] for j in range(Mk.shape[1])],
            eta_vectors=[scale * Dk[:, :, j] for j in range(Dk.shape[2])],
            note=f"{Mk.shape[1]} systematics from {Path(path).name}"
            + (f" (e.g. {', '.join(np.array(names_k)[keep][:4])} ...)" if names_k else ""),
            doc=spec.get("doc", ""),
        )

    if t == "alpha_beta_blocks":
        from .readers import LoadedMatrix, load

        if level is not DataLevel.SALT:
            return _skip(spec, "alpha/beta blocks need SALT parameters (level B)")
        fl = spec.get("files") or {}
        blocks = {}
        for k in AB_KEYS:
            if k not in fl:
                continue
            mats = [m for m in load(fl[k]) if isinstance(m, LoadedMatrix)]
            if not mats:
                return _skip(spec, f"no matrix found in '{fl[k]}'")
            M = mats[0].matrix
            if orig_index is not None and M.shape[0] != n:
                if M.shape[0] <= int(np.max(orig_index)):
                    return _skip(spec, f"{k} is {M.shape[0]}x{M.shape[0]} but the input has more rows")
                M = M[np.ix_(orig_index, orig_index)]
            if M.shape != (n, n):
                return _skip(spec, f"{k} shape {M.shape} does not match N={n}")
            blocks[k] = M * float(spec.get("scale", 1.0)) ** 2
        if not blocks:
            return _skip(spec, "no files given (keys v0, va, vb, v0a, v0b, vab)")
        return SystematicResult(
            spec.get("name", "alpha_beta_blocks"),
            t,
            combine_ab(blocks, std.alpha, std.beta),
            [],
            note=f"blocks {', '.join(blocks)}",
            doc=spec.get("doc", ""),
            ab_blocks=blocks,
        )

    if t == "matrix":
        from .readers import LoadedMatrix, load

        path = spec.get("file")
        mats = [m for m in load(path) if isinstance(m, LoadedMatrix)] if path else []
        if not mats:
            return _skip(spec, f"no matrix found in '{path}'")
        M = mats[0].matrix
        if orig_index is not None and M.shape[0] != n:
            if M.shape[0] <= int(np.max(orig_index)):
                return _skip(spec, f"matrix is {M.shape[0]}x{M.shape[0]} but input has more rows")
            M = M[np.ix_(orig_index, orig_index)]
        if M.shape != (n, n):
            return _skip(spec, f"matrix shape {M.shape} does not match N={n}")
        M = M * float(spec.get("scale", 1.0)) ** 2
        return SystematicResult(spec.get("name", "matrix"), "matrix", M, [], note=str(path), doc=spec.get("doc", ""))

    return _skip(spec, f"unknown systematic type '{t}'")


def published_errors(cfg: Config) -> List[Dict[str, Any]]:
    """``alpha_err`` and ``beta_err`` of the settings, written as systematics.

    An error of a published alpha or beta moves every supernova together (by x1_i sigma_alpha and
    -c_i sigma_beta), so it belongs to the shared part of the matrix."""
    std = cfg.standardization
    return [
        {
            "name": f"{par}_error",
            "type": "parameter",
            "parameter": par,
            "sigma": getattr(std, f"{par}_err"),
            "doc": f"Error of the published {par}, shared by all supernovae",
        }
        for par in ("alpha", "beta")
        if getattr(std, f"{par}_err") > 0
    ]


def evaluate_all(
    df: pd.DataFrame,
    level: DataLevel,
    cfg: Config,
    orig_index: Optional[np.ndarray] = None,
    alpha_beta_fitted: bool = False,
) -> List[SystematicResult]:
    """Evaluate every systematic of the configuration.

    ``alpha_beta_fitted`` says that alpha and beta were fitted to these same supernovae.  Their error is then
    not added: the fit error is made of the same measurement errors that are already in the matrix, so adding
    it would count them twice (docs/METHOD.md, section 8.2; tests/test_monte_carlo.py)."""
    out = []
    for spec in list(cfg.systematics) + published_errors(cfg):
        if (
            alpha_beta_fitted
            and spec.get("enabled", True)
            and spec.get("type") == "parameter"
            and spec.get("parameter") in ("alpha", "beta")
        ):
            out.append(
                _skip(
                    spec,
                    f"not added: {spec['parameter']} is fitted to these supernovae, so its error "
                    "comes from errors that are already in the matrix",
                )
            )
        else:
            out.append(evaluate(spec, df, level, cfg, orig_index))
    return out
