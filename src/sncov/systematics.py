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


@dataclass
class SystematicResult:
    name: str
    type: str
    matrix: Optional[np.ndarray]
    vectors: List[np.ndarray] = field(default_factory=list)
    applied: bool = True
    note: str = ""
    doc: str = ""

    @property
    def rms_mag(self) -> float:
        """RMS over SNe of the diagonal contribution sqrt(C_kk) [mag]."""
        if self.matrix is None:
            return 0.0
        return float(np.sqrt(np.mean(np.diag(self.matrix))))


def _skip(spec, why) -> SystematicResult:
    return SystematicResult(spec.get("name", spec.get("type", "?")), spec.get("type", "?"), None,
                            applied=False, note=why, doc=spec.get("doc", ""))


def _from_vectors(spec, vecs: List[np.ndarray], note: str = "") -> SystematicResult:
    scale = float(spec.get("scale", 1.0))
    n = vecs[0].size
    M = np.zeros((n, n))
    for v in vecs:
        v = np.nan_to_num(np.asarray(v, float))
        M += np.outer(v, v)
    M *= scale ** 2
    return SystematicResult(spec.get("name", spec["type"]), spec["type"], M, vecs,
                            note=note, doc=spec.get("doc", ""))


def evaluate(spec: Dict[str, Any], df: pd.DataFrame, level: DataLevel, cfg: Config,
             orig_index: Optional[np.ndarray] = None) -> SystematicResult:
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
        k = float(spec.get("dmb_dzp", 1.0)) - std.beta * float(spec.get("dc_dzp", 0.0))
        if spec.get("per_survey", True) and "survey" in df.columns:
            surv = df["survey"].astype(str).to_numpy()
            vecs = []
            for s in pd.unique(surv):
                sig = float(per.get(str(s), sig_default))
                vecs.append(sig * k * (surv == s).astype(float))
            return _from_vectors(spec, vecs, f"{len(vecs)} survey(s): " + ", ".join(map(str, pd.unique(surv))))
        note = "no survey column: one common zero point for all SNe" if spec.get("per_survey", True) else ""
        return _from_vectors(spec, [sig_default * k * np.ones(n)], note)

    if t == "redshift":
        sig = float(spec.get("sigma", 4e-5))
        d = dmu_dz(z, cfg.fiducial.H0, cfg.fiducial.Om0)
        return _from_vectors(spec, [d * sig])

    if t == "mwebv":
        if "mwebv" not in df.columns:
            return _skip(spec, "no MWEBV column")
        frac = float(spec.get("fraction", 0.05)); RB = float(spec.get("R_B", 4.1))
        ebv = df["mwebv"].to_numpy(float)
        # under-corrected extinction: mB fainter by R_B dE, colour redder by dE
        return _from_vectors(spec, [frac * ebv * (RB - std.beta)])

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
            return _from_vectors(spec, [v])
        return _skip(spec, f"unknown parameter '{par}'")

    if t == "column":
        col = spec.get("column"); shifted = spec.get("shifted_mu_column")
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
            key = spec.get("key") or next((k for k in ("d_eta", "d_mBx1c", "d_mBx1c_dcalib") if k in z), None) \
                or next(k for k in z.keys() if z[k].ndim == 3)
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
        Mk = D[:, 0, :] + std.alpha * D[:, 1, :] - std.beta * D[:, 2, :]      # (N, K): Delta mu per systematic
        keep = np.any(Mk != 0, axis=0)
        Mk = Mk[:, keep]
        scale = float(spec.get("scale", 1.0))
        M = (scale ** 2) * (Mk @ Mk.T)
        return SystematicResult(spec.get("name", "eta_derivatives"), t, M, [Mk[:, j] for j in range(Mk.shape[1])],
                                note=f"{Mk.shape[1]} systematics from {Path(path).name}"
                                     + (f" (e.g. {', '.join(np.array(names_k)[keep][:4])} ...)" if names_k else ""),
                                doc=spec.get("doc", ""))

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
        return SystematicResult(spec.get("name", "matrix"), "matrix", M, [], note=str(path),
                                doc=spec.get("doc", ""))

    return _skip(spec, f"unknown systematic type '{t}'")


def evaluate_all(df, level, cfg, orig_index=None) -> List[SystematicResult]:
    return [evaluate(s, df, level, cfg, orig_index) for s in cfg.systematics]
