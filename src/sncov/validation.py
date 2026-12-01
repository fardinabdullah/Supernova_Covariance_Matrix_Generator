"""Mathematical validation (and optional minimal repair) of covariance matrices.

A valid covariance matrix must be
  * finite,
  * symmetric (C = C^T),
  * positive semi-definite (all eigenvalues >= 0) - and for a likelihood it
    must be strictly positive definite so that C^-1 and log det C exist,
  * have a positive diagonal and correlations in [-1, 1].
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class ValidationReport:
    n: int
    finite: bool
    max_asymmetry: float
    symmetric: bool
    diag_positive: bool
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    positive_definite: bool
    cholesky_ok: bool
    max_abs_correlation_offdiag: float
    log_det: float
    passed: bool
    messages: List[str] = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in d.items()}

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return (f"[{status}] N={self.n}, symmetric={self.symmetric} (max|C-C^T|={self.max_asymmetry:.2e}), "
                f"PD={self.positive_definite} (lambda_min={self.min_eigenvalue:.3e}), "
                f"cond={self.condition_number:.3e}, Cholesky={'ok' if self.cholesky_ok else 'failed'}")


def validate(C: np.ndarray, sym_tol: float = 1e-5) -> ValidationReport:
    C = np.asarray(C, dtype=float)
    msgs: List[str] = []
    n = C.shape[0]
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"covariance must be square, got shape {C.shape}")
    finite = bool(np.all(np.isfinite(C)))
    if not finite:
        msgs.append("matrix contains NaN or Inf")
        return ValidationReport(n, False, np.nan, False, False, np.nan, np.nan, np.inf,
                                False, False, np.nan, np.nan, False, msgs)
    # asymmetry is judged element-wise against sqrt(C_ii C_jj), so matrices that
    # were stored as rounded text (e.g. 8 significant digits) still pass
    asym = float(np.max(np.abs(C - C.T)))
    d = np.sqrt(np.clip(np.abs(np.diag(C)), 1e-300, None))
    rel_asym = float(np.max(np.abs(C - C.T) / np.outer(d, d)))
    symmetric = rel_asym <= sym_tol
    if not symmetric:
        msgs.append(f"matrix is not symmetric (max |C-C^T| = {asym:.3e})")
    diag = np.diag(C)
    diag_pos = bool(np.all(diag > 0))
    if not diag_pos:
        msgs.append(f"{int(np.sum(diag <= 0))} non-positive diagonal element(s)")
    Cs = 0.5 * (C + C.T)
    eig = np.linalg.eigvalsh(Cs)
    lmin, lmax = float(eig[0]), float(eig[-1])
    pd_ = lmin > 0
    cond = float(lmax / lmin) if lmin > 0 else np.inf
    if not pd_:
        msgs.append(f"not positive definite: {int(np.sum(eig <= 0))} eigenvalue(s) <= 0 (min {lmin:.3e})")
    if np.isfinite(cond) and cond > 1e12:
        msgs.append(f"ill-conditioned (cond = {cond:.2e}); inversion may lose precision")
    try:
        L = np.linalg.cholesky(Cs)
        chol = True
        logdet = float(2.0 * np.sum(np.log(np.diag(L))))
    except np.linalg.LinAlgError:
        chol, logdet = False, float("nan")
    if diag_pos:
        d = np.sqrt(diag)
        R = Cs / np.outer(d, d)
        np.fill_diagonal(R, 0.0)
        maxcorr = float(np.max(np.abs(R))) if n > 1 else 0.0
        if maxcorr > 1 + 1e-9:
            msgs.append(f"correlation coefficient outside [-1, 1] (max |rho| = {maxcorr:.4f})")
    else:
        maxcorr = float("nan")
    passed = finite and symmetric and diag_pos and pd_ and chol
    if passed and not msgs:
        msgs.append("all checks passed")
    return ValidationReport(n, finite, asym, symmetric, diag_pos, lmin, lmax, cond, pd_, chol,
                            maxcorr, logdet, passed, msgs)


def nearest_psd(C: np.ndarray, eps_rel: float = 1e-12) -> Tuple[np.ndarray, dict]:
    """Nearest symmetric positive-definite matrix in the Frobenius norm
    (Higham 1988): symmetrise, then clip eigenvalues to eps_rel * lambda_max.

    Returns the repaired matrix and a dict describing the change."""
    C = np.asarray(C, float)
    S = 0.5 * (C + C.T)
    w, V = np.linalg.eigh(S)
    floor = eps_rel * max(w[-1], 1e-300)
    n_clipped = int(np.sum(w < floor))
    w2 = np.clip(w, floor, None)
    R = (V * w2) @ V.T
    R = 0.5 * (R + R.T)
    info = {
        "eigenvalues_clipped": n_clipped,
        "min_eigenvalue_before": float(w[0]),
        "frobenius_change": float(np.linalg.norm(R - C)),
        "relative_change": float(np.linalg.norm(R - C) / max(np.linalg.norm(C), 1e-300)),
    }
    return R, info


def correlation(C: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)
