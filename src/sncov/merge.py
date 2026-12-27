"""Merge newly observed supernovae with a published compilation.

    C_merged = | C_base    X     |      X = sum_k  dmu_k(base) dmu_k(new)^T
               | X^T       C_new |

The diagonal blocks are taken as they are (the published matrix already holds
the base sample's own systematics; C_new is what sncov just built).  The
off-diagonal block X carries the *shared* systematics - those that move both
samples coherently (redshift offset, Milky Way extinction scale, a common
calibration system, absolute-magnitude shifts ...).  Each systematic is
evaluated on the combined table; ones that cannot be evaluated on both samples
are skipped and reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from .config import Config
from .covariance import CovarianceResult
from .quality import duplicate_groups
from .schema import DataLevel
from .systematics import evaluate, published_errors
from .validation import ValidationReport, nearest_psd, validate

#: systematic types that can be evaluated from distances alone
_CROSS_TYPES = {"calibration", "redshift", "mwebv", "biascor", "parameter", "column"}


@dataclass
class MergeResult:
    table: pd.DataFrame
    cov: np.ndarray
    n_base: int
    n_new: int
    cross_terms: List[str]
    skipped: List[str]
    overlaps: List[str]
    validation: ValidationReport
    notes: List[str] = field(default_factory=list)


def merge(
    base_table: pd.DataFrame,
    base_cov: np.ndarray,
    new: CovarianceResult,
    cfg: Config,
    base_label: str = "base",
    new_label: str = "new",
) -> MergeResult:
    nb, nn = len(base_table), new.n
    if base_cov.shape != (nb, nb):
        raise ValueError(f"base covariance {base_cov.shape} does not match base table ({nb} rows)")
    b = base_table.reset_index(drop=True).copy()
    if "mu" not in b.columns and "mb_corr" in b.columns:
        b["mu"] = b["mb_corr"].astype(float) - cfg.standardization.M
    b["sample"] = base_label
    nw = new.table.copy()
    nw["sample"] = new_label

    keep = sorted(set(b.columns) & set(nw.columns) | {"name", "z", "mu", "sample"})
    combined = pd.concat([b.reindex(columns=keep), nw.reindex(columns=keep)], ignore_index=True)

    notes: List[str] = []
    known = combined if "name" in b.columns and "name" in nw.columns else combined.drop(columns="name")
    groups = duplicate_groups(known, cfg.duplicates)
    in_base = set(groups[:nb])
    overlaps = [str(name) for name, g in zip(combined["name"][nb:], groups[nb:], strict=True) if g in in_base]
    if overlaps:
        notes.append(
            f"{len(overlaps)} new SN(e) already in the base sample - treated as duplicates "
            "only through shared systematics; consider removing them: " + ", ".join(overlaps[:10])
        )

    X = np.zeros((nb, nn))
    used, skipped = [], []
    for spec in list(cfg.systematics) + published_errors(cfg):
        if spec.get("type") not in _CROSS_TYPES or not spec.get("enabled", True):
            skipped.append(f"{spec.get('name')}: not a shared/cross-sample systematic")
            continue
        if spec.get("type") == "calibration" and "survey" not in combined.columns:
            skipped.append(f"{spec.get('name')}: survey labels not present in both samples")
            continue
        r = evaluate(spec, combined, DataLevel.DISTANCE, cfg)
        if not r.applied or not r.vectors:
            skipped.append(f"{r.name}: {r.note}")
            continue
        scale = float(spec.get("scale", 1.0)) ** 2
        Xk = np.zeros((nb, nn))
        for v in r.vectors:
            v = np.nan_to_num(v)
            Xk += scale * np.outer(v[:nb], v[nb:])
        if not np.any(Xk):
            skipped.append(f"{r.name}: no shared effect between the two samples (e.g. no common survey labels)")
            continue
        X += Xk
        used.append(r.name)

    C = np.block([[base_cov, X], [X.T, new.cov]])
    C = 0.5 * (C + C.T)
    rep = validate(C)
    if not rep.passed and cfg.psd_repair and rep.finite:
        C, info = nearest_psd(C)
        notes.append(f"merged matrix repaired ({info['eigenvalues_clipped']} eigenvalue(s) clipped)")
        rep = validate(C)
    combined["mu_err_total"] = np.sqrt(np.diag(C))
    return MergeResult(combined, C, nb, nn, used, skipped, overlaps, rep, notes)
