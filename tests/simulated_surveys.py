"""Thousands of simulated surveys: the scatter of their distances around the truth is the real covariance.

Every error source is drawn from its own distribution in this file (not in sncov).  Used by
tests/test_monte_carlo.py and tools/validate_all.py."""

import numpy as np
import pandas as pd

from sncov.config import Config
from sncov.cosmo import C_KMS, distance_modulus, dmu_dz
from sncov.covariance import build_covariance
from sncov.schema import DataLevel

ALPHA, BETA, M = 0.148, 3.112, -19.253
N, SURVEYS, AT_ONCE = 80, 100_000, 10_000
# the systematic errors are made large enough to be seen one by one: zero points 0.03 mag per survey,
# dust map wrong by 50 %, all redshifts shifted by 5e-4
SYSTEMATICS = [
    {"name": "calibration", "type": "calibration", "sigma": 0.03, "per_survey": True},
    {"name": "dust", "type": "mwebv", "fraction": 0.5, "R_B": 4.1},
    {"name": "redshift", "type": "redshift", "sigma": 5e-4},
]


def matrix_2(table, leave_out=(), **settings):
    """What sncov claims: the covariance of the distances, at the true alpha and beta."""
    cfg = Config()
    cfg.systematics = [s for s in SYSTEMATICS if s["name"] not in leave_out]
    cfg.duplicates.enabled = "duplicates" not in leave_out
    for k, v in settings.items():
        section, name = k.split("__")
        setattr(getattr(cfg, section), name, v)
    return build_covariance(table, DataLevel.SALT, cfg).cov


def true_supernovae():
    """(table without errors in the values, their 3 x 3 covariances, which supernova each row is).

    The last two rows are the supernovae 5 and 40 seen again by another survey."""
    rng = np.random.default_rng(1)
    who = np.r_[np.arange(N - 2), 5, 40]
    z = np.sort(rng.uniform(0.02, 0.8, N - 2))[who]
    x1, c = rng.normal(0, 1, N - 2)[who], rng.normal(0, 0.09, N - 2)[who]
    ebv = np.abs(rng.normal(0.03, 0.02, N - 2))[who]
    site = np.where(z < 0.1, "LOW", np.where(z < 0.4, "MID", "HIGH")).astype(object)
    site[-2:] = "AGAIN"
    s = np.column_stack([0.03 + 0.05 * z, 0.15 + 0.4 * z, 0.02 + 0.03 * z])  # errors of mB, x1, c
    rho = np.array([[1, 0.1, 0.5], [0.1, 1, 0.1], [0.5, 0.1, 1]])
    S = s[:, :, None] * s[:, None, :] * rho
    mb = distance_modulus(z, None, 70, 0.3) + M - ALPHA * x1 + BETA * c
    t = pd.DataFrame(
        dict(
            name=[f"S{i}" for i in who],
            survey=site,
            z=z,
            zerr=1e-4,
            mb=mb,
            x1=x1,
            c=c,
            mwebv=ebv,
            mb_err=s[:, 0],
            x1_err=s[:, 1],
            c_err=s[:, 2],
            cov_mb_x1=S[:, 0, 1],
            cov_mb_c=S[:, 0, 2],
            cov_x1_c=S[:, 1, 2],
        )
    )
    return t, S, who


def measured_covariance(t, S, who):
    """Covariance of (measured distance - true distance) over SURVEYS simulated surveys."""
    rng = np.random.default_rng(2)
    z, ebv = t["z"].to_numpy(), t["mwebv"].to_numpy()
    sites, group = np.unique(t["survey"].astype(str), return_inverse=True)
    return sum(_simulate(rng, t, S, who, z, ebv, len(sites), group) for _ in range(SURVEYS // AT_ONCE)) / SURVEYS


def _simulate(rng, t, S, who, z, ebv, n_sites, group):
    own = lambda sigma: (rng.normal(size=(AT_ONCE, N - 2)) * sigma[: N - 2])[:, who]  # belongs to the supernova
    e = np.einsum("nij,rnj->rni", np.linalg.cholesky(S), rng.normal(size=(AT_ONCE, N, 3)))  # light-curve errors
    zero_point = rng.normal(0, 0.03, (AT_ONCE, n_sites))[:, group]  # one per survey
    dust = rng.normal(0, 0.5, (AT_ONCE, 1)) * ebv  # one scale for the whole map
    mb = t["mb"].to_numpy() + e[:, :, 0] + own(np.full(N, 0.10)) + own(0.055 * z) + zero_point + 4.1 * dust
    x1, c = t["x1"].to_numpy() + e[:, :, 1], t["c"].to_numpy() + e[:, :, 2] + dust
    dz = own((1 + z) * 250 / C_KMS) + rng.normal(0, 1e-4, (AT_ONCE, N)) + rng.normal(0, 5e-4, (AT_ONCE, 1))
    mu = mb - M + ALPHA * x1 - BETA * c
    d = mu - (distance_modulus(z, None, 70, 0.3) + dmu_dz(z) * dz)  # truth at the redshift that was measured
    return d.T @ d


def pulls(measured, claimed):
    """(measured - claimed) / expected statistical error of the measurement, for every pair of supernovae."""
    err = np.sqrt((np.outer(np.diag(claimed), np.diag(claimed)) + claimed**2) / SURVEYS)
    return ((measured - claimed) / err)[np.triu_indices(N, 1)]


def mismatch(measured, claimed):
    """Mean squared pull over the whole matrix: 1 when the claimed matrix is right."""
    diagonal = np.mean((np.diag(measured) / np.diag(claimed) - 1) ** 2) * SURVEYS / 2
    return max(np.mean(pulls(measured, claimed) ** 2), diagonal)
