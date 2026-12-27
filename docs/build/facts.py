"""Compute every number used in the visual guide by running sncov itself.

Nothing in the guide is typed in by hand except published reference values: if the code
changes, rebuilding the guide changes its numbers with it."""

from __future__ import annotations

import io
import logging
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from sncov.config import Config
from sncov.cosmo import distance_modulus, dmu_dz
from sncov.pipeline import run
from sncov.validation import correlation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEMO = ROOT / "demo"


def _run(files, cfg=None, **kw):
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    with redirect_stdout(io.StringIO()):
        return run([str(f) for f in files], cfg or Config(), **kw)


def four():
    """The four real Pantheon+ supernovae used for every hand calculation."""
    cfg = Config()
    res = _run([HERE / "data" / "four_pantheon_plus.csv"], cfg, fit_cosmo=False)
    cov = res.covariance
    t = cov.table.reset_index(drop=True)
    raw = pd.read_csv(HERE / "data" / "four_pantheon_plus.csv", dtype={"CID": str})
    st = cfg.standardization
    z = t["z"].to_numpy(float)
    f = {
        "t": t,
        "raw": raw,
        "alpha": st.alpha,
        "beta": st.beta,
        "M": st.M,
        "stat": {k: np.diag(v).copy() for k, v in cov.stat_components.items()},
        "sys": [(s.name, s.type, [np.asarray(v, float) for v in s.vectors], s.matrix) for s in cov.systematics],
        "C_stat": cov.cov_stat,
        "C_sys": cov.cov_sys,
        "C": cov.cov,
        "corr": correlation(cov.cov),
        "eig": np.linalg.eigvalsh(cov.cov),
        "L": np.linalg.cholesky(cov.cov),
        "dmudz": dmu_dz(z, cfg.fiducial.H0, cfg.fiducial.Om0),
        "validation": cov.validation,
        "names": list(t["name"].astype(str)),
        "surveys": list(t["survey"].astype(str)),
        "survey_names": {"15": "PS1", "1": "SDSS", "4": "SNLS"},
        "log": res.log,
        "fiducial": cfg.fiducial,
    }
    return f


def demo_a():
    """Level A: the demo light curves, fitted with SALT3."""
    res = _run([DEMO / "A_raw_lightcurves.csv"])
    raw = pd.read_csv(DEMO / "A_raw_lightcurves.csv")
    return {
        "res": res,
        "raw": raw,
        "fits": res.lc_fits.reset_index(drop=True),
        "table": res.covariance.table,
        "cosmo": res.cosmology,
        "removed": res.removed,
        "val": res.covariance.validation,
    }


def demo_b():
    """Level B: 405 simulated SALT rows with the demo survey configuration."""
    cfg = Config.from_yaml(DEMO / "survey_config.yaml")
    res = _run([DEMO / "B_salt_parameters.FITRES"], cfg)
    cov, fit = res.covariance, res.cosmology
    t = cov.table.reset_index(drop=True)
    z, mu, C = t["z"].to_numpy(float), t["mu"].to_numpy(float), cov.cov
    zhel = t["zhel"].to_numpy(float) if "zhel" in t else None
    Ci = np.linalg.inv(C)
    one = np.ones(len(z))

    def chi2_profile(om):
        d = mu - distance_modulus(z, zhel, cfg.fiducial.H0, om)
        dm = (one @ Ci @ d) / (one @ Ci @ one)
        r = d - dm
        return float(r @ Ci @ r)

    grid = np.linspace(0.15, 0.55, 81)
    scan = np.array([chi2_profile(o) for o in grid])
    sig = np.sqrt(np.diag(C))
    r = fit.residuals
    return {
        "res": res,
        "cfg": cfg,
        "t": t,
        "C": C,
        "fit": fit,
        "grid": grid,
        "scan": scan,
        "pulls": r / sig,
        "sig": sig,
        "budget": cov.error_budget(),
        "val": cov.validation,
        "removed": res.removed,
        "systematics": cov.systematics,
        "notes": cov.notes,
        "dup": cov.duplicates,
        "timings": res.timings,
    }


def demo_c():
    res = _run([DEMO / "C_distances_no_header.txt"])
    return {"res": res, "fit": res.cosmology, "val": res.covariance.validation, "t": res.covariance.table}


def three_sn_fit():
    """The 3-supernova toy fit of the consistency-check chapter (only the Ωm knob)."""
    z = np.array([0.1, 0.5, 1.0])
    mu = np.array([38.35, 42.20, 44.10])
    s = np.array([0.05, 0.04, 0.06])
    from scipy.optimize import brentq, minimize_scalar

    def chi2(om):
        return float(np.sum(((mu - distance_modulus(z, None, 70.0, om)) / s) ** 2))

    b = minimize_scalar(chi2, bounds=(0.01, 0.99), method="bounded")
    lo = brentq(lambda o: chi2(o) - b.fun - 1, 0.01, b.x)
    hi = brentq(lambda o: chi2(o) - b.fun - 1, b.x, 0.99)
    rows = {om: (distance_modulus(z, None, 70.0, om), chi2(om)) for om in (0.2, 0.3, 0.349, 0.4, 0.5)}
    return {
        "z": z,
        "mu": mu,
        "s": s,
        "best": float(b.x),
        "chi2": float(b.fun),
        "lo": lo,
        "hi": hi,
        "rows": rows,
        "line_best": distance_modulus(z, None, 70.0, b.x),
    }


def collect():
    return {"four": four(), "A": demo_a(), "B": demo_b(), "C": demo_c(), "toy": three_sn_fit()}
