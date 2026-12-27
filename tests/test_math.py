"""Mathematical correctness of every building block."""

import numpy as np
import pandas as pd
import pytest

from sncov.config import Config
from sncov.cosmo import distance_modulus, dmu_dz, fit_cosmology
from sncov.covariance import build_covariance
from sncov.schema import DataLevel, canonicalize, to_numeric_canonical
from sncov.standardize import compute_mu, ensure_mb, eta_to_mu_cov, lc_variance, salt_cov_blocks
from sncov.systematics import evaluate
from sncov.validation import nearest_psd, validate


def canon(df):
    return to_numeric_canonical(canonicalize(df))


def test_distance_modulus_matches_astropy():
    from astropy.cosmology import FlatLambdaCDM

    z = np.array([0.01, 0.1, 0.5, 1.0, 2.0])
    ref = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=0).distmod(z).value
    np.testing.assert_allclose(distance_modulus(z), ref, atol=2e-5)


def test_dmu_dz_matches_numerical_derivative():
    z = np.array([0.01, 0.05, 0.3, 1.2])
    h = 1e-6
    num = (distance_modulus(z + h) - distance_modulus(z - h)) / (2 * h)
    np.testing.assert_allclose(dmu_dz(z), num, rtol=1e-4)
    # low-z limit 5 / (z ln 10)
    assert dmu_dz([1e-3])[0] == pytest.approx(5 / (1e-3 * np.log(10)), rel=2e-3)


def test_lc_variance_explicit_formula(salt_df):
    df = canon(salt_df)
    a, b = 0.15, 3.1
    var = lc_variance(salt_cov_blocks(df), a, b)
    explicit = (
        df.mb_err**2
        + a**2 * df.x1_err**2
        + b**2 * df.c_err**2
        + 2 * a * df.cov_mb_x1
        - 2 * b * df.cov_mb_c
        - 2 * a * b * df.cov_x1_c
    )
    np.testing.assert_allclose(var, explicit)


def test_eta_propagation_equals_blockwise(salt_df):
    df = canon(salt_df).head(20)
    S = salt_cov_blocks(df)
    n = len(df)
    C_eta = np.zeros((3 * n, 3 * n))
    for i in range(n):
        C_eta[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = S[i]
    Cmu = eta_to_mu_cov(C_eta, 0.14, 3.1)
    np.testing.assert_allclose(np.diag(Cmu), lc_variance(S, 0.14, 3.1))
    assert np.allclose(Cmu - np.diag(np.diag(Cmu)), 0)


def test_x0_to_mb_jacobian():
    df = pd.DataFrame(
        {
            "x0": [1e-4, 3e-5],
            "x0_err": [1e-6, 2e-6],
            "cov_x0_x1": [1e-7, -2e-7],
            "cov_x0_c": [3e-8, 1e-8],
            "x1": [0, 0],
            "c": [0, 0],
        }
    )
    out = ensure_mb(df)
    np.testing.assert_allclose(out["mb"], -2.5 * np.log10(df.x0) + 10.635)
    d = -2.5 / (np.log(10) * df.x0)
    np.testing.assert_allclose(out["mb_err"], np.abs(d) * df.x0_err)
    np.testing.assert_allclose(out["cov_mb_x1"], d * df.cov_x0_x1)


def test_tripp_relation():
    df = pd.DataFrame({"mb": [20.0], "x1": [1.0], "c": [0.1], "z": [0.5]})
    cfg = Config()
    s = cfg.standardization
    assert compute_mu(df, s)[0] == pytest.approx(20.0 - s.M + s.alpha * 1.0 - s.beta * 0.1)


def test_calibration_block_structure(salt_df):
    df = canon(salt_df)
    cfg = Config()
    r = evaluate(cfg.systematics[0], df, DataLevel.SALT, cfg)
    nsurv = df["survey"].nunique()
    assert len(r.vectors) == nsurv
    assert np.linalg.matrix_rank(r.matrix) == nsurv
    s = df["survey"].to_numpy()
    i, j = np.where(s == s[0])[0][:2]
    k = np.where(s != s[0])[0][0]
    assert r.matrix[i, j] == pytest.approx(0.01**2) and r.matrix[i, k] == 0


def test_parameter_shift_beta(salt_df):
    df = canon(salt_df)
    cfg = Config()
    r = evaluate({"name": "b", "type": "parameter", "parameter": "beta", "sigma": 0.1}, df, DataLevel.SALT, cfg)
    np.testing.assert_allclose(r.vectors[0], -0.1 * df["c"].to_numpy())


def test_validation_detects_problems():
    assert validate(np.eye(4)).passed
    bad = np.array([[1, 2], [2, 1.0]])  # eigenvalues 3, -1
    r = validate(bad)
    assert not r.positive_definite and not r.passed
    asym = np.array([[1, 0.1], [0.2, 1.0]])
    assert not validate(asym).symmetric
    R, info = nearest_psd(bad)
    assert validate(R).passed and info["eigenvalues_clipped"] == 1


def test_duplicates_add_offdiagonal(salt_df):
    df = canon(salt_df)
    cfg = Config()
    res = build_covariance(df, DataLevel.SALT, cfg)
    assert len(res.duplicates) >= 1
    names = res.table["name"].to_numpy()
    a, b = np.where(names == res.duplicates[0][0])[0][:2]
    assert res.stat_components["duplicates"][a, b] > cfg.standardization.sigma_int**2 * 0.99
    assert res.validation.passed


def test_covariance_is_calibrated_against_truth(salt_df):
    """Pulls (mu - mu_true)/sigma_stat must be ~N(0,1) and the cosmology fit
    must recover the input Om0 within its error: the error model is right."""
    df = canon(salt_df)
    cfg = Config()
    cfg.systematics = []
    cfg.duplicates.enabled = False
    res = build_covariance(df, DataLevel.SALT, cfg)
    t = res.table
    # remove the duplicates (truth table only has one true mu per original SN)
    pull = (t["mu"] - t["MU_TRUE"]) / t["mu_err_total"]
    assert abs(pull.mean()) < 0.15
    assert 0.85 < pull.std() < 1.15
    fit = fit_cosmology(t["z"], t["mu"], res.cov, t["zhel"])
    assert abs(fit.params["Om0"] - 0.3) < 3 * fit.errors["Om0"]
    assert 0.8 < fit.chi2_red < 1.2
