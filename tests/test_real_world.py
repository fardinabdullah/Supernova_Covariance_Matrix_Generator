"""Regression tests for issues found on the real Pantheon+ release.

Each test reproduces, in miniature, a property of the published files that the
synthetic data did not have.  If the real files are present in
demo/D_merge_with_pantheon/ an end-to-end check against the published analysis
also runs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sncov
from sncov.config import Config
from sncov.covariance import build_covariance
from sncov.export import write_cov
from sncov.schema import DataLevel, canonicalize, map_columns, to_numeric_canonical
from sncov.standardize import ensure_mb, lc_variance, repair_blocks, salt_cov_blocks
from sncov.validation import validate

PANTHEON = Path(__file__).resolve().parents[1] / "demo" / "D_merge_with_pantheon"


def test_text_rounded_matrix_counts_as_symmetric():
    """Published .cov files are rounded to ~8 digits -> tiny asymmetries."""
    A = np.random.default_rng(1).normal(size=(30, 30))
    C = A @ A.T / 30 + np.eye(30) * 0.01
    C_txt = np.round(C, 8)
    C_txt[3, 7] += 3e-8          # like Pantheon+ (0.00023483 vs 0.00023486)
    assert validate(C_txt).symmetric
    C_bad = C.copy(); C_bad[3, 7] += 0.05 * np.sqrt(C[3, 3] * C[7, 7])
    assert not validate(C_bad).symmetric


def test_pantheon_bias_column_alias():
    inv = {v: k for k, v in map_columns(["biasCor_m_b", "biasCorErr_m_b"]).items()}
    assert inv["biascor"] == "biasCor_m_b" and inv["biascor_err"] == "biasCorErr_m_b"


def test_mb_covariances_derived_from_x0_when_mb_given():
    """Pantheon+ gives mB, mBERR but COV_x1_x0 / COV_c_x0 - they must not be dropped."""
    x0 = np.array([2.6e-5, 1.1e-5])
    df = pd.DataFrame({"mB": -2.5 * np.log10(x0) + 10.635, "mBERR": [0.03, 0.04], "x0": x0,
                       "x0ERR": [7e-7, 4e-7], "COV_x1_x0": [-2e-8, 1e-8], "COV_c_x0": [-1.5e-8, -6e-9],
                       "x1": [0.1, -0.2], "c": [0.0, 0.05]})
    out = ensure_mb(to_numeric_canonical(canonicalize(df)))
    d = -2.5 / (np.log(10) * x0)
    np.testing.assert_allclose(out["cov_mb_x1"], d * df["COV_x1_x0"])
    np.testing.assert_allclose(out["cov_mb_c"], d * df["COV_c_x0"])
    np.testing.assert_allclose(out["mb_err"], df["mBERR"])          # given value kept


def test_invalid_per_sn_block_is_repaired():
    good = np.diag([0.03 ** 2, 0.1 ** 2, 0.02 ** 2])
    bad = good.copy()
    bad[0, 2] = bad[2, 0] = 1.2 * 0.03 * 0.02     # |rho| > 1, as in 14 Pantheon+ rows
    S = np.stack([good, bad])
    assert lc_variance(S, 0.148, 3.112)[1] < lc_variance(S, 0.148, 3.112)[0]
    R, idx = repair_blocks(S)
    assert list(idx) == [1]
    np.testing.assert_array_equal(R[0], good)
    assert np.all(np.linalg.eigvalsh(R[1]) >= -1e-15)
    assert np.all(lc_variance(R, 0.148, 3.112) > 0)


def _mini(n=40, zerr=None, vpec_err=None):
    rng = np.random.default_rng(2)
    z = np.linspace(0.015, 0.8, n)
    d = pd.DataFrame({"name": [f"S{i}" for i in range(n)], "z": z, "mb": 20 + rng.normal(0, .1, n),
                      "mb_err": 0.03, "x1": 0.0, "x1_err": 0.2, "c": 0.0, "c_err": 0.03})
    if zerr is not None:
        d["zerr"] = zerr
    if vpec_err is not None:
        d["vpec_err"] = vpec_err
    return d


def test_zerr_that_contains_vpec_is_not_double_counted():
    cfg = Config(); cfg.systematics = []
    r = build_covariance(_mini(zerr=250 / 299792.458), DataLevel.SALT, cfg)
    assert "peculiar_velocity" not in r.stat_components and "redshift_error" in r.stat_components
    r = build_covariance(_mini(zerr=1e-5), DataLevel.SALT, cfg)            # pure measurement error
    assert "peculiar_velocity" in r.stat_components
    cfg.uncertainties.zerr_includes_vpec = False
    r = build_covariance(_mini(zerr=250 / 299792.458), DataLevel.SALT, cfg)
    assert "peculiar_velocity" in r.stat_components


def test_per_sn_vpec_error_used():
    cfg = Config(); cfg.systematics = []
    v = np.full(40, 250.0); v[0] = 1000.0
    r = build_covariance(_mini(vpec_err=v), DataLevel.SALT, cfg)
    pv = np.diag(r.stat_components["peculiar_velocity"])
    ref = build_covariance(_mini(), DataLevel.SALT, cfg)
    assert pv[0] == pytest.approx(16 * np.diag(ref.stat_components["peculiar_velocity"])[0])
    np.testing.assert_allclose(pv[1:], np.diag(ref.stat_components["peculiar_velocity"])[1:])


def test_table_with_distances_and_matching_matrix_uses_level_c(tmp_path, salt_df):
    d = salt_df.head(60).copy()
    d["MU"] = d["MU_TRUE"]; d["MUERR"] = 0.15
    p = tmp_path / "pub.dat"; d.to_csv(p, sep=" ", index=False)
    C = np.diag(np.full(60, 0.15 ** 2))
    cp = write_cov(tmp_path / "pub.cov", C)
    cfg = Config(); cfg.cuts.enabled = False; cfg.duplicates.enabled = False
    res = sncov.run([p, cp], cfg, fit_cosmo=False)
    assert res.level is DataLevel.DISTANCE
    np.testing.assert_allclose(res.covariance.cov, C)


@pytest.mark.skipif(not (PANTHEON / "Pantheon+SH0ES.dat").exists(), reason="Pantheon+ files not downloaded")
def test_pantheon_plus_end_to_end():
    """Published distances + matrix, z > 0.01: 1590 SNe and Om0 = 0.334 +- 0.018
    (Brout et al. 2022, SN-only flat LCDM)."""
    cfg = Config(); cfg.cuts.z_min = 0.01; cfg.duplicates.enabled = False
    res = sncov.run([PANTHEON / "Pantheon+SH0ES.dat", PANTHEON / "Pantheon+SH0ES_STAT+SYS.cov"], cfg)
    assert res.covariance.n == 1590 and res.covariance.validation.passed
    assert abs(res.cosmology.params["Om0"] - 0.334) < 0.018
    # rebuilt from SALT parameters: light-curve term equals Pantheon's own
    cfg = Config(); cfg.prefer_level = "B"; cfg.cuts.z_min = 0.01
    cfg.cuts.fitprob_min = 0.0; cfg.cuts.t0_err_max = 1e9
    cfg.fit.use_fitted_alpha_beta = False           # Pantheon+'s errors were computed with its own alpha, beta
    res = sncov.run([PANTHEON / "Pantheon+SH0ES.dat"], cfg)
    raw = pd.read_csv(PANTHEON / "Pantheon+SH0ES.dat", sep=r"\s+")
    raw = raw[raw.zHD > 0.01]
    lc = np.sqrt(np.diag(res.covariance.stat_components["light_curve"]))
    assert abs(np.median(lc / raw["m_b_corr_err_RAW"].to_numpy()) - 1) < 0.01
    assert res.covariance.validation.passed and abs(res.cosmology.params["Om0"] - 0.334) < 2 * 0.018


def test_dmu_dz_matches_astropy_derivative():
    from astropy.cosmology import FlatLambdaCDM
    from sncov.cosmo import dmu_dz
    cos = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=0)
    z = np.array([0.01, 0.1, 0.5, 1.0, 1.5]); h = 1e-5
    ref = (cos.distmod(z + h).value - cos.distmod(z - h).value) / (2 * h)
    np.testing.assert_allclose(dmu_dz(z), ref, rtol=1e-5)


@pytest.mark.skipif(not (PANTHEON / "Pantheon+SH0ES.dat").exists(), reason="Pantheon+ files not downloaded")
def test_redshift_velocity_term_matches_pantheon_column():
    """The term sncov uses for Pantheon+ (dmu/dz * zHDERR, which already holds
    sigma_v) reproduces Pantheon+'s own per-SN m_b_corr_err_VPEC to ~1%."""
    from sncov.cosmo import dmu_dz
    r = pd.read_csv(PANTHEON / "Pantheon+SH0ES.dat", sep=r"\s+")
    r = r[(r.zHD > 0.01) & (r.VPECERR > 0)]
    ratio = dmu_dz(r.zHD.to_numpy()) * r.zHDERR.to_numpy() / r.m_b_corr_err_VPEC.to_numpy()
    assert abs(np.median(ratio) - 1) < 0.02
    assert np.percentile(ratio, 84) < 1.05


def test_eta_derivatives_systematic(tmp_path):
    """Union3/JLA-style per-SN (mB, x1, c) derivatives: C = sum_k dmu_k dmu_k^T,
    dmu_k = d_mB + alpha d_x1 - beta d_c."""
    from sncov.systematics import evaluate
    rng = np.random.default_rng(7)
    n, k = 12, 5
    D = rng.normal(0, 0.01, size=(n, 3, k))
    D[:, :, 4] = 0.0                                    # an unused systematic is dropped
    f = tmp_path / "d.npz"
    np.savez(f, d_eta=D, names=np.array([f"s{i}" for i in range(k)]))
    cfg = Config()
    df = _mini(n)
    r = evaluate({"name": "u3", "type": "eta_derivatives", "file": str(f)}, df, DataLevel.SALT, cfg)
    a, b = cfg.standardization.alpha, cfg.standardization.beta
    M = D[:, 0, :4] + a * D[:, 1, :4] - b * D[:, 2, :4]
    np.testing.assert_allclose(r.matrix, M @ M.T)
    assert len(r.vectors) == 4
    r = evaluate({"name": "u3", "type": "eta_derivatives", "file": str(f)}, df, DataLevel.DISTANCE, cfg)
    assert not r.applied


@pytest.mark.skipif(not Path("F:/BCDAP/data/union3_release/mu_mat_union3_cosmo=2_mu.fits").exists(),
                    reason="Union3 release not on this machine")
def test_union3_binned_matrix_reproduces_published_om():
    """Union3+UNITY1.5 binned distances: Om0 = 0.356 +0.028/-0.026 (Rubin et al.)."""
    from astropy.io import fits
    from sncov.cosmo import fit_cosmology
    m = fits.getdata("F:/BCDAP/data/union3_release/mu_mat_union3_cosmo=2_mu.fits").astype(float)
    z, mu, C = m[0, 1:], m[1:, 0], np.linalg.inv(m[1:, 1:])
    f = fit_cosmology(z, mu, 0.5 * (C + C.T))
    assert abs(f.params["Om0"] - 0.356) < 0.01
