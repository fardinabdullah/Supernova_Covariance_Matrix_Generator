"""The (mB, x1, c) covariance blocks and the parameter fit (H0, Omega_m, w, alpha, beta, M)."""
from pathlib import Path

import numpy as np
import pytest

import sncov
from sncov.config import Config
from sncov.etacov import EtaCovariance
from sncov.systematics import combine_ab

ROOT = Path(__file__).resolve().parents[1]
DEMO_B = ROOT / "demo" / "B_salt_parameters.FITRES"
PPLUS = ROOT / "demo" / "D_merge_with_pantheon"


@pytest.fixture(scope="module")
def demo_b():
    return sncov.run([str(DEMO_B)], Config.from_yaml(ROOT / "demo" / "survey_config.yaml"))


def test_blocks_reproduce_distance_covariance(demo_b):
    e = demo_b.eta_cov
    assert e is not None and e.n == demo_b.covariance.n
    assert e.max_rel_diff < 1e-10
    s, ab = demo_b.config.standardization, demo_b.alpha_beta
    # the blocks give back the distances and the matrix at the alpha, beta they were built with
    assert np.allclose(e.mu(ab["alpha"], ab["beta"], s.M), demo_b.covariance.table["mu"].to_numpy(), atol=1e-10)
    C = e.cov(ab["alpha"], ab["beta"])
    assert np.allclose(C, C.T)
    assert np.linalg.eigvalsh(C).min() > 0


def test_combine_ab_formula():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(3, 5))               # rows: d_m, d_x, d_c of one systematic
    a, b = 0.14, 3.1
    blocks = {"v0": np.outer(d[0], d[0]), "va": np.outer(d[1], d[1]), "vb": np.outer(d[2], d[2]),
              "v0a": (np.outer(d[0], d[1]) + np.outer(d[1], d[0])) / 2,
              "v0b": (np.outer(d[0], d[2]) + np.outer(d[2], d[0])) / 2,
              "vab": (np.outer(d[1], d[2]) + np.outer(d[2], d[1])) / 2}
    dmu = d[0] + a * d[1] - b * d[2]
    assert np.allclose(combine_ab(blocks, a, b), np.outer(dmu, dmu))


def test_eta_covariance_save_load(demo_b, tmp_path):
    p = demo_b.eta_cov.save(tmp_path / "eta.npz")
    e = EtaCovariance.load(p)
    assert np.allclose(e.cov(0.15, 3.0), demo_b.eta_cov.cov(0.15, 3.0))
    assert list(e.table["name"]) == list(demo_b.eta_cov.table["name"])


def test_fit_recovers_simulated_parameters(demo_b):
    # demo B was simulated with alpha 0.148, beta 3.112, Omega_m 0.3
    f = demo_b.param_fit
    assert f is not None and f.success
    assert abs(f.params["alpha"] - 0.148) < 3 * f.errors["alpha"]
    assert abs(f.params["beta"] - 3.112) < 3 * f.errors["beta"]
    assert abs(f.params["Om0"] - 0.3) < 3 * f.errors["Om0"]
    assert f.h0_method == "none" and "H0" in f.fixed
    assert 0.8 < f.chi2_red < 1.2


def test_m_prior_gives_h0():
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.M_prior = [-19.253, 0.027]
    f = sncov.run([str(DEMO_B)], cfg).param_fit
    assert f.h0_method == "M prior"
    assert abs(f.params["H0"] - 70.0) < 3 * f.errors["H0"]      # simulated with H0 = 70
    assert 0.8 < f.errors["H0"] < 1.6                             # set by the 0.027 mag prior


def test_pantheon_plus_shoes_h0():
    """Published (Brout+2022): H0 = 73.6 +- 1.1, Omega_m = 0.334 +- 0.018."""
    r = sncov.run([str(PPLUS / "Pantheon+SH0ES.dat"), str(PPLUS / "Pantheon+SH0ES_STAT+SYS.cov")])
    f = r.param_fit
    assert f.h0_method == "calibrators" and f.n_calibrators == 77
    assert abs(f.params["H0"] - 73.6) < 0.5 and 0.9 < f.errors["H0"] < 1.2
    assert abs(f.params["Om0"] - 0.334) < 0.01 and abs(f.errors["Om0"] - 0.018) < 0.003


def test_fit_can_be_switched_off():
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.enabled = False
    assert sncov.run([str(DEMO_B)], cfg).param_fit is None


def test_final_distances_and_matrix_use_fitted_alpha_beta(demo_b):
    r, ab = demo_b, demo_b.alpha_beta
    assert ab["source"] == "fitted"
    assert ab["alpha"] == r.param_fit.params["alpha"] and ab["beta"] == r.param_fit.params["beta"]
    t, M = r.covariance.table, r.config.standardization.M
    assert np.allclose(r.eta_cov.mu(ab["alpha"], ab["beta"], M), t["mu"].to_numpy(), atol=1e-10)
    assert r.eta_cov.max_rel_diff < 1e-10 and r.covariance.validation.passed
    assert r.provenance["alpha_beta_used"] == ab
    assert r.config.standardization.alpha == 0.148                # the user's settings are not changed


def test_result_does_not_depend_on_the_starting_alpha_beta(demo_b):
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.standardization.alpha, cfg.standardization.beta = 0.10, 2.5
    r = sncov.run([str(DEMO_B)], cfg)
    assert np.allclose(r.covariance.table["mu"], demo_b.covariance.table["mu"], atol=1e-3)
    assert np.allclose(r.covariance.cov, demo_b.covariance.cov, atol=1e-4)


def test_alpha_beta_from_settings_when_asked_or_too_few_sne():
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.use_fitted_alpha_beta = False
    r = sncov.run([str(DEMO_B)], cfg)
    assert r.alpha_beta == {"alpha": 0.148, "beta": 3.112, "source": "settings"}
    assert "alpha" not in r.param_fit.fixed                       # still fitted, only not applied
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.min_sn = 1000
    assert sncov.run([str(DEMO_B)], cfg).alpha_beta["source"] == "settings"


def test_eta_correlation_matrix(demo_b):
    C = demo_b.eta_cov.correlation([0, 5, 9])
    assert C.shape == (9, 9) and np.allclose(C, C.T) and np.allclose(np.diag(C), 1)


TRUTH = {"H0": 73.0, "Om0": 0.3, "alpha": 0.165, "beta": 2.9, "M": -19.32}      # none is a default of the tool


def _survey_with_calibrators(path, seed, n_far=170, n_cal=30, ceph_err=0.05):
    """A SALT table with velocities, scatter and calibrators, simulated with TRUTH."""
    import pandas as pd
    from sncov.cosmo import distance_modulus
    rng = np.random.default_rng(seed)
    n, T = n_far + n_cal, TRUTH
    cal = np.arange(n) >= n_far
    z = np.where(cal, rng.uniform(0.002, 0.009, n), rng.uniform(0.015, 0.6, n))
    mu = distance_modulus(z, None, T["H0"], T["Om0"])
    x1, c = rng.normal(0, 1, n), rng.normal(0, 0.08, n)
    mb = mu + T["M"] - T["alpha"] * x1 + T["beta"] * c + rng.normal(0, 0.10, n) + rng.normal(0, 0.055, n) * z
    pd.DataFrame({
        "CID": [f"S{i}" for i in range(n)], "zHD": np.clip(z + rng.normal(0, 250 / 299792.458, n) * (1 + z), 5e-4, None),
        "mB": mb + rng.normal(0, 0.03, n), "mBERR": 0.03, "x1": x1 + rng.normal(0, 0.1, n), "x1ERR": 0.1,
        "c": c + rng.normal(0, 0.02, n), "cERR": 0.02, "IS_CALIBRATOR": cal.astype(int),
        "CEPH_DIST": np.where(cal, mu + rng.normal(0, ceph_err, n), -9.0), "CEPH_DIST_ERR": np.where(cal, ceph_err, -9.0),
    }).to_csv(path, index=False)
    cfg = Config(); cfg.systematics = []; cfg.cuts.enabled = False
    return sncov.run([str(path)], cfg, fit_cosmo=False)


def test_h0_from_calibrators_recovers_the_truth(tmp_path):
    pulls = []
    for s in range(6):
        f = _survey_with_calibrators(tmp_path / "s.csv", s).param_fit
        assert f.h0_method == "calibrators" and f.n_calibrators == 30
        assert 0.7 < f.errors["H0"] < 1.6              # calibrators at z < 0.01 are not swamped by velocities
        pulls.append((f.params["H0"] - TRUTH["H0"]) / f.errors["H0"])
    assert abs(np.mean(pulls)) < 1.3 and np.max(np.abs(pulls)) < 3.5


def test_calibrator_columns_survive_raw_light_curves():
    from sncov.readers import load
    t = load(ROOT / "demo" / "E_H0_from_raw_lightcurves.csv")[0]
    cal = [lc for lc in t.lightcurves if float(lc.meta["is_calibrator"]) == 1]
    assert len(t.lightcurves) == 140 and len(cal) == 30
    assert all(lc.meta["calibrator_mu"] > 20 and lc.meta["calibrator_mu_err"] == 0.05 for lc in cal)
    from sncov.lightcurve import fit_one
    pytest.importorskip("sncosmo")
    row = fit_one(cal[0], Config().lightcurve)
    assert row["calibrator_mu"] == cal[0].meta["calibrator_mu"]
