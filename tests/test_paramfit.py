"""The (mB, x1, c) covariance blocks and the fit of alpha and beta."""

from pathlib import Path

import numpy as np
import pytest

import sncov
from sncov.config import Config
from sncov.etacov import EtaCovariance
from sncov.systematics import combine_ab

ROOT = Path(__file__).resolve().parents[1]
DEMO_B = ROOT / "demo" / "B_salt_parameters.FITRES"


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
    d = rng.normal(size=(3, 5))  # rows: d_m, d_x, d_c of one systematic
    a, b = 0.14, 3.1
    blocks = {
        "v0": np.outer(d[0], d[0]),
        "va": np.outer(d[1], d[1]),
        "vb": np.outer(d[2], d[2]),
        "v0a": (np.outer(d[0], d[1]) + np.outer(d[1], d[0])) / 2,
        "v0b": (np.outer(d[0], d[2]) + np.outer(d[2], d[0])) / 2,
        "vab": (np.outer(d[1], d[2]) + np.outer(d[2], d[1])) / 2,
    }
    dmu = d[0] + a * d[1] - b * d[2]
    assert np.allclose(combine_ab(blocks, a, b), np.outer(dmu, dmu))


def test_eta_covariance_save_load(demo_b, tmp_path):
    p = demo_b.eta_cov.save(tmp_path / "eta.npz")
    e = EtaCovariance.load(p)
    assert np.allclose(e.cov(0.15, 3.0), demo_b.eta_cov.cov(0.15, 3.0))
    assert list(e.table["name"]) == list(demo_b.eta_cov.table["name"])


def test_fit_recovers_simulated_parameters(demo_b):
    # demo B was simulated with alpha 0.148, beta 3.112, Omega_m 0.3
    f = demo_b.ab_fit
    assert f is not None and f.success
    assert abs(f.params["alpha"] - 0.148) < 3 * f.errors["alpha"]
    assert abs(f.params["beta"] - 3.112) < 3 * f.errors["beta"]
    assert abs(f.nuisance["Om0"] - 0.3) < 3 * f.nuisance_errors["Om0"]
    assert set(f.params) == {"alpha", "beta"}
    assert 0.8 < f.chi2_red < 1.2


def test_fit_can_be_switched_off():
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.enabled = False
    assert sncov.run([str(DEMO_B)], cfg).ab_fit is None


def test_final_distances_and_matrix_use_fitted_alpha_beta(demo_b):
    r, ab = demo_b, demo_b.alpha_beta
    assert ab["source"] == "fitted"
    assert ab["alpha"] == r.ab_fit.params["alpha"] and ab["beta"] == r.ab_fit.params["beta"]
    t, M = r.covariance.table, r.config.standardization.M
    assert np.allclose(r.eta_cov.mu(ab["alpha"], ab["beta"], M), t["mu"].to_numpy(), atol=1e-10)
    assert r.eta_cov.max_rel_diff < 1e-10 and r.covariance.validation.passed
    assert r.provenance["alpha_beta_used"] == ab
    assert r.config.standardization.alpha == 0.148  # the user's settings are not changed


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
    assert r.ab_fit.errors["alpha"] > 0  # still fitted, only not applied
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.min_sn = 1000
    r = sncov.run([str(DEMO_B)], cfg)
    assert r.alpha_beta["source"] == "settings" and r.ab_fit is None
    assert any("1000 are needed" in line for line in r.log)  # and the reason is given


def test_eta_correlation_matrix(demo_b):
    C = demo_b.eta_cov.correlation([0, 5, 9])
    assert C.shape == (9, 9) and np.allclose(C, C.T) and np.allclose(np.diag(C), 1)


TRUTH = {"alpha": 0.165, "beta": 2.9}  # not the defaults of the tool


def _survey(path, seed, n=200, H0=70.0):
    """A SALT table with velocities and scatter, simulated with TRUTH."""
    import pandas as pd

    from sncov.cosmo import distance_modulus

    rng = np.random.default_rng(seed)
    z = rng.uniform(0.015, 0.6, n)
    x1, c = rng.normal(0, 1, n), rng.normal(0, 0.08, n)
    mb = (
        distance_modulus(z, None, H0, 0.3)
        - 19.32
        - TRUTH["alpha"] * x1
        + TRUTH["beta"] * c
        + rng.normal(0, 0.10, n)
        + rng.normal(0, 0.055, n) * z
    )
    pd.DataFrame(
        {
            "CID": [f"S{i}" for i in range(n)],
            "zHD": z + rng.normal(0, 250 / 299792.458, n) * (1 + z),
            "mB": mb + rng.normal(0, 0.03, n),
            "mBERR": 0.03,
            "x1": x1 + rng.normal(0, 0.1, n),
            "x1ERR": 0.1,
            "c": c + rng.normal(0, 0.02, n),
            "cERR": 0.02,
        }
    ).to_csv(path, index=False)
    cfg = Config()
    cfg.systematics = []
    cfg.cuts.enabled = False
    return sncov.run([str(path)], cfg, fit_cosmo=False)


def test_alpha_and_beta_recover_the_truth(tmp_path):
    f = [_survey(tmp_path / "s.csv", s).ab_fit for s in range(8)]
    for k in TRUTH:
        mean, err = np.mean([x.params[k] for x in f]), np.mean([x.errors[k] for x in f])
        assert abs(mean - TRUTH[k]) < 1.5 * err  # 8 surveys: the mean itself is good to 0.35 err
        assert np.std([x.params[k] for x in f]) < 2 * err


def test_true_expansion_rate_does_not_matter(tmp_path):
    """Another H0 moves all distances together: alpha, beta and the matrix stay the same."""
    a, b = _survey(tmp_path / "a.csv", 3), _survey(tmp_path / "b.csv", 3, H0=60.0)
    assert a.ab_fit.params["alpha"] == pytest.approx(b.ab_fit.params["alpha"], abs=1e-4)
    assert a.ab_fit.params["beta"] == pytest.approx(b.ab_fit.params["beta"], abs=1e-3)
    assert np.allclose(a.covariance.cov, b.covariance.cov, atol=1e-6)


def test_nearby_supernovae_stay_in_the_matrix_but_not_in_the_fit(demo_b):
    cfg = Config.from_yaml(ROOT / "demo" / "survey_config.yaml")
    cfg.fit.z_min = 0.05
    r = sncov.run([str(DEMO_B)], cfg)
    near = int((r.covariance.table["z"] <= 0.05).sum())
    assert near > 0 and r.ab_fit.n_sn == r.covariance.n - near and r.covariance.n == demo_b.covariance.n


def test_each_supernova_has_its_own_matrix(tmp_path, salt_df):
    """The 3x3 blocks are the input ones, sit unchanged in Matrix 1 except for added variance, and are exported."""
    import pandas as pd

    f = tmp_path / "s.csv"
    salt_df.to_csv(f, index=False)
    res = sncov.run([str(f)], fit_cosmo=False)
    e, t = res.eta_cov, res.covariance.table
    np.testing.assert_allclose(
        np.sqrt(e.lc_blocks[:, [0, 1, 2], [0, 1, 2]]), t[["mb_err", "x1_err", "c_err"]], rtol=1e-6
    )
    d = e.per_supernova()
    for i in (0, 7):
        C = e.covariance([i])
        assert np.linalg.eigvalsh(C - e.lc_blocks[i]).min() > -1e-12  # other errors only add
        np.testing.assert_allclose(
            [d["all_var_mb"][i], d["all_cov_mb_c"][i], d["all_cov_x1_c"][i]], [C[0, 0], C[0, 2], C[1, 2]]
        )
    out = pd.read_csv(res.export_data(tmp_path / "o")["eta_per_sn"])
    assert len(out) == len(t) and np.allclose(out["lc_var_c"], d["lc_var_c"], rtol=1e-6)
