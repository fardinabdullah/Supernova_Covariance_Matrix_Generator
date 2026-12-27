"""Single terms of Matrix 2 against values calculated here by hand, and fits that need each other."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sncov
from sncov.config import Config
from sncov.cosmo import C_KMS, dmu_dz
from sncov.covariance import MAX_SHARED_FRACTION, build_statistical, salt_to_distance
from sncov.schema import DataLevel, canonicalize, to_numeric_canonical
from sncov.simulate import simulate_distance_table, simulate_salt_sample

ROOT = Path(__file__).resolve().parents[1]
DEMO_B = ROOT / "demo" / "B_salt_parameters.FITRES"


def canon(df):
    return to_numeric_canonical(canonicalize(df))


@pytest.fixture(scope="module")
def sample():
    df = simulate_salt_sample({"A": (0.02, 0.4, 60), "B": (0.05, 0.7, 60)}, n_duplicates=0, seed=21)
    return df[(df["x1"].abs() < 2.8) & (df["c"].abs() < 0.28)].reset_index(drop=True)


# ------------------------------------------------------------------ errors of alpha and beta
def test_errors_of_published_alpha_beta_are_a_shared_error(tmp_path, sample):
    p = tmp_path / "t.csv"
    sample.to_csv(p, index=False)
    cfg = Config()
    cfg.fit.fit_alpha_beta = False
    plain = sncov.run([p], cfg, fit_cosmo=False)
    cfg.standardization.alpha_err, cfg.standardization.beta_err = 0.006, 0.075
    res = sncov.run([p], cfg, fit_cosmo=False)
    x1, c = sample["x1"].to_numpy(), sample["c"].to_numpy()
    by_hand = 0.006**2 * np.outer(x1, x1) + 0.075**2 * np.outer(c, c)
    np.testing.assert_allclose(res.covariance.cov - plain.covariance.cov, by_hand, atol=1e-12)
    assert {s.name for s in res.covariance.systematics if s.applied} >= {"alpha_error", "beta_error"}
    assert res.eta_cov.max_rel_diff < 1e-10  # Matrix 1 itself holds no alpha, beta error
    for k, v in plain.eta_cov.blocks.items():
        np.testing.assert_allclose(res.eta_cov.blocks[k], v, atol=1e-15)


def test_errors_of_fitted_alpha_beta_are_not_added_a_second_time(tmp_path, sample):
    p = tmp_path / "t.csv"
    sample.to_csv(p, index=False)
    plain = sncov.run([p], Config(), fit_cosmo=False)
    cfg = Config()
    cfg.standardization.alpha_err = 0.006
    cfg.systematics.append({"name": "beta_uncertainty", "type": "parameter", "parameter": "beta", "sigma": 0.075})
    res = sncov.run([p], cfg, fit_cosmo=False)
    assert res.alpha_beta["source"] == "fitted"
    np.testing.assert_allclose(res.covariance.cov, plain.covariance.cov, atol=1e-6)
    notes = {s.name: s.note for s in res.covariance.systematics if not s.applied}
    assert "already in the matrix" in notes["alpha_error"] and "already in the matrix" in notes["beta_uncertainty"]


def test_why_the_error_of_fitted_alpha_beta_is_already_in_the_matrix():
    """The argument in its simplest form, a straight-line fit, where everything can be written down.

    mu = mB + a x1 - b c has the error e.  A fit of (a, b, M) to the same data follows part of e, so the
    distances end up closer to the truth (covariance C - G P G^T), not farther away (C + G P G^T)."""
    rng = np.random.default_rng(4)
    n = 60
    G = np.column_stack([rng.normal(0, 1, n), -rng.normal(0, 0.1, n), np.ones(n)])  # shifts by a, b, M
    A = rng.normal(0, 0.03, (n, 5))
    C = np.diag(rng.uniform(0.1, 0.2, n) ** 2) + A @ A.T
    P = np.linalg.inv(G.T @ np.linalg.solve(C, G))
    e = rng.multivariate_normal(np.zeros(n), C, size=20000)
    fit = e @ np.linalg.solve(C, G) @ P  # what the fit makes of the errors
    left = e - fit @ G.T
    C_left = left.T @ left / len(e)
    assert np.abs(C_left - (C - G @ P @ G.T)).max() < 0.04 * np.diag(C).max()
    size = lambda M: np.trace(np.linalg.solve(C, M)) / n  # 1 = as large as the matrix C says
    assert size(C_left) == pytest.approx(1 - 3 / n, abs=0.005)  # slightly less than C, by 3 fitted numbers
    assert size(C + G @ P @ G.T) > 1  # adding the term goes the wrong way


# ------------------------------------------------------------------ sigma_int and alpha, beta fitted together
def test_scatter_and_alpha_beta_agree_with_each_other(tmp_path, sample):
    p = tmp_path / "t.csv"
    sample.to_csv(p, index=False)
    cfg = Config()
    cfg.standardization.sigma_int = "fit"
    cfg.systematics = []
    a = sncov.run([p], cfg)
    cfg.standardization.alpha, cfg.standardization.beta = 0.05, 2.0  # a poor start
    b = sncov.run([p], cfg)
    for s in ("A", "B"):
        assert a.scatter_fit.values[s] == pytest.approx(b.scatter_fit.values[s], abs=0.004)
    assert a.alpha_beta["alpha"] == pytest.approx(b.alpha_beta["alpha"], abs=0.002)
    assert a.alpha_beta["beta"] == pytest.approx(b.alpha_beta["beta"], abs=0.03)
    assert any("fitting α, β again" in line for line in b.log)
    # the matrix holds the final scatter of each survey, and with it chi2/dof is 1
    used = np.sqrt(np.diag(b.covariance.stat_components["intrinsic"]))
    np.testing.assert_allclose(used, b.covariance.table["survey"].map(b.scatter_fit.values), rtol=1e-6)
    assert 0.93 < b.cosmology.chi2_red < 1.07


# ------------------------------------------------------------------ the same supernova in two surveys
def test_simulated_second_measurement_is_independent():
    df = simulate_salt_sample({"A": (0.05, 0.3, 700)}, n_duplicates=700, seed=5)
    first, second = df.iloc[:700].set_index("CID"), df.iloc[700:].set_index("CID")
    second = second.loc[first.index]
    for col, err in (("mB", "mBERR"), ("x1", "x1ERR"), ("c", "cERR")):
        pull = (second[col] - first[col]) / (np.sqrt(2) * first[err])
        assert pull.astype(float).std() == pytest.approx(1.0, abs=0.08)  # 0.71 if the noise were copied
    r = np.corrcoef(
        (second["mB"] - first["mB"]).astype(float) / first["mBERR"],
        (second["c"] - first["c"]).astype(float) / first["cERR"],
    )
    assert r[0, 1] == pytest.approx(0.4, abs=0.1)  # the correlation of the covariance is kept


def test_shared_velocity_is_not_larger_than_the_redshift_error(sample):
    """When the redshift error already holds the velocity, two measurements share at most that error."""
    df = canon(pd.concat([sample.iloc[:1], sample.iloc[:1].assign(SURVEY="B")]).assign(zHDERR=2e-4))
    cfg = Config()
    cfg.uncertainties.zerr_includes_vpec = True
    comps, dups, _ = build_statistical(df, DataLevel.SALT, cfg)
    z = df["z"].iloc[0]
    v = abs(dmu_dz([z])[0]) * 2e-4
    assert v < abs(dmu_dz([z])[0]) * (1 + z) * 250 / C_KMS and len(dups) == 1
    want = 0.10**2 + (0.055 * z) ** 2 + v**2
    np.testing.assert_allclose(comps["duplicates"], [[0, want], [want, 0]], rtol=1e-12)
    assert np.linalg.eigvalsh(sum(comps.values())).min() > 0


def test_shared_error_never_exceeds_the_quoted_error_of_a_distance_table():
    df = canon(
        pd.DataFrame(
            {
                "name": ["X", "X", "Y"],
                "z": [0.03, 0.03, 0.2],
                "mu": [35.6, 35.7, 39.9],
                "mu_err": [0.05, 0.12, 0.15],
                "survey": ["A", "B", "A"],
            }
        )
    )  # 0.05 is below sigma_int
    comps, dups, notes = build_statistical(df, DataLevel.DISTANCE, Config())
    C = sum(comps.values())
    np.testing.assert_allclose(np.diag(C), [0.05**2, 0.12**2, 0.15**2])  # the quoted errors stay
    rho = C[0, 1] / (0.05 * 0.12)
    assert rho == pytest.approx(MAX_SHARED_FRACTION, abs=1e-9) and C[0, 2] == 0
    assert np.linalg.eigvalsh(C).min() > 0 and any("limited to 90%" in n for n in notes) and len(dups) == 1


# ------------------------------------------------------------------ parameters and distances mixed
def test_parameters_turned_into_distances_keep_all_their_errors(tmp_path, sample):
    cfg = Config()
    cfg.standardization.sigma_int = {"default": 0.1, "B": 0.14}
    df = canon(sample)
    got = salt_to_distance(df, cfg)
    comps, _, _ = build_statistical(df, DataLevel.SALT, cfg)
    np.testing.assert_allclose(got["mu_err"] ** 2, np.diag(sum(comps.values())), rtol=1e-12)
    cfg.uncertainties.level_c_err_is_total = False  # the other terms are added later
    np.testing.assert_allclose(salt_to_distance(df, cfg)["mu_err"] ** 2, np.diag(comps["light_curve"]), rtol=1e-12)
    # through the whole pipeline: the diagonal of the statistical part is the same as for the parameters alone
    cfg = Config()
    cfg.fit.enabled = False
    sample.iloc[:40].to_csv(tmp_path / "b.csv", index=False)
    simulate_distance_table(sample.iloc[40:]).to_csv(tmp_path / "c.csv", index=False)
    alone = sncov.run([tmp_path / "b.csv"], cfg, fit_cosmo=False).covariance
    mixed = sncov.run([tmp_path / "b.csv", tmp_path / "c.csv"], cfg, fit_cosmo=False)
    np.testing.assert_allclose(np.diag(mixed.covariance.cov_stat)[:40], np.diag(alone.cov_stat), rtol=1e-6)
    assert any("from the settings" in line for line in mixed.log)


# ------------------------------------------------------------------ merging
def test_merging_keeps_the_published_alpha_beta(tmp_path, sample):
    base = simulate_distance_table(simulate_salt_sample({"OLD": (0.02, 0.6, 40)}, n_duplicates=0, seed=33))
    base["name"] = "P" + base["name"].astype(str)
    base.to_csv(tmp_path / "base.csv", index=False)
    from sncov.export import write_cov

    C_base = np.diag(base["sigma_mu"] ** 2) + 1e-4
    write_cov(tmp_path / "base.cov", C_base)
    p = tmp_path / "new.csv"
    sample.to_csv(p, index=False)
    files = [tmp_path / "base.csv", tmp_path / "base.cov"]
    auto = sncov.run([p], Config(), base=files, fit_cosmo=False)
    assert auto.alpha_beta == {"alpha": 0.148, "beta": 3.112, "source": "settings"}
    assert auto.ab_fit is not None and any("made with published values" in line for line in auto.log)
    cfg = Config()
    cfg.fit.fit_alpha_beta = True  # asked for: fitted all the same
    assert sncov.run([p], cfg, base=files, fit_cosmo=False).alpha_beta["source"] == "fitted"
    # the published block and the new block are unchanged inside the merged matrix
    np.testing.assert_allclose(auto.merged.cov[:40, :40], C_base, rtol=1e-9)
    np.testing.assert_allclose(auto.merged.cov[40:, 40:], auto.covariance.cov, atol=1e-12)
