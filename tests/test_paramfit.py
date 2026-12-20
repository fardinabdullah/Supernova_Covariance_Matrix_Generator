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
    s = demo_b.config.standardization
    # the blocks give back the distances and the matrix at the configured alpha, beta
    assert np.allclose(e.mu(s.alpha, s.beta, s.M), demo_b.covariance.table["mu"].to_numpy(), atol=1e-10)
    C = e.cov(s.alpha, s.beta)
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
