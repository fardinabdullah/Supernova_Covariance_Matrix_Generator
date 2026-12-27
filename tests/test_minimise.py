"""The search for the smallest chi2: exact derivatives, the same minimum as a general search, small samples."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import optimize

from sncov.config import Config
from sncov.cosmo import distance_modulus, fit_cosmology
from sncov.etacov import EtaCovariance
from sncov.paramfit import _Chi2, fit_alpha_beta

M, SETTINGS = -19.253, Config()


def _survey(n=60, zmax=0.9, seed=0, tilt=0.0):
    """(Matrix 1 of n supernovae in which every block is full, its 3n x 3n matrix); alpha 0.15, beta 3.0."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.03, zmax, n))
    size = np.tile([0.05, 0.15, 0.03], n)
    shared = rng.normal(size=(3 * n, 4)) * size[:, None] * 0.2  # four errors common to all, different for mb, x1, c
    big = np.diag(size**2) + shared @ shared.T
    big[::3, ::3] += np.diag(np.full(n, 0.1**2))  # scatter
    noise = rng.multivariate_normal(np.zeros(3 * n), big).reshape(n, 3)
    x1, c = rng.normal(0, 1, n), rng.normal(0, 0.1, n)
    mb = distance_modulus(z, None, 70.0, 0.3) + tilt * z + M - 0.15 * x1 + 3.0 * c
    table = pd.DataFrame(dict(name=[f"S{i}" for i in range(n)], z=z, mb=mb, x1=x1, c=c, mu_offset=0.0))
    table[["mb", "x1", "c"]] += noise
    part = {a + b: big[i::3, j::3] for i, a in enumerate("mxc") for j, b in enumerate("mxc")}
    blocks = {
        "v0": part["mm"],
        "va": part["xx"],
        "vb": part["cc"],
        "v0a": (part["mx"] + part["xm"]) / 2,
        "v0b": (part["mc"] + part["cm"]) / 2,
        "vab": (part["xc"] + part["cx"]) / 2,
    }
    return EtaCovariance(blocks, table, 0.15, 3.0, M), big


def _chi2_written_out(eta, big):
    """chi2(alpha, beta, Om0, M) straight from its definition: A big A^T, a matrix inverse, no shortcuts."""
    t, n = eta.table, len(eta.table)

    def chi2(p):
        A = np.zeros((n, 3 * n))
        A[range(n), range(0, 3 * n, 3)], A[range(n), range(1, 3 * n, 3)], A[range(n), range(2, 3 * n, 3)] = (
            1,
            p[0],
            -p[1],
        )
        r = (t.mb + p[0] * t.x1 - p[1] * t.c - p[3] - distance_modulus(t.z, None, 70.0, p[2])).to_numpy()
        return r @ np.linalg.inv(A @ big @ A.T) @ r

    return chi2


def _numerical(f, x, steps):
    """First and second derivatives of f by central differences."""
    e = np.diag(steps)
    first = np.array([(f(x + d) - f(x - d)) / (2 * d.sum()) for d in e])
    second = np.array(
        [[(f(x + a + b) - f(x + a - b) - f(x - a + b) + f(x - a - b)) / (4 * a.sum() * b.sum()) for a in e] for b in e]
    )
    return first, second


def test_derivatives_are_exact():
    eta, big = _survey(25)
    p = {"alpha": 0.21, "beta": 2.4, "Om0": 0.45}  # far from the minimum, so that every term counts
    t = _Chi2(eta, np.arange(25), SETTINGS.standardization, SETTINGS.fiducial).trial(p, True)
    f, x = _chi2_written_out(eta, big), np.array([*p.values(), M + t.shift])
    first, second = _numerical(f, x, [1e-3, 1e-2, 2e-3, 1e-3])
    assert t.chi2 == pytest.approx(f(x), rel=1e-10)
    size = np.sqrt(np.diag(second))
    assert np.allclose(t.first / size, first / size, atol=2e-3)
    assert np.allclose(t.second / np.outer(size, size), second / np.outer(size, size), atol=2e-3)


def test_same_alpha_and_beta_as_a_general_search():
    eta, big = _survey()
    fit = fit_alpha_beta(eta, SETTINGS.fit, SETTINGS.standardization, SETTINGS.fiducial)
    f = _chi2_written_out(eta, big)
    options = dict(xatol=1e-7, fatol=1e-9, maxiter=4000, maxfev=4000)
    m = optimize.minimize(f, [0.14, 3.1, 0.3, M], method="Nelder-Mead", options=options)
    error = np.sqrt(np.diag(2 * np.linalg.inv(_numerical(f, m.x, [1e-3, 1e-2, 2e-3, 1e-3])[1])))
    found = [*fit.params.values(), fit.nuisance["Om0"], fit.nuisance["M"]]
    quoted = [*fit.errors.values(), fit.nuisance_errors["Om0"], fit.nuisance_errors["M"]]
    assert fit.success and fit.chi2 == pytest.approx(m.fun, abs=1e-6)
    assert np.all(np.abs(found - m.x) < 1e-3 * error)
    assert np.allclose(quoted, error, rtol=2e-3)


@pytest.mark.parametrize("alpha, beta", [(0.0, 0.0), (0.5, 8.0), (-0.9, 0.1), (0.9, 9.9)])
def test_far_starting_values_lead_to_the_same_minimum(alpha, beta):
    eta, _ = _survey()
    near = fit_alpha_beta(eta, SETTINGS.fit, SETTINGS.standardization, SETTINGS.fiducial)
    far = fit_alpha_beta(eta, SETTINGS.fit, SimpleNamespace(alpha=alpha, beta=beta, M=M), SETTINGS.fiducial)
    assert far.success and near.success
    for k in ("alpha", "beta"):
        assert abs(far.params[k] - near.params[k]) < 1e-3 * near.errors[k]


@pytest.mark.parametrize("model", ["LCDM", "wCDM"])
def test_consistency_fit_equals_a_general_search(model):
    eta, big = _survey(120, 1.2)
    t, C = eta.table, eta.cov(0.15, 3.0)
    mu = eta.mu(0.15, 3.0, M)
    fit = fit_cosmology(t.z, mu, C, model=model)
    inverse, k = np.linalg.inv(C), len(fit.params)

    def f(p):
        r = mu - distance_modulus(t.z, None, 70.0, p[0], *p[2:]) - p[1]
        return r @ inverse @ r

    m = optimize.minimize(
        f, [0.3, 0.0, -1.0][:k], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000)
    )
    error = np.sqrt(np.diag(2 * np.linalg.inv(_numerical(f, m.x, [3e-4, 3e-4, 1e-3][:k])[1])))
    assert list(fit.params) == ["Om0", "dM", "w0"][:k] and fit.ndof == 120 - k and not fit.fixed
    assert np.all(np.abs(list(fit.params.values()) - m.x) < 1e-3 * error)
    assert np.allclose(list(fit.errors.values()), error, rtol=1e-3)
    r = mu - distance_modulus(t.z, None, 70.0, *[fit.params[x] for x in ("Om0", "w0")[: k - 1]]) - fit.params["dM"]
    assert np.allclose(fit.residuals, r)


def test_a_small_sample_does_not_pretend_to_know_omega_m():
    """Distances that would need a negative Omega_m: it is held, not reported as 0.01 with an error of zero."""
    eta, _ = _survey(24, 0.35, tilt=3.0)
    ab = fit_alpha_beta(eta, SETTINGS.fit, SETTINGS.standardization, SETTINGS.fiducial)
    assert ab.success and ab.nuisance["Om0"] == 0.3 and ab.nuisance_errors["Om0"] == 0 and ab.ndof == 24 - 3
    assert any("cannot tell Ωm" in x for x in ab.notes)
    for model, what in (("LCDM", "Ωm:"), ("wCDM", "Ωm and w:")):
        fit = fit_cosmology(eta.table.z, eta.mu(0.15, 3.0, M), eta.cov(0.15, 3.0), model=model)
        assert fit.fixed == ["Om0"] and fit.params["Om0"] == 0.3 and fit.ndof == 23 and what in fit.reason
        assert fit.errors["dM"] > 0
