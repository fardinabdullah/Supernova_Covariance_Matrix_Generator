"""The direct method: distances straight from the light curves (MLCS2k2), without alpha, beta."""

import numpy as np
import pandas as pd
import pytest

import sncov
from sncov.config import Config, Cuts, LightCurveFit
from sncov.cosmo import distance_modulus
from sncov.pipeline import PipelineError
from sncov.quality import apply_cuts
from sncov.readers import LightCurve
from sncov.schema import DataLevel

BANDS = ("sdssg", "sdssr", "sdssi")


def simulate(n, seed=0, z_range=(0.02, 0.1), H0=73.0, snr=40.0, sigma_int=0.0, zero=0.0, mw=0.05):
    """Light curves drawn from the MLCS2k2 model itself; ``zero`` shifts the zero point of all distances."""
    from sncov.direct import make_model

    rng, cfg = np.random.default_rng(seed), LightCurveFit(method="direct")
    m, out, truth = make_model(cfg), [], []
    for i in range(n):
        z = rng.uniform(*z_range)
        mu, delta, av = float(distance_modulus([z], None, H0, 0.3)[0]), rng.uniform(-0.25, 0.5), rng.exponential(0.33)
        m.set(
            z=z,
            t0=60000.0,
            delta=delta,
            hostebv=av / cfg.direct_host_rv,
            mwebv=mw,
            amplitude=10 ** (-0.4 * (mu + zero + rng.normal(0, sigma_int))),
        )
        t = 60000.0 + np.arange(-9, 42, 3.0) * (1 + z)
        rows = []
        for b in BANDS:
            f = m.bandflux(b, t, zp=27.5, zpsys="ab")
            e = np.full(len(t), f.max() / snr)
            rows.append(
                pd.DataFrame(
                    {"time": t, "band": b, "flux": f + rng.normal(0, e), "fluxerr": e, "zp": 27.5, "zpsys": "ab"}
                )
            )
        meta = dict(z=z, zhel=z, mwebv=mw, survey="NEW")
        out.append(LightCurve(f"SN{i:03d}", pd.concat(rows, ignore_index=True), meta))
        truth.append((mu + zero, delta, av))
    return out, np.array(truth)


def loaded(lcs):
    from sncov.readers import LoadedTable

    df = pd.concat([lc.data.assign(name=lc.name) for lc in lcs], ignore_index=True)
    return LoadedTable(df, DataLevel.LIGHTCURVE, "simulated", "test", lightcurves=lcs)


# ---------------------------------------------------------------- without the model
def test_method_name_is_checked():
    assert Config.from_dict({"lightcurve": {"method": "direct"}}).lightcurve.method == "direct"
    with pytest.raises(ValueError, match="salt or direct"):
        Config.from_dict({"lightcurve": {"method": "mlcs"}})


def test_cuts_on_dust_and_shape_only_touch_direct_fits():
    df = pd.DataFrame(
        {"name": list("abcd"), "z": 0.05, "mu": 36.0, "mu_err": 0.1, "t0_err": 0.1, "fitprob": [0.5, 0.5, 0.5, 1e-9]}
    )
    assert len(apply_cuts(df, Cuts(), DataLevel.DISTANCE)[0]) == 4  # a published distance table: untouched
    df["mlcs_av"], df["mlcs_delta"] = [0.1, 2.0, 0.1, 0.1], [0.0, 0.0, 1.2, 0.0]
    kept, removed = apply_cuts(df, Cuts(), DataLevel.DISTANCE)
    assert list(kept["name"]) == ["a"] and len(removed) == 3


# ---------------------------------------------------------------- with the model
@pytest.mark.network
def test_model_flux_agrees_with_sncosmo():
    from sncov.direct import _BandTables, make_model

    cfg = LightCurveFit(method="direct")
    z, t0 = 0.06, 60000.0
    tab = _BandTables([(b, "ab") for b in BANDS], z, 0.08, cfg)
    m = make_model(cfg)
    t = t0 + np.arange(-8, 40, 2.3)
    for delta, av in ((-0.2, 0.0), (0.13, 0.47), (0.6, 1.33)):
        m.set(z=z, t0=t0, amplitude=1.0, delta=delta, hostebv=av / cfg.direct_host_rv, mwebv=0.08)
        for b in BANDS:
            ours = tab.flux((b, "ab"), t, np.full(len(t), 27.5), [t0], np.array([delta]), np.array([av]))[0, :, 0, 0]
            theirs = m.bandflux(b, t, zp=27.5, zpsys="ab")
            assert np.max(np.abs(ours - theirs)) < 2e-3 * theirs.max()


@pytest.mark.network
def test_fit_finds_the_true_distance_and_its_error():
    from sncov.direct import fit_one_direct

    lcs, truth = simulate(24, seed=3)
    cfg = LightCurveFit(method="direct", direct_model_err=0.0)
    fits = pd.DataFrame([fit_one_direct(lc, cfg) for lc in lcs])
    assert (fits["status"] == "ok").all(), fits["message"].tolist()
    pull = (fits["mu"] - truth[:, 0]) / fits["mu_err"]
    assert abs(pull.mean()) < 0.7 and 0.6 < pull.std() < 1.4
    assert np.median(np.abs(fits["mlcs_delta"] - truth[:, 1])) < 0.05
    assert 0.8 < (fits["chi2"] / fits["ndof"]).mean() < 1.2
    # both a fainter shape and more dust mean a smaller distance; for the dust this holds at a fixed shape,
    # because Delta and A_V also trade off against each other
    assert (fits["cov_mu_delta"] < 0).all()
    assert (fits["cov_mu_av"] - fits["cov_mu_delta"] * fits["cov_delta_av"] / fits["mlcs_delta_err"] ** 2 < 0).all()
    # more Milky Way dust than assumed: the supernova is closer, but the host dust takes part of the change
    assert np.isfinite(fits["dmu_debv"]).all()


@pytest.mark.network
def test_matrix_from_direct_distances():
    lcs, _ = simulate(30, seed=5, sigma_int=0.08, zero=0.31)  # an arbitrary zero point
    cfg = Config()
    cfg.lightcurve.method = "direct"
    res = sncov.run([loaded(lcs)], cfg)
    assert res.method == "direct" and res.level is DataLevel.DISTANCE
    assert res.eta_cov is None and res.alpha_beta == {} and res.ab_fit is None
    cov = res.covariance
    assert cov.validation.passed
    # the fit error alone is not the total: the physical terms are added, and shared errors link supernovae
    assert {"distance_error", "intrinsic", "lensing", "peculiar_velocity"} <= set(cov.stat_components)
    assert np.all(cov.cov[~np.eye(cov.n, dtype=bool)] > 0)
    # the zero point does not enter the errors: shifting every distance leaves the matrix as it is
    lcs2, _ = simulate(30, seed=5, sigma_int=0.08, zero=0.0)
    res2 = sncov.run([loaded(lcs2)], cfg)
    assert np.allclose(res2.covariance.cov, cov.cov, atol=2e-5)
    assert np.allclose(res2.covariance.table["mu"] + 0.31, cov.table["mu"], atol=0.01)


@pytest.mark.network
def test_direct_distances_are_not_mixed_with_a_table(salt_csv):
    lcs, _ = simulate(3)
    cfg = Config()
    cfg.lightcurve.method = "direct"
    with pytest.raises(PipelineError, match="zero point"):
        sncov.run([loaded(lcs), salt_csv], cfg)
