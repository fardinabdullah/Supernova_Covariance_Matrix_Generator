"""Magnitude systems, survey labels, SNANA scale and parallel light-curve fitting."""
import numpy as np
import pytest

from sncov.config import LightCurveFit
from sncov.lightcurve import fit_all, n_workers, resolve_zpsys
from sncov.readers import LoadedTable, load


def test_zpsys_priority():
    cfg = LightCurveFit(band_zpsys={"CSP-B/e": "bd17", "CSP-*": "csp"}, zpsys="ab")
    assert resolve_zpsys("CSP-B/e", "", cfg) == "bd17"       # exact name wins
    assert resolve_zpsys("CSP-g/b", "ab", cfg) == "csp"      # then wildcard, over the file's value
    assert resolve_zpsys("sdssg", "VEGA", cfg) == "vega"     # then the file
    assert resolve_zpsys("sdssg", "", cfg) == "ab"           # then the default


def test_worker_count():
    assert n_workers(LightCurveFit(n_jobs=1), 100) == 1
    assert n_workers(LightCurveFit(n_jobs=4), 3) == 1        # too few to be worth starting processes
    assert n_workers(LightCurveFit(n_jobs=4), 100) == 4


def test_subsurvey_vpec_and_undefined_values(tmp_path):
    from astropy.table import Table
    Table({"MJD": np.arange(4.0), "BAND": np.array(["g", "r", "g", "r"]), "FLUXCAL": np.ones(4) * 10,
           "FLUXCALERR": np.ones(4)}).write(tmp_path / "Y_PHOT.FITS")
    Table({"SNID": np.array(["A", "B"]), "SUBSURVEY": np.array(["CSP   ", "CFA3K "]),
           "PTROBS_MIN": np.array([1, 3]), "PTROBS_MAX": np.array([2, 4]),
           "REDSHIFT_HELIO": np.array([0.02, 0.03]), "VPEC_ERR": np.array([250.0, 150.0]),
           "HOSTGAL_LOGMASS": np.array([10.5, -9.0])}).write(tmp_path / "Y_HEAD.FITS")
    a, b = [x for x in load(tmp_path / "Y_HEAD.FITS") if isinstance(x, LoadedTable)][0].lightcurves
    assert (a.meta["survey"], b.meta["survey"]) == ("CSP", "CFA3K") and b.meta["vpec_err"] == 150.0
    assert a.meta["host_logmass"] == 10.5 and "host_logmass" not in b.meta      # -9 = undefined


@pytest.mark.network
def test_parallel_equals_serial_and_snana_scale(tmp_path):
    pytest.importorskip("sncosmo")
    from sncov.simulate import simulate_lightcurves
    try:
        df = simulate_lightcurves(n=5, seed=8)
    except Exception as e:
        pytest.skip(f"SALT3 model unavailable: {e}")
    p = tmp_path / "lc.csv"
    df.to_csv(p, index=False)
    lcs = load(p)[0].lightcurves
    serial, _ = fit_all(lcs, LightCurveFit(n_jobs=1))
    par, _ = fit_all(lcs, LightCurveFit(n_jobs=2))
    assert list(par["name"]) == list(serial["name"])
    np.testing.assert_allclose(par["mb"], serial["mb"], atol=1e-6)
    # SNANA scale is 0.27 mag brighter than sncosmo; errors and covariances of mB do not change
    raw, _ = fit_all(lcs, LightCurveFit(n_jobs=1, snana_mag_offset=0.0))
    np.testing.assert_allclose(raw["mb"] - serial["mb"], 0.27, atol=1e-9)
    np.testing.assert_allclose(raw["mb_err"], serial["mb_err"])
    np.testing.assert_allclose(raw["cov_mb_c"], serial["cov_mb_c"])
