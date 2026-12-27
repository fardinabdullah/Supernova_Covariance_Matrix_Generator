"""Magnitude systems, survey labels, SNANA scale and parallel light-curve fitting."""

import multiprocessing
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sncov.config import LightCurveFit
from sncov.lightcurve import _start_file_hidden, fit_all, n_workers, resolve_zpsys
from sncov.readers import LoadedTable, load

DEMO = Path(__file__).resolve().parents[1] / "demo"


def test_zpsys_priority():
    cfg = LightCurveFit(band_zpsys={"CSP-B/e": "bd17", "CSP-*": "csp"}, zpsys="ab")
    assert resolve_zpsys("CSP-B/e", "", cfg) == "bd17"  # exact name wins
    assert resolve_zpsys("CSP-g/b", "ab", cfg) == "csp"  # then wildcard, over the file's value
    assert resolve_zpsys("sdssg", "VEGA", cfg) == "vega"  # then the file
    assert resolve_zpsys("sdssg", "", cfg) == "ab"  # then the default


def test_worker_count(monkeypatch):
    assert n_workers(LightCurveFit(n_jobs=1), 100) == 1
    assert n_workers(LightCurveFit(n_jobs=4), 3) == 1  # too few to be worth starting processes
    assert n_workers(LightCurveFit(n_jobs=4), 100) == 4
    monkeypatch.setitem(multiprocessing.current_process()._config, "daemon", True)
    assert n_workers(LightCurveFit(n_jobs=4), 100) == 1  # a worker of multiprocessing.Pool may not start processes


@pytest.mark.network
def test_a_plain_script_can_fit_light_curves(tmp_path):
    """The example of the README, saved as a file without ``if __name__ == "__main__":``. On Windows and macOS each
    worker would run it again; that must not happen, and the start file must be known again afterwards."""
    pytest.importorskip("sncosmo")
    try:
        fit_all(load(DEMO / "A_raw_lightcurves.csv")[0].lightcurves[:1], LightCurveFit())
    except Exception as e:
        pytest.skip(f"SALT3 model unavailable: {e}")
    script = tmp_path / "example.py"
    script.write_text(
        "import sncov\n"
        "print('the script runs')\n"
        "config = sncov.Config()\n"
        "config.lightcurve.n_jobs = 2\n"
        f"result = sncov.run([{str(DEMO / 'A_raw_lightcurves.csv')!r}], config)\n"
        "print('matrix', result.covariance.cov.shape, result.covariance.validation.passed)\n",
        encoding="utf-8",
    )
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=400)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.count("the script runs") == 1 and "matrix (8, 8) True" in out.stdout


def test_the_start_file_is_hidden_only_for_a_moment():
    main = vars(sys.modules["__main__"])
    before = {k: main[k] for k in ("__file__", "__spec__") if k in main}
    with pytest.raises(RuntimeError), _start_file_hidden():
        assert main["__file__"] is None and main["__spec__"] is None
        raise RuntimeError("an error must not leave it hidden")
    assert {k: main[k] for k in ("__file__", "__spec__") if k in main} == before


def test_subsurvey_vpec_and_undefined_values(tmp_path):
    from astropy.table import Table

    Table(
        {
            "MJD": np.arange(4.0),
            "BAND": np.array(["g", "r", "g", "r"]),
            "FLUXCAL": np.ones(4) * 10,
            "FLUXCALERR": np.ones(4),
        }
    ).write(tmp_path / "Y_PHOT.FITS")
    Table(
        {
            "SNID": np.array(["A", "B"]),
            "SUBSURVEY": np.array(["CSP   ", "CFA3K "]),
            "PTROBS_MIN": np.array([1, 3]),
            "PTROBS_MAX": np.array([2, 4]),
            "REDSHIFT_HELIO": np.array([0.02, 0.03]),
            "VPEC_ERR": np.array([250.0, 150.0]),
            "HOSTGAL_LOGMASS": np.array([10.5, -9.0]),
        }
    ).write(tmp_path / "Y_HEAD.FITS")
    a, b = [x for x in load(tmp_path / "Y_HEAD.FITS") if isinstance(x, LoadedTable)][0].lightcurves
    assert (a.meta["survey"], b.meta["survey"]) == ("CSP", "CFA3K") and b.meta["vpec_err"] == 150.0
    assert a.meta["host_logmass"] == 10.5 and "host_logmass" not in b.meta  # -9 = undefined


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
