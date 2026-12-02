"""Build timing, runtime estimate, and per-sample sigma_int fitting."""
import numpy as np
import pandas as pd
import pytest

import sncov
import sncov.estimate as est
from sncov.config import Config
from sncov.simulate import simulate_salt_sample
from sncov.timing import StageTimer, format_seconds


def test_format_and_timer():
    assert format_seconds(0.123) == "0.12 s" and format_seconds(12.34) == "12.3 s"
    assert format_seconds(125) == "2 min 05 s"
    t = StageTimer()
    with t.stage("a"):
        sum(range(10000))
    t.add("b", 1.5)
    assert set(t.stages) == {"a", "b"} and t.total >= 1.5 and "b 1.5 s" in t.summary()


def test_run_records_timings_and_provenance(tmp_path, salt_csv):
    res = sncov.run([salt_csv])
    for stage in ("read", "quality cuts", "covariance & validation", "consistency check"):
        assert stage in res.timings
    assert res.build_seconds > 0 and res.provenance["build_s"] > 0
    res.export(tmp_path / "o")
    assert "export" in res.timings
    import json
    prov = json.loads((tmp_path / "o" / "provenance.json").read_text())
    assert "export" in prov["timings_s"] and prov["total_s"] >= prov["build_s"]


def test_estimate_scales_and_learns():
    small = est.estimate_runtime(100)
    big = est.estimate_runtime(3000)
    assert 0 < small.total < big.total
    lc = est.estimate_runtime(100, n_lc=100, n_points=6000)
    dense = est.estimate_runtime(100, n_lc=100, n_points=60000)
    par = est.estimate_runtime(100, n_lc=100, n_points=60000, n_workers=4)
    assert small.total < lc.total < dense.total          # cost follows the number of points ...
    assert par.total < dense.total / 2                   # ... and is shared between workers
    assert small.learned_stages == 0 and "under a second" != big.text()
    # a run that took 3x the prediction pulls the next estimate up for that stage
    feats = small.features
    pred = small.stages["export"]
    est.record_run(feats, {"export": 3 * pred})
    again = est.estimate_runtime(100)
    assert again.learned_stages == 1
    assert again.stages["export"] == pytest.approx(3 * pred, rel=0.05)


def test_sigma_int_fit_recovers_per_sample_scatter(tmp_path):
    # two surveys with very different true intrinsic scatter
    a = simulate_salt_sample({"QUIET": (0.02, 0.6, 300)}, sigma_int=0.06, n_duplicates=0, seed=11)
    b = simulate_salt_sample({"NOISY": (0.02, 0.6, 300)}, sigma_int=0.20, n_duplicates=0, seed=12)
    b["CID"] = "N" + b["CID"]
    p = tmp_path / "two.csv"
    pd.concat([a, b]).to_csv(p, index=False)
    cfg = Config(); cfg.standardization.sigma_int = "fit"; cfg.systematics = []
    res = sncov.run([p], cfg)
    f = res.scatter_fit
    assert f is not None and f.converged
    assert abs(f.values["QUIET"] - 0.06) < 0.03 and abs(f.values["NOISY"] - 0.20) < 0.04
    assert 0.9 < res.cosmology.chi2_red < 1.1
    assert "fitted_sigma_int" in res.provenance
    # config_used keeps "fit" (re-running reproduces the same values)
    assert res.config.standardization.sigma_int == "fit"


def test_sigma_int_fit_not_applied_to_total_errors(tmp_path, dist_df):
    p = tmp_path / "c.csv"; dist_df.to_csv(p, index=False)
    cfg = Config(); cfg.standardization.sigma_int = "fit"
    res = sncov.run([p], cfg, fit_cosmo=False)
    assert res.scatter_fit is None and any("not applied" in l for l in res.log)
