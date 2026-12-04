"""End-to-end runs, merge, config and CLI."""
from importlib import resources

import numpy as np
import pytest

import sncov
from sncov.cli import main as cli_main
from sncov.config import Config
from sncov.export import write_cov
from sncov.readers import load


def test_run_level_b_and_export(tmp_path, salt_csv):
    res = sncov.run([salt_csv])
    assert res.level is sncov.DataLevel.SALT
    assert res.covariance.validation.passed
    assert res.cosmology is not None and abs(res.cosmology.params["Om0"] - 0.3) < 0.1
    files = res.export(tmp_path / "out", formats=("cov", "cov_parts", "npz", "fits", "csv"))
    for k in ("cov_total", "cov_stat", "cov_sys", "npz", "fits", "csv", "report", "provenance", "config", "table"):
        assert files[k].exists()
    # defaults: the large optional text files are not written, the compact formats are
    dflt = res.export(tmp_path / "dflt")
    assert "csv" not in dflt and "cov_stat" not in dflt and dflt["npz"].exists()
    z = np.load(dflt["npz"])
    assert "cov_stat" in z and "cov_sys" in z
    # components stored compactly but exactly
    diag_keys = [k for k in z.files if k.endswith("_diag")]
    assert diag_keys, z.files
    vec_keys = [k for k in z.files if k.endswith("_vectors")]
    for k in vec_keys:
        name = k[: -len("_vectors")]
        s_ = next(s for s in res.covariance.systematics if f"sys_{s.name}" == name)
        np.testing.assert_allclose(z[k] @ z[k].T, s_.matrix, atol=1e-14)
    m = load(files["cov_total"])[0].matrix
    np.testing.assert_allclose(m, res.covariance.cov, rtol=1e-9)
    prov = (tmp_path / "out" / "provenance.json").read_text()
    assert "sha256" in prov
    # the saved config reproduces the run exactly
    res2 = sncov.run([salt_csv], Config.from_yaml(files["config"]))
    np.testing.assert_array_equal(res2.covariance.cov, res.covariance.cov)


def test_level_c_with_supplied_total(tmp_path, dist_df):
    p = tmp_path / "hd.csv"; dist_df.to_csv(p, index=False)
    n = len(dist_df)
    C = np.diag(dist_df["sigma_mu"].to_numpy() ** 2) + 1e-4
    cp = write_cov(tmp_path / "hd.cov", C)
    cfg = Config(); cfg.cuts.enabled = False; cfg.duplicates.enabled = False
    res = sncov.run([p, cp], cfg, fit_cosmo=False)
    assert res.covariance.n == n
    np.testing.assert_allclose(res.covariance.cov, C)
    res = sncov.run([p, cp], cfg, supplied_matrix="systematic", fit_cosmo=False)
    assert np.all(np.diag(res.covariance.cov) > np.diag(C))


def test_mixed_b_and_c(tmp_path, salt_df, dist_df):
    pb = tmp_path / "b.csv"; salt_df.head(50).to_csv(pb, index=False)
    pc = tmp_path / "c.csv"; dist_df.tail(50).to_csv(pc, index=False)
    res = sncov.run([pb, pc], fit_cosmo=False)
    assert res.level is sncov.DataLevel.DISTANCE and res.covariance.n >= 95


def test_merge_with_base(tmp_path, salt_df, dist_df):
    base = dist_df.head(200).copy()
    bt = tmp_path / "base.csv"; base.to_csv(bt, index=False)
    bc = write_cov(tmp_path / "base.cov", np.diag(base["sigma_mu"].to_numpy() ** 2))
    pn = tmp_path / "new.csv"; salt_df.tail(40).to_csv(pn, index=False)
    res = sncov.run([pn], base=[bt, bc], fit_cosmo=False)
    m = res.merged
    assert m.cov.shape == (200 + m.n_new,) * 2 and m.validation.passed
    assert "redshift_shift" in m.cross_terms
    X = m.cov[:200, 200:]
    assert np.all(X > 0)  # coherent redshift shift correlates every pair


def test_unrecognised_columns_error(tmp_path):
    p = tmp_path / "weird.csv"
    p.write_text("foo,bar\n1,2\n3,4\n")
    with pytest.raises(sncov.PipelineError, match="could not recognise"):
        sncov.run([p])


def test_config_template_matches_defaults():
    import yaml
    text = resources.files("sncov").joinpath("data/default_config.yaml").read_text(encoding="utf-8")
    assert Config.from_dict(yaml.safe_load(text)).to_dict() == Config().to_dict()
    with pytest.raises(ValueError, match="unknown key"):
        Config.from_dict({"standardization": {"alpah": 0.1}})


def test_cli_build_and_validate(tmp_path, salt_csv):
    out = tmp_path / "cli_out"
    assert cli_main(["build", str(salt_csv), "-o", str(out), "--no-cosmo", "--formats", "cov,npz"]) == 0
    assert (out / "covariance_total.cov").exists() and (out / "report.html").exists()
    assert cli_main(["validate", str(out / "covariance_total.cov")]) == 0
    assert cli_main(["inspect", str(salt_csv)]) == 0


@pytest.mark.network
def test_lightcurve_fit_recovers_truth(tmp_path):
    pytest.importorskip("sncosmo")
    from sncov.simulate import simulate_lightcurves
    try:
        lc = simulate_lightcurves(n=3, seed=5)
    except Exception as e:  # no internet for model download
        pytest.skip(f"SALT3 model unavailable: {e}")
    p = tmp_path / "lc.csv"; lc.to_csv(p, index=False)
    res = sncov.run([p], fit_cosmo=False)
    f = res.lc_fits.set_index("name")
    truth = lc.groupby("name").first()
    assert np.all(np.abs(f["mb"] - truth["mb_true"]) < 5 * f["mb_err"] + 0.02)
    assert np.all(np.abs(f["c"] - truth["c_true"]) < 5 * f["c_err"] + 0.02)
    assert res.covariance.validation.passed


def test_yaml_numbers_without_exponent_sign():
    """PyYAML reads '1.0e9' as text; numeric settings must still be numbers."""
    import yaml
    cfg = Config.from_dict(yaml.safe_load("cuts:\n  t0_err_max: 1.0e9\nstandardization:\n  sigma_int: fit\n"))
    assert isinstance(cfg.cuts.t0_err_max, float) and cfg.cuts.t0_err_max == 1e9
    assert cfg.standardization.sigma_int == "fit"
    with pytest.raises(ValueError, match="expected a number"):
        Config.from_dict({"cuts": {"z_min": "abc"}})


def test_npz_opens_without_pickle(salt_csv, tmp_path):
    import numpy as np
    import sncov
    res = sncov.run([str(salt_csv)])
    res.export_data(tmp_path)
    with np.load(tmp_path / "covariance.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    assert len(data["names"]) == len(data["cov_total"])
