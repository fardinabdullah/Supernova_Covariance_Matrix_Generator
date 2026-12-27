"""Wrong input and unusual data: a clear message or a correct result, never a silent error."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import sncov
from sncov.cli import main
from sncov.config import Config
from sncov.cosmo import C_KMS, helio_to_cmb
from sncov.pipeline import PipelineError
from sncov.simulate import simulate_salt_sample


@pytest.fixture(scope="module")
def small():
    """About 60 supernovae without repeated ones, all inside the quality cuts."""
    df = simulate_salt_sample({"A": (0.02, 0.3, 32), "B": (0.05, 0.6, 32)}, n_duplicates=0, seed=9)
    return df[(df["x1"].abs() < 2.8) & (df["c"].abs() < 0.28)].reset_index(drop=True)


def build(tmp_path, df, cfg=None, name="t.csv", **kw):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return sncov.run([p], cfg, fit_cosmo=False, **kw)


# ------------------------------------------------------------------------------------------ settings
@pytest.mark.parametrize(
    "text, words",
    [
        ("standardization: {sigma_int: -0.1}", "sigma_int = -0.1"),
        ("standardization: {sigma_int: {default: 0.1, LOWZ: -0.2}}", "sigma_int.LOWZ"),
        ("standardization: {sigma_int: fitt}", "must be a number, 'fit'"),
        ("standardization: {beta_err: -0.04}", "beta_err"),
        ("uncertainties: {sigma_vpec_kms: -250}", "sigma_vpec_kms"),
        ("cuts: {z_min: 0.5, z_max: 0.1}", "first must be below the second"),
        ("fiducial: {Om0: 1.3}", "between 0 and 1"),
        ("lightcurve: {x1_bounds: [5, -5]}", "increasing"),
        ("fit: {fit_alpha_beta: maybe}", "auto, true or false"),
        ("prefer_level: D", "auto, B or C"),
        ("systematics: [{name: cal, type: calibraton, sigma: 0.01}]", "unknown type 'calibraton'"),
        ("systematics: [{name: cal, type: calibration, sigam: 0.05}]", "unknown key(s) ['sigam']"),
        ("systematics: [{name: cal, type: calibration, sigma: -0.01}]", "at least 0"),
        ("systematics: [{name: b, type: parameter, parameter: betta, sigma: 0.1}]", "must be one of"),
        ("systematics: [{name: x, type: column}]", "needs 'column'"),
        (
            "standardization: {beta_err: 0.04}\nsystematics: [{name: b, type: parameter, parameter: beta, sigma: 0.04}]",
            "counted twice",
        ),
    ],
)
def test_wrong_settings_are_refused_with_the_reason(text, words):
    with pytest.raises(ValueError) as e:
        Config.from_dict(yaml.safe_load(text))
    assert words in str(e.value)


def test_wrong_settings_made_in_python_are_refused_too(tmp_path, small):
    cfg = Config()
    cfg.uncertainties.sigma_vpec_kms = -250.0
    with pytest.raises(PipelineError, match="sigma_vpec_kms"):
        build(tmp_path, small, cfg)


def test_numbers_written_without_a_point_are_read_as_numbers():
    """YAML 1.1 reads 4e-5 as text."""
    cfg = Config.from_dict(yaml.safe_load("systematics: [{name: z, type: redshift, sigma: 4e-5}]"))
    assert cfg.systematics[0]["sigma"] == 4e-5


# ------------------------------------------------------------------------------------------ command line
def test_wrong_input_gives_a_message_and_exit_code_2(tmp_path, capsys, salt_csv):
    (tmp_path / "broken.yaml").write_text("standardization: {alpha: [0.1", encoding="utf-8")
    (tmp_path / "typo.yaml").write_text("systematics: [{name: c, type: calibraton}]", encoding="utf-8")
    (tmp_path / "empty.csv").write_text("", encoding="utf-8")
    (tmp_path / "fake.zip").write_bytes(b"this is not a zip file")
    out = ["-o", str(tmp_path / "o")]
    for args, words in (
        (["build", str(tmp_path / "missing.csv"), *out], "file not found"),
        (["build", str(salt_csv), "-c", str(tmp_path / "missing.yaml"), *out], "missing.yaml"),
        (["build", str(salt_csv), "-c", str(tmp_path / "broken.yaml"), *out], "not a valid YAML"),
        (["build", str(salt_csv), "-c", str(tmp_path / "typo.yaml"), *out], "calibraton"),
        (["build", str(tmp_path / "empty.csv"), *out], "it is empty"),
        (["build", str(tmp_path / "fake.zip"), *out], "not a valid zip"),
        (["build", str(salt_csv), "--formats", "cov,xls", *out], "unknown ['xls']"),
        (["build", str(salt_csv), "--map", "z", *out], "--map expects"),
        (
            ["build", str(salt_csv), "--base", str(tmp_path / "no.dat"), str(tmp_path / "no.cov"), *out],
            "file not found",
        ),
        (["inspect", str(tmp_path / "missing.csv")], "file not found"),
        (["validate", str(tmp_path / "missing.cov")], "file not found"),
        (["view", str(tmp_path / "missing.cov")], "file not found"),
    ):
        assert main(args) == 2, args
        err = capsys.readouterr().err
        assert err.startswith("ERROR: ") and words in err and "Traceback" not in err, (args, err)
    assert not (tmp_path / "o").exists()  # nothing half-written
    with pytest.raises(PipelineError):  # the full error for developers
        main(["--debug", "build", str(tmp_path / "missing.csv"), *out])


def app_command(monkeypatch, *args):
    seen = []
    monkeypatch.setattr(subprocess, "call", lambda cmd: seen.append(cmd) or 0)
    assert main(["app", *args]) == 0
    return seen[0][:4], dict(zip(seen[0][5::2], seen[0][6::2], strict=True))


def test_app_is_started_with_the_same_python(monkeypatch):
    command, options = app_command(monkeypatch, "--port", "8765")
    assert command == [sys.executable, "-m", "streamlit", "run"] and options["--server.port"] == "8765"


def test_app_is_private(monkeypatch):
    """Only this computer can open the app, it reports nothing about its use, and no button publishes it."""
    options = app_command(monkeypatch)[1]
    assert options["--server.address"] == "localhost"
    assert options["--browser.gatherUsageStats"] == "false" and options["--client.toolbarMode"] == "viewer"
    assert app_command(monkeypatch, "--host", "0.0.0.0")[1]["--server.address"] == "0.0.0.0"  # only when asked
    start = (Path(__file__).parents[1] / "Start_SN_Covariance_App.bat").read_text(encoding="utf-8")
    assert "-m sncov.cli app" in start and "streamlit run" not in start  # the double click starts it the same way


# ------------------------------------------------------------------------------------------ the results folder
def test_results_of_two_runs_never_mix(tmp_path, small, dist_df):
    """The second run into a folder leaves exactly its own files there, and files that sncov did not write."""
    from sncov.report import RESULTS

    out = tmp_path / "o"

    def written():
        return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {"notes.txt"}

    dist_df.to_csv(tmp_path / "base.csv", index=False)
    np.savetxt(tmp_path / "base.cov", np.r_[len(dist_df), np.diag(dist_df["sigma_mu"] ** 2).ravel()])
    sample = small.copy()
    sample.loc[0, "x1"] = 5  # removed by the cuts
    first = build(tmp_path, sample, base=(tmp_path / "base.csv", tmp_path / "base.cov"))
    first.export(out, formats=("cov", "cov_parts", "npz", "fits", "csv"))
    (out / "notes.txt").write_text("written by the user", encoding="utf-8")
    assert written() <= set(RESULTS)  # the list of files is complete
    assert {"merged_covariance.cov", "alpha_beta_fit.json", "removed_by_cuts.csv"} <= written()

    second = build(tmp_path, dist_df[["name", "z", "mu", "sigma_mu"]], name="distances.csv")
    files = second.export(out, report=False, figures=False)
    assert written() == {p.relative_to(out).as_posix() for p in files.values()}
    assert (out / "notes.txt").exists()


def test_the_results_folder_is_checked_before_the_calculation(tmp_path, monkeypatch, capsys, salt_csv):
    """Otherwise hours of light-curve fits could be lost, or an input file."""
    monkeypatch.setattr("sncov.pipeline.run", lambda *a, **k: pytest.fail("the calculation was started"))
    (tmp_path / "file").write_text("", encoding="utf-8")
    old = tmp_path / "old"
    old.mkdir()
    data = old / "hubble_table.csv"  # a result of an earlier run, used as the input of this one
    data.write_bytes(salt_csv.read_bytes())
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "covariance_total.cov").write_text("1\n1\n", encoding="utf-8")
    (locked / "covariance_total.cov").chmod(0o444)  # like a file that is open in Excel
    for source, out, words in (
        (salt_csv, tmp_path / "file", "is a file, not a folder"),
        (salt_csv, tmp_path / "file" / "o", "is a file, not a folder"),
        (data, old, "would replace the input file"),
        (salt_csv, locked, "open in another program or write-protected"),
    ):
        assert main(["build", str(source), "-o", str(out)]) == 2
        err = capsys.readouterr().err
        assert err.startswith("ERROR: ") and words in err, err
    assert data.read_bytes() == salt_csv.read_bytes()
    assert sorted(p.name for p in old.iterdir()) == ["hubble_table.csv"]  # and nothing was left behind


def test_the_settings_template_never_replaces_a_file(tmp_path, capsys):
    file = tmp_path / "my_config.yaml"
    assert main(["config", "-o", str(file)]) == 0
    Config.from_yaml(file)  # the template itself is a valid settings file
    file.write_text("standardization: {alpha: 0.15}", encoding="utf-8")  # edited by the user
    assert main(["config", "-o", str(file)]) == 2 and "File exists" in capsys.readouterr().err
    assert file.read_text(encoding="utf-8") == "standardization: {alpha: 0.15}"


# ------------------------------------------------------------------------------------------ unusual data
def test_names_with_accents_are_exported(tmp_path, small):
    from astropy.io import fits

    df = small.copy()
    df["Größe"] = "é"  # also an extra column with such a name
    df.loc[df.index[0], "CID"] = "SN Étoile-α"
    res = build(tmp_path, df)
    files = res.export(tmp_path / "o")
    assert pd.read_csv(files["table"])["name"][0] == "SN Étoile-α"  # unchanged in the text table
    assert np.load(files["npz"])["names"][0] == "SN Étoile-α"
    with fits.open(files["fits"]) as h:  # FITS allows ASCII only
        assert h["SNTABLE"].data["name"][0].strip() == "SN Etoile-?"
        np.testing.assert_array_equal(h[0].data, res.covariance.cov)


def test_the_same_file_twice_is_used_once(tmp_path, small):
    small.to_csv(tmp_path / "a.csv", index=False)
    small.to_csv(tmp_path / "copy.csv", index=False)
    res = sncov.run([tmp_path / "a.csv", tmp_path / "copy.csv"], fit_cosmo=False)
    assert res.covariance.n == len(small) and res.covariance.duplicates == []
    assert any("copy.csv: left out" in line for line in res.log)
    assert [x["file"] for x in res.provenance["inputs"]] == ["a.csv"]


def test_supernovae_without_a_name_are_not_one_supernova(tmp_path, small):
    df = small.copy()
    df.loc[df.index[[3, 7, 9]], "CID"] = np.nan
    res = build(tmp_path, df)
    assert res.covariance.n == len(df) and res.covariance.duplicates == []
    assert list(res.covariance.table["name"][[3, 7, 9]]) == ["unnamed_row4", "unnamed_row8", "unnamed_row10"]
    assert any("without a name" in line for line in res.log)


def test_two_files_with_one_name_in_a_zip(tmp_path, small):
    with zipfile.ZipFile(tmp_path / "two.zip", "w") as z:
        z.writestr("night1/t.csv", small.iloc[:30].to_csv(index=False))
        z.writestr("night2/t.csv", small.iloc[30:].to_csv(index=False))
    assert sncov.run([tmp_path / "two.zip"], fit_cosmo=False).covariance.n == len(small)


# ------------------------------------------------------------------------------------------ redshift frame
def test_heliocentric_to_cmb_redshift():
    beta = 369.82 / C_KMS
    toward, away = helio_to_cmb(0.02, 167.942, -6.944), helio_to_cmb(0.02, 167.942 - 180, 6.944)
    assert toward == pytest.approx(1.02 * (1 + beta) - 1, abs=1e-12)
    assert away == pytest.approx(1.02 * (1 - beta) - 1, abs=1e-12)
    # independent: the angle from astropy, the direction from the galactic coordinates of the Planck paper
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    rng = np.random.default_rng(0)
    ra, dec, z = rng.uniform(0, 360, 20), rng.uniform(-90, 90, 20), rng.uniform(0.01, 1, 20)
    angle = SkyCoord(ra * u.deg, dec * u.deg).separation(
        SkyCoord(l=264.021 * u.deg, b=48.253 * u.deg, frame="galactic").icrs
    )
    np.testing.assert_allclose(helio_to_cmb(z, ra, dec), (1 + z) * (1 + beta * np.cos(angle.rad)) - 1, atol=1e-8)


def test_table_with_only_heliocentric_redshifts(tmp_path, small):
    df = small.drop(columns="zHD")
    res = build(tmp_path, df)
    t = res.covariance.table
    np.testing.assert_allclose(t["z"], helio_to_cmb(df["zHEL"], df["RA"], df["DEC"]))
    np.testing.assert_allclose(t["zhel"], df["zHEL"])
    assert any("converted to the CMB frame" in line for line in res.log)
    res = build(tmp_path, df.drop(columns=["RA", "DEC"]), name="no_position.csv")
    np.testing.assert_allclose(res.covariance.table["z"], df["zHEL"])
    assert any("sky position (RA, Dec) is missing" in line for line in res.log)


def test_light_curves_with_only_heliocentric_redshifts():
    from sncov.pipeline import _attach_metadata, _cmb_redshifts
    from sncov.readers import LightCurve

    lcs = [
        LightCurve(n, pd.DataFrame(), dict(m))
        for n, m in (
            ("a", {"zhel": 0.02, "ra": 167.942, "dec": -6.944}),
            ("b", {"zhel": 0.03}),
            ("c", {"zhel": 0.04, "z": 0.041}),
        )
    ]
    _attach_metadata(lcs, pd.DataFrame({"name": ["b"], "z": [0.031]}))  # a given redshift comes first
    log = []
    _cmb_redshifts(lcs, lambda message, note: log.append(message))
    assert lcs[0].meta["z"] == pytest.approx(1.02 * (1 + 369.82 / C_KMS) - 1)
    assert lcs[1].meta["z"] == 0.031 and lcs[2].meta["z"] == 0.041 and len(log) == 1


# ------------------------------------------------------------------------------------------ traceability of a run
def test_provenance_identifies_every_input(tmp_path, small):
    import hashlib

    cfg = Config()
    res = build(tmp_path, small, cfg)
    res.export(tmp_path / "o", formats=("cov",), report=False, figures=False)
    prov = json.loads((tmp_path / "o" / "provenance.json").read_text(encoding="utf-8"))
    assert prov["inputs"][0]["sha256"] == hashlib.sha256((tmp_path / "t.csv").read_bytes()).hexdigest()
    assert prov["version"] == sncov.__version__ and set(prov["software"]) >= {"numpy", "scipy", "pandas", "astropy"}
    again = sncov.run([tmp_path / "t.csv"], Config.from_yaml(tmp_path / "o" / "config_used.yaml"), fit_cosmo=False)
    assert np.array_equal(again.covariance.cov, res.covariance.cov)  # same input, same settings: same matrix
