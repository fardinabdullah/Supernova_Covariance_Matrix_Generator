"""Catalogues write -1, -9, -99, -999, 0 or 99 where they have no value: such a mark must never be used as a number."""

import zipfile

import numpy as np
import pandas as pd
import pytest

import sncov
from sncov.config import Config, Duplicates
from sncov.quality import duplicate_groups
from sncov.readers import FormatError, dust_missing, load, rows_left_out
from sncov.schema import ALIASES, POSSIBLE, TEXT_COLUMNS, to_numeric_canonical

MARKS = (-1, -9, -99, -999, 99, 99.99, 999, 9999)
#: marks that are a possible number in their column; for a position the second number shows that there is none
VALID = {"ra": {-1, -9, -99, 99, 99.99}, "dec": {-1, -9}, "x1": {-1}, "vpec_err": {99, 99.99}}
#: numeric columns without a range, and why a mark there does no harm
NO_RANGE = {
    "mu_err": "surveys give doubtful supernovae an error of 10 mag and more on purpose",
    "mb_corr_err": "the same",
    "t0": "only dates between 30000 and 100000 are used",
    "t0_err": "a large one removes the supernova, which is listed",
    "vpec": "not used",
    "host_logmass_err": "not used",
    "time": "a date far from the others lies outside the model and is not fitted",
    "flux": "any number is possible; the error tells whether it is a measurement",
    "fluxerr": "must be above 0",
    "mag": "must be above 0 and below 50",
    "magerr": "must be above 0",
}


def test_every_column_has_a_range_or_a_reason():
    assert set(ALIASES) - TEXT_COLUMNS - set(POSSIBLE) == set(NO_RANGE)


@pytest.mark.parametrize("column", POSSIBLE)
def test_marks_are_read_as_blank_cells(column):
    low, high = POSSIBLE[column]
    real = 0.5 * (low + high)
    got = to_numeric_canonical(pd.DataFrame({column: [real, *MARKS]}))
    kept = {mark for mark, value in zip(MARKS, got[column].iloc[1:], strict=True) if not np.isnan(value)}
    assert got[column].iloc[0] == real and kept == VALID.get(column, set())
    assert got.attrs["marks"] == {column: len(MARKS) - len(kept)}


def _settings():
    """Every optional column of the table is used."""
    cfg = Config()
    cfg.fit.enabled = False
    cfg.standardization.gamma = 0.05
    return cfg


OPTIONAL = {  # column of the file -> marks that catalogues write there
    "zHDERR": (-1, -9, -999, 99),
    "COV_mB_x1": (-1, -9, -999, 99),
    "COV_mB_c": (-1, -9, -999, 99),
    "COV_x1_c": (-1, -9, -999, 99),
    "MWEBV": (-1, -9, -999, 99),
    "HOST_LOGMASS": (-1, -9, -999, 0),
    "biasCor_mu": (-1, -9, -999, 99),
    "biasCorErr_mu": (-1, -9, -999, 99),
    "mB": (-1, -9, -999, 0),
    "mBERR": (-1, -9, -999, 99),
    "cERR": (-1, -9, -999, 99),
}


@pytest.mark.parametrize("number", range(4))
def test_a_table_with_marks_gives_the_same_matrix_as_blank_cells(tmp_path, salt_df, number):
    df = salt_df.head(60).drop(columns=["MU_TRUE"]).assign(biasCor_mu=0.01, biasCorErr_mu=0.004)
    results = {}
    for kind in ("blank", "mark"):
        t = df.copy()
        for row, (column, marks) in enumerate(OPTIONAL.items()):  # another supernova for every column
            t[column] = t[column].astype(float)
            t.loc[t.index[row], column] = np.nan if kind == "blank" else marks[number]
        t.to_csv(tmp_path / f"{kind}.csv", index=False)
        results[kind] = sncov.run([tmp_path / f"{kind}.csv"], _settings(), fit_cosmo=False)
    blank, mark = results["blank"], results["mark"]
    np.testing.assert_array_equal(mark.covariance.cov, blank.covariance.cov)
    np.testing.assert_array_equal(mark.covariance.table["mu"], blank.covariance.table["mu"])
    pd.testing.assert_frame_equal(mark.removed, blank.removed)
    assert len(mark.removed) == 3  # without a brightness, or without its error, a supernova cannot be used
    notes = " | ".join(mark.covariance.notes)
    assert "read as blank" in notes and all(column in notes for column in OPTIONAL)
    for missing in (
        "no bias correction",
        "no error of the bias correction",
        "no host mass",
        "no Milky Way dust value",
        "have a blank zerr",
    ):
        assert missing in notes and missing in " | ".join(blank.covariance.notes)


def _photometry(n=12):
    """One supernova in two filters, as magnitudes."""
    days = np.repeat(59980.0 + 3 * np.arange(n), 2)
    return pd.DataFrame(
        {
            "name": "SN1",
            "z": 0.05,
            "MWEBV": 0.03,
            "mjd": days,
            "filter": ["sdssg", "sdssr"] * n,
            "mag": 17 + 0.004 * (days - 59995) ** 2,
            "magerr": 0.03,
            "zpsys": "ab",
        }
    )


@pytest.mark.parametrize(
    "mag, magerr",
    [
        (99, 99),
        (99, 0.1),
        (99.99, 9.99),
        (-999, -999),
        (-9, 0.1),
        (-1, 0.1),
        (0, 0.1),
        ("", ""),
        (">21.3", ""),
        (128, 0),
    ],
)
def test_measurements_without_a_detection_are_left_out(tmp_path, mag, magerr):
    seen = _photometry()
    missed = seen.iloc[::5].assign(mjd=lambda t: t["mjd"] + 100, mag=mag, magerr=magerr)
    seen.to_csv(tmp_path / "a.csv", index=False)
    pd.concat([seen.astype(object), missed]).to_csv(tmp_path / "b.csv", index=False)
    (a,), (b,) = (load(tmp_path / f)[0].lightcurves for f in ("a.csv", "b.csv"))
    pd.testing.assert_frame_equal(a.data, b.data)
    assert len(a.data) == len(seen) and rows_left_out([a]) == ""
    assert b.left_out == len(missed) and f"{len(missed)} of {len(seen) + len(missed)}" in rows_left_out([b])


def test_a_measurement_given_twice_counts_once(tmp_path):
    seen = _photometry()
    pd.concat([seen, seen.iloc[[3, 4]]]).to_csv(tmp_path / "twice.csv", index=False)
    lc = load(tmp_path / "twice.csv")[0].lightcurves[0]
    assert len(lc.data) == len(seen) and lc.left_out == 2


def _as_flux(df, zero_point, flux="flux", error="fluxerr"):
    f = 10 ** (-0.4 * (df["mag"] - zero_point))
    return df.drop(columns=["mag", "magerr"]).assign(**{flux: f, error: f * 0.4 * np.log(10) * df["magerr"]})


def _magnitudes(data):
    return data["zp"] - 2.5 * np.log10(data["flux"])


def test_the_scale_of_the_fluxes(tmp_path):
    """A flux has a meaning only together with its zero point: the tool uses the right one, or says what it assumes."""
    seen = _photometry()
    calibrated = _as_flux(seen, 27.5, "FLUXCAL", "FLUXCALERR").assign(ZPT=30.6)  # ZPT belongs to the exposure
    microjansky = _as_flux(seen, 23.9)
    cases = {
        "fluxcal": (calibrated, None, seen["mag"], "FLUXCAL always has the zero point 27.5"),
        "chosen": (calibrated, {"zp": "ZPT"}, seen["mag"] + 3.1, ""),  # the user knows better
        "given": (microjansky.assign(zp=23.9), None, seen["mag"], ""),
        "unknown": (microjansky, None, seen["mag"] + 3.6, "no zero point (column zp): 27.5 is used"),
        "marks": (microjansky.assign(zp=-999), None, seen["mag"] + 3.6, "no zero point (column zp): 27.5 is used"),
        "both": (microjansky.assign(mag=seen["mag"], magerr=0.03), None, seen["mag"], "so the magnitudes are used"),
        "empty": (seen.assign(flux=np.nan, fluxerr=np.nan), None, seen["mag"], ""),
    }
    for name, (table, columns, expected, note) in cases.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False)
        item = load(tmp_path / f"{name}.csv", overrides=columns)[0]
        np.testing.assert_allclose(_magnitudes(item.lightcurves[0].data), expected, atol=1e-9, err_msg=name)
        assert (note in " ".join(item.notes)) if note else not item.notes, (name, item.notes)


@pytest.mark.parametrize("mark", [-1, -9, -99, -999, 99, 999, ""])
def test_a_measurement_without_a_zero_point_is_left_out(tmp_path, mark):
    table = _as_flux(_photometry(), 23.9).assign(zp=23.9).astype({"zp": object})
    table.loc[[3, 4], "zp"] = mark
    table.to_csv(tmp_path / "t.csv", index=False)
    lc = load(tmp_path / "t.csv")[0].lightcurves[0]
    assert lc.left_out == 2 and set(lc.data["zp"]) == {23.9}


def test_instrumental_magnitudes_are_refused(tmp_path):
    _photometry().assign(mag=lambda t: t["mag"] - 25).to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(FormatError, match="not calibrated: they lie between -8.0 and -6.7"):
        load(tmp_path / "t.csv")


SNANA = """SURVEY: TEST
SNID: SN1
RA: {ra}
DEC: {dec}
REDSHIFT_HELIO: 0.0512 +- {mark}
REDSHIFT_FINAL: 0.0500 +- {mark}
MWEBV: {mark}
HOSTGAL_LOGMASS: {mark}
VPEC_ERR: {mark}
SEARCH_PEAKMJD: {mark}
VARLIST: MJD FLT FIELD FLUXCAL FLUXCALERR ZPT
OBS: 60000.0 g NULL 1200.5 30.1 31.2
OBS: 60001.0 r NULL 1500.2 31.2 31.4
OBS: 60002.0 i NULL 1400.0 29.9 31.1
END:
"""


@pytest.mark.parametrize("ra, dec, mark", [(-9, -9, -9), (-999, -999, -999), (0, 0, -99)])
def test_marks_in_the_header_of_snana_files(tmp_path, ra, dec, mark):
    from astropy.table import Table

    (tmp_path / "SN1.DAT").write_text(SNANA.format(ra=ra, dec=dec, mark=mark))
    head = {"SNID": ["SN1"], "PTROBS_MIN": [1], "PTROBS_MAX": [3], "RA": [ra], "DEC": [dec]}
    head |= {"REDSHIFT_HELIO": [0.0512], "REDSHIFT_FINAL": [0.05], "SURVEY": ["TEST"]}
    head |= {key: [float(mark)] for key in ("REDSHIFT_FINAL_ERR", "MWEBV", "HOSTGAL_LOGMASS", "VPEC_ERR", "PEAKMJD")}
    Table(head).write(tmp_path / "X_HEAD.FITS")
    obs = [line.split()[1:] for line in SNANA.splitlines() if line.startswith("OBS:")]
    columns = dict(zip(("MJD", "BAND", "FIELD", "FLUXCAL", "FLUXCALERR", "ZPT"), zip(*obs, strict=True), strict=True))
    Table({k: v if k in ("BAND", "FIELD") else np.array(v, float) for k, v in columns.items()}).write(
        tmp_path / "X_PHOT.FITS"
    )
    for file in ("SN1.DAT", "X_HEAD.FITS"):
        lc = load(tmp_path / file)[0].lightcurves[0]
        assert lc.name == "SN1" and lc.meta == {"zhel": 0.0512, "z": 0.05, "survey": "TEST"}
        assert set(lc.data["zp"]) == {27.5} and len(lc.data) == 3
        assert "1 of 1 light curves have no Milky Way dust value" in dust_missing([lc])


@pytest.mark.parametrize("mark", [0, -1, -9, -999, 99, 999])
def test_marks_in_a_table_with_x0(tmp_path, salt_df, mark):
    """x0, its error and its covariances in place of those of m_B."""
    df = salt_df.head(20).drop(columns=["MU_TRUE"]).reset_index(drop=True)
    df["x0"] = 10 ** (-0.4 * (df["mB"] - 10.635))
    slope = df["x0"] * np.log(10) / 2.5
    df["x0ERR"], df["COV_x1_x0"], df["COV_c_x0"] = (
        slope * df["mBERR"],
        -slope * df["COV_mB_x1"],
        -slope * df["COV_mB_c"],
    )
    df = df.drop(columns=["mB", "mBERR", "COV_mB_x1", "COV_mB_c"]).astype({"zHDERR": float})
    results = []
    for value in (np.nan, mark):
        t = df.copy()
        for row, column in enumerate(("x0", "x0ERR", "COV_x1_x0", "COV_c_x0", "zHDERR"), 2):
            t.loc[row, column] = value
        t.to_csv(tmp_path / "t.csv", index=False)
        results.append(sncov.run([tmp_path / "t.csv"], _settings(), fit_cosmo=False))
    blank, marked = results
    np.testing.assert_array_equal(marked.covariance.cov, blank.covariance.cov)
    assert list(marked.removed["name"]) == [str(df["CID"][2]), str(df["CID"][3])]  # without x0, or without its error


def test_a_mark_is_no_stretch_even_without_quality_cuts(tmp_path, salt_df):
    t = salt_df.head(20).drop(columns=["MU_TRUE"]).assign(x1=lambda d: d["x1"].where(d.index != 4, -9.0))
    t.to_csv(tmp_path / "t.csv", index=False)
    cfg = _settings()
    cfg.cuts.enabled = False
    assert list(sncov.run([tmp_path / "t.csv"], cfg, fit_cosmo=False).removed["reason"]) == ["missing/invalid x1"]


@pytest.mark.parametrize("unknown", [None, 0, -9])
def test_the_information_table_is_matched_by_name(tmp_path, monkeypatch, unknown):
    """SN 2027abc and 2027abc are one name; light curves that the table does not list are counted.  A redshift that the
    light-curve file does not have, or marks as unknown, comes from the table."""
    import sncov.lightcurve

    seen = _photometry().drop(columns=["z", "MWEBV"])
    if unknown is not None:
        seen["z"] = unknown
    two = pd.concat([seen.assign(name="2027abc"), seen.assign(name="other")])
    two.to_csv(tmp_path / "lc.csv", index=False)
    (tmp_path / "info.csv").write_text("name,zCMB,MWEBV\nSN 2027abc,0.05,0.031\n")
    fitted = []
    failures = pd.DataFrame({"name": ["-"], "message": ["not fitted in this test"]})
    monkeypatch.setattr(sncov.lightcurve, "fit_all", lambda lcs, *a: fitted.extend(lcs) or (pd.DataFrame(), failures))
    said = []
    with pytest.raises(sncov.PipelineError):
        sncov.run(
            [tmp_path / "lc.csv"], metadata=[tmp_path / "info.csv"], progress=lambda message, _: said.append(message)
        )
    assert fitted[0].meta == {"z": 0.05, "mwebv": 0.031} and fitted[1].meta == {}
    assert "information table: lists 1 of the 2 light curves by name" in said


def test_a_dust_value_of_zero_is_a_value(tmp_path):
    _photometry().assign(MWEBV=0.0).to_csv(tmp_path / "a.csv", index=False)
    assert dust_missing(load(tmp_path / "a.csv")[0].lightcurves) == ""


def test_sky_positions(tmp_path):
    """Positions in degrees or in hours; a mark must not make two supernovae the same one."""
    positions = [("188.73625", "-1.0341667"), ("12:34:56.7", "-01:02:03"), ("12h34m56.7s", "-01d02m03s")]
    positions += [("-999", "-999"), ("-999", "-999"), ("0", "0"), ("0", "0"), ("-9", "-9"), ("-9", "-9"), ("", "12.5")]
    table = pd.DataFrame(positions, columns=["RA", "DEC"]).assign(z=0.05, mu=36.7, mu_err=0.1)
    table["name"] = [f"SN{i}" for i in range(len(table))]
    table.to_csv(tmp_path / "p.csv", index=False)
    df = load(tmp_path / "p.csv")[0].df
    np.testing.assert_allclose(df["ra"][:3], 188.73625, atol=1e-6)  # 15 * (12 + 34/60 + 56.7/3600)
    np.testing.assert_allclose(df["dec"][:3], -(1 + 2 / 60 + 3 / 3600), atol=1e-6)
    assert df[["ra", "dec"]].iloc[3:].isna().all(axis=None)
    groups = duplicate_groups(df, Duplicates())
    assert set(groups[:3]) == {0} and len(set(groups[3:])) == 7


@pytest.mark.parametrize("column", ["MJD", "JD", "HJD", "BJD", "MJD-OBS", "time"])
def test_names_of_the_date_column(tmp_path, column):
    seen = _photometry().rename(columns={"mjd": column, "filter": "FILT", "magerr": "mag_error"})
    seen.to_csv(tmp_path / "t.csv", index=False)
    assert len(load(tmp_path / "t.csv")[0].lightcurves[0].data) == len(seen)


def test_an_unknown_column_is_named_in_the_message(tmp_path):
    _photometry().rename(columns={"mjd": "night"}).to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(sncov.PipelineError, match="Missing for light curves: time; for light-curve parameters"):
        sncov.run([tmp_path / "t.csv"])
    assert load(tmp_path / "t.csv", overrides={"time": "night"})[0].level is sncov.DataLevel.LIGHTCURVE


def test_dates_written_as_text_are_refused_with_the_reason(tmp_path):
    _photometry().assign(mjd="2023-01-12T10:55:01").to_csv(tmp_path / "t.csv", index=False)
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as archive:
        archive.write(tmp_path / "t.csv", "t.csv")
    for file in ("t.csv", "t.zip"):
        with pytest.raises(FormatError, match="Modified Julian Date"):
            load(tmp_path / file)


def test_the_reason_is_given_when_no_light_curve_can_be_fitted(tmp_path, monkeypatch):
    import sncov.lightcurve

    failures = pd.DataFrame({"name": ["SN1"], "message": ["too few points"]})
    monkeypatch.setattr(sncov.lightcurve, "fit_all", lambda *a, **k: (pd.DataFrame(), failures))
    _photometry().to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(sncov.PipelineError, match="too few points"):
        sncov.run([tmp_path / "t.csv"])


def test_inspect_shows_what_is_missing(tmp_path, capsys):
    from sncov.cli import main

    seen = _photometry()
    seen.loc[3, "mag"] = 99
    seen.assign(MWEBV=-9).to_csv(tmp_path / "t.csv", index=False)
    assert main(["inspect", str(tmp_path / "t.csv")]) == 0
    text = capsys.readouterr().out
    for part in ("read as blank: mwebv (24)", "1 of 24 photometry rows left out", "no Milky Way dust value"):
        assert part.lower() in text.lower()


def test_corrections_that_mixed_tables_go_without_are_reported(tmp_path, salt_df, dist_df):
    salt_df.head(20).drop(columns=["MU_TRUE"]).assign(MWEBV=-9).to_csv(tmp_path / "salt.csv", index=False)
    dist_df.tail(20).to_csv(tmp_path / "dist.csv", index=False)
    result = sncov.run([tmp_path / "salt.csv", tmp_path / "dist.csv"], _settings(), fit_cosmo=False)
    assert "20 SN(e) have no Milky Way dust value" in " | ".join(result.covariance.notes)
