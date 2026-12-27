"""Format detection and column mapping across real-world layouts."""

import gzip
import zipfile

import numpy as np
import pandas as pd
import pytest

from sncov.readers import FormatError, LoadedMatrix, LoadedTable, load
from sncov.schema import DataLevel, map_columns


def only_table(items):
    t = [i for i in items if isinstance(i, LoadedTable)]
    assert len(t) == 1
    return t[0]


def test_alias_mapping_known_catalogues():
    pantheon = [
        "CID",
        "IDSURVEY",
        "zHD",
        "zHDERR",
        "zCMB",
        "zHEL",
        "m_b_corr",
        "m_b_corr_err_DIAG",
        "MU_SH0ES",
        "MU_SH0ES_ERR_DIAG",
        "x1",
        "x1ERR",
        "c",
        "cERR",
        "mB",
        "mBERR",
        "HOST_LOGMASS",
        "COV_x1_c",
        "COV_x1_x0",
        "COV_c_x0",
        "RA",
        "DEC",
        "MWEBV",
        "biasCor_m_b",
    ]
    m = map_columns(pantheon)
    inv = {v: k for k, v in m.items()}
    assert inv["z"] == "zHD" and inv["zhel"] == "zHEL" and inv["mu"] == "MU_SH0ES"
    assert inv["mb"] == "mB" and inv["cov_x0_x1"] == "COV_x1_x0" and inv["survey"] == "IDSURVEY"
    jla = [
        "name",
        "zcmb",
        "zhel",
        "dz",
        "mb",
        "dmb",
        "x1",
        "dx1",
        "color",
        "dcolor",
        "3rdvar",
        "d3rdvar",
        "cov_m_s",
        "cov_m_c",
        "cov_s_c",
        "set",
    ]
    inv = {v: k for k, v in map_columns(jla).items()}
    assert inv["c"] == "color" and inv["c_err"] == "dcolor" and inv["host_logmass"] == "3rdvar"
    assert inv["cov_mb_x1"] == "cov_m_s" and inv["survey"] == "set"
    des = ["CID", "zHD", "zHEL", "MU", "MUERR_FINAL"]
    inv = {v: k for k, v in map_columns(des).items()}
    assert inv["mu_err"] == "MUERR_FINAL"


def test_override_wins():
    m = map_columns(["zcmb", "zfoo"], {"z": "zfoo"})
    assert m["zfoo"] == "z" and "zcmb" not in m


def test_csv_level_b(salt_csv):
    t = only_table(load(salt_csv))
    assert t.level is DataLevel.SALT and len(t.df) > 400
    assert {"z", "mb", "x1", "c", "mb_err", "survey"} <= set(t.df.columns)


def test_jla_style_comment_header(tmp_path, salt_df):
    p = tmp_path / "jla_lcparams.txt"
    d = salt_df.head(20)
    lines = ["#name zcmb zhel dz mb dmb x1 dx1 color dcolor 3rdvar d3rdvar cov_m_s cov_m_c cov_s_c set"]
    for _, r in d.iterrows():
        lines.append(
            f"{r.CID} {r.zHD} {r.zHEL} 0 {r.mB} {r.mBERR} {r.x1} {r.x1ERR} {r.c} {r.cERR} "
            f"10 0.1 {r.COV_mB_x1} {r.COV_mB_c} {r.COV_x1_c} 1"
        )
    p.write_text("\n".join(lines))
    t = only_table(load(p))
    assert t.level is DataLevel.SALT and len(t.df) == 20
    np.testing.assert_allclose(t.df["c"].to_numpy(), d["c"].to_numpy())


def test_fitres_and_gzip(tmp_path, salt_df):
    d = salt_df.head(30)
    body = (
        "# comment\nVARNAMES: "
        + " ".join(d.columns)
        + "\n"
        + "\n".join("SN: " + " ".join(map(str, r)) for r in d.values)
    )
    p = tmp_path / "out.FITRES.gz"
    p.write_bytes(gzip.compress(body.encode()))
    t = only_table(load(p))
    assert t.fmt == "SNANA FITRES" and t.level is DataLevel.SALT and len(t.df) == 30


def test_union_headerless(tmp_path, dist_df):
    p = tmp_path / "union.txt"
    dist_df[["name", "z", "mu", "sigma_mu"]].assign(p=0.5).to_csv(p, sep="\t", header=False, index=False)
    t = only_table(load(p))
    assert t.level is DataLevel.DISTANCE and len(t.df) == len(dist_df)


def test_prefer_level(tmp_path, salt_df):
    d = salt_df.head(10).copy()
    d["MU"] = 35.0
    d["MUERR"] = 0.1
    p = tmp_path / "both.csv"
    d.to_csv(p, index=False)
    assert only_table(load(p)).level is DataLevel.SALT
    assert only_table(load(p, prefer="C")).level is DataLevel.DISTANCE


def test_pantheon_cov_roundtrip(tmp_path):
    from sncov.export import write_cov

    A = np.random.default_rng(0).normal(size=(7, 7))
    C = A @ A.T
    p = write_cov(tmp_path / "x.cov", C)
    m = load(p)[0]
    assert isinstance(m, LoadedMatrix) and "Pantheon" in m.fmt
    np.testing.assert_allclose(m.matrix, C, rtol=1e-9)


def test_small_numeric_table_not_a_matrix(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("0.1 35.0 0.2 1\n0.2 36.0 0.2 1\n0.3 37.0 0.1 2\n0.4 38.0 0.3 2\n")
    assert isinstance(load(p)[0], LoadedTable)


def test_npz_npy_fits(tmp_path, dist_df):
    C = np.diag(np.arange(1.0, 6.0))
    np.savez(tmp_path / "c.npz", cov=C)
    np.save(tmp_path / "c.npy", C)
    assert np.allclose(load(tmp_path / "c.npz")[0].matrix, C)
    assert np.allclose(load(tmp_path / "c.npy")[0].matrix, C)
    from astropy.io import fits
    from astropy.table import Table

    hdul = fits.HDUList([fits.PrimaryHDU(C), fits.BinTableHDU(Table.from_pandas(dist_df.head(5)))])
    hdul.writeto(tmp_path / "m.fits")
    items = load(tmp_path / "m.fits")
    assert any(isinstance(i, LoadedMatrix) for i in items)
    assert any(isinstance(i, LoadedTable) and i.level is DataLevel.DISTANCE for i in items)


@pytest.mark.parametrize("fmt,ext", [("ascii.ecsv", ".ecsv"), ("votable", ".vot"), ("ipac", ".tbl")])
def test_astropy_formats(tmp_path, dist_df, fmt, ext):
    from astropy.table import Table

    p = tmp_path / f"t{ext}"
    Table.from_pandas(dist_df.head(12).drop(columns=["survey"])).write(p, format=fmt)
    t = only_table(load(p))
    assert t.level is DataLevel.DISTANCE and len(t.df) == 12


SNANA_LC = """SURVEY: TEST
SNID: 2099abc
REDSHIFT_HELIO: 0.0512 +- 0.0001
REDSHIFT_FINAL: 0.0500 +- 0.0001
MWEBV: 0.031
NOBS: 3
VARLIST: MJD FLT FIELD FLUXCAL FLUXCALERR
OBS: 60000.0 g NULL 1200.5 30.1
OBS: 60001.0 r NULL 1500.2 31.2
OBS: 60002.0 i NULL 1400.0 29.9
END:
"""


def test_snana_ascii_lightcurve_and_zip(tmp_path):
    p = tmp_path / "SN2099abc.DAT"
    p.write_text(SNANA_LC)
    t = only_table(load(p))
    assert t.level is DataLevel.LIGHTCURVE and len(t.lightcurves) == 1
    lc = t.lightcurves[0]
    assert lc.name == "2099abc" and lc.meta["zhel"] == pytest.approx(0.0512) and lc.meta["mwebv"] == 0.031
    assert set(lc.data.columns) >= {"time", "band", "flux", "fluxerr", "zp", "zpsys"} and lc.data["zp"].iloc[0] == 27.5
    z = tmp_path / "lcs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a/SN1.DAT", SNANA_LC)
        zf.writestr("a/SN2.DAT", SNANA_LC.replace("2099abc", "2099abd"))
    t = only_table(load(z))
    assert t.level is DataLevel.LIGHTCURVE and [lc.name for lc in t.lightcurves] == ["2099abc", "2099abd"]


def test_zip_skips_snana_release_housekeeping_files(tmp_path):
    # SNANA releases (e.g. Pantheon+ CfA3_DJ20) ship .LIST/.README/.IGNORE next to the light curves
    z = tmp_path / "release.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("r/SN1.DAT", SNANA_LC)
        zf.writestr("r/r.LIST", "SN1.DAT\nSN2.DAT\n")
        zf.writestr("r/r.README", "Light curves of a survey, see the paper\n")
        zf.writestr("r/r.IGNORE", "")
    t = only_table(load(z))
    assert t.level is DataLevel.LIGHTCURVE and len(t.lightcurves) == 1


def test_zip_slip_rejected(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../evil.txt", "x")
    with pytest.raises(FormatError):
        load(z)


def test_magnitudes_converted_to_flux(tmp_path):
    p = tmp_path / "lc.csv"
    pd.DataFrame(
        {
            "name": ["a"] * 3,
            "mjd": [1, 2, 3],
            "filter": ["g", "r", "i"],
            "mag": [20.0, 21.0, 22.0],
            "magerr": [0.05, 0.05, 0.1],
            "z": 0.1,
        }
    ).to_csv(p, index=False)
    t = only_table(load(p))
    lc = t.lightcurves[0]
    np.testing.assert_allclose(lc.data["flux"], 10 ** (-0.4 * (np.array([20.0, 21.0, 22.0]) - 27.5)))
    np.testing.assert_allclose(lc.data["fluxerr"] / lc.data["flux"], 0.4 * np.log(10) * np.array([0.05, 0.05, 0.1]))


def test_snana_fits_head_phot_big_endian(tmp_path):
    """Real SNANA FITS files are big-endian; pandas cannot sort those (DES-SN5YR LOWZ)."""
    from astropy.table import Table

    phot = Table(
        {
            "MJD": np.array([60000.0, 60002.0, 60001.0, 60010.0, 60011.0]),
            "BAND": np.array(["CSP-B/e", "CSP-B/e", "CSP-g/b", "CSP-g/b", "CSP-B/e"]),
            "FLUXCAL": np.array([100.0, 120.0, 90.0, 80.0, 70.0]),
            "FLUXCALERR": np.array([5.0, 5.0, 4.0, 4.0, 4.0]),
        }
    )
    head = Table(
        {
            "SNID": np.array(["SNA", "SNB"]),
            "PTROBS_MIN": np.array([1, 4]),
            "PTROBS_MAX": np.array([3, 5]),
            "REDSHIFT_HELIO": np.array([0.02, 0.03]),
            "REDSHIFT_FINAL": np.array([0.021, 0.031]),
            "MWEBV": np.array([0.01, 0.02]),
        }
    )
    head.write(tmp_path / "X_HEAD.FITS")
    phot.write(tmp_path / "X_PHOT.FITS")
    t = only_table(load(tmp_path / "X_HEAD.FITS"))
    assert t.level is DataLevel.LIGHTCURVE and [lc.name for lc in t.lightcurves] == ["SNA", "SNB"]
    a = t.lightcurves[0]
    assert list(a.data["time"]) == sorted(a.data["time"]) and len(a.data) == 3
    assert set(a.bands) == {"CSP-B/e", "CSP-g/b"} and a.meta["zhel"] == pytest.approx(0.02)


def test_quoted_csv_fields(tmp_path):
    """A comma inside a quoted field must not shift the columns after it."""
    df = pd.DataFrame(
        {
            "name": ["a", "b", "c"],
            "note": ["bands ['x', 'y'] dropped", "ok", 'say "hi", ok'],
            "z": [0.1, 0.2, 0.3],
            "mu": [38.0, 39.9, 40.9],
            "mu_err": [0.1, 0.2, 0.3],
        }
    )
    p = tmp_path / "q.csv"
    df.to_csv(p, index=False)
    out = only_table(load(p)).df
    np.testing.assert_allclose(out["z"], df["z"])
    np.testing.assert_allclose(out["mu_err"], df["mu_err"])
    assert list(out["note"]) == list(df["note"])
