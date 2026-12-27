"""The web app end to end: upload -> build -> results -> downloads (in-process, no browser)."""

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "sncov" / "app.py"


def _upload_and_build(name: str, data: bytes) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=240).run()
    assert not at.exception
    next(u for u in at.file_uploader if u.key == "data").upload(name, data, "text/csv").run()
    assert not at.exception
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    thread = at.session_state["report_thread"]
    thread.join(timeout=120)  # figures + report are written in the background
    return at


def test_app_builds_from_salt_table(salt_csv):
    at = _upload_and_build("salt.csv", salt_csv.read_bytes())
    assert any("covariance matrix" in s.value and " in **" in s.value for s in at.success)
    assert at.session_state["result"].covariance.validation.passed
    assert (Path(at.session_state["outdir"]) / "report.html").exists()


def test_uploads_and_results_are_deleted_with_the_session(dist_df):
    import gc

    at = _upload_and_build("distances.csv", dist_df[["name", "z", "mu", "sigma_mu"]].to_csv(index=False).encode())
    folder = Path(at.session_state["workdir"].name)
    names = {p.name for p in folder.rglob("*")}
    assert {"distances.csv", "covariance_total.cov", "sncov_results.zip"} <= names
    del at
    gc.collect()
    assert not folder.exists()


def test_zip_with_several_unrecognised_tables_does_not_crash():
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:  # two tables the app cannot classify, one zip
        zf.writestr("notes_a.csv", "foo,bar\n1,2\n")
        zf.writestr("notes_b.csv", "foo,baz\n3,4\n")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    next(u for u in at.file_uploader if u.key == "data").upload("mixed.zip", buf.getvalue(), "application/zip").run()
    assert not at.exception
    assert sum("Columns not recognised" in w.value for w in at.warning) == 2


def test_the_first_page_says_what_is_missing_in_the_light_curves():
    """Before anything is calculated: rows without a detection, and no value for the Milky Way dust."""
    rows = [f"SN1,0.05,-9,{59990 + 2 * i},{b},{99 if i == 3 else 17.5},0.03" for i in range(8) for b in ("g", "r")]
    data = "\n".join(["name,z,MWEBV,mjd,filter,mag,magerr", *rows]).encode()
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    next(u for u in at.file_uploader if u.key == "data").upload("own.csv", data, "text/csv").run()
    assert not at.exception and not at.error
    assert any("2 of 16 photometry rows left out" in i.value for i in at.info)
    assert any("1 of 1 light curves have no Milky Way dust value" in w.value for w in at.warning)
    assert any("read as blank: MWEBV (16)" in c.value for c in at.caption)
    # with an information table, the values may come from there: the result says what is still missing
    table = b"name,MWEBV\nSN1,0.03\n"
    next(u for u in at.file_uploader if u.key == "meta").upload("info.csv", table, "text/csv").run()
    assert not at.exception and not any("Milky Way dust value" in w.value for w in at.warning)


def test_downloads_offer_a_ready_zip_with_file_sizes(salt_csv):
    import zipfile

    at = _upload_and_build("salt.csv", salt_csv.read_bytes())
    at.run()  # the background thread has finished: zip is ready
    assert not at.exception
    out = Path(at.session_state["outdir"])
    z = out.parent / "sncov_results.zip"
    with zipfile.ZipFile(z) as zf:  # zip holds every output file, figures and report included
        assert sorted(zf.namelist()) == sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    labels = [b.label for b in at.get("download_button")]
    assert any(lb.startswith("Download everything (zip, ") and lb.endswith("B)") for lb in labels)
    assert any(lb.startswith("covariance_total.cov · ") for lb in labels)


@pytest.mark.network
def test_app_fits_light_curves_in_parallel(tmp_path):
    """Worker processes re-import the main script; they must not render the page."""
    pytest.importorskip("sncosmo")
    from sncov.simulate import simulate_lightcurves

    try:
        df = simulate_lightcurves(n=6, seed=2)
    except Exception as e:
        pytest.skip(f"SALT3 model unavailable: {e}")
    p = tmp_path / "lc.csv"
    df.to_csv(p, index=False)
    at = _upload_and_build("lc.csv", p.read_bytes())
    res = at.session_state["result"]
    assert len(res.lc_fits) == 6 and res.covariance.validation.passed
    # the plotted SALT curves must be the fitted ones: chi2 per point close to the fit's own
    import numpy as np

    from sncov.lightcurve import fitted_curves

    row = res.lc_fits.iloc[0]
    lc = next(x for x in at.session_state["lightcurves"] if str(x.name) == str(row["name"]))
    pulls = np.concatenate(
        [
            (b["flux"] - np.interp(b["time"], b["t_model"], b["f_model"])) / b["fluxerr"]
            for b in fitted_curves(lc, row.to_dict(), res.config.lightcurve)
            if b["f_model"] is not None
        ]
    )
    assert np.median(np.abs(pulls)) < 1.5
    assert not any("cannot be drawn" in c.value for c in at.caption)


def test_results_page_with_a_supernova_observed_twice(salt_df):
    """Both rows in one 10x10 window (as in Pantheon+) must not break the results page."""
    import pandas as pd

    twin = salt_df.iloc[[2]].assign(SURVEY="OTHER")
    df = pd.concat([salt_df.iloc[:3], twin, salt_df.iloc[3:40]], ignore_index=True)
    at = _upload_and_build("twice.csv", df.to_csv(index=False).encode())
    at.run()
    assert not at.exception
    assert any("Download everything" in b.label for b in at.get("download_button"))


def test_every_setting_of_a_loaded_config_is_used(monkeypatch):
    """The sidebar must not replace values of an uploaded YAML file with defaults."""
    import yaml

    from sncov.config import Config

    def change(v):
        if isinstance(v, dict):
            return {k: change(x) for k, x in v.items()}
        if isinstance(v, list):
            return [change(x) for x in v]
        if isinstance(v, bool):
            return not v
        return round(v * 1.07 + 0.0013, 6) if isinstance(v, float) else v + 1 if isinstance(v, int) else v

    d = change(Config().to_dict())
    d["standardization"]["sigma_int"] = {"default": 0.11, "LOWZ": 0.13}
    d["lightcurve"].update(model="salt2", band_prefix="des", band_map={"g": "desg"})
    for i, s in enumerate(d["systematics"]):
        s["enabled"] = i != 1
    want = Config.from_dict(d).to_dict()

    seen = {}
    original = Config.to_yaml

    def spy(self, path=None):
        seen["last"] = self.to_dict()  # the sidebar writes its final config for the download button
        return original(self, path)

    monkeypatch.setattr(Config, "to_yaml", spy)
    at = AppTest.from_file(str(APP), default_timeout=60).run()  # defaults are on screen first
    next(u for u in at.file_uploader if u.key == "cfgup").upload(
        "c.yaml", yaml.safe_dump(d).encode(), "text/yaml"
    ).run()
    assert not at.exception and not at.error
    assert seen["last"] == want


def test_steps_follow_the_analysis_from_every_starting_point(salt_csv):
    """Light-curve parameters show both matrices; distances skip steps 2 and 3."""
    import pandas as pd

    at = _upload_and_build("salt.csv", salt_csv.read_bytes())
    at.run()
    heads = [s.value for s in at.subheader]
    m1, m2 = (next(i for i, h in enumerate(heads) if h.startswith(m)) for m in ("Matrix 1", "Matrix 2"))
    assert m1 < heads.index("Distance moduli μ") < m2
    assert [t.label for t in at.tabs][:6] == [
        "1 · Light curves",
        "2 · m_B, x1, c",
        "3 · Matrix 1",
        "4 · Distances",
        "5 · Matrix 2",
        "Checks",
    ]
    assert any(m.value.startswith("μ = ") and " mag**" in m.value for m in at.markdown)  # the worked example

    # every supernova's own 3x3 matrix can be seen and downloaded, one by one or all together
    assert {"m1_dl_light_curve", "m1_dl_all_errors", "m1_dl_table", "m1_dl_zip"} <= {
        b.key for b in at.get("download_button")
    }
    next(s for s in at.selectbox if s.key == "m1_pick").select_index(5).run()
    assert not at.exception
    name = str(at.session_state["result"].eta_cov.table["name"][5])
    assert any(m.value.startswith(f"**{name}**: m_B = ") for m in at.markdown)

    t = at.session_state["result"].covariance.table
    mu = pd.DataFrame({"name": t["name"], "z": t["z"], "mu": t["mu"], "mu_err": t["mu_err_total"]})
    at = AppTest.from_file(str(APP), default_timeout=240).run()
    next(u for u in at.file_uploader if u.key == "data_other").upload(
        "mu.csv", mu.to_csv(index=False).encode(), "text/csv"
    ).run()
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    at.session_state["report_thread"].join(timeout=120)
    assert not at.exception and not at.error
    assert sum("not needed" in i.value for i in at.info) == 2
    assert not any(s.value.startswith("Matrix 1") for s in at.subheader)


@pytest.mark.network
def test_app_offers_salt_and_direct_and_compares_them():
    demo = APP.parents[2] / "demo" / "A_raw_lightcurves.csv"
    at = _upload_and_build(demo.name, demo.read_bytes())  # SALT is the default
    assert at.session_state["result"].method == "salt"
    assert not any("compared" in s.value for s in at.subheader)
    next(r for r in at.radio if r.key.startswith("method_")).set_value("direct").run()
    assert not any(r.key and r.key.startswith("ab_how_") for r in at.radio)  # no alpha, beta to choose
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    res = at.session_state["result"]
    assert res.method == "direct" and res.eta_cov is None and res.covariance.validation.passed
    text = " ".join(m.value for m in at.markdown)
    assert "Host dust A_V" in text and "Step 3 · not needed" in text
    assert any("SALT and direct method compared" in s.value for s in at.subheader)
    assert any("no Matrix 1" in i.value for i in at.info)
    # three supernovae moved beyond the range of the direct method, with a wrong distance: they do not count
    both = at.session_state["by_method"]
    far = sorted(both["direct"]["table"]["name"])[:3]
    for method, error in (("salt", 0.0), ("direct", 5.0)):
        t = both[method]["table"]
        t.loc[t["name"].isin(far), ["z", "mu"]] += [0.4, error]
    at.run()
    tile = next(m.value for m in at.markdown if "Scatter between the two" in m.value).split("Scatter between the two")[
        1
    ]
    assert f"{len(both['direct']['table']) - 3} supernovae in both with z ≤ 0.15" in tile
    assert float(re.search(r"\d+\.\d+", tile)[0]) < 0.5
    at.session_state["report_thread"].join(timeout=120)
    assert not getattr(res, "report_error", None)


def _shown_points(at) -> dict:
    """{legend entry: number of points} of the Hubble diagram on the page."""
    import json

    for chart in at.get("plotly_chart"):
        fig = json.loads(chart.proto.spec or chart.proto.figure.spec)
        if "distance modulus" in str(fig["layout"].get("yaxis", {}).get("title")):
            out = {}
            for tr in fig["data"]:
                if tr.get("mode") == "markers":
                    out[tr["name"]] = len(tr["text"])
            return out
    raise AssertionError("no Hubble diagram on the page")


def test_hubble_diagram_shows_every_supernova_of_many_surveys(salt_df):
    """Only 8 colours exist; the smaller surveys must be drawn together, not left out."""
    df = salt_df.iloc[:120].copy()
    df["SURVEY"] = [f"S{int(k**0.5):02d}" for k in range(120)]  # 11 surveys, sizes 1, 3, 5, ...
    at = _upload_and_build("many.csv", df.to_csv(index=False).encode())
    shown, n = _shown_points(at), at.session_state["result"].covariance.n
    assert sum(shown.values()) == n and len(shown) == 8 and "4 smaller surveys" in shown


def test_two_uploads_with_one_name_and_published_errors(salt_df):
    """night1/t.csv and night2/t.csv must both be used; errors of published alpha, beta enter Matrix 2."""
    import numpy as np

    df = salt_df[(salt_df["x1"].abs() < 2.8) & (salt_df["c"].abs() < 0.28)].drop_duplicates("CID").iloc[:60]
    at = AppTest.from_file(str(APP), default_timeout=240).run()
    next(u for u in at.file_uploader if u.key == "data").set_value(
        [
            ("t.csv", df.iloc[:30].to_csv(index=False).encode(), "text/csv"),
            ("t.csv", df.iloc[30:].to_csv(index=False).encode(), "text/csv"),
        ]
    ).run()
    assert not at.exception and not at.error
    next(r for r in at.radio if r.key.startswith("ab_how_")).set_value(1).run()
    for key, v in (("alpha_err_", 0.006), ("beta_err_", 0.075)):
        next(n for n in at.number_input if n.key.startswith(key)).set_value(v).run()
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    cov = at.session_state["result"].covariance
    assert cov.n == len(df)
    x1, c = cov.table["x1"].to_numpy(), cov.table["c"].to_numpy()
    got = sum(s.matrix for s in cov.systematics if s.name in ("alpha_error", "beta_error"))
    np.testing.assert_allclose(got, 0.006**2 * np.outer(x1, x1) + 0.075**2 * np.outer(c, c), atol=1e-14)
    at.session_state["report_thread"].join(timeout=120)
