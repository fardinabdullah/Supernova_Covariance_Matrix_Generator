"""The web app end to end: upload -> build -> results -> downloads (in-process, no browser)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "src" / "sncov" / "app.py"


def _upload_and_build(name: str, data: bytes) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=240).run()
    assert not at.exception
    next(u for u in at.file_uploader if u.key == "data").upload(name, data, "text/csv").run()
    assert not at.exception
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    thread = at.session_state["report_thread"]
    thread.join(timeout=120)                 # figures + report are written in the background
    return at


def test_app_builds_from_salt_table(salt_csv):
    at = _upload_and_build("salt.csv", salt_csv.read_bytes())
    assert any("covariance matrix" in s.value and " in **" in s.value for s in at.success)
    assert at.session_state["result"].covariance.validation.passed
    assert (Path(at.session_state["outdir"]) / "report.html").exists()


def test_zip_with_several_unrecognised_tables_does_not_crash(tmp_path):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:            # two tables the app cannot classify, one zip
        zf.writestr("notes_a.csv", "foo,bar\n1,2\n")
        zf.writestr("notes_b.csv", "foo,baz\n3,4\n")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    next(u for u in at.file_uploader if u.key == "data").upload("mixed.zip", buf.getvalue(), "application/zip").run()
    assert not at.exception
    assert sum("Columns not recognised" in w.value for w in at.warning) == 2


def test_downloads_offer_a_ready_zip_with_file_sizes(salt_csv):
    import zipfile
    at = _upload_and_build("salt.csv", salt_csv.read_bytes())
    at.run()                                  # the background thread has finished: zip is ready
    assert not at.exception
    out = Path(at.session_state["outdir"])
    z = out.parent / "sncov_results.zip"
    with zipfile.ZipFile(z) as zf:            # zip holds every output file, figures and report included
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


def test_results_page_with_a_supernova_observed_twice(tmp_path, salt_df):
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
        seen["last"] = self.to_dict()                # the sidebar writes its final config for the download button
        return original(self, path)

    monkeypatch.setattr(Config, "to_yaml", spy)
    at = AppTest.from_file(str(APP), default_timeout=60).run()      # defaults are on screen first
    next(u for u in at.file_uploader if u.key == "cfgup").upload("c.yaml", yaml.safe_dump(d).encode(), "text/yaml").run()
    assert not at.exception and not at.error
    assert seen["last"] == want
