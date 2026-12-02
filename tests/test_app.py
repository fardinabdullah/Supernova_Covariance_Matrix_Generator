"""The web app end to end: upload -> estimate -> build -> results (in-process, no browser)."""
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
    assert any("Estimated time" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    thread = at.session_state["report_thread"]
    thread.join(timeout=120)                 # figures + report are written in the background
    return at


def test_app_builds_from_salt_table(salt_csv):
    at = _upload_and_build("salt.csv", salt_csv.read_bytes())
    assert any("covariance matrix" in s.value and "estimated" in s.value for s in at.success)
    assert at.session_state["result"].covariance.validation.passed
    assert (Path(at.session_state["outdir"]) / "report.html").exists()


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
