"""A new telescope: its own filter curves, and alpha, beta fitted or taken from a paper."""

import io
import zipfile

import numpy as np
import pytest
import yaml

import sncov
from sncov.config import Config, LightCurveFit
from sncov.filters import effective_wavelength, load_filter_file, merge_filters, registered_name

# (centre, half width) in Angstrom: clearly not SDSS (4700, 6200, 7500)
SHAPES = {"g": (5000.0, 650.0), "r": (6500.0, 600.0), "i": (7900.0, 700.0)}


def curve(centre, half):
    w = np.linspace(centre - half - 200, centre + half + 200, 81)
    return w, 0.6 / (1 + np.exp((np.abs(w - centre) - half) / 40.0))


def write_curves(folder, unit=1.0, scale=1.0, sep=" ", head=""):
    folder.mkdir(exist_ok=True)
    out = []
    for k, s in SHAPES.items():
        w, t = curve(*s)
        p = folder / f"{k}.dat"
        p.write_text(
            head + "\n".join(f"{a * unit:.6f}{sep}{b * scale:.6f}" for a, b in zip(w, t, strict=True)), encoding="utf-8"
        )
        out.append(p)
    return out


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(unit=0.1),
        dict(unit=1e-4),
        dict(scale=100.0, sep=","),
        dict(unit=0.1, head="# my telescope\nWavelength (nm) Transmission\n"),
        dict(head="wavelength\ttransmission\n", sep="\t"),
    ],
)
def test_units_and_layouts_give_the_same_curve(tmp_path, kw):
    for p in write_curves(tmp_path / "f", **kw):
        got = load_filter_file(p)[p.stem]
        assert effective_wavelength(got) == pytest.approx(SHAPES[p.stem][0], abs=1.0)
        assert 0.55 < max(got["trans"]) <= 0.6


def test_one_table_and_zip_hold_several_filters(tmp_path):
    rows = ["filter,wavelength,transmission"]
    for k, s in SHAPES.items():
        rows += [f"{k},{a:.3f},{b:.6f}" for a, b in zip(*curve(*s), strict=True)]
    table = load_filter_file("all.csv", "\n".join(rows).encode())
    assert list(table) == ["g", "r", "i"]
    assert list(load_filter_file("all.csv", "\n".join(rows[1:]).encode())) == ["g", "r", "i"]  # no header
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in write_curves(tmp_path / "f"):
            z.write(p, f"curves/{p.name}")
    assert set(load_filter_file("f.zip", buf.getvalue())) == {"g", "r", "i"}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello world",
        "4000 0.1\n5000 0.2",
        "4000 0\n5000 0\n6000 0",
        "4000 0.1\n4000 0.5\n5000 0.2\n6000 0.1",
        "4000 0.1 3\n5000 0.2 3\n6000 0.1 3",
        "4000 0.1\n5000\n6000 0.2",
    ],
)
def test_files_that_are_no_filter_curve_are_refused(text):
    with pytest.raises(ValueError):
        load_filter_file("g.dat", text.encode())


def test_same_name_with_another_curve_is_not_replaced_silently():
    a, b = (
        dict(zip(("wave", "trans"), [list(map(float, x)) for x in curve(c, 600)], strict=True)) for c in (5000, 5200)
    )
    with pytest.raises(ValueError, match="twice"):
        merge_filters({"g": a}, {"g": b})
    assert registered_name("g", a) != registered_name("g", b)  # two telescopes can both have a g


def _survey(n=6):
    """Light curves seen through the new telescope's filters, called just g, r, i."""
    from sncov.simulate import simulate_lightcurves

    own = {
        k: dict(zip(("wave", "trans"), [[float(v) for v in x] for x in curve(*s)], strict=True))
        for k, s in SHAPES.items()
    }
    reg = {registered_name(k, c): k for k, c in own.items()}
    d = simulate_lightcurves(n=n, bands=tuple(reg), snr_peak=80, sigma_int=0.0, seed=5)
    d["band"] = d["band"].map(reg)
    return d, own


@pytest.mark.network
def test_own_filters_recover_the_true_supernovae_and_built_in_ones_do_not(tmp_path):
    d, _ = _survey()
    f = tmp_path / "lc.csv"
    d.drop(columns=["x1_true", "c_true", "mb_true"]).to_csv(f, index=False)
    truth = d.groupby("name")[["mb_true", "x1_true", "c_true"]].first()
    files = write_curves(tmp_path / "filters", unit=0.1)
    # through a settings file with paths next to it; 6 light curves are fitted in parallel processes
    (tmp_path / "cfg.yaml").write_text(
        yaml.safe_dump({"lightcurve": {"filters": {p.stem: f"filters/{p.name}" for p in files}}}), encoding="utf-8"
    )

    def off(cfg):
        cfg.cuts.enabled = False
        fit = sncov.run([str(f)], cfg, fit_cosmo=False).lc_fits.set_index("name")
        assert len(fit) == len(truth)
        return np.abs((fit["c"] - truth["c_true"]).median()), np.abs((fit["mb"] - truth["mb_true"]).median())

    cfg = Config.from_yaml(tmp_path / "cfg.yaml")
    assert effective_wavelength(cfg.lightcurve.filters["r"]) == pytest.approx(6500, abs=1)
    dc, dm = off(cfg)
    assert dc < 0.02 and dm < 0.03
    dc0, dm0 = off(Config())  # the same data read as SDSS filters
    assert dc0 > 3 * 0.02 or dm0 > 3 * 0.03
    again = Config.from_dict(yaml.safe_load(cfg.to_yaml()))  # config_used.yaml holds the curves themselves
    assert again.lightcurve.filters == cfg.lightcurve.filters


@pytest.mark.network
def test_band_map_links_a_differently_named_curve():
    from sncov.lightcurve import resolve_band

    c = dict(zip(("wave", "trans"), [list(map(float, x)) for x in curve(5000, 600)], strict=True))
    cfg = LightCurveFit(filters={"BD_green": c}, band_map={"g": "BD_green"})
    assert resolve_band("g", cfg) == resolve_band("BD_green", cfg) == registered_name("BD_green", c)
    assert resolve_band("r", cfg) == "sdssr"  # no own curve: the built-in one


def test_published_alpha_beta_are_used_as_given(salt_csv, tmp_path):
    import json

    from sncov.cli import main

    assert (
        main(
            [
                "build",
                str(salt_csv),
                "-o",
                str(tmp_path / "o"),
                "--alpha-beta",
                "0.141",
                "3.101",
                "--no-report",
                "--no-figures",
            ]
        )
        == 0
    )
    p = json.loads((tmp_path / "o" / "provenance.json").read_text(encoding="utf-8"))
    assert p["alpha_beta_used"] == {"alpha": 0.141, "beta": 3.101, "source": "settings"}
    assert not (tmp_path / "o" / "alpha_beta_fit.json").exists()
    used = yaml.safe_load((tmp_path / "o" / "config_used.yaml").read_text(encoding="utf-8"))
    assert used["standardization"]["alpha"] == 0.141 and used["fit"]["fit_alpha_beta"] is False


def test_app_offers_both_ways_and_reads_filter_curves(salt_csv, tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = Path(sncov.__file__).parent / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120).run()
    box = {u.key: u for u in at.file_uploader}
    box["filters"].upload(
        [(p.name, p.read_bytes(), "text/plain") for p in write_curves(tmp_path / "f")][0][0],
        (tmp_path / "f" / "g.dat").read_bytes(),
        "text/plain",
    ).run()
    assert not at.exception and not at.error
    assert any("centre (Å)" in d.value.columns and d.value["filter"].tolist() == ["g"] for d in at.dataframe)
    next(u for u in at.file_uploader if u.key == "data").upload("salt.csv", salt_csv.read_bytes(), "text/csv").run()
    next(r for r in at.radio if r.key.startswith("ab_how_")).set_value(1).run()
    next(n for n in at.number_input if n.key.startswith("alpha_")).set_value(0.141).run()
    next(n for n in at.number_input if n.key.startswith("beta_")).set_value(3.101).run()
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert not at.exception and not at.error
    ab = at.session_state["result"].alpha_beta
    assert (ab["alpha"], ab["beta"]) == (0.141, 3.101) and ab["source"] != "fitted"
    next(r for r in at.radio if r.key.startswith("ab_how_")).set_value(0).run()
    next(b for b in at.button if b.label == "Build covariance matrix").click().run()
    assert at.session_state["result"].alpha_beta["source"] == "fitted"
