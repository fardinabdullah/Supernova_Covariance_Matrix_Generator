"""The demo files are what demo/make_demo_data.py writes: nobody can change one of them by accident."""

import importlib.util
import zipfile
from pathlib import Path

import pandas as pd
import pytest

DEMO = Path(__file__).resolve().parents[1] / "demo"


def _script():
    spec = importlib.util.spec_from_file_location("make_demo_data", DEMO / "make_demo_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same(name, folder, **read):
    old, new = (pd.read_csv(d / name, **read) for d in (DEMO, folder))
    pd.testing.assert_frame_equal(old, new, rtol=1e-6)


def test_parameter_and_distance_files_can_be_made_again(tmp_path):
    script = _script()
    script.salt_parameters(tmp_path)
    script.distances(tmp_path)
    _same("B_salt_parameters.FITRES", tmp_path, sep=r"\s+", comment="#")
    _same("C_distances_no_header.txt", tmp_path, sep="\t", header=None)


@pytest.mark.network
def test_light_curve_files_can_be_made_again(tmp_path):
    script = _script()
    script.light_curves(tmp_path)
    script.survey(tmp_path)
    script.new_telescope(tmp_path)
    for name in (
        "A_raw_lightcurves.csv",
        "E_survey_lightcurves.csv",
        "F_filter_curves.csv",
        "F_new_telescope_lightcurves.csv",
    ):
        _same(name, tmp_path)
    old, new = (zipfile.ZipFile(d / "A_raw_lightcurves_SNANA.zip") for d in (DEMO, tmp_path))
    assert old.namelist() == new.namelist() and len(old.namelist()) == 8
    assert all(old.read(n) == new.read(n) for n in old.namelist())
