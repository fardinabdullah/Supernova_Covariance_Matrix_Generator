import numpy as np
import pandas as pd
import pytest

from sncov.simulate import simulate_distance_table, simulate_salt_sample


@pytest.fixture(scope="session")
def salt_df():
    return simulate_salt_sample(seed=3)


@pytest.fixture(scope="session")
def dist_df(salt_df):
    return simulate_distance_table(salt_df)


@pytest.fixture
def salt_csv(tmp_path, salt_df):
    p = tmp_path / "salt.csv"
    salt_df.to_csv(p, index=False)
    return p


@pytest.fixture(autouse=True)
def _isolated_timing_history(tmp_path, monkeypatch):
    """Never let tests write into the user's real ~/.sncov timing history."""
    import sncov.estimate as est
    monkeypatch.setattr(est, "_HISTORY_FILE", tmp_path / "timing_history.json")
