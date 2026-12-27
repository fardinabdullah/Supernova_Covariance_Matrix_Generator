"""Quality cuts and the search for supernovae that were observed twice."""

import numpy as np
import pandas as pd

from sncov.config import Cuts, Duplicates
from sncov.quality import apply_cuts, duplicate_groups
from sncov.schema import DataLevel

GOOD = dict(z=0.2, mb=21.0, x1=0.0, c=0.0, mb_err=0.03, x1_err=0.2, c_err=0.02, t0_err=0.1, fitprob=0.5)


def test_every_cut_removes_its_supernova_and_says_why():
    cases = {
        "kept": {},
        "|x1| > 3.0": dict(x1=-3.2),
        "c < -0.3": dict(c=-0.31),
        "c > 0.3": dict(c=0.31),
        "sigma_x1 > 1.5": dict(x1_err=1.6),
        "sigma_t0 > 2.0 d": dict(t0_err=2.5),
        "fit probability < 0.001": dict(fitprob=1e-4),
        "z < 0.01": dict(z=0.005),
        "z <= 0": dict(z=0.0),
        "missing/invalid mb": dict(mb=np.nan),
        "missing/invalid c_err": dict(c_err=0.0),
    }
    df = pd.DataFrame([{**GOOD, **change, "name": why} for why, change in cases.items()])
    kept, removed = apply_cuts(df, Cuts(z_min=0.01), DataLevel.SALT)
    assert list(kept["name"]) == ["kept"]
    assert len(removed) == len(cases) - 1
    for name, reason in removed.itertuples(index=False):
        assert reason == name  # each row is removed by the cut it was made for


def test_cuts_can_be_switched_off_but_unusable_rows_never_pass():
    df = pd.DataFrame([{**GOOD, "name": "red", "c": 0.9}, {**GOOD, "name": "no error", "mb_err": np.nan}])
    kept, removed = apply_cuts(df, Cuts(enabled=False), DataLevel.SALT)
    assert list(kept["name"]) == ["red"] and list(removed["name"]) == ["no error"]


def test_the_same_supernova_is_found_by_name_or_by_position():
    df = pd.DataFrame(
        {
            "name": ["SN 1", "other", "sn 1", "same place", "same place, farther", "0.5 arcsec away"],
            "ra": [10.0, 150.0, 200.0, 150.0, 150.0, 150.0],
            "dec": [0.0, 20.0, 50.0, 20.0, 20.0, 20.0 + 0.5 / 3600],
            "z": [0.1, 0.3, 0.1, 0.3005, 0.4, 0.3],
        }
    )
    groups = duplicate_groups(df, Duplicates())
    assert groups[0] == groups[2]  # by name, although the positions differ
    assert groups[1] == groups[3] == groups[5]  # by position and redshift
    assert len(set(groups)) == 3  # the one at another redshift stays alone
    assert len(set(duplicate_groups(df, Duplicates(enabled=False)))) == len(df)


def _groups(**columns):
    apart = []
    groups = duplicate_groups(pd.DataFrame(columns), Duplicates(), apart)
    return list(groups), apart


def test_two_supernovae_in_one_galaxy_are_not_the_same_one():
    """Two pairs of the DES survey, listed with the position of their galaxy, and one supernova seen by two surveys."""
    ra, dec = [53.294861, 53.294842, 35.409367, 35.409367, 64.4077, 64.4077], [-27.957586, -27.957588] + [-5.76592] * 2
    dates = [57286.3, 57001.7, 57345.4, 57362.2, 53599.2, 2453599.6]  # the last one as Julian Date
    names = ["1307830", "1315950", "1336693", "1339102", "2005df", "2005df_ANU"]
    columns = dict(name=names, ra=ra, dec=dec + [-62.7693] * 2, z=[0.35948] * 2 + [0.64795] * 2 + [0.00407] * 2)
    assert _groups(**columns, t0=dates) == ([0, 1, 2, 3, 4, 4], [(0, 1), (2, 3)])
    # without a usable date the position decides, as before
    assert _groups(**columns, t0=[np.nan, 57001.7, 345.4, 362.2, 0, 0]) == ([0, 0, 2, 2, 4, 4], [])
    assert _groups(**columns) == ([0, 0, 2, 2, 4, 4], [])


def test_official_names_with_and_without_prefix_are_one_name():
    names = [
        "2016coj",
        "SN2016coj",
        "SN 2016coj",
        "AT2016coj",
        "SN2016cob",
        "2016",
        "SN 2016",
        "ATLAS16cpu",
        "LAS16cpu",
    ]
    assert _groups(name=names, z=[0.005] * 9) == ([0, 0, 0, 0, 4, 5, 6, 7, 8], [])


def test_two_surveys_may_use_the_same_numbers():
    names, z = ["1", "2", "3", "1", "2", "3"], [0.10, 0.20, 0.30, 0.45, 0.21, 0.30]
    assert _groups(name=names, z=z) == ([0, 1, 2, 3, 1, 2], [(0, 3)])
    dates = [60000, 60100, 60200, 60300, 60103, 60500]
    assert _groups(name=names, z=z, t0=dates) == ([0, 1, 2, 3, 1, 5], [(0, 3), (2, 5)])


def test_supernovae_that_only_look_the_same_share_no_error(tmp_path, salt_df):
    import sncov

    t = salt_df.head(30).drop(columns=["MU_TRUE"]).assign(PKMJD=60000.0)
    for column in ("RA", "DEC", "zHD", "zHEL"):
        t.loc[t.index[1], column] = t.loc[t.index[0], column]
    shared = {}
    for days in (2, 200):
        t.loc[t.index[1], "PKMJD"] = 60000.0 + days
        t.to_csv(tmp_path / "t.csv", index=False)
        config = sncov.Config()
        config.fit.enabled = False
        cov = sncov.run([tmp_path / "t.csv"], config, fit_cosmo=False).covariance
        shared[days] = cov.cov_stat[0, 1]
        assert ("1 pair(s) with the same name or position differ" in " ".join(cov.notes)) == (days == 200)
    assert shared[2] > 0.01 and shared[200] == 0.0


def test_a_merge_names_the_supernovae_that_the_published_sample_already_has(tmp_path, salt_df):
    """Found by position as well, because a new survey gives its supernovae other names."""
    import sncov

    base = salt_df.iloc[:12].rename(columns={"CID": "name"})[["name", "SURVEY", "zHD", "RA", "DEC"]]
    base.assign(mu=38.0, mu_err=0.1).to_csv(tmp_path / "base.csv", index=False)
    np.savetxt(tmp_path / "base_cov.txt", np.eye(12) * 0.01)
    new = salt_df.iloc[10:30].drop(columns=["MU_TRUE"])
    new["CID"] = [f"NEW{i}" for i in range(20)]
    new.to_csv(tmp_path / "new.csv", index=False)
    config = sncov.Config()
    config.fit.enabled = False
    result = sncov.run([tmp_path / "new.csv"], config, base=[tmp_path / "base.csv", tmp_path / "base_cov.txt"])
    assert result.merged.overlaps == ["NEW0", "NEW1"]
