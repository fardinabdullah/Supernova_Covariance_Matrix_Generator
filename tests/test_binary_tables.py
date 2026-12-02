"""Excel, Parquet and every common HDF5 layout give the same table as the CSV."""
import numpy as np
import pandas as pd
import pytest

from sncov.readers import load


def _excel(df, p):
    pytest.importorskip("openpyxl")
    df.to_excel(p, index=False)


def _parquet(df, p):
    pytest.importorskip("pyarrow")
    df.to_parquet(p)


def _pandas_h5(df, p):
    pytest.importorskip("tables")
    df.to_hdf(p, key="sn")


def _astropy_h5(df, p):
    pytest.importorskip("h5py")
    from astropy.table import Table
    Table.from_pandas(df).write(p, path="sn", format="hdf5")


def _columns_h5(df, p):
    h5py = pytest.importorskip("h5py")
    with h5py.File(p, "w") as f:
        g = f.create_group("data")
        for c in df.columns:
            v = df[c].to_numpy()
            g[c] = v.astype(">f8") if v.dtype.kind == "f" else (v if v.dtype.kind in "iu" else [str(x) for x in v])


@pytest.mark.parametrize("ext, write", [(".xlsx", _excel), (".parquet", _parquet), (".h5", _pandas_h5),
                                        (".h5", _astropy_h5), (".hdf5", _columns_h5)])
def test_same_table_as_csv(salt_csv, tmp_path, ext, write):
    df = pd.read_csv(salt_csv)
    p = tmp_path / f"t{ext}"
    write(df, p)
    ref, got = load(salt_csv)[0], load(p)[0]
    assert got.level is ref.level and len(got.df) == len(ref.df)
    assert list(got.df["name"].astype(str)) == list(ref.df["name"].astype(str))
    for c in ("z", "mb", "x1", "c"):
        np.testing.assert_allclose(got.df[c].astype(float), ref.df[c].astype(float))
