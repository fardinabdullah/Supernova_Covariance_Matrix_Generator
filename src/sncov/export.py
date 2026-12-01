"""Writers for covariance matrices and Hubble-diagram tables.

Formats
-------
cov    Pantheon+/SNANA text: first line N, then the N*N elements row by row
npz    NumPy archive: cov, cov_stat, cov_sys, every component, names, z, mu
fits   primary HDU = total covariance, image HDUs per part, BINTABLE = SN table
csv    plain comma-separated N x N matrix (+ header row of SN names)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

ALL_FORMATS = ("cov", "npz", "fits", "csv")


def write_cov(path, C: np.ndarray) -> Path:
    path = Path(path)
    n = C.shape[0]
    with open(path, "w", encoding="ascii") as f:
        f.write(f"{n}\n")
        np.savetxt(f, C.reshape(-1), fmt="%.10e")
    return path


def write_csv_matrix(path, C: np.ndarray, names: Optional[Iterable[str]] = None) -> Path:
    path = Path(path)
    names = list(names) if names is not None else [str(i) for i in range(C.shape[0])]
    pd.DataFrame(C, index=names, columns=names).to_csv(path, float_format="%.10e")
    return path


def write_npz(path, matrices: Dict[str, np.ndarray], table: pd.DataFrame) -> Path:
    path = Path(path)
    arrays = {k: np.asarray(v) for k, v in matrices.items()}
    arrays["names"] = table["name"].astype(str).to_numpy()
    for col in ("z", "zhel", "mu", "mu_err_total"):
        if col in table.columns:
            arrays[col] = table[col].to_numpy(float)
    np.savez_compressed(path, **arrays)
    return path


def write_fits(path, matrices: Dict[str, np.ndarray], table: pd.DataFrame, header: Optional[dict] = None) -> Path:
    from astropy.io import fits
    from astropy.table import Table

    path = Path(path)
    items = list(matrices.items())
    prim = fits.PrimaryHDU(items[0][1].astype(np.float64))
    prim.header["EXTNAME"] = items[0][0].upper()[:68]
    prim.header["BUNIT"] = "mag2"
    prim.header["CONTENT"] = "SN Ia distance-modulus covariance"
    for k, v in (header or {}).items():
        try:
            prim.header[k[:8].upper()] = v
        except (ValueError, TypeError):
            pass
    hdus = [prim]
    for name, M in items[1:]:
        h = fits.ImageHDU(np.asarray(M, np.float64), name=name.upper()[:68])
        h.header["BUNIT"] = "mag2"
        hdus.append(h)
    t = table.copy()
    for c in t.columns:
        if t[c].dtype == object:
            t[c] = t[c].astype(str)
    hdus.append(fits.BinTableHDU(Table.from_pandas(t), name="SNTABLE"))
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def write_table(path, table: pd.DataFrame) -> Path:
    path = Path(path)
    table.to_csv(path, index=False, float_format="%.8g")
    return path


def write_json(path, obj) -> Path:
    path = Path(path)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")
    return path
