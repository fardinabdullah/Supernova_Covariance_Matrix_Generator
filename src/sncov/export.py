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
from typing import Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd

ALL_FORMATS = ("cov", "cov_parts", "npz", "fits", "csv")
DEFAULT_FORMATS = ("cov", "npz", "fits")
# cov       covariance_total.cov (Pantheon text format)
# cov_parts covariance_stat.cov + covariance_sys.cov as text (also always inside .npz/.fits)
# csv       labelled N x N matrix; optional because text output of N^2 values is slow for large N


def check_formats(formats: Union[str, Iterable[str]]) -> List[str]:
    """The names as a list, from a list or from one text with commas.  A name that does not exist is an error."""
    names = formats.split(",") if isinstance(formats, str) else formats
    names = [n.strip() for n in names if n.strip()]
    unknown = sorted(set(names) - set(ALL_FORMATS))
    if unknown:
        raise ValueError(f"formats: unknown {unknown}; choose from {', '.join(ALL_FORMATS)}")
    return names


def write_cov(path, C: np.ndarray) -> Path:
    path = Path(path)
    n = C.shape[0]
    with open(path, "w", encoding="ascii") as f:
        f.write(f"{n}\n")
        # one value per line (Pantheon/SNANA layout); formatting a whole row per
        # call is ~N times fewer Python steps than one call per value
        np.savetxt(f, np.asarray(C, float), fmt="%.10e", delimiter="\n")
    return path


def compact_components(
    components: Dict[str, np.ndarray], vectors: Optional[Dict[str, np.ndarray]] = None
) -> Dict[str, np.ndarray]:
    """Store each component in its smallest exact form.

    * diagonal matrices  -> '<name>_diag'     (N,)      C = diag(v)
    * low-rank matrices  -> '<name>_vectors'  (N, K)    C = V V^T   (when K < N/4)
    * anything else      -> '<name>'          (N, N)
    Full N x N copies of every component would make a 3000-SN export ~1 GB."""
    out: Dict[str, np.ndarray] = {}
    vectors = vectors or {}
    for name, M in components.items():
        M = np.asarray(M, float)
        d = np.diag(M)
        if not np.any(M - np.diag(d)):
            out[f"{name}_diag"] = d
        elif name in vectors and vectors[name].shape[1] < M.shape[0] / 4:
            out[f"{name}_vectors"] = vectors[name]
        else:
            out[name] = M
    return out


def write_csv_matrix(path, C: np.ndarray, names: Optional[Iterable[str]] = None) -> Path:
    path = Path(path)
    names = list(names) if names is not None else [str(i) for i in range(C.shape[0])]
    pd.DataFrame(C, index=names, columns=names).to_csv(path, float_format="%.10e")
    return path


def write_npz(path, matrices: Dict[str, np.ndarray], table: pd.DataFrame) -> Path:
    path = Path(path)
    arrays = {k: np.asarray(v) for k, v in matrices.items()}
    arrays["names"] = np.array(table["name"].astype(str).tolist(), dtype=str)  # not object: loads without pickle
    for col in ("z", "zhel", "mu", "mu_err_total"):
        if col in table.columns:
            arrays[col] = table[col].to_numpy(float)
    big = sum(a.nbytes for a in arrays.values()) > 20e6
    (np.savez if big else np.savez_compressed)(path, **arrays)  # dense floats barely compress; skip it when large
    return path


def _ascii(text) -> str:
    """Closest plain-ASCII form of a text (FITS allows nothing else): accents are dropped, other letters become ?"""
    import unicodedata

    plain = "".join(ch for ch in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(ch))
    return plain.encode("ascii", "replace").decode("ascii")


def write_fits(path, matrices: Dict[str, np.ndarray], table: pd.DataFrame, header: Optional[dict] = None) -> Path:
    from astropy.io import fits
    from astropy.table import Table

    path = Path(path)
    items = list(matrices.items())
    prim = fits.PrimaryHDU(items[0][1].astype(np.float64))
    prim.header["EXTNAME"] = _ascii(items[0][0]).upper()[:68]
    prim.header["BUNIT"] = "mag2"
    prim.header["CONTENT"] = "SN Ia distance-modulus covariance"
    for k, v in (header or {}).items():
        try:
            prim.header[k[:8].upper()] = v
        except (ValueError, TypeError):
            pass
    hdus = [prim]
    for name, M in items[1:]:
        h = fits.ImageHDU(np.asarray(M, np.float64), name=_ascii(name).upper()[:68])
        h.header["BUNIT"] = "mag" if name.endswith("_vectors") else "mag2"
        if name.endswith("_vectors"):
            h.header["COMMENT"] = "low-rank factor V: component = V V^T"
        elif name.endswith("_diag"):
            h.header["COMMENT"] = "diagonal of a diagonal component"
        hdus.append(h)
    t = table.copy()
    for c in t.columns:
        if t[c].dtype == object or pd.api.types.is_string_dtype(t[c]):
            t[c] = t[c].map(_ascii).astype(object)
    plain = [_ascii(c) for c in t.columns]
    t.columns = [c if plain.count(c) == 1 else f"{c}_{i}" for i, c in enumerate(plain)]
    hdus.append(fits.BinTableHDU(Table.from_pandas(t), name="SNTABLE"))
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def write_table(path, table: pd.DataFrame) -> Path:
    path = Path(path)
    table.to_csv(path, index=False, float_format="%.10g", encoding="utf-8")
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
