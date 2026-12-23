"""Format-agnostic readers.

``load(path)`` accepts essentially anything a supernova group is likely to hand
over and returns a list of :class:`LoadedTable` / :class:`LoadedMatrix` objects
with columns already translated to the canonical schema (see
:mod:`sncov.schema`).

Supported inputs
----------------
Tables
    CSV, TSV, whitespace text (``.txt``/``.dat``/``.csv``/``.tsv``, optionally
    ``.gz``), SNANA ``FITRES`` (``VARNAMES:`` / ``SN:`` rows), FITS binary
    tables, NASA/IPAC ``.tbl``, ECSV, VOTable, HDF5, Parquet, JSON, Excel.
    Header-less files (e.g. Union2.1) are recognised by column count.
Light curves
    Any of the table formats above with time / band / flux(err) or mag(err)
    columns (one or many SNe, grouped by a ``name`` column); SNANA ``.DAT``
    light-curve files (``VARLIST:`` / ``OBS:``); SNANA ``*_HEAD.FITS`` +
    ``*_PHOT.FITS`` pairs.
Matrices
    Pantheon-style ``.cov`` (first value N, then N*N values), plain square text
    matrices, ``.npy``, ``.npz``, FITS image HDUs.
Archives
    ``.zip`` - every member is loaded (safe extraction, no path traversal).
"""
from __future__ import annotations

import gzip
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .schema import (
    HEADERLESS_LAYOUTS,
    DataLevel,
    canonicalize,
    detect_level,
    to_numeric_canonical,
)

PathLike = Union[str, os.PathLike]

#: SNANA metadata that is only meaningful when positive (-9 = undefined)
_SNANA_POSITIVE = {"calibrator_mu", "calibrator_mu_err", "z", "zhel", "host_logmass", "vpec_err", "t0_guess"}

#: SNANA FLUXCAL convention: mag = 27.5 - 2.5 log10(FLUXCAL)
SNANA_ZP = 27.5


class FormatError(ValueError):
    """Raised when a file cannot be interpreted."""


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class LightCurve:
    """Photometry of one supernova in sncosmo-ready canonical form."""

    name: str
    data: pd.DataFrame                      # time, band, flux, fluxerr, zp, zpsys
    meta: Dict[str, Any] = field(default_factory=dict)   # z, zhel, mwebv, ra, dec, survey

    @property
    def bands(self) -> List[str]:
        return sorted(self.data["band"].astype(str).unique())


@dataclass
class LoadedTable:
    df: pd.DataFrame
    level: DataLevel
    source: str
    fmt: str
    mapping: Dict[str, str] = field(default_factory=dict)
    lightcurves: List[LightCurve] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        n = len(self.lightcurves) if self.level is DataLevel.LIGHTCURVE else len(self.df)
        unit = "light curves" if self.level is DataLevel.LIGHTCURVE else "rows"
        return f"{Path(self.source).name}: {self.fmt}, {self.level.label}, {n} {unit}"


@dataclass
class LoadedMatrix:
    matrix: np.ndarray
    source: str
    fmt: str
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return f"{Path(self.source).name}: {self.fmt}, {self.matrix.shape[0]}x{self.matrix.shape[1]} matrix"


Loaded = Union[LoadedTable, LoadedMatrix]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$|^[+-]?(nan|inf|NaN|Inf)$")


def _is_num(tok: str) -> bool:
    return bool(_NUM_RE.match(tok.strip()))


def _strip_ext(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return Path(name).suffix


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise FormatError(f"{path}: cannot decode text")


def _split(line: str, sep: Optional[str]) -> List[str]:
    if sep is None:
        return line.split()
    if '"' in line:                       # quoted fields may contain the separator
        import csv
        return [t.strip() for t in next(csv.reader([line], delimiter=sep, skipinitialspace=True))]
    return [t.strip() for t in line.split(sep)]


def _numeric_frac(tokens: Sequence[str]) -> float:
    return sum(_is_num(t) for t in tokens) / max(len(tokens), 1)


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns that are entirely numeric-looking to floats/ints."""
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            conv = pd.to_numeric(df[col], errors="coerce")
            ok = conv.notna() | df[col].isna() | df[col].astype(str).str.strip().isin(["", "nan", "NaN", "-"])
            if ok.all() and conv.notna().any():
                df[col] = conv
    return df


# ---------------------------------------------------------------------------
# Text parsing
# ---------------------------------------------------------------------------
def _parse_fitres(text: str) -> pd.DataFrame:
    """SNANA FITRES / BBC output: ``VARNAMES: ...`` then ``SN: ...`` rows."""
    header: Optional[List[str]] = None
    rows: List[List[str]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("VARNAMES:"):
            header = s.split()[1:]
            continue
        if header is None:
            continue
        toks = s.split()
        if toks[0].endswith(":"):
            toks = toks[1:]
        if len(toks) == len(header):
            rows.append(toks)
    if header is None or not rows:
        raise FormatError("FITRES file without VARNAMES/rows")
    df = pd.DataFrame(rows, columns=header)
    return _coerce_numeric(df)


def _parse_snana_lc(text: str, source: str) -> LightCurve:
    """SNANA ASCII light curve (``SNID:``, ``VARLIST:``, ``OBS:`` rows)."""
    meta: Dict[str, Any] = {}
    varlist: Optional[List[str]] = None
    rows: List[List[str]] = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith("VARLIST:"):
            varlist = s.split()[1:]
            continue
        if s.startswith("OBS:"):
            rows.append(s.split()[1:])
            continue
        m = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", s)
        if m:
            key, val = m.group(1), m.group(2).split()
            if val:
                meta[key] = val[0]
                if len(val) >= 3 and val[1] in ("+-", "±"):
                    meta[key + "_ERR"] = val[2]
    if varlist is None or not rows:
        raise FormatError(f"{source}: SNANA light curve without VARLIST/OBS rows")
    rows = [r for r in rows if len(r) == len(varlist)]
    phot = _coerce_numeric(pd.DataFrame(rows, columns=varlist))
    phot = canonicalize(phot)
    m2: Dict[str, Any] = {}
    for key, canon in [("REDSHIFT_HELIO", "zhel"), ("REDSHIFT_FINAL", "z"), ("REDSHIFT_CMB", "z"),
                       ("REDSHIFT_FINAL_ERR", "zerr"), ("REDSHIFT_HELIO_ERR", "zhel_err"),
                       ("MWEBV", "mwebv"), ("RA", "ra"), ("DECL", "dec"), ("DEC", "dec"),
                       ("SUBSURVEY", "survey"), ("SURVEY", "survey"), ("HOSTGAL_LOGMASS", "host_logmass"),
                       ("HOST_LOGMASS", "host_logmass"), ("VPEC_ERR", "vpec_err"), ("PEAKMJD", "t0_guess"),
                       ("SEARCH_PEAKMJD", "t0_guess"), ("IS_CALIBRATOR", "is_calibrator"), ("CEPH_DIST", "calibrator_mu"),
                       ("CEPH_DIST_ERR", "calibrator_mu_err")]:
        if key in meta and canon not in m2:
            v = meta[key]
            val = float(v) if _is_num(v) else v
            if canon in _SNANA_POSITIVE and isinstance(val, float) and val <= 0:
                continue                      # SNANA writes -9 for "undefined"
            m2[canon] = val
    name = str(meta.get("SNID", meta.get("CID", Path(source).stem)))
    if "zp" not in phot.columns and "flux" in phot.columns:
        phot["zp"] = SNANA_ZP
    return LightCurve(name=name, data=phot, meta=m2)


def _parse_matrix_text(text: str) -> Optional[np.ndarray]:
    """Pantheon ``.cov`` (N then N*N values) or a plain square numeric block."""
    lines = [l.split("#", 1)[0].strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    if not lines:
        return None
    toks: List[str] = []
    for l in lines:
        toks.extend(l.replace(",", " ").split())
    if not all(_is_num(t) for t in toks):
        return None
    vals = np.array([float(t.replace("d", "e").replace("D", "e")) for t in toks])
    first = vals[0]
    if first == int(first) and first > 0:
        n = int(first)
        if vals.size == 1 + n * n:
            return vals[1:].reshape(n, n)
    n = int(round(np.sqrt(vals.size)))
    rows = len(lines)
    if n * n == vals.size and rows in (n, n * n) and n > 1:
        m = vals.reshape(n, n)
        scale = np.nanmax(np.abs(m)) or 1.0
        # a plain square block is only accepted as a covariance if symmetric
        if np.allclose(m, m.T, rtol=1e-6, atol=1e-9 * scale):
            return m
    return None


def _parse_delimited(text: str) -> pd.DataFrame:
    """Generic CSV/TSV/whitespace table with smart header detection."""
    all_lines = text.splitlines()
    comments: List[str] = []
    data_lines: List[str] = []
    for l in all_lines:
        s = l.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("%") or s.startswith("\\"):
            if not data_lines:
                comments.append(s.lstrip("#%\\").strip())
            continue
        data_lines.append(s)
    if not data_lines:
        raise FormatError("no data lines")

    first = data_lines[0]
    if "," in first:
        sep: Optional[str] = ","
    elif "\t" in first:
        sep = "\t"
    elif ";" in first and len(first.split(";")) > 2:
        sep = ";"
    elif "|" in first and first.count("|") >= 2:
        sep = "|"
    else:
        sep = None

    t1 = _split(first, sep)
    t2 = _split(data_lines[1], sep) if len(data_lines) > 1 else t1
    header: Optional[List[str]] = None
    body = data_lines
    if _numeric_frac(t1) < _numeric_frac(t2) or (_numeric_frac(t1) == 0 and len(data_lines) == 1):
        header, body = t1, data_lines[1:]
    elif comments:
        cand = _split(comments[-1], sep)
        if len(cand) == len(t1) and _numeric_frac(cand) == 0:
            header = cand
    if sep == "|":
        header = [h for h in header if h] if header else header

    rows = [_split(l, sep) for l in body]
    if sep == "|":
        rows = [[t for t in r if t != ""] for r in rows]
    ncol = len(header) if header else max(len(r) for r in rows)
    rows = [r[:ncol] + [""] * (ncol - len(r)) for r in rows]
    if header is None:
        header = list(HEADERLESS_LAYOUTS.get(ncol, [f"col{i}" for i in range(ncol)]))
    df = pd.DataFrame(rows, columns=[h.strip() for h in header])
    df = df.replace({"": np.nan})
    return _coerce_numeric(df)


# ---------------------------------------------------------------------------
# Light-curve assembly
# ---------------------------------------------------------------------------
_META_COLS = ["is_calibrator", "calibrator_mu", "calibrator_mu_err", "z", "zhel", "zerr", "vpec_err", "mwebv", "ra", "dec", "survey", "host_logmass", "host_logmass_err"]


def _standardize_phot(df: pd.DataFrame, default_zpsys: str = "") -> pd.DataFrame:
    """Return time, band, flux, fluxerr, zp, zpsys (fluxes derived from mags if needed).

    zpsys "" means the file does not state a magnitude system; the fitter then
    uses lightcurve.band_zpsys / lightcurve.zpsys."""
    out = pd.DataFrame({"time": pd.to_numeric(df["time"], errors="coerce"),
                        "band": df["band"].astype(str).str.strip()})
    if "flux" in df.columns and "fluxerr" in df.columns:
        out["flux"] = pd.to_numeric(df["flux"], errors="coerce")
        out["fluxerr"] = pd.to_numeric(df["fluxerr"], errors="coerce")
        out["zp"] = pd.to_numeric(df["zp"], errors="coerce") if "zp" in df.columns else SNANA_ZP
    else:
        zp = pd.to_numeric(df["zp"], errors="coerce") if "zp" in df.columns else SNANA_ZP
        mag = pd.to_numeric(df["mag"], errors="coerce")
        magerr = pd.to_numeric(df["magerr"], errors="coerce")
        out["zp"] = zp
        out["flux"] = 10 ** (-0.4 * (mag - zp))
        out["fluxerr"] = out["flux"] * 0.4 * np.log(10) * magerr
    out["zpsys"] = df["zpsys"].astype(str).str.lower() if "zpsys" in df.columns else default_zpsys
    good = np.isfinite(out["time"]) & np.isfinite(out["flux"]) & np.isfinite(out["fluxerr"]) & (out["fluxerr"] > 0)
    return out.loc[good].sort_values("time").reset_index(drop=True)


def _lightcurves_from_table(df: pd.DataFrame, source: str) -> List[LightCurve]:
    groups = df.groupby("name", sort=False) if "name" in df.columns else [(Path(source).stem, df)]
    lcs: List[LightCurve] = []
    for name, g in groups:
        meta: Dict[str, Any] = {}
        for col in _META_COLS:
            if col in g.columns:
                v = g[col].dropna()
                if len(v):
                    meta[col] = v.iloc[0]
        lcs.append(LightCurve(name=str(name), data=_standardize_phot(g), meta=meta))
    return lcs


def _finalize_table(df: pd.DataFrame, source: str, fmt: str,
                    overrides: Optional[Mapping[str, str]], prefer: str) -> LoadedTable:
    cdf = to_numeric_canonical(canonicalize(df, overrides))
    mapping = cdf.attrs.get("column_mapping", {})
    level = detect_level(cdf, prefer)
    lt = LoadedTable(df=cdf, level=level, source=source, fmt=fmt, mapping=mapping)
    if level is DataLevel.LIGHTCURVE:
        lt.lightcurves = _lightcurves_from_table(cdf, source)
    return lt


def _lc_table(lcs: List[LightCurve], source: str, fmt: str) -> LoadedTable:
    frames = []
    for lc in lcs:
        lc.data = _standardize_phot(lc.data) if "flux" not in lc.data or "zpsys" not in lc.data else lc.data
        d = lc.data.copy()
        d.insert(0, "name", lc.name)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return LoadedTable(df=df, level=DataLevel.LIGHTCURVE, source=source, fmt=fmt, lightcurves=lcs)


# ---------------------------------------------------------------------------
# Format-specific loaders
# ---------------------------------------------------------------------------
def _load_fits(path: Path, overrides, prefer) -> List[Loaded]:
    from astropy.io import fits
    from astropy.table import Table

    name = path.name.upper()
    if "_HEAD.FITS" in name:
        phot = Path(str(path).replace("_HEAD.FITS", "_PHOT.FITS").replace("_head.fits", "_phot.fits"))
        if phot.exists():
            return [_load_snana_fits(path, phot)]
    if "_PHOT.FITS" in name:
        return []  # loaded together with its HEAD file

    out: List[Loaded] = []
    with fits.open(path, memmap=False) as hdul:
        for i, hdu in enumerate(hdul):
            if hdu.data is None:
                continue
            if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)):
                arr = np.asarray(hdu.data, dtype=float)
                if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                    out.append(LoadedMatrix(arr, str(path), f"FITS image HDU {i} ({hdu.name})"))
                elif arr.ndim == 1 and int(np.sqrt(arr.size)) ** 2 == arr.size:
                    n = int(np.sqrt(arr.size))
                    out.append(LoadedMatrix(arr.reshape(n, n), str(path), f"FITS image HDU {i} (flattened)"))
            elif isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                t = Table(hdu.data)
                scalar = [c for c in t.colnames if t[c].ndim == 1]
                df = t[scalar].to_pandas()
                for c in df.columns:
                    if df[c].dtype == object:
                        df[c] = df[c].apply(lambda v: v.decode().strip() if isinstance(v, bytes) else v)
                out.append(_finalize_table(df, str(path), f"FITS table HDU {i} ({hdu.name})", overrides, prefer))
    if not out:
        raise FormatError(f"{path}: no usable FITS HDU")
    return out


def _load_snana_fits(head: Path, phot: Path) -> LoadedTable:
    from astropy.io import fits

    with fits.open(head) as hh, fits.open(phot) as ph:
        H = hh[1].data
        P = ph[1].data
        hcols = {c.upper(): c for c in H.columns.names}
        def _native(a):
            # FITS stores numbers big-endian; pandas cannot sort/index those
            a = np.asarray(a)
            if a.dtype.kind in "SU":
                return np.char.strip(a.astype(str))
            return a.astype(a.dtype.newbyteorder("=")) if a.dtype.byteorder not in ("=", "|") else a

        pdf = pd.DataFrame({c: _native(P[c]) for c in P.columns.names if np.asarray(P[c]).ndim == 1})
        pdf = canonicalize(pdf)
        lcs: List[LightCurve] = []
        for row in H:
            lo, hi = int(row[hcols["PTROBS_MIN"]]) - 1, int(row[hcols["PTROBS_MAX"]])
            seg = pdf.iloc[lo:hi].copy()
            if "zp" not in seg.columns:
                seg["zp"] = SNANA_ZP
            meta: Dict[str, Any] = {}
            for key, canon in [("REDSHIFT_HELIO", "zhel"), ("REDSHIFT_FINAL", "z"), ("MWEBV", "mwebv"),
                               ("RA", "ra"), ("DEC", "dec"), ("DECL", "dec"), ("REDSHIFT_FINAL_ERR", "zerr"),
                               ("HOSTGAL_LOGMASS", "host_logmass"), ("VPEC_ERR", "vpec_err"), ("IS_CALIBRATOR", "is_calibrator"), ("CEPH_DIST", "calibrator_mu"),
                       ("CEPH_DIST_ERR", "calibrator_mu_err")]:
                if key in hcols and canon not in meta:
                    val = float(row[hcols[key]])
                    if canon in _SNANA_POSITIVE and val <= 0:
                        continue              # SNANA writes -9 for "undefined"
                    meta[canon] = val
            for key in ("SUBSURVEY", "SURVEY"):
                if key in hcols:
                    v = row[hcols[key]]
                    v = v.decode() if isinstance(v, bytes) else str(v)
                    if v.strip():
                        meta["survey"] = v.strip()
                        break
            snid = row[hcols["SNID"]]
            snid = snid.decode().strip() if isinstance(snid, bytes) else str(snid).strip()
            lcs.append(LightCurve(name=snid, data=_standardize_phot(seg), meta=meta))
    return _lc_table(lcs, str(head), "SNANA FITS (HEAD+PHOT)")


def _load_astropy_table(path: Path, fmt: str, overrides, prefer) -> List[Loaded]:
    from astropy.table import Table

    t = Table.read(path, format=fmt)
    scalar = [c for c in t.colnames if t[c].ndim == 1]
    df = t[scalar].to_pandas()
    return [_finalize_table(df, str(path), fmt.upper(), overrides, prefer)]


def _read_hdf5(path: Path) -> pd.DataFrame:
    """Table in an HDF5 file: a structured dataset (astropy, h5py), a group of
    equal-length 1-D columns, or a pandas store. The largest table is used."""
    import h5py
    tables: List[pd.DataFrame] = []

    def column(a: np.ndarray) -> np.ndarray:
        if a.dtype.kind in "SO":
            return np.array([v.decode("utf-8", "replace") if isinstance(v, bytes) else v for v in a], dtype=object)
        return a.astype(a.dtype.newbyteorder("="))

    def visit(group) -> None:
        cols = {}
        for name, obj in group.items():
            if isinstance(obj, h5py.Group):
                visit(obj)
            elif isinstance(obj, h5py.Dataset) and obj.ndim == 1:
                if obj.dtype.names:
                    rec = obj[()]
                    tables.append(pd.DataFrame({n: column(rec[n]) for n in rec.dtype.names if rec[n].ndim == 1}))
                elif not name.endswith("__table_column_meta__"):
                    cols[name] = column(obj[()])
        if len(cols) > 1 and len({len(v) for v in cols.values()}) == 1:
            tables.append(pd.DataFrame(cols))

    with h5py.File(path, "r") as f:
        is_pandas = any("pandas_type" in g.attrs for g in f.values())
        if not is_pandas:
            visit(f)
    if is_pandas:
        return pd.read_hdf(path)
    if not tables:
        raise FormatError(f"{path}: no table found in the HDF5 file")
    return max(tables, key=len)


def _load_npz(path: Path) -> List[Loaded]:
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.keys())
        pref = ["cov", "covariance", "cov_total", "C", "cov_tot", "stat+sys", "arr_0"]
        chosen = next((k for k in pref if k in keys), None)
        cands = [chosen] if chosen else keys
        out: List[Loaded] = []
        for k in cands:
            arr = np.asarray(z[k], dtype=float)
            if arr.ndim == 1 and int(np.sqrt(arr.size)) ** 2 == arr.size and arr.size > 1:
                n = int(np.sqrt(arr.size))
                arr = arr.reshape(n, n)
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                out.append(LoadedMatrix(arr, str(path), f"NumPy .npz ['{k}']"))
    if not out:
        raise FormatError(f"{path}: no square matrix found in npz (keys: {keys})")
    return out[:1] if chosen else out


#: files that SNANA data releases ship next to the light curves (.LIST = file
#: names, .README = notes, .IGNORE = names to skip); they are not data
_SNANA_HOUSEKEEPING = {".list", ".readme", ".ignore"}


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> List[Path]:
    paths = []
    root = dest.resolve()
    for info in zf.infolist():
        if info.is_dir():
            continue
        target = (dest / info.filename).resolve()
        if root not in target.parents:
            raise FormatError(f"unsafe path in zip archive: {info.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as dst:
            dst.write(src.read())
        paths.append(target)
    return paths


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def load(path: PathLike, overrides: Optional[Mapping[str, str]] = None,
         prefer: str = "auto", matrix_is_inverse: bool = False) -> List[Loaded]:
    """Load any supported file; return a list of tables and/or matrices.

    Parameters
    ----------
    path : file path
    overrides : optional ``{canonical: source_column}`` mapping
    prefer : ``"auto"``, ``"B"`` or ``"C"`` - which level to use when a table
        contains both SALT parameters and distances
    matrix_is_inverse : if True, matrices are inverted on load (e.g. Union3
        ships an *inverse* covariance)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    ext = _strip_ext(path)
    items: List[Loaded]

    if ext == ".zip":
        items = []
        with zipfile.ZipFile(path) as zf, tempfile.TemporaryDirectory() as td:
            members = _safe_extract(zf, Path(td))
            lcs: List[LightCurve] = []
            for m in sorted(members):
                if m.name.startswith(".") or "__MACOSX" in m.parts:
                    continue
                if m.suffix.lower() in _SNANA_HOUSEKEEPING:     # file lists and notes, not data
                    continue
                try:
                    sub = load(m, overrides, prefer, matrix_is_inverse)
                except FormatError:
                    continue
                for s in sub:
                    s.source = f"{path.name}::{m.name}"
                    if isinstance(s, LoadedTable) and s.level is DataLevel.LIGHTCURVE:
                        lcs.extend(s.lightcurves)
                    else:
                        items.append(s)
            if lcs:
                items.append(_lc_table(lcs, str(path), "ZIP archive of light curves"))
        if not items:
            raise FormatError(f"{path}: no readable files in archive")
    elif ext in (".fits", ".fit", ".fts", ".fz"):
        items = _load_fits(path, overrides, prefer)
    elif ext == ".npy":
        arr = np.load(path, allow_pickle=False).astype(float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise FormatError(f"{path}: .npy is not a square matrix")
        items = [LoadedMatrix(arr, str(path), "NumPy .npy")]
    elif ext == ".npz":
        items = _load_npz(path)
    elif ext == ".tbl":
        items = _load_astropy_table(path, "ipac", overrides, prefer)
    elif ext == ".ecsv":
        items = _load_astropy_table(path, "ascii.ecsv", overrides, prefer)
    elif ext in (".vot", ".votable", ".xml"):
        items = _load_astropy_table(path, "votable", overrides, prefer)
    elif ext in (".h5", ".hdf5"):
        items = [_finalize_table(_read_hdf5(path), str(path), "HDF5", overrides, prefer)]
    elif ext == ".parquet":
        items = [_finalize_table(pd.read_parquet(path), str(path), "Parquet", overrides, prefer)]
    elif ext in (".xlsx", ".xls"):
        items = [_finalize_table(pd.read_excel(path), str(path), "Excel", overrides, prefer)]
    elif ext == ".json":
        items = [_finalize_table(pd.read_json(path), str(path), "JSON", overrides, prefer)]
    else:
        items = _load_text(path, overrides, prefer)

    if matrix_is_inverse:
        for it in items:
            if isinstance(it, LoadedMatrix):
                it.matrix = np.linalg.inv(it.matrix)
                it.notes.append("inverted on load (file stored an inverse covariance)")
    return items


def _load_text(path: Path, overrides, prefer) -> List[Loaded]:
    text = _read_text(path)
    if re.search(r"^\s*VARLIST:", text, re.M) and re.search(r"^\s*OBS:", text, re.M):
        lc = _parse_snana_lc(text, str(path))
        return [_lc_table([lc], str(path), "SNANA ASCII light curve")]
    if re.search(r"^\s*VARNAMES:", text, re.M):
        df = _parse_fitres(text)
        return [_finalize_table(df, str(path), "SNANA FITRES", overrides, prefer)]
    mat = _parse_matrix_text(text)
    if mat is not None and mat.shape[0] > 1:
        fmt = "Pantheon-style .cov (N + N*N values)" if text.lstrip().split()[0].isdigit() and \
            mat.size + 1 == len(text.split()) else "square text matrix"
        return [LoadedMatrix(mat, str(path), fmt)]
    df = _parse_delimited(text)
    return [_finalize_table(df, str(path), "delimited text table", overrides, prefer)]


def load_many(paths: Sequence[PathLike], **kw) -> List[Loaded]:
    out: List[Loaded] = []
    for p in paths:
        out.extend(load(p, **kw))
    return out
