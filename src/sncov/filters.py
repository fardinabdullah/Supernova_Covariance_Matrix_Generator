"""Filter curves of a telescope that sncosmo does not know (e.g. a new observatory).

A curve gives, for each wavelength, the fraction of the light that is detected: filter x detector x optics
(and atmosphere, if the fluxes are not corrected for it), as *photon* transmission.  Its overall height does not
matter, because the magnitude system sets the zero point; its shape and position do.

Accepted files
  * one filter per file: two columns, wavelength and transmission; the file name is the filter name (``g.dat`` -> g)
  * several filters in one table: columns filter, wavelength, transmission
  * a zip of such files
Wavelengths may be in Angstrom, nm or micron (recognised from their size); transmission as a fraction or in percent.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

Curve = Dict[str, List[float]]  # {"wave": [Angstrom], "trans": [0..1]}
_WAVE = ("wave", "lambda", "lam", "angstrom", "nm", "micron")
_TRANS = ("trans", "throughput", "response", "through", "qe", "t")
_NAME = ("filter", "band", "filt", "passband", "name")


def clean_curve(wave, trans, name: str = "filter") -> Curve:
    """Sorted, in Angstrom and as a fraction; raises ValueError when it cannot be a filter curve."""
    w, t = np.asarray(wave, float), np.asarray(trans, float)
    good = np.isfinite(w) & np.isfinite(t)
    w, t = w[good], t[good]
    if len(w) < 3:
        raise ValueError(f"filter '{name}': at least 3 wavelengths are needed")
    if w.min() <= 0:
        raise ValueError(f"filter '{name}': wavelengths must be positive")
    order = np.argsort(w, kind="stable")
    w, t = w[order], t[order]
    if np.any(np.diff(w) == 0):
        raise ValueError(
            f"filter '{name}': the same wavelength is given twice (several filters in one file need "
            "a column with the filter name)"
        )
    mid = float(np.median(w))
    w = w * (1e4 if mid < 30 else 10.0 if mid < 2500 else 1.0)  # micron, nm or Angstrom
    if t.max() <= 0:
        raise ValueError(f"filter '{name}': the transmission is zero everywhere")
    if t.max() > 1.5:  # percent
        t = t / 100.0
    if t.max() > 1.5:
        raise ValueError(f"filter '{name}': transmission above 100%")
    return {"wave": [float(v) for v in np.round(w, 4)], "trans": [float(v) for v in np.clip(t, 0.0, None)]}


def _column(cols: List[str], words) -> Optional[str]:
    for word in words:
        for c in cols:
            low = c.strip().lower()
            if low == word or (len(word) > 2 and low.startswith(word)):
                return c
    return None


def _read_text(text: str, stem: str) -> Dict[str, Curve]:
    lines = [ln.strip().lstrip("\ufeff") for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(("#", "!", "%"))]
    rows = [[v for v in re.split(r"[,;\s]+", ln) if v] for ln in lines]
    if not rows:
        raise ValueError(f"{stem}: no numbers found")

    def is_number(v):
        try:
            float(v)
            return True
        except ValueError:
            return False

    header = None if any(is_number(v) for v in rows[0]) else rows.pop(0)
    width = len(rows[0]) if rows else 0
    if not rows or any(len(r) != width for r in rows):
        raise ValueError(f"{stem}: not a table with the same columns in every row")
    if header is not None and len(header) != width:
        header = None  # e.g. "Wavelength (nm)  Transmission"
    df = pd.DataFrame(rows, columns=header or [str(i) for i in range(width)])
    cols = [str(c) for c in df.columns]
    if header is not None:
        w, t, n = _column(cols, _WAVE), _column(cols, _TRANS), _column(cols, _NAME)
    else:
        text_cols = [c for c in cols if not df[c].map(is_number).all()]
        nums = [c for c in cols if c not in text_cols]
        n = text_cols[0] if len(text_cols) == 1 else None
        w, t = (nums[0], nums[1]) if len(nums) == 2 and len(text_cols) <= 1 else (None, None)
    if w is None or t is None:
        raise ValueError(
            f"{stem}: expected the columns wavelength and transmission (and filter, when the file holds several)"
        )
    try:
        if n is None:
            return {stem: clean_curve(df[w], df[t], stem)}
        return {str(k): clean_curve(g[w], g[t], str(k)) for k, g in df.groupby(n, sort=False)}
    except (TypeError, ValueError) as e:
        raise ValueError(str(e) if str(e).startswith("filter") else f"{stem}: {e}") from None


def load_filter_file(path: Union[str, Path], data: Optional[bytes] = None) -> Dict[str, Curve]:
    """Filter curves in one file (or zip): {filter name: {"wave", "trans"}}.  `data`: its content, if already read."""
    p = Path(path)
    raw = p.read_bytes() if data is None else data
    if p.suffix.lower() == ".zip":
        out: Dict[str, Curve] = {}
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for info in z.infolist():
                q = Path(info.filename)
                if not info.is_dir() and not q.name.startswith(".") and "__MACOSX" not in info.filename:
                    merge_filters(out, load_filter_file(q.name, z.read(info)))
        if not out:
            raise ValueError(f"{p.name}: the zip holds no filter curves")
        return out
    return _read_text(raw.decode("utf-8", errors="replace"), p.stem)


def merge_filters(into: Dict[str, Curve], new: Dict[str, Curve]) -> Dict[str, Curve]:
    """Add curves; the same name with a different curve is an error, not a silent replacement."""
    for k, v in new.items():
        if k in into and into[k] != v:
            raise ValueError(f"filter '{k}' is given twice with different curves")
        into[k] = v
    return into


def registered_name(name: str, curve: Curve) -> str:
    """Register the curve in sncosmo and return the name it has there.  The name contains a fingerprint of the
    curve, so two telescopes can both have a 'g', and a corrected curve never meets an old one."""
    import sncosmo

    w, t = np.asarray(curve["wave"], float), np.asarray(curve["trans"], float)
    key = f"own::{name}::{hashlib.sha256(w.tobytes() + t.tobytes()).hexdigest()[:12]}".lower()
    try:
        sncosmo.get_bandpass(key)
    except Exception:
        sncosmo.register(sncosmo.Bandpass(w, t, name=key), key, force=True)
    return key


def effective_wavelength(curve: Curve) -> float:
    """Transmission-weighted mean wavelength [Angstrom]."""
    w, t = np.asarray(curve["wave"]), np.asarray(curve["trans"])
    d = np.diff(w)
    area = np.sum((t[1:] + t[:-1]) / 2 * d)
    return float(np.sum((t[1:] * w[1:] + t[:-1] * w[:-1]) / 2 * d) / area)
