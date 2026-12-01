"""Inspect the numerical values of a covariance matrix in small windows.

A full SN covariance is far too large to read (Pantheon+ is 1701 x 1701 =
2.9 million numbers), so values are viewed through a movable window of at most
``MAX_WINDOW`` x ``MAX_WINDOW`` elements.  Rows and columns can start at
different positions, so off-diagonal blocks (e.g. low-z vs high-z SNe) can be
inspected too.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .validation import correlation

MAX_WINDOW = 10


def order_index(z: Optional[Sequence[float]], n: int, by: str = "input") -> np.ndarray:
    """Row order: as in the input table (``"input"``) or by increasing redshift (``"z"``)."""
    if by == "z" and z is not None:
        return np.argsort(np.asarray(z, float), kind="stable")
    return np.arange(n)


def clamp_start(start: int, size: int, n: int) -> int:
    """Keep a window of ``size`` inside a matrix of dimension ``n``."""
    return int(min(max(int(start), 0), max(n - size, 0)))


def matrix_window(C: np.ndarray, names: Sequence[str], row_start: int = 0,
                  col_start: Optional[int] = None, size: int = MAX_WINDOW,
                  kind: str = "covariance", order: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Return a labelled ``size x size`` block of the matrix.

    Parameters
    ----------
    C : full N x N covariance [mag^2]
    names : SN names in the row order of ``C``
    row_start, col_start : first row / column of the window (positions *after*
        applying ``order``); ``col_start`` defaults to ``row_start`` (diagonal block)
    size : window size, 1 .. MAX_WINDOW (clipped to N)
    kind : ``"covariance"`` (mag^2) or ``"correlation"`` (rho_ij = C_ij / sqrt(C_ii C_jj))
    order : optional permutation (e.g. :func:`order_index` by redshift)
    """
    C = np.asarray(C, float)
    n = C.shape[0]
    size = int(min(max(int(size), 1), MAX_WINDOW, n))
    order = np.arange(n) if order is None else np.asarray(order)
    r0 = clamp_start(row_start, size, n)
    c0 = clamp_start(r0 if col_start is None else col_start, size, n)
    rows, cols = order[r0:r0 + size], order[c0:c0 + size]
    if kind == "correlation":
        d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
        block = C[np.ix_(rows, cols)] / np.outer(d[rows], d[cols])
    else:
        block = C[np.ix_(rows, cols)]
    names = np.asarray([str(x) for x in names])
    df = pd.DataFrame(block, index=names[rows], columns=names[cols])
    df.attrs.update(row_range=(r0, r0 + size - 1), col_range=(c0, c0 + size - 1), n=n, kind=kind)
    return df


def format_window(df: pd.DataFrame) -> str:
    """Plain-text rendering for the terminal."""
    kind = df.attrs.get("kind", "covariance")
    fmt = (lambda v: f"{v:+.3f}") if kind == "correlation" else (lambda v: f"{v:.3e}")
    w = max(10, max(len(str(c)) for c in df.columns) + 1)
    lab = max(len(str(i)) for i in df.index) + 1
    lines = [" " * lab + "".join(f"{str(c)[:w - 1]:>{w}}" for c in df.columns)]
    for i, row in df.iterrows():
        lines.append(f"{str(i):<{lab}}" + "".join(f"{fmt(v):>{w}}" for v in row.values))
    r, c = df.attrs.get("row_range"), df.attrs.get("col_range")
    unit = "" if kind == "correlation" else "  [mag^2]"
    head = f"{kind} window: rows {r[0]}-{r[1]}, columns {c[0]}-{c[1]} of N={df.attrs.get('n')}{unit}"
    return head + "\n" + "\n".join(lines)
