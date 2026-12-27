"""Level A -> level B: SALT2/SALT3 light-curve fitting with sncosmo.

For each supernova:
  1. map raw band names to sncosmo bandpasses and drop bands outside the
     model's rest-frame wavelength coverage at that redshift,
  2. fix z to the heliocentric redshift and apply Milky Way dust (CCM89, MWEBV),
  3. first fit (t0, x0, x1, c) on all points, then refit inside the rest-frame
     phase window (default -15..+45 d) with the SALT *model* covariance
     included (``modelcov=True``),
  4. convert x0 -> mB and propagate the covariance.

Magnitude systems: SNANA FLUXCAL is calibrated in each survey's own system
(e.g. CSP natural, CfA Vega-based), so every point carries a zpsys taken from
lightcurve.band_zpsys (raw band name or wildcard), else the file's own
column, else lightcurve.zpsys.  Fitting all bands as AB when they are not
biases colours and inflates the Hubble scatter (CfA3: chi2/ndof 3.4 -> 1.05).

With ``lightcurve.method: direct`` the distance is fitted straight from the light curve
instead (see :mod:`sncov.direct`); steps 1 and 2 are the same.

Fits run in parallel processes (lightcurve.n_jobs; 0 = all cores but one).
"""

from __future__ import annotations

import fnmatch
import multiprocessing
import os
import sys
import threading
import warnings
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import LightCurveFit
from .readers import LightCurve

LN10 = np.log(10.0)


def _require_sncosmo():
    try:
        import sncosmo

        return sncosmo
    except ImportError as e:  # pragma: no cover
        raise ImportError("Light-curve fitting needs sncosmo + iminuit: pip install 'sncov[lightcurves]'") from e


def resolve_band(band: str, cfg: LightCurveFit) -> str:
    """Translate a raw band label into a registered sncosmo bandpass name."""
    sncosmo = _require_sncosmo()
    b = str(band).strip()
    own = cfg.band_map.get(b, b)
    if own in cfg.filters:  # the telescope's own curve comes before any built-in one
        from .filters import registered_name

        return registered_name(own, cfg.filters[own])
    if b in cfg.band_map:
        return cfg.band_map[b]
    try:
        sncosmo.get_bandpass(b)
        return b
    except Exception:
        pass
    candidates = []
    if len(b) == 1:
        if b in "UBVRI":
            candidates.append("bessellux" if b == "U" else "bessell" + b.lower())
        candidates.append(f"{cfg.band_prefix}{b.lower()}")
        candidates.append(f"{cfg.band_prefix}::{b.lower()}")
    for cand in candidates:
        try:
            sncosmo.get_bandpass(cand)
            return cand
        except Exception:
            continue
    raise KeyError(f"cannot map band '{b}' to an sncosmo bandpass; add it to lightcurve.band_map")


def resolve_zpsys(band: str, given: str, cfg: LightCurveFit) -> str:
    """Magnitude system of one raw band: band_zpsys (exact, then wildcard) >
    the file's own value > lightcurve.zpsys."""
    b = str(band).strip()
    if b in cfg.band_zpsys:
        return cfg.band_zpsys[b]
    for pattern, zs in cfg.band_zpsys.items():
        if any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(b, pattern):
            return zs
    g = str(given or "").strip().lower()
    return g if g and g != "nan" else cfg.zpsys


def _make_model(cfg: LightCurveFit):
    if cfg.method == "direct":
        from .direct import make_model

        return make_model(cfg)
    sncosmo = _require_sncosmo()
    if cfg.mw_dust:
        return sncosmo.Model(
            source=cfg.model, effects=[sncosmo.CCM89Dust()], effect_names=["mw"], effect_frames=["obs"]
        )
    return sncosmo.Model(source=cfg.model)


def prepare(lc: LightCurve, cfg: LightCurveFit, model, wave_range) -> Tuple[Dict, Optional[pd.DataFrame], float]:
    """First steps of every fit: result row with the metadata, photometry with sncosmo band names and
    magnitude systems, limited to bands the model covers, and the heliocentric redshift.
    The photometry is None when the light curve cannot be fitted (row["message"] says why)."""
    sncosmo = _require_sncosmo()
    row: Dict = {"name": lc.name, "status": "failed", "message": ""}
    row.update(
        {
            k: lc.meta.get(k)
            for k in (
                "z",
                "zhel",
                "zerr",
                "vpec_err",
                "mwebv",
                "ra",
                "dec",
                "survey",
                "host_logmass",
                "host_logmass_err",
            )
            if k in lc.meta
        }
    )
    zhel = lc.meta.get("zhel", lc.meta.get("z"))
    if zhel is None or not np.isfinite(float(zhel)) or float(zhel) <= 0:
        row["message"] = "no redshift"
        return row, None, np.nan
    zhel = float(zhel)
    row.setdefault("z", zhel)
    row.setdefault("zhel", zhel)

    d = lc.data.copy()
    raw = d["band"].astype(str)
    given = d["zpsys"] if "zpsys" in d.columns else pd.Series([""] * len(d), index=d.index)
    d["zpsys"] = [resolve_zpsys(b, g, cfg) for b, g in zip(raw, given, strict=True)]
    try:
        mapping = {b: resolve_band(b, cfg) for b in raw.unique()}
    except KeyError as e:
        row["message"] = str(e)
        return row, None, zhel
    d["band"] = d["band"].astype(str).map(mapping)
    lo, hi = wave_range
    keep = [
        b
        for b in d["band"].unique()
        if model.bandoverlap(b, z=zhel) and lo <= sncosmo.get_bandpass(b).wave_eff / (1.0 + zhel) <= hi
    ]
    dropped = sorted(set(d["band"].unique()) - set(keep))
    d = d[d["band"].isin(keep)]
    row["npts"] = int(len(d))
    row["nbands"] = int(d["band"].nunique())
    if dropped:
        row["message"] = f"bands outside model coverage dropped: {dropped}; "
    if len(d) < cfg.min_points or d["band"].nunique() < cfg.min_bands:
        row["message"] += f"too few points/bands ({len(d)} pts, {d['band'].nunique()} bands)"
        return row, None, zhel
    return row, d, zhel


def fit_one(lc: LightCurve, cfg: LightCurveFit, mb_offset: float = 10.635) -> Dict:
    """Fit one light curve.  Returns a flat dict (level-B row, or a distance row with the direct method)."""
    if cfg.method == "direct":
        from .direct import fit_one_direct

        return fit_one_direct(lc, cfg)
    sncosmo = _require_sncosmo()
    from astropy.table import Table
    from scipy import stats

    model = _make_model(cfg)
    row, d, zhel = prepare(lc, cfg, model, cfg.rest_wave_range)
    if d is None:
        return row
    model.set(z=zhel)
    if cfg.mw_dust:
        model.set(mwebv=float(lc.meta.get("mwebv", 0.0) or 0.0), mwr_v=cfg.r_v)

    tab = Table.from_pandas(d[["time", "band", "flux", "fluxerr", "zp", "zpsys"]].reset_index(drop=True))
    snr = (d["flux"] / d["fluxerr"]).to_numpy()
    t_guess = float(lc.meta.get("t0_guess", d["time"].to_numpy()[int(np.argmax(snr))]))
    bounds = {"t0": (t_guess - 30, t_guess + 30), "x1": tuple(cfg.x1_bounds), "c": tuple(cfg.c_bounds)}
    params = ["t0", "x0", "x1", "c"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.set(t0=t_guess)
            res, fitted = sncosmo.fit_lc(tab, model, params, bounds=bounds)
            res, fitted = sncosmo.fit_lc(
                tab, fitted, params, bounds=bounds, phase_range=tuple(cfg.phase_range), modelcov=True
            )
    except Exception as e:  # sncosmo raises many exception types
        row["message"] += f"fit error: {type(e).__name__}: {e}"
        return row

    vals = dict(zip(res.param_names, res.parameters, strict=True))
    if res.covariance is None:
        row["message"] += "fit did not return a covariance"
        return row
    cov = pd.DataFrame(res.covariance, index=res.vparam_names, columns=res.vparam_names)
    # sncosmo -> SNANA scale: mB(SNANA) = mB(sncosmo) - offset, i.e. x0 is larger
    f = 10 ** (0.4 * cfg.snana_mag_offset)
    cov.loc["x0", :] *= f
    cov.loc[:, "x0"] *= f
    x0 = vals["x0"] * f
    dmb = -2.5 / (LN10 * x0)
    ndof = int(res.ndof) if res.ndof else 0
    row.update(
        {
            "t0": vals["t0"],
            "t0_err": float(np.sqrt(cov.loc["t0", "t0"])),
            "x0": x0,
            "x0_err": float(np.sqrt(cov.loc["x0", "x0"])),
            "x1": vals["x1"],
            "x1_err": float(np.sqrt(cov.loc["x1", "x1"])),
            "c": vals["c"],
            "c_err": float(np.sqrt(cov.loc["c", "c"])),
            "cov_x0_x1": cov.loc["x0", "x1"],
            "cov_x0_c": cov.loc["x0", "c"],
            "cov_x1_c": cov.loc["x1", "c"],
            "mb": -2.5 * np.log10(x0) + mb_offset,
            "mb_err": float(abs(dmb) * np.sqrt(cov.loc["x0", "x0"])),
            "cov_mb_x1": dmb * cov.loc["x0", "x1"],
            "cov_mb_c": dmb * cov.loc["x0", "c"],
            "chi2": float(res.chisq),
            "ndof": ndof,
            "fitprob": float(stats.chi2.sf(res.chisq, ndof)) if ndof > 0 else np.nan,
            "status": "ok",
        }
    )
    row["message"] = (row["message"] or "").strip() or "ok"
    return row


def fitted_curves(lc: LightCurve, row: Dict, cfg: LightCurveFit, zp: float = 27.5) -> List[Dict]:
    """Data points and fitted curve of one supernova, per band, all on the zero point `zp`.
    `row` is its line in the table of fits.  Returns [{band, time, flux, fluxerr, t_model, f_model}]
    ordered by wavelength; f_model is None for a band the model does not cover."""
    sncosmo = _require_sncosmo()
    model = _make_model(cfg)
    if cfg.method == "direct":
        from .direct import set_row

        set_row(model, row)
    else:
        model.set(
            z=float(row["zhel"]),
            t0=float(row["t0"]),
            x1=float(row["x1"]),
            c=float(row["c"]),
            x0=float(row["x0"]) / 10 ** (0.4 * cfg.snana_mag_offset),
        )  # back to the sncosmo scale
    if cfg.mw_dust:
        mw = row.get("mwebv")
        model.set(mwebv=float(mw) if mw is not None and np.isfinite(float(mw)) else 0.0, mwr_v=cfg.r_v)
    out = []
    for raw, d in lc.data.groupby(lc.data["band"].astype(str), sort=False):
        d = d.sort_values("time")
        scale = 10 ** (0.4 * (zp - d["zp"].to_numpy(float)))
        band = resolve_band(raw, cfg)
        tt = np.linspace(d["time"].min(), d["time"].max(), 120)
        try:
            zs = resolve_zpsys(raw, d["zpsys"].iloc[0] if "zpsys" in d.columns else "", cfg)
            fm = model.bandflux(band, tt, zp=zp, zpsys=zs)
        except ValueError:  # band outside the model's wavelength range
            fm = None
        out.append(
            dict(
                band=raw,
                wave=float(sncosmo.get_bandpass(band).wave_eff),
                time=d["time"].to_numpy(float),
                flux=d["flux"].to_numpy(float) * scale,
                fluxerr=d["fluxerr"].to_numpy(float) * scale,
                t_model=tt,
                f_model=fm,
            )
        )
    return sorted(out, key=lambda b: b["wave"])


def _fit_worker(args):
    """Top-level so it can run in a worker process."""
    import warnings as _w

    _w.filterwarnings("ignore")
    lc, cfg, mb_offset = args
    return fit_one(lc, cfg, mb_offset)


_starting = threading.Lock()


@contextmanager
def _start_file_hidden():
    """Worker processes started in this block do not run the start file of the program.

    On Windows and macOS every new process first imports that file. A script that calls sncov without
    ``if __name__ == "__main__":`` would then begin the whole calculation again in each worker, and fail. The workers
    do not need the file: they use only sncov and their arguments.
    """
    with _starting:  # one thread at a time: the web application has one for every open page
        main = vars(sys.modules["__main__"])
        kept = {k: main[k] for k in ("__file__", "__spec__") if k in main}
        main.update(__file__=None, __spec__=None)
        try:
            yield
        finally:
            del main["__file__"], main["__spec__"]
            main.update(kept)


def n_workers(cfg: LightCurveFit, n_lc: int) -> int:
    """Worker processes to use: n_jobs, or all cores but one (never more than the light curves)."""
    if cfg.n_jobs == 1 or n_lc < 4 or multiprocessing.current_process().daemon:  # a daemon may not start processes
        return 1
    cores = os.cpu_count() or 1
    want = cfg.n_jobs if cfg.n_jobs > 0 else max(1, cores - 1)
    return max(1, min(want, n_lc))


def _warm_cache(lcs: List[LightCurve], cfg: LightCurveFit) -> None:
    """Download/cache the model, bandpasses and magnitude systems once, before
    worker processes start (so they never race to write the same cache file)."""
    sncosmo = _require_sncosmo()
    _make_model(cfg)
    bands, systems = set(), set()
    for lc in lcs:
        raw = lc.data["band"].astype(str)
        given = lc.data["zpsys"] if "zpsys" in lc.data.columns else [""] * len(raw)
        bands.update(raw.unique())
        systems.update(resolve_zpsys(b, g, cfg) for b, g in zip(raw, given, strict=True))
    for b in bands:
        try:
            sncosmo.get_bandpass(resolve_band(b, cfg))
        except Exception:
            pass  # reported per light curve by fit_one
    for zs in systems:
        sncosmo.get_magsystem(zs)  # unknown name -> clear error before any fitting


def fit_all(
    lcs: List[LightCurve],
    cfg: LightCurveFit,
    mb_offset: float = 10.635,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every light curve (in parallel when worthwhile).
    Returns (table of the fits, failures table), in input order."""
    n = len(lcs)
    workers = n_workers(cfg, n)
    rows: List[Optional[Dict]] = [None] * n
    if n:
        _warm_cache(lcs, cfg)
    if workers == 1:
        for i, lc in enumerate(lcs):
            if progress:
                progress(i, n, lc.name)
            rows[i] = fit_one(lc, cfg, mb_offset)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        if progress:
            progress(0, n, f"starting {workers} parallel workers")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            with _start_file_hidden():
                futs = {ex.submit(_fit_worker, (lc, cfg, mb_offset)): i for i, lc in enumerate(lcs)}
            done = 0
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    rows[i] = fut.result()
                except Exception as e:  # a crashed worker fails only its own light curve
                    rows[i] = {"name": lcs[i].name, "status": "failed", "message": f"worker error: {e}"}
                done += 1
                if progress:
                    progress(done, n, f"{lcs[i].name} ({workers} workers)")
    if progress:
        progress(n, n, "done")
    df = pd.DataFrame([r for r in rows if r is not None])
    if df.empty:
        return df, pd.DataFrame(columns=["name", "message"])
    ok = df["status"] == "ok"
    return df[ok].drop(columns=["status"]).reset_index(drop=True), df.loc[~ok, ["name", "message"]].reset_index(
        drop=True
    )
