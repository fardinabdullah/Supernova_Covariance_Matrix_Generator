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

Fits run in parallel processes (lightcurve.n_jobs; 0 = all cores but one).
"""
from __future__ import annotations

import fnmatch
import os
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import LightCurveFit
from .readers import LightCurve

LN10 = np.log(10.0)

def _require_sncosmo():
    try:
        import sncosmo  # noqa: F401
        return sncosmo
    except ImportError as e:  # pragma: no cover
        raise ImportError("Light-curve fitting needs sncosmo + iminuit: pip install 'sncov[lightcurves]'") from e


def resolve_band(band: str, cfg: LightCurveFit) -> str:
    """Translate a raw band label into a registered sncosmo bandpass name."""
    sncosmo = _require_sncosmo()
    b = str(band).strip()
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
    sncosmo = _require_sncosmo()
    if cfg.mw_dust:
        return sncosmo.Model(source=cfg.model, effects=[sncosmo.CCM89Dust()],
                             effect_names=["mw"], effect_frames=["obs"])
    return sncosmo.Model(source=cfg.model)


def fit_one(lc: LightCurve, cfg: LightCurveFit, mb_offset: float = 10.635) -> Dict:
    """Fit one light curve.  Returns a flat dict (level-B row + diagnostics)."""
    sncosmo = _require_sncosmo()
    from astropy.table import Table
    from scipy import stats

    row: Dict = {"name": lc.name, "status": "failed", "message": ""}
    row.update({k: lc.meta.get(k) for k in ("z", "zhel", "zerr", "vpec_err", "mwebv", "ra", "dec", "survey",
                                            "host_logmass", "host_logmass_err",
                                            "is_calibrator", "calibrator_mu", "calibrator_mu_err") if k in lc.meta})
    zhel = lc.meta.get("zhel", lc.meta.get("z"))
    if zhel is None or not np.isfinite(float(zhel)) or float(zhel) <= 0:
        row["message"] = "no redshift"
        return row
    zhel = float(zhel)
    row.setdefault("z", zhel)
    row.setdefault("zhel", zhel)

    model = _make_model(cfg)
    model.set(z=zhel)
    if cfg.mw_dust:
        model.set(mwebv=float(lc.meta.get("mwebv", 0.0) or 0.0), mwr_v=cfg.r_v)

    d = lc.data.copy()
    raw = d["band"].astype(str)
    given = d["zpsys"] if "zpsys" in d.columns else pd.Series([""] * len(d), index=d.index)
    d["zpsys"] = [resolve_zpsys(b, g, cfg) for b, g in zip(raw, given)]
    try:
        mapping = {b: resolve_band(b, cfg) for b in raw.unique()}
    except KeyError as e:
        row["message"] = str(e)
        return row
    d["band"] = d["band"].astype(str).map(mapping)
    lo, hi = cfg.rest_wave_range
    keep = [b for b in d["band"].unique() if model.bandoverlap(b, z=zhel)
            and lo <= sncosmo.get_bandpass(b).wave_eff / (1.0 + zhel) <= hi]
    dropped = sorted(set(d["band"].unique()) - set(keep))
    d = d[d["band"].isin(keep)]
    row["npts"] = int(len(d)); row["nbands"] = int(d["band"].nunique())
    if dropped:
        row["message"] = f"bands outside model coverage dropped: {dropped}; "
    if len(d) < cfg.min_points or d["band"].nunique() < cfg.min_bands:
        row["message"] += f"too few points/bands ({len(d)} pts, {d['band'].nunique()} bands)"
        return row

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
            res, fitted = sncosmo.fit_lc(tab, fitted, params, bounds=bounds,
                                         phase_range=tuple(cfg.phase_range), modelcov=True)
    except Exception as e:  # sncosmo raises many exception types
        row["message"] += f"fit error: {type(e).__name__}: {e}"
        return row

    vals = dict(zip(res.param_names, res.parameters))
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
    row.update({
        "t0": vals["t0"], "t0_err": float(np.sqrt(cov.loc["t0", "t0"])),
        "x0": x0, "x0_err": float(np.sqrt(cov.loc["x0", "x0"])),
        "x1": vals["x1"], "x1_err": float(np.sqrt(cov.loc["x1", "x1"])),
        "c": vals["c"], "c_err": float(np.sqrt(cov.loc["c", "c"])),
        "cov_x0_x1": cov.loc["x0", "x1"], "cov_x0_c": cov.loc["x0", "c"], "cov_x1_c": cov.loc["x1", "c"],
        "mb": -2.5 * np.log10(x0) + mb_offset,
        "mb_err": float(abs(dmb) * np.sqrt(cov.loc["x0", "x0"])),
        "cov_mb_x1": dmb * cov.loc["x0", "x1"], "cov_mb_c": dmb * cov.loc["x0", "c"],
        "chi2": float(res.chisq), "ndof": ndof,
        "fitprob": float(stats.chi2.sf(res.chisq, ndof)) if ndof > 0 else np.nan,
        "status": "ok",
    })
    row["message"] = (row["message"] or "").strip() or "ok"
    return row


def _fit_worker(args):
    """Top-level so it can run in a worker process."""
    import warnings as _w
    _w.filterwarnings("ignore")
    lc, cfg, mb_offset = args
    return fit_one(lc, cfg, mb_offset)


def n_workers(cfg: LightCurveFit, n_lc: int) -> int:
    """Worker processes to use: n_jobs, or all cores but one (never more than the light curves)."""
    if cfg.n_jobs == 1 or n_lc < 4:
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
        systems.update(resolve_zpsys(b, g, cfg) for b, g in zip(raw, given))
    for b in bands:
        try:
            sncosmo.get_bandpass(resolve_band(b, cfg))
        except Exception:
            pass                       # reported per light curve by fit_one
    for zs in systems:
        sncosmo.get_magsystem(zs)      # unknown name -> clear error before any fitting


def fit_all(lcs: List[LightCurve], cfg: LightCurveFit, mb_offset: float = 10.635,
            progress: Optional[Callable[[int, int, str], None]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every light curve (in parallel when worthwhile).
    Returns (fitted level-B table, failures table), in input order."""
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
            futs = {ex.submit(_fit_worker, (lc, cfg, mb_offset)): i for i, lc in enumerate(lcs)}
            done = 0
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    rows[i] = fut.result()
                except Exception as e:   # a crashed worker fails only its own light curve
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
    return df[ok].drop(columns=["status"]).reset_index(drop=True), \
        df.loc[~ok, ["name", "message"]].reset_index(drop=True)
