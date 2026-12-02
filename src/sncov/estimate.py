"""Build-time estimate that adapts to the user's computer.

    t_stage = machine_factor * learned_correction[stage] * cost_model[stage](sizes)

* cost_model: per-stage formulas  a + b*N^2 + c*N^3 (+ file-size / light-curve
  terms), coefficients calibrated by benchmarking the pipeline (see
  ``CALIBRATION``).  N^2 terms are matrix filling and text output, N^3 terms are
  eigen-decompositions and Cholesky factorisations.
* machine_factor: a ~80 ms linear-algebra speed probe, run once per process,
  relative to the calibration computer.  A slower PC gets a proportionally
  larger estimate.
* learned_correction: after every real run the ratio actual/predicted of each
  stage is blended into a small local history file (exponential moving
  average), so estimates on a given computer improve with use.  If the file
  cannot be read or written, estimates still work without it.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .timing import format_seconds

#: coefficients (seconds on the calibration computer); N = number of SNe.
#: each entry: const, per_n, n2, n3, per_byte, per_lc
CALIBRATION: Dict[str, Dict[str, float]] = {
    # fitted (relative least squares) to pipeline timings at N = 250 ... 2000, plus
    # direct timings of merge (401 + 1701 SNe) and SALT3 light-curve fits
    "read":                    {"const": 0.10, "per_byte": 5.0e-7},
    "light-curve fit":         {"per_lc": 0.21, "per_point": 0.0131, "startup": 6.0},  # work / workers + start-up
    "quality cuts":            {"const": 0.01, "per_n": 1e-5},
    "covariance & validation": {"const": 0.0825, "n2": 8.33e-8, "n3": 3.15e-10},
    "σ_int fit":               {"per_n": 1.38e-3, "n2": 2.27e-6},
    "merge":                   {"const": 0.30, "n2": 2.0e-6, "n3": 1.5e-10},
    "consistency check":       {"per_n": 4.82e-4, "n2": 7.44e-7},
    "provenance":              {"const": 0.002, "per_byte": 2.0e-9},
    "export":                  {"const": 0.50, "n2": 1.0e-6},
    "export cov_parts":        {"n2": 1.5e-6},
    "export csv":              {"n2": 3.0e-6},
    "figures & report":        {"const": 4.30},
    "plotting import":         {"const": 1.50},      # one-time matplotlib import per process
}
PROBE_REFERENCE_S = 0.0102          # speed_probe() on the calibration computer (idle; stable to ~5%)
_HISTORY_FILE = Path(os.environ.get("SNCOV_HOME", Path.home() / ".sncov")) / "timing_history.json"
_EMA = 0.35
_probe_cache: Optional[float] = None


def speed_probe() -> float:
    """Best of 7 timings of a 300x300 eigen-decomposition + Cholesky, after a warm-up (~80 ms)."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(300, 300))
    A = A @ A.T
    np.linalg.eigvalsh(A)              # warm-up: BLAS thread pool start-up is not computer speed
    best = float("inf")
    for _ in range(7):
        t = time.perf_counter()
        np.linalg.eigvalsh(A)
        np.linalg.cholesky(A + 300.0 * np.eye(300))
        best = min(best, time.perf_counter() - t)
    return best


def machine_factor() -> float:
    global _probe_cache
    if _probe_cache is None:
        _probe_cache = speed_probe()
    return float(np.clip(_probe_cache / PROBE_REFERENCE_S, 0.2, 20.0))


#: history key per stage; bump when a stage's cost formula changes so that
#: corrections learned for the old formula are not applied to the new one
_HISTORY_KEY = {"light-curve fit": "light-curve fit v2"}


def _hkey(stage: str) -> str:
    return _HISTORY_KEY.get(stage, stage)


def _load_history() -> Dict[str, float]:
    try:
        return {k: float(v) for k, v in json.loads(_HISTORY_FILE.read_text(encoding="utf-8")).items()}
    except Exception:
        return {}


def _save_history(h: Dict[str, float]) -> None:
    try:
        _HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        _HISTORY_FILE.write_text(json.dumps(h, indent=1), encoding="utf-8")
    except Exception:
        pass


def _stage_cost(stage: str, n: float, n_bytes: float = 0.0, n_lc: float = 0.0) -> float:
    c = CALIBRATION.get(stage, {})
    return (c.get("const", 0.0) + c.get("per_n", 0.0) * n + c.get("n2", 0.0) * n * n
            + c.get("n3", 0.0) * n ** 3 + c.get("per_byte", 0.0) * n_bytes + c.get("per_lc", 0.0) * n_lc)


def _stage_sizes(features: Dict) -> Dict[str, float]:
    """Raw (uncorrected, reference-machine) cost of every stage that will run."""
    n = float(features.get("n_used") or features.get("n_input") or 0)
    nb = float(features.get("n_base", 0))
    b = float(features.get("bytes", 0))
    out = {"read": _stage_cost("read", n, n_bytes=b)}
    if features.get("n_lc"):
        # fit time grows with the number of photometric points, shared between workers
        c = CALIBRATION["light-curve fit"]
        w = max(1, int(features.get("n_workers", 1)))
        work = c["per_lc"] * features["n_lc"] + c["per_point"] * features.get("n_points", 60 * features["n_lc"])
        out["light-curve fit"] = work / w + (c["startup"] if w > 1 else 0.3)
    out["quality cuts"] = _stage_cost("quality cuts", n)
    if features.get("fit_sigma"):
        out["σ_int fit"] = _stage_cost("σ_int fit", n)
    else:
        out["covariance & validation"] = _stage_cost("covariance & validation", n)
    if nb:
        out["merge"] = _stage_cost("merge", n + nb)
    if features.get("fit_cosmo", True):
        out["consistency check"] = _stage_cost("consistency check", n)
    out["provenance"] = _stage_cost("provenance", n, n_bytes=b)
    if features.get("export", True):
        out["export"] = (_stage_cost("export", n + nb)
                         + (_stage_cost("export csv", n) if features.get("csv") else 0.0)
                         + (_stage_cost("export cov_parts", n) if features.get("cov_parts") else 0.0))
    if features.get("report", True):
        out["figures & report"] = _stage_cost("figures & report", n)
        import sys
        if "matplotlib.pyplot" not in sys.modules:
            out["figures & report"] += _stage_cost("plotting import", n)
    return out


@dataclass
class RuntimeEstimate:
    total: float
    stages: Dict[str, float]
    machine_factor: float
    learned_stages: int
    features: Dict = field(default_factory=dict)

    def text(self) -> str:
        t = self.total
        if t < 1:
            return "under a second"
        if t < 60:
            return f"about {max(1, round(t)):d} s"
        return f"about {round(t / 60, 1):g} min"

    def basis(self) -> str:
        speed = "same speed as" if abs(self.machine_factor - 1) < 0.15 else (
            f"{1 / self.machine_factor:.1f}× faster than" if self.machine_factor < 1 else
            f"{self.machine_factor:.1f}× slower than")
        learned = (f"; refined by {self.learned_stages} stage(s) timed on earlier runs here"
                   if self.learned_stages else "; gets more accurate after each run on this computer")
        return f"Speed test: this computer is {speed} the calibration machine{learned}."

    def breakdown(self) -> str:
        return " · ".join(f"{k} {format_seconds(v)}" for k, v in self.stages.items() if v >= 0.01)


def estimate_runtime(n: int, n_lc: int = 0, n_base: int = 0, n_bytes: int = 0,
                     fit_sigma: bool = False, fit_cosmo: bool = True, export: bool = True,
                     csv: bool = False, cov_parts: bool = False, report: bool = True,
                     n_points: Optional[int] = None, n_workers: int = 1) -> RuntimeEstimate:
    """Estimate the wall-clock time of a run on *this* computer.

    ``report=False`` leaves out the figures and HTML report (the web app writes
    them in the background after showing the results)."""
    feats = dict(n_input=n, n_used=n, n_lc=n_lc, n_base=n_base, bytes=n_bytes, fit_sigma=fit_sigma,
                 fit_cosmo=fit_cosmo, export=export, csv=csv, cov_parts=cov_parts, report=report,
                 n_workers=n_workers, n_points=60 * n_lc if n_points is None else n_points)
    mf = machine_factor()
    hist = _load_history()
    stages = {k: v * mf * hist.get(_hkey(k), 1.0) for k, v in _stage_sizes(feats).items()}
    learned = sum(1 for k in stages if _hkey(k) in hist)
    return RuntimeEstimate(float(sum(stages.values())), stages, mf, learned, feats)


def record_run(features: Dict, actual: Dict[str, float]) -> None:
    """Blend actual stage times into the local correction history."""
    if not features:
        return
    pred = _stage_sizes({**features, "export": True, "report": True})
    mf = machine_factor()
    hist = _load_history()
    for k, t in actual.items():
        p = pred.get(k, 0.0) * mf
        if p <= 1e-3 or t <= 0:
            continue
        ratio = float(np.clip(t / p, 0.1, 10.0))
        h = _hkey(k)
        hist[h] = (1 - _EMA) * hist[h] + _EMA * ratio if h in hist else ratio
    _save_history(hist)


def estimate_for_inputs(loaded, base_n: int = 0, fit_sigma: bool = False, fit_cosmo: bool = True,
                        csv: bool = False, cov_parts: bool = False, report: bool = True,
                        lc_cfg=None) -> RuntimeEstimate:
    """Estimate from already-loaded inputs (as shown in the web app before building)."""
    from .readers import LoadedTable
    from .schema import DataLevel
    from .config import LightCurveFit
    from .lightcurve import n_workers
    n = n_lc = n_points = 0
    n_bytes = 0
    for it in loaded:
        if isinstance(it, LoadedTable):
            if it.level is DataLevel.LIGHTCURVE:
                n_lc += len(it.lightcurves)
                n_points += sum(len(lc.data) for lc in it.lightcurves)
                n += len(it.lightcurves)
            elif it.level in (DataLevel.SALT, DataLevel.DISTANCE):
                n += len(it.df)
        try:
            n_bytes += Path(str(it.source).split("::")[0]).stat().st_size
        except Exception:
            pass
    return estimate_runtime(n, n_lc=n_lc, n_base=base_n, n_bytes=n_bytes, fit_sigma=fit_sigma,
                            fit_cosmo=fit_cosmo, csv=csv, cov_parts=cov_parts, report=report,
                            n_points=n_points, n_workers=n_workers(lc_cfg or LightCurveFit(), n_lc))
