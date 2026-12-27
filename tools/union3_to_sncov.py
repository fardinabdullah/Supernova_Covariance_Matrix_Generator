"""Convert the Union3 UNITY input pickle into plain files sncov can read.

    python -I tools/union3_to_sncov.py <union3 .pickle> <output folder>

Safety: a pickle can run arbitrary code when loaded.  This script never calls
plain pickle.load.  It uses a whitelist unpickler that only allows the NumPy
functions needed to rebuild arrays; the one SciPy object in the file (a
k-correction spline that is not needed here) is replaced by an inert
placeholder, and any other type aborts the load.

What the Union3 file contains (from the release's read_and_sample.py):
    (the_data, stan_data, params), gzip-compressed, where the_data holds per SN
    mB_list, x1_list, c_list, mBx1c_cov_list (N,3,3), z_CMB_list, z_helio_list,
    sample_list, sample_names, mass, mass_err, RA, Dec, calib_names and
    d_mBx1c_dcalib_list (N,3,K) = 1-sigma shifts of (mB, x1, c) for each of the
    K systematics (UNITY uses calibs ~ Normal(0, 1)).
    The per-SN 3x3 covariance already includes lensing (0.055 z), peculiar
    velocity and Milky Way extinction scatter.

Outputs (in <output folder>):
    union3_salt.csv          level-B table for sncov (one row per SN)
    union3_calib_derivs.npz  d_mBx1c (N,3,K) + names, for the 'eta_derivatives' systematic
    union3_config.yaml       sncov config that avoids double counting
"""

from __future__ import annotations

import gzip
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


class _Inert:
    """Stands in for any object we deliberately do not reconstruct."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "set"),
    ("builtins", "tuple"),
    ("builtins", "complex"),
    ("collections", "OrderedDict"),
}
_INERT = {("scipy.interpolate.fitpack2", "RectBivariateSpline"), ("scipy.interpolate._fitpack2", "RectBivariateSpline")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _INERT:
            return _Inert
        if (module, name) in _ALLOWED:
            mod = module.replace("numpy.core.", "numpy._core.") if np.__version__ >= "2" else module
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name} (not on the whitelist)")


def _angle_deg(x, unit: str) -> float:
    """Decimal degrees from a number or a sexagesimal string ('14:02:00.3' = hours for RA)."""
    if x is None:
        return float("nan")
    s = x.decode() if isinstance(x, bytes) else str(x)
    s = s.strip()
    if ":" in s or " " in s:
        from astropy.coordinates import Angle

        try:
            return float(Angle(s.replace(" ", ":"), unit=unit).deg)
        except Exception:
            return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def load_union3(path: Path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return SafeUnpickler(io.BytesIO(raw), encoding="latin1").load()


CONFIG = """# sncov configuration for the Union3 UNITY inputs (written by union3_to_sncov.py)
# Union3's per-SN (mB, x1, c) covariance ALREADY includes lensing, peculiar velocity
# and Milky Way extinction scatter, and every systematic is in the derivative file.
# So sncov's own versions of those terms are switched off here to avoid double counting.
standardization:
  alpha: {alpha}
  beta: {beta}
  sigma_int: fit               # per-sample intrinsic scatter, like UNITY (chi2/dof = 1 per sample)
  sigma_int_bounds: [0.01, 0.3] # UNITY's prior range
  use_biascor: false
fit:
  use_fitted_alpha_beta: false   # keep alpha, beta above, to compare with the published numbers (true: use the fitted ones)
uncertainties:
  sigma_vpec_kms: 0.0          # already in the per-SN covariance
  lensing_coeff: 0.0           # already in the per-SN covariance
  use_redshift_error: false
duplicates:
  enabled: false               # Union3 has one entry per SN
cuts:
  enabled: false               # Union3 is already cut by its authors
systematics:
  - name: union3_systematics
    type: eta_derivatives
    file: {derivs}
    doc: Union3 1-sigma (mB, x1, c) shifts for all {k} systematics (calibration, bulk flows, redshift, dust maps ...)
"""


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    obj = load_union3(src)
    the_data = obj[0] if isinstance(obj, tuple) else obj
    params = obj[2] if isinstance(obj, tuple) and len(obj) > 2 else {}

    n = len(the_data["mB_list"])
    cov = np.asarray(the_data["mBx1c_cov_list"], float)
    samples = np.asarray(the_data["sample_list"], int)
    names_s = [Path(str(s)).name.replace(".txt", "") for s in the_data["sample_names"]]
    snpaths = list(the_data.get("snpaths", []))
    names = [Path(str(p)).name for p in snpaths] if len(snpaths) == n else [f"U3_{i:04d}" for i in range(n)]

    df = pd.DataFrame(
        {
            "name": names,
            "survey": [names_s[s] for s in samples],
            "z": np.asarray(the_data["z_CMB_list"], float),
            "zhel": np.asarray(the_data["z_helio_list"], float),
            "mb": np.asarray(the_data["mB_list"], float),
            "x1": np.asarray(the_data["x1_list"], float),
            "c": np.asarray(the_data["c_list"], float),
            "mb_err": np.sqrt(cov[:, 0, 0]),
            "x1_err": np.sqrt(cov[:, 1, 1]),
            "c_err": np.sqrt(cov[:, 2, 2]),
            "cov_mb_x1": cov[:, 0, 1],
            "cov_mb_c": cov[:, 0, 2],
            "cov_x1_c": cov[:, 1, 2],
        }
    )
    for key, col in (("mass", "host_logmass"), ("mass_err", "host_logmass_err")):
        v = the_data.get(key)
        if v is not None and len(v) == n:
            df[col] = np.asarray(v, float)
    for key, col, unit in (("RA", "ra", "hourangle"), ("Dec", "dec", "deg")):
        v = the_data.get(key)
        if v is not None and len(v) == n:
            df[col] = [_angle_deg(x, unit) for x in v]
    df.to_csv(out / "union3_salt.csv", index=False, float_format="%.10g")

    D = np.asarray(the_data["d_mBx1c_dcalib_list"], float)
    calib = [str(c) for c in the_data["calib_names"]]
    np.savez_compressed(out / "union3_calib_derivs.npz", d_eta=D, names=np.array(calib))

    (out / "union3_config.yaml").write_text(
        CONFIG.format(
            alpha=0.148,
            beta=3.112,
            sigma_int=0.10,
            derivs=(out / "union3_calib_derivs.npz").resolve().as_posix(),
            k=len(calib),
        ),
        encoding="utf-8",
    )

    print(f"supernovae: {n}   samples: {len(names_s)}   systematics (derivative columns): {len(calib)}")
    print(f"redshift range {df.z.min():.4f} - {df.z.max():.3f}")
    print("per-sample counts:", df.survey.value_counts().to_dict())
    print(f"wrote {out / 'union3_salt.csv'}, {out / 'union3_calib_derivs.npz'}, {out / 'union3_config.yaml'}")
    if params:
        keys = [k for k in ("pec_vel_disp", "lensing_disp", "min_redshift", "do_host_mass") if k in params]
        print("UNITY params:", {k: params[k] for k in keys})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
