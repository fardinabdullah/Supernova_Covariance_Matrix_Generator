"""Synthetic supernova samples with a known truth (for validation and demos)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .cosmo import distance_modulus

DEFAULT_SURVEYS: Dict[str, Tuple[float, float, int]] = {
    # name: (z_min, z_max, number of SNe)
    "LOWZ": (0.012, 0.10, 120),
    "MIDZ": (0.08, 0.45, 160),
    "HIGHZ": (0.35, 1.10, 120),
}


def simulate_salt_sample(
    surveys: Optional[Dict[str, Tuple[float, float, int]]] = None,
    alpha: float = 0.148,
    beta: float = 3.112,
    M: float = -19.253,
    sigma_int: float = 0.10,
    H0: float = 70.0,
    Om0: float = 0.3,
    n_duplicates: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate SALT2/3 fit results (level B) for several surveys."""
    rng = np.random.default_rng(seed)
    surveys = surveys or DEFAULT_SURVEYS
    rows, truth = [], []
    k = 0
    for sname, (z0, z1, n) in surveys.items():
        z = np.sort(rng.uniform(z0, z1, n)) if z0 > 0.05 else np.exp(rng.uniform(np.log(z0), np.log(z1), n))
        vpec = rng.normal(0, 250.0, n)
        zhel = z + rng.normal(0, 0.0005, n)
        zobs = (1 + z) * (1 + vpec / 299792.458) - 1
        mu_true = distance_modulus(z, zhel, H0, Om0)
        x1 = rng.normal(0.0, 1.0, n)
        c = rng.normal(-0.02, 0.08, n)
        logm = rng.normal(10.0, 0.7, n)
        frac = (z - z0) / max(z1 - z0, 1e-9)
        s_mb = 0.02 + 0.08 * frac
        s_x1 = 0.10 + 0.50 * frac
        s_c = 0.02 + 0.04 * frac
        for i in range(n):
            S = np.array(
                [
                    [s_mb[i] ** 2, 0.1 * s_mb[i] * s_x1[i], 0.4 * s_mb[i] * s_c[i]],
                    [0.1 * s_mb[i] * s_x1[i], s_x1[i] ** 2, 0.1 * s_x1[i] * s_c[i]],
                    [0.4 * s_mb[i] * s_c[i], 0.1 * s_x1[i] * s_c[i], s_c[i] ** 2],
                ]
            )
            mb_true = (
                mu_true[i] + M - alpha * x1[i] + beta * c[i] + rng.normal(0, sigma_int) + rng.normal(0, 0.055 * z[i])
            )
            obs = rng.multivariate_normal([mb_true, x1[i], c[i]], S)
            truth.append((np.array([mb_true, x1[i], c[i]]), S))
            rows.append(
                {
                    "CID": f"SIM{k:04d}",
                    "SURVEY": sname,
                    "zHD": zobs[i],
                    "zHEL": zhel[i],
                    "zHDERR": 1e-4,
                    "mB": obs[0],
                    "mBERR": s_mb[i],
                    "x1": obs[1],
                    "x1ERR": s_x1[i],
                    "c": obs[2],
                    "cERR": s_c[i],
                    "COV_mB_x1": S[0, 1],
                    "COV_mB_c": S[0, 2],
                    "COV_x1_c": S[1, 2],
                    "MWEBV": abs(rng.normal(0.03, 0.02)),
                    "HOST_LOGMASS": logm[i],
                    "RA": rng.uniform(0, 360),
                    "DEC": np.degrees(np.arcsin(rng.uniform(-1, 1))),
                    "MU_TRUE": mu_true[i],
                }
            )
            k += 1
    df = pd.DataFrame(rows)
    # the same SN observed by a second survey: same supernova (so the same scatter, lensing and velocity),
    # new and independent measurement errors around the true mB, x1, c
    for j in rng.choice(len(df), size=min(n_duplicates, len(df)), replace=False):
        r = df.iloc[j].copy()
        r["SURVEY"] = "FOLLOWUP"
        eta, S = truth[j]
        r["mB"], r["x1"], r["c"] = eta + np.linalg.cholesky(S) @ rng.normal(size=3)
        df = pd.concat([df, r.to_frame().T], ignore_index=True)
    return df.infer_objects()


def simulate_distance_table(df_salt: pd.DataFrame, alpha=0.148, beta=3.112, M=-19.253, sigma_int=0.10) -> pd.DataFrame:
    """Convert a simulated level-B table into a level-C (Hubble diagram) table."""
    mu = df_salt["mB"] - M + alpha * df_salt["x1"] - beta * df_salt["c"]
    var = (
        df_salt["mBERR"] ** 2
        + (alpha * df_salt["x1ERR"]) ** 2
        + (beta * df_salt["cERR"]) ** 2
        + 2 * alpha * df_salt["COV_mB_x1"]
        - 2 * beta * df_salt["COV_mB_c"]
        - 2 * alpha * beta * df_salt["COV_x1_c"]
    )
    from .cosmo import C_KMS, dmu_dz

    z = df_salt["zHD"].to_numpy(float)
    sig_v = dmu_dz(z) * (1 + z) * 250.0 / C_KMS  # peculiar velocities (simulated at 250 km/s)
    err = np.sqrt(var + sigma_int**2 + (0.055 * z) ** 2 + sig_v**2)
    return pd.DataFrame(
        {
            "name": df_salt["CID"],
            "z": df_salt["zHD"],
            "zhel": df_salt["zHEL"],
            "mu": mu,
            "sigma_mu": err,
            "survey": df_salt["SURVEY"],
        }
    )


def simulate_lightcurves(
    n: int = 5,
    model: str = "salt3",
    bands=("sdssg", "sdssr", "sdssi"),
    z_range=(0.03, 0.15),
    alpha=0.148,
    beta=3.112,
    M=-19.253,
    H0=70.0,
    Om0=0.3,
    snr_peak: float = 40.0,
    sigma_int: float = 0.10,
    seed: int = 1,
) -> pd.DataFrame:
    """Simulate photometry (requires sncosmo), without dust in the Milky Way.  Returns one long table
    with name, z, mwebv, mjd, band, flux, fluxerr, zp, zpsys, plus the truth columns."""
    import sncosmo

    rng = np.random.default_rng(seed)
    mdl = sncosmo.Model(source=model)
    rows = []
    for i in range(n):
        z = rng.uniform(*z_range)
        x1, c = rng.normal(0, 1), rng.normal(0, 0.08)
        t0 = 60000.0 + 10 * i
        mu = float(distance_modulus([z], None, H0, Om0)[0])
        mb = mu + M - alpha * x1 + beta * c + rng.normal(0, sigma_int)  # real SNe scatter ~0.1 mag
        x0 = 10 ** (-0.4 * (mb + 0.27 - 10.635))  # mb is on the SNANA scale, sncosmo is 0.27 mag fainter
        mdl.set(z=z, t0=t0, x0=x0, x1=x1, c=c)
        times = t0 + np.arange(-12, 40, 3.0) * (1 + z)
        for b in bands:
            f = mdl.bandflux(b, times, zp=27.5, zpsys="ab")
            peak = max(np.max(f), 1e-9)
            err = np.sqrt((peak / snr_peak) ** 2 * 0.5 + np.abs(f) * peak / snr_peak**2 * 0.5)
            obs = f + rng.normal(0, err)
            for t, fo, e in zip(times, obs, err, strict=True):
                rows.append(
                    {
                        "name": f"LC{i:03d}",
                        "z": z,
                        "mwebv": 0.0,
                        "mjd": t,
                        "band": b,
                        "flux": fo,
                        "fluxerr": e,
                        "zp": 27.5,
                        "zpsys": "ab",
                        "x1_true": x1,
                        "c_true": c,
                        "mb_true": mb,
                    }
                )
    return pd.DataFrame(rows)
