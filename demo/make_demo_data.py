"""Generate the presentation demo files (one per data level).

Run from F:\\CMG:   .\\.venv\\Scripts\\python.exe demo\\make_demo_data.py
"""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from sncov.cosmo import distance_modulus
from sncov.simulate import simulate_distance_table, simulate_lightcurves, simulate_salt_sample

OUT = Path(__file__).resolve().parent
rng_seed = 2026

# ---- Level A: raw light curves --------------------------------------------
lc = simulate_lightcurves(n=8, z_range=(0.03, 0.12), seed=rng_seed)
lc = lc.rename(columns={"band": "filter"})            # a different column name, recognised automatically
lc.drop(columns=["x1_true", "c_true", "mb_true"]).to_csv(OUT / "A_raw_lightcurves.csv", index=False)

# the same photometry as SNANA .DAT files in a zip (format variety)
zpath = OUT / "A_raw_lightcurves_SNANA.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
    for name, g in lc.groupby("name"):
        z = g["z"].iloc[0]
        lines = ["SURVEY: DEMO", f"SNID: {name}", f"REDSHIFT_HELIO: {z:.5f} +- 0.0001",
                 f"REDSHIFT_FINAL: {z:.5f} +- 0.0001", "MWEBV: 0.0", f"NOBS: {len(g)}",
                 "VARLIST: MJD FLT FIELD FLUXCAL FLUXCALERR"]
        for _, r in g.iterrows():
            lines.append(f"OBS: {r.mjd:.3f} {r['filter']} NULL {r.flux:.4f} {r.fluxerr:.4f}")
        lines.append("END:")
        zf.writestr(f"lightcurves/{name}.DAT", "\n".join(lines) + "\n")

# ---- Level B: SALT fit parameters (SNANA FITRES) ----------------------------
salt = simulate_salt_sample(seed=rng_seed).drop(columns=["MU_TRUE"])
with open(OUT / "B_salt_parameters.FITRES", "w") as f:
    f.write("# Simulated SALT3 fit results, SNANA FITRES format (3 surveys + follow-up duplicates)\n")
    f.write("VARNAMES: " + " ".join(salt.columns) + "\n")
    for _, r in salt.iterrows():
        f.write("SN: " + " ".join(str(v) for v in r.values) + "\n")

# ---- Level C: distances (Hubble diagram), header-less like Union2.1 ---------
dist = simulate_distance_table(simulate_salt_sample(seed=rng_seed + 1, n_duplicates=0))
dist[["name", "z", "mu", "sigma_mu"]].assign(p=0.5).to_csv(
    OUT / "C_distances_no_header.txt", sep="\t", index=False, header=False, float_format="%.6f")

# ---- Level A with calibrators: H0 from raw light curves -----------------------
# A blind test: the true values differ from every default setting of the tool (alpha 0.148, beta 3.112,
# M -19.253, H0 70), so a correct answer can only come from the data.
TRUE = dict(H0=73.0, Om0=0.3, alpha=0.165, beta=2.90, M=-19.32)
rng = np.random.default_rng(rng_seed)
far = simulate_lightcurves(n=110, z_range=(0.015, 0.45), seed=rng_seed + 2, **TRUE)
near = simulate_lightcurves(n=30, z_range=(0.002, 0.009), seed=rng_seed + 3, **TRUE)
near["name"] = near["name"].str.replace("LC", "CAL")
far["is_calibrator"], far["ceph_dist"], far["ceph_dist_err"] = 0, -9.0, -9.0
mu_true = {k: float(distance_modulus([z], None, TRUE["H0"], TRUE["Om0"])[0]) for k, z in near.groupby("name")["z"].first().items()}
ceph = {k: m + rng.normal(0, 0.05) for k, m in mu_true.items()}       # Cepheid distances, good to 0.05 mag
near["is_calibrator"], near["ceph_dist"], near["ceph_dist_err"] = 1, near["name"].map(ceph).round(4), 0.05
h0 = pd.concat([near, far], ignore_index=True)
kick = {k: rng.normal(0, 250 / 299792.458) for k in h0["name"].unique()}   # peculiar velocities, 250 km/s
h0["z"] = (h0["z"] + h0["name"].map(kick) * (1 + h0["z"])).clip(lower=5e-4).round(6)
h0 = h0.rename(columns={"band": "filter"}).drop(columns=["x1_true", "c_true", "mb_true"])
h0.round({"mjd": 3, "flux": 2, "fluxerr": 2}).to_csv(OUT / "E_H0_from_raw_lightcurves.csv", index=False)

print("demo files written to", OUT)
for p in sorted(OUT.glob("[ABCE]_*")):
    print(f"  {p.name:36s} {p.stat().st_size / 1024:8.1f} kB")
