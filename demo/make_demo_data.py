"""Generate the presentation demo files (one per data level).

Run from F:\\CMG:   .\\.venv\\Scripts\\python.exe demo\\make_demo_data.py
"""
from pathlib import Path
import zipfile

import numpy as np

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

print("demo files written to", OUT)
for p in sorted(OUT.glob("[ABC]_*")):
    print(f"  {p.name:36s} {p.stat().st_size / 1024:8.1f} kB")
