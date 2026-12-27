"""Write the demo files again:  python demo/make_demo_data.py [output folder]

All files are simulated with fixed random numbers, so every run gives the same data
(tests/test_demo_files.py checks this).  D_merge_with_pantheon/ holds published data and is not touched.
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from sncov.cosmo import C_KMS
from sncov.filters import clean_curve, registered_name
from sncov.simulate import simulate_distance_table, simulate_lightcurves, simulate_salt_sample

SEED = 2026
TRUE_VALUES = ["x1_true", "c_true", "mb_true"]  # known to the simulation, not given to the user
LF = {"index": False, "lineterminator": "\n"}


def light_curves(out: Path) -> None:
    """A: eight supernovae as raw photometry, once as a table and once as SNANA files in a zip."""
    lc = simulate_lightcurves(n=8, z_range=(0.03, 0.12), seed=SEED)
    lc = lc.rename(columns={"band": "filter"})  # another column name, recognised automatically
    lc.drop(columns=TRUE_VALUES).to_csv(out / "A_raw_lightcurves.csv", **LF)
    with zipfile.ZipFile(out / "A_raw_lightcurves_SNANA.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, g in lc.groupby("name"):
            z = g["z"].iloc[0]
            lines = [
                "SURVEY: DEMO",
                f"SNID: {name}",
                f"REDSHIFT_HELIO: {z:.5f} +- 0.0001",
                f"REDSHIFT_FINAL: {z:.5f} +- 0.0001",
                "MWEBV: 0.0",
                f"NOBS: {len(g)}",
                "VARLIST: MJD FLT FIELD FLUXCAL FLUXCALERR",
            ]
            lines += [f"OBS: {r.mjd:.3f} {r['filter']} NULL {r.flux:.4f} {r.fluxerr:.4f}" for _, r in g.iterrows()]
            info = zipfile.ZipInfo(f"lightcurves/{name}.DAT", date_time=(2026, 1, 1, 0, 0, 0))  # no clock time inside
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, "\n".join([*lines, "END:", ""]))


def salt_parameters(out: Path) -> None:
    """B: 400 supernovae of three surveys, five of them seen again by a fourth one (SNANA FITRES)."""
    salt = simulate_salt_sample(seed=SEED).drop(columns=["MU_TRUE"])
    with open(out / "B_salt_parameters.FITRES", "w", encoding="ascii", newline="\n") as f:
        f.write("# Simulated SALT3 fit results, SNANA FITRES format (3 surveys + follow-up duplicates)\n")
        f.write("VARNAMES: " + " ".join(salt.columns) + "\n")
        for _, r in salt.iterrows():
            f.write("SN: " + " ".join(str(v) for v in r.values) + "\n")


def distances(out: Path) -> None:
    """C: 400 distances without a header line, like the Union2.1 file (name, z, mu, error, probability)."""
    table = simulate_distance_table(simulate_salt_sample(seed=SEED + 1, n_duplicates=0))
    table[["name", "z", "mu", "sigma_mu"]].assign(p=0.5).to_csv(
        out / "C_distances_no_header.txt", sep="\t", header=False, float_format="%.6f", **LF
    )


def survey(out: Path) -> None:
    """E: the light curves of a whole small survey, simulated with alpha 0.165 and beta 2.90.

    These are not the starting values of the tool, so a correct answer can only come from the data."""
    rng = np.random.default_rng(SEED)
    lc = simulate_lightcurves(n=110, z_range=(0.015, 0.45), seed=SEED + 2, alpha=0.165, beta=2.90, M=-19.32)
    velocity = {name: rng.normal(0, 250 / C_KMS) for name in lc["name"].unique()}  # 250 km/s
    lc["z"] = (lc["z"] + lc["name"].map(velocity) * (1 + lc["z"])).round(6)
    lc = lc.rename(columns={"band": "filter"}).drop(columns=TRUE_VALUES)
    lc.round({"mjd": 3, "flux": 2, "fluxerr": 2}).to_csv(out / "E_survey_lightcurves.csv", **LF)


def new_telescope(out: Path) -> None:
    """F: light curves seen through invented filters that no survey has, and the curves of these filters."""
    curves, rows = {}, []
    for band, (centre, half) in {"g": (5000.0, 650.0), "r": (6500.0, 600.0), "i": (7900.0, 700.0)}.items():
        w = np.linspace(centre - half - 200, centre + half + 200, 81)
        t = 0.6 / (1 + np.exp((np.abs(w - centre) - half) / 40.0))
        rows.append(  # in nm
            pd.DataFrame({"filter": band, "wavelength": (w / 10).round(3), "transmission": t.round(5)})
        )
        curves[band] = clean_curve(rows[-1]["wavelength"], rows[-1]["transmission"], band)
    pd.concat(rows).to_csv(out / "F_filter_curves.csv", **LF)
    bands = {registered_name(k, c): k for k, c in curves.items()}
    lc = simulate_lightcurves(n=8, bands=tuple(bands), z_range=(0.03, 0.12), snr_peak=80, seed=SEED + 4)
    lc["filter"] = lc["band"].map(bands)
    lc = lc[["name", "z", "mwebv", "mjd", "filter", "flux", "fluxerr", "zp", "zpsys"]]
    lc.round({"mjd": 3, "flux": 2, "fluxerr": 2}).to_csv(out / "F_new_telescope_lightcurves.csv", **LF)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    light_curves(out)
    salt_parameters(out)
    distances(out)
    survey(out)
    new_telescope(out)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    main(folder)
    print(f"wrote the demo files to {folder}")
