"""Turn three public releases into files sncov reads directly.

    python -I tools/prepare_public_datasets.py des <folder with DES-Dovekie files>
    python -I tools/prepare_public_datasets.py jla <lcparams.txt> <folder with jla_v*_covmatrix.dat> <out folder>
    python -I tools/prepare_public_datasets.py pantheon <folder with STATONLY.cov, CALIB.cov, ...>

DES-SN5YR (Dovekie) ships STAT+SYS.npz as the *inverse* covariance, packed as
the upper triangle (row-major, numpy.triu_indices) of the 1820 x 1820 matrix.
This follows DES-Dovekie-SN_Likelihood.py exactly: unpack, mirror, invert.

JLA (CosmoMC/Cobaya layout) ships six N x N blocks of the (mB, x1, c)
covariance - V0 = C(mB,mB), Va = C(x1,x1), Vb = C(c,c), V0a = C(mB,x1),
V0b = C(mB,c), Vab = C(x1,c) - combined as
    C_mu = V0 + a^2 Va + b^2 Vb + 2a V0a - 2b V0b - 2ab Vab.
They already contain intrinsic dispersion, lensing and peculiar velocities
(jla.dataset: intrinsicdisp = 0, pecz = 0); only each SN's light-curve-fit
3x3 from jla_lcparams.txt is added on the diagonal blocks.  The result is the
combined N x N distance covariance, computed here with JLA's best-fit
alpha = 0.141 and beta = 3.101 (the cross blocks are stored symmetrised, so
the 3N x 3N eta matrix cannot be rebuilt).  sncov adds it as a systematic
matrix and adds each SN's light-curve-fit error from jla_lcparams.txt.

Pantheon+ ships one matrix per systematic ("sytematic_groupings"), each with a
common statistical part B added.  SCATTERMOD = B + (BS21 + C11 + G10 without B),
so B = (BS21 + C11 + G10 - SCATTERMOD) / 2 and each systematic is its file minus B.
The published total is STATONLY + the eight systematics written here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncov.readers import LoadedMatrix, LoadedTable, load
from sncov.validation import validate

JLA_CONFIG = """# sncov configuration for JLA (Betoule et al. 2014), written by prepare_public_datasets.py
# jla_C_mu_systematic.npy holds intrinsic dispersion, lensing, peculiar velocities and
# all systematics (computed with alpha = 0.141, beta = 3.101 - keep these values).
# sncov adds only each SN's light-curve-fit error from jla_lcparams.txt.
fit:
  use_fitted_alpha_beta: false   # keep alpha, beta below: the supplied matrix was combined with them
standardization:
  alpha: 0.141       # JLA best fit
  beta: 3.101        # JLA best fit
  M: -19.05
  gamma: 0.070       # JLA host-mass step at log10(M*) = 10 ('3rdvar' column)
  mass_step: 10.0
  sigma_int: 0.0     # already in the covariance
  use_biascor: false
uncertainties:
  sigma_vpec_kms: 0.0
  lensing_coeff: 0.0
  use_redshift_error: false
duplicates:
  enabled: false
cuts:
  enabled: false     # JLA is already cut
systematics: []      # all inside jla_C_mu_systematic.npy (upload it with the table)
"""


def prepare_des(folder: Path) -> None:
    for name in ("STAT+SYS", "STATONLY"):
        z = np.load(folder / f"{name}.npz", allow_pickle=False)
        n = int(z["nsn"][0])
        packed = np.asarray(z["cov"], dtype=np.float64)
        assert packed.size == n * (n + 1) // 2, (packed.size, n)
        inv = np.zeros((n, n))
        inv[np.triu_indices(n)] = packed
        il = np.tril_indices(n, -1)
        inv[il] = inv.T[il]
        C = np.linalg.inv(inv)
        C = 0.5 * (C + C.T)
        out = folder / f"{name}_cov.npy"
        np.save(out, C)
        print(f"{out.name}: {n}x{n}  {validate(C).summary()}")


def prepare_jla(lcparams: Path, vdir: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    blocks = {}
    for key in ("v0", "va", "vb", "v0a", "v0b", "vab"):
        m = [x for x in load(vdir / f"jla_{key}_covmatrix.dat") if isinstance(x, LoadedMatrix)]
        if not m:
            raise SystemExit(f"could not read jla_{key}_covmatrix.dat")
        M = m[0].matrix
        asym = np.max(np.abs(M - M.T)) / max(np.max(np.abs(M)), 1e-300)
        blocks[key] = 0.5 * (M + M.T)
        print(f"jla_{key}_covmatrix.dat: {M.shape[0]}x{M.shape[0]}, relative asymmetry {asym:.1e}")
    # The cross blocks are stored symmetrised (they only enter as 2a V0a etc.), so a
    # 3N x 3N eta covariance cannot be rebuilt from them (it is not positive
    # definite).  Use the combination itself, with JLA's best-fit alpha and beta.
    a, b = 0.141, 3.101
    C = (
        blocks["v0"]
        + a * a * blocks["va"]
        + b * b * blocks["vb"]
        + 2 * a * blocks["v0a"]
        - 2 * b * blocks["v0b"]
        - 2 * a * b * blocks["vab"]
    )
    C = 0.5 * (C + C.T)
    rows = sum(len(x.df) for x in load(lcparams) if isinstance(x, LoadedTable))
    if rows != C.shape[0]:
        raise SystemExit(f"{lcparams.name} holds {rows} supernovae, the matrices {C.shape[0]}: not the same sample")
    np.save(out / "jla_C_mu_systematic.npy", C)
    stale = out / "jla_C_eta.npy"
    if stale.exists():
        stale.unlink()
    (out / "jla_config.yaml").write_text(JLA_CONFIG, encoding="utf-8")
    print(f"jla_C_mu_systematic.npy: {C.shape[0]}x{C.shape[0]}  {validate(C).summary()}")
    print(f"wrote {out / 'jla_C_mu_systematic.npy'} and {out / 'jla_config.yaml'}")


PANTHEON_GROUPS = ("CALIB", "MASSSTEP", "MWCOLORLAW", "MWEBV", "SCATTERMOD", "SPECEFF", "VPEC", "ZSHIFT")


def prepare_pantheon(folder: Path) -> None:
    def read(name: str) -> np.ndarray:
        return load(folder / f"{name}.cov")[0].matrix

    base = (read("BS21") + read("C11") + read("G10") - read("SCATTERMOD")) / 2
    out = folder / "systematics_only"
    out.mkdir(exist_ok=True)
    lines = []
    for g in PANTHEON_GROUPS:
        Y = read(g) - base
        np.save(out / f"{g}.npy", 0.5 * (Y + Y.T))
        lines.append(f"  - {{name: {g}, type: matrix, file: '{(out / f'{g}.npy').resolve().as_posix()}'}}\n")
        print(f"{g}.npy: rms {np.sqrt(np.mean(np.abs(np.diag(Y)))):.4f} mag")
    cfg = folder / "pantheon_published_systematics.yaml"
    cfg.write_text(
        "# Pantheon+ SALT parameters with Pantheon+'s own error model and systematics.\n"
        "# Upload Pantheon+SH0ES.dat only: sncov computes the statistical part itself.\n"
        "prefer_level: B\n"
        "uncertainties: {use_survey_error_model: true}\n"
        "cuts: {z_min: 0.01, fitprob_min: 0.0, t0_err_max: 1.0e9}\n"
        "systematics:\n" + "".join(lines),
        encoding="utf-8",
    )
    print(f"wrote {cfg}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "des":
        prepare_des(Path(sys.argv[2]))
    elif len(sys.argv) >= 5 and sys.argv[1] == "jla":
        prepare_jla(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "pantheon":
        prepare_pantheon(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
