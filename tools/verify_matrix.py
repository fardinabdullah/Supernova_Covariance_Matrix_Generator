"""Check the sncov covariance matrix against a separate calculation, entry by entry.

Run from anywhere:   .venv\\Scripts\\python.exe tools\\verify_matrix.py

Data: the 2087 Union3 supernovae and their 517 published systematic shifts.
The matrix is calculated twice from the same input files:

  1. by the tool (sncov.run);
  2. by hand_calculation() below, which uses only NumPy and the equation

         C_ij = delta_ij (a^T S_i a + sigma_int^2) + sum_k dmu_ik dmu_jk
         a = (1, alpha, -beta),   dmu_ik = a . d(mB, x1, c)_i / d(systematic k)

     S_i is the 3x3 covariance of (mB, x1, c) of supernova i.

This checks the calculation. It does not check the inputs (the size of the
systematic errors, alpha, beta, sigma_int), which come from the survey.
sigma_int is fixed at 0.10 here so that both calculations use the same value.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "external" / "union3"
ALPHA, BETA, SIGMA_INT = 0.148, 3.112, 0.10
TOLERANCE = 1e-10          # mag^2; typical diagonal entries are about 0.03


def hand_calculation(alpha: float, beta: float, sigma_int: float) -> np.ndarray:
    """The equation in plain NumPy. Nothing from sncov is used here."""
    t = pd.read_csv(DATA / "union3_salt.csv")
    with np.load(DATA / "union3_calib_derivs.npz", allow_pickle=False) as f:
        shifts = f["d_eta"]                                   # (supernova, [mB, x1, c], systematic)
    a = np.array([1.0, alpha, -beta])

    S = np.zeros((len(t), 3, 3))
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = t.mb_err**2, t.x1_err**2, t.c_err**2
    S[:, 0, 1] = S[:, 1, 0] = t.cov_mb_x1
    S[:, 0, 2] = S[:, 2, 0] = t.cov_mb_c
    S[:, 1, 2] = S[:, 2, 1] = t.cov_x1_c

    statistical = np.diag(np.einsum("i,nij,j->n", a, S, a) + sigma_int**2)
    dmu = np.einsum("nik,i->nk", shifts, a)
    return statistical + dmu @ dmu.T


def tool_calculation() -> np.ndarray:
    import sncov
    from sncov.config import Config
    cfg = Config.from_yaml(DATA / "union3_config.yaml")
    cfg.standardization.alpha, cfg.standardization.beta = ALPHA, BETA
    cfg.standardization.sigma_int = SIGMA_INT
    cfg.fit.enabled = False                                   # compare at the given alpha, beta
    return sncov.run([str(DATA / "union3_salt.csv")], cfg).covariance.cov


def main() -> int:
    os.chdir(ROOT)                                            # the config uses paths relative to the project
    print("Building the matrix with the tool ...", flush=True)
    tool = tool_calculation()
    print("Building the matrix by hand (NumPy only) ...\n", flush=True)
    hand = hand_calculation(ALPHA, BETA, SIGMA_INT)
    if tool.shape != hand.shape:
        print(f"FAILED: sizes differ, {tool.shape} and {hand.shape}")
        return 1

    diff = np.abs(tool - hand)
    print("First 4 x 4 entries (mag^2)")
    for label, m in (("tool", tool), ("hand", hand)):
        print(f"  {label}:")
        for row in m[:4, :4]:
            print("    " + "  ".join(f"{v:12.8f}" for v in row))
    n = len(tool)
    print(f"\nMatrix size               {n} x {n}  ({tool.size:,} entries)")
    print(f"Largest difference        {diff.max():.1e} mag^2")
    print(f"Entries that differ       {int((diff > TOLERANCE).sum()):,}  (by more than {TOLERANCE:.0e})")

    # The check must be able to fail: a 1% error in beta has to be noticed.
    wrong = np.abs(tool - hand_calculation(ALPHA, 1.01 * BETA, SIGMA_INT))
    detected = bool((wrong > TOLERANCE).any())
    print(f"Test with a wrong beta    {int((wrong > TOLERANCE).sum()):,} entries differ "
          f"({'error detected, as it should be' if detected else 'ERROR NOT DETECTED'})")

    ok = bool((diff <= TOLERANCE).all()) and detected
    print("\nRESULT: " + ("PASSED, the tool's matrix equals the separate calculation." if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
