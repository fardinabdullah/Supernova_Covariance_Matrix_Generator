"""Compare the matrix sncov builds for Pantheon+ with the published one.

    .venv\\Scripts\\python.exe tools\\compare_with_pantheon.py

The tool gets the SALT table (Pantheon+SH0ES.dat) and calculates the statistical
part itself: light-curve errors, velocity errors and repeated supernovae, with
Pantheon+'s per-supernova COVSCALE/COVADD columns. The systematic part is the sum
of Pantheon+'s eight published systematic matrices, so it is their input and not a
prediction of the tool. The published STAT+SYS matrix is used only for comparing.

Needs the folder sncov_test_datasets_20261202 (not in the repository); see
tools/prepare_public_datasets.py pantheon.
"""

import sys
from pathlib import Path

import numpy as np

import sncov
from sncov.config import Config
from sncov.readers import load

DATA = Path(__file__).resolve().parents[1] / "sncov_test_datasets_20261202"
TABLE = DATA / "C_distances" / "PantheonPlus" / "Pantheon+SH0ES.dat"
PUBLISHED = DATA / "C_distances" / "PantheonPlus" / "Pantheon+SH0ES_STAT+SYS.cov"
PARTS = DATA / "covariance_components_PantheonPlus"


def describe(label: str, ours: np.ndarray, pub: np.ndarray) -> None:
    n = len(ours)
    iu = np.triu_indices(n, 1)
    s = np.sqrt(np.diag(ours) / np.diag(pub))
    a, b = ours[iu], pub[iu]
    print(f"{label}")
    print(
        f"  error sizes (diagonal):  ours/published median {np.median(s):.3f}, "
        f"68% within {np.percentile(s, 16):.3f}-{np.percentile(s, 84):.3f}, "
        f"correlation {np.corrcoef(np.diag(ours), np.diag(pub))[0, 1]:.3f}"
    )
    if np.any(b) and np.any(a):
        print(
            f"  links (off-diagonal):    correlation {np.corrcoef(a, b)[0, 1]:.4f}, "
            f"typical size {np.std(b):.1e}, typical difference {np.std(a - b):.1e} mag^2"
        )


def main() -> int:
    cfg_file = PARTS / "pantheon_published_systematics.yaml"
    for p in (TABLE, PUBLISHED, cfg_file):
        if not p.exists():
            print(f"missing: {p}")
            return 2

    raw = load(TABLE, prefer="B")[0].df.reset_index(drop=True)
    total, stat = load(PUBLISHED)[0].matrix, load(PARTS / "STATONLY.cov")[0].matrix

    def key(t):
        return [
            f"{n}|{s}|{z:.5f}" for n, s, z in zip(t["name"].astype(str), t["survey"].astype(str), t["z"], strict=True)
        ]

    row = {k: i for i, k in enumerate(key(raw))}

    def build(cfg):
        cfg.fit.enabled = False  # compare at the configured alpha, beta
        cov = sncov.run([str(TABLE)], cfg).covariance
        ix = np.array([row[k] for k in key(cov.table)])
        if len(set(ix)) != len(ix):
            raise SystemExit("supernovae could not be matched one to one")
        return cov, np.ix_(ix, ix)

    plain = Config.from_yaml(cfg_file)
    plain.uncertainties.use_survey_error_model = False
    plain.systematics = Config().systematics
    cov, sel = build(plain)
    print(f"{cov.n} supernovae\n")
    describe("1. Tool with its own default errors, full matrix", cov.cov, total[sel])
    own = {s.name: s.matrix for s in cov.systematics if s.applied}

    cov, sel = build(Config.from_yaml(cfg_file))
    print()
    describe("2. Pantheon+ error model, statistical part only (calculated by the tool)", cov.cov_stat, stat[sel])
    print()
    describe("3. Pantheon+ error model and systematics, full matrix", cov.cov, total[sel])
    names = cov.table["name"].astype(str).str.lower().to_numpy()
    same = np.triu(names[:, None] == names[None, :], 1)
    other = np.triu(np.ones_like(same), 1) & ~same
    print(
        f"  same supernova, two surveys ({same.sum()} pairs): correlation "
        f"{np.corrcoef(cov.cov[same], total[sel][same])[0, 1]:.3f}, mean ours {cov.cov[same].mean():.4f}, "
        f"published {total[sel][same].mean():.4f}"
    )
    print(f"  all other pairs: correlation {np.corrcoef(cov.cov[other], total[sel][other])[0, 1]:.4f}")
    print(f"  valid matrix: {cov.validation.passed}, repaired: {cov.repair is not None}")

    print("\n4. Systematics the tool calculates by itself, against the published ones")
    pub = {s.name: s.matrix for s in cov.systematics if s.applied}
    print(f"  tool terms: {', '.join(own)}")
    for mine, theirs in (("redshift", "ZSHIFT"), ("mw_extinction", "MWEBV"), ("calibration", "CALIB")):
        m = next((v for k, v in own.items() if mine.split("_")[0] in k.lower()), None)
        if m is not None:
            iu = np.triu_indices(cov.n, 1)
            print(
                f"  {mine:14s} vs {theirs:7s} correlation {np.corrcoef(m[iu], pub[theirs][iu])[0, 1]:.3f}, "
                f"rms error ours {np.sqrt(np.mean(np.diag(m))):.4f}, published "
                f"{np.sqrt(np.mean(np.diag(pub[theirs]))):.4f} mag"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
