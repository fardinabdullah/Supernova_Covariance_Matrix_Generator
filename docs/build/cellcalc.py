"""Every number of sncov_cell_by_cell.pdf and of the presentation, worked out by hand and compared with sncov.

The formulas are written out again here with NumPy only; nothing is taken from sncov's own calculation code.  Each
result is then compared with what sncov gives for the same input (:func:`same`).  One difference stops the build.

    collect()   all worked examples, as one dictionary
    CHECKS      the list of comparisons: (what, by hand, sncov)
"""

from __future__ import annotations

import copy
import io
import json
import logging
import tempfile
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq, minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEMO = ROOT / "demo"
PANTHEON = DEMO / "D_merge_with_pantheon"

CK, LN10 = 299792.458, np.log(10.0)  # speed of light [km/s]
H0, OM = 70.0, 0.3  # fixed reference distance scale
ALPHA, BETA, M0 = 0.148, 3.112, -19.253  # published values used when the sample is too small for a fit
RB = 4.1
CHECKS: list = []


def same(what: str, hand, tool, rel: float = 1e-6, absolute: float = 0.0) -> None:
    """Stop unless the value worked out here equals the one of sncov."""
    a, b = np.atleast_1d(np.asarray(hand, float)), np.atleast_1d(np.asarray(tool, float))
    if a.shape != b.shape or np.any(np.abs(a - b) > np.maximum(rel * np.abs(b), max(absolute, 1e-15))):
        raise SystemExit(f"{what}: by hand {hand!r}, sncov {tool!r}")
    CHECKS.extend((what, float(x), float(y)) for x, y in zip(a.ravel(), b.ravel(), strict=True))


def sn_run(files, settings=None, **kw):
    """Run sncov quietly on files (or tables, which are written to a temporary folder first)."""
    from sncov.config import Config
    from sncov.pipeline import run

    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        paths = []
        for k, f in enumerate(files):
            if isinstance(f, pd.DataFrame):
                p = Path(tmp) / f"table{k}.csv"
                f.to_csv(p, index=False)
            elif isinstance(f, np.ndarray):
                p = Path(tmp) / f"matrix{k}.npy"
                np.save(p, f)
            else:
                p = f
            paths.append(str(p))
        cfg = settings if isinstance(settings, Config) else Config.from_dict(settings or {})
        return run(paths, cfg, **kw)


# ---------------------------------------------------------------------- the distance scale
def ez(z):
    return np.sqrt(OM * (1 + z) ** 3 + 1 - OM)


def integral(z, om=OM):
    return quad(lambda x: 1 / np.sqrt(om * (1 + x) ** 3 + 1 - om), 0, z, epsabs=1e-13)[0]


def mu_model(z, zhel=None, om=OM):
    return 5 * np.log10((1 + (z if zhel is None else zhel)) * CK / H0 * integral(z, om)) + 25


def slope(z):
    """How fast the distance modulus changes with redshift, d mu / d z."""
    return 5 / LN10 * (1 / (1 + z) + 1 / (ez(z) * integral(z)))


# ---------------------------------------------------------------------- one supernova from a SALT table
def salt_row(r, alpha=ALPHA, beta=BETA) -> dict:
    """All error terms of one row of a Pantheon+ table, each from its formula."""
    k = -2.5 / (LN10 * r.x0)
    d = dict(name=str(r.CID), survey=str(r.IDSURVEY), z=r.zHD, zhel=r.zHEL, zerr=r.zHDERR, k=k)
    d.update(mb=r.mB, x1=r.x1, c=r.c, smb=r.mBERR, sx1=r.x1ERR, sc=r.cERR)
    d.update(cmx=k * r.COV_x1_x0, cmc=k * r.COV_c_x0, cxc=r.COV_x1_c, ebv=r.MWEBV, mass=r.HOST_LOGMASS)
    d.update(bias=r.biasCor_m_b, sbias=r.biasCorErr_m_b, scale=r.biasCor_m_b_COVSCALE, add=r.biasCor_m_b_COVADD)
    d["mu"] = r.mB - M0 + alpha * r.x1 - beta * r.c - r.biasCor_m_b
    d["lc"] = [
        r.mBERR**2,
        alpha**2 * r.x1ERR**2,
        beta**2 * r.cERR**2,
        2 * alpha * d["cmx"],
        -2 * beta * d["cmc"],
        -2 * alpha * beta * r.COV_x1_c,
    ]
    d["slope"] = slope(r.zHD)
    d["int"], d["lens"], d["red"], d["sb"] = 0.1**2, (0.055 * r.zHD) ** 2, (d["slope"] * r.zHDERR) ** 2, d["sbias"] ** 2
    d["vel"] = (d["slope"] * (1 + r.zHD) * r.VPECERR / CK) ** 2
    d["stat"] = sum(d["lc"]) + d["int"] + d["lens"] + d["red"] + d["sb"]
    # what a one-sigma change of each shared input does to the distance
    d["shift"] = dict(
        cal=0.01,
        zshift=d["slope"] * 4e-5,
        dust=0.05 * r.MWEBV * (RB - beta),
        bias=0.1 * r.biasCor_m_b,
        host=0.01 * ((1.0 if r.HOST_LOGMASS > 10 else 0.0) - 0.5),
    )
    return d


def shared(p: dict, q: dict) -> dict:
    """The shared terms of a cell between two supernovae: shift of one times shift of the other."""
    out = {k: p["shift"][k] * q["shift"][k] for k in p["shift"]}
    if p["survey"] != q["survey"]:
        out["cal"] = 0.0  # every survey has its own zero point
    return out


def four() -> dict:
    """Four real supernovae of Pantheon+ (level B), all 16 cells, and every setting that changes a cell."""
    raw = pd.read_csv(HERE / "data" / "four_pantheon_plus.csv", dtype={"CID": str})
    res = sn_run([raw], fit_cosmo=False)
    S = [salt_row(r) for r in raw.itertuples()]
    C = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            C[i, j] = sum(shared(S[i], S[j]).values()) + (S[i]["stat"] if i == j else 0.0)
    cov = res.covariance
    same("four supernovae: distances", [s["mu"] for s in S], cov.table["mu"], 1e-9)
    same("four supernovae: all 16 cells", C, cov.cov, 1e-6)
    F = dict(raw=raw, S=S, C=C, names=[s["name"] for s in S], res=res)

    # ---- one change at a time: the cells (2, 2) and (1, 2) before and after
    base = [
        dict(name="calibration", type="calibration", sigma=0.01),
        dict(name="redshift_shift", type="redshift", sigma=4e-5),
        dict(name="mw_extinction", type="mwebv", fraction=0.05, R_B=RB),
        dict(name="bias_correction", type="biascor", fraction=0.1),
        dict(name="host_mass_step", type="parameter", parameter="gamma", sigma=0.01),
    ]
    p, q = S[1], S[2]  # 6057 and 18965, both from SDSS
    V: dict = {}

    def variant(key, own, pair, settings, table=raw, files=(), **kw):
        out = sn_run([table, *files], settings, fit_cosmo=False, **kw).covariance.cov
        same(f"{key}: diagonal cell", own, out[2, 2], 1e-6)
        same(f"{key}: cell between two supernovae", pair, out[1, 2], 1e-6)
        V[key] = dict(own=own, pair=pair, tool_own=out[2, 2], tool_pair=out[1, 2])

    own, pair = C[2, 2], C[1, 2]
    V["base"] = dict(own=own, pair=pair)
    U = lambda **k: {"uncertainties": k}
    St = lambda **k: {"standardization": k}
    more = lambda *extra: {"systematics": base + list(extra)}

    variant("sigma_int per survey", own - 0.1**2 + 0.08**2, pair, St(sigma_int={"default": 0.1, "1": 0.08}))
    variant("velocity on its own", own + q["vel"], pair, U(zerr_includes_vpec=False))
    lc = sum(q["lc"])
    variant(
        "survey error model",
        q["scale"] * lc + q["add"] + q["red"] + sum(shared(q, q).values()),
        pair,
        U(use_survey_error_model=True),
    )
    variant("error floor", own + 0.02**2, pair, U(floor=0.02))
    # calibration: another size for one survey, and an effect on the colour too
    variant(
        "calibration per survey",
        own - 0.01**2 + 0.005**2,
        pair - 0.01**2 + 0.005**2,
        {"systematics": [{**base[0], "surveys": {"1": 0.005}}] + base[1:]},
    )
    kc = 0.01 * (1 - BETA * 0.2)
    variant(
        "calibration with colour",
        own - 0.01**2 + kc**2,
        pair - 0.01**2 + kc**2,
        {"systematics": [{**base[0], "dmb_dzp": 1.0, "dc_dzp": 0.2}] + base[1:]},
    )
    # published alpha, beta with their errors
    sa, sb = 0.004, 0.04
    ab = lambda s, t: s["x1"] * sa * t["x1"] * sa + s["c"] * sb * t["c"] * sb
    variant("published alpha, beta", own + ab(q, q), pair + ab(p, q), St(alpha_err=sa, beta_err=sb))
    # shift of the absolute brightness, of the host-mass step size and of its position
    variant("absolute brightness", own + 4e-4, pair + 4e-4, more(dict(type="parameter", parameter="M", sigma=0.02)))
    moved = lambda s: 0.05 * ((s["mass"] > 10.7) * 1.0 - (s["mass"] > 10.0) * 1.0)
    F["moved"] = [moved(s) for s in S]
    variant(
        "position of the host step",
        own + moved(q) ** 2,
        pair + moved(p) * moved(q),
        {**St(gamma=0.05), **more(dict(type="parameter", parameter="mass_step", sigma=0.7))},
    )
    F["mu_host"] = [s["mu"] + 0.05 * ((s["mass"] > 10) * 1.0 - 0.5) for s in S]
    r2 = sn_run([raw], St(gamma=0.05), fit_cosmo=False).covariance
    same("host-mass correction: distances", F["mu_host"], r2.table["mu"], 1e-9)
    same("host-mass correction: matrix does not change", C, r2.cov, 1e-6)
    # a column of shifts, a matrix, derivatives and the six blocks, as users can supply them
    shift = np.array([0.004, 0.012, -0.008, 0.003])
    F["column"] = shift
    variant(
        "column of shifts",
        own + shift[2] ** 2,
        pair + shift[1] * shift[2],
        more(dict(type="column", column="MY_SHIFT")),
        table=raw.assign(MY_SHIFT=shift),
    )
    with tempfile.TemporaryDirectory() as tmp:
        given = 1e-4 * np.array([[4, 1, 1, 0], [1, 5, 2, 1], [1, 2, 6, 1], [0, 1, 1, 3.0]])
        F["given"] = given
        np.save(Path(tmp) / "m.npy", given)
        variant(
            "matrix from a file",
            own + 1.5**2 * given[2, 2],
            pair + 1.5**2 * given[1, 2],
            more(dict(type="matrix", file=str(Path(tmp) / "m.npy"), scale=1.5)),
        )
        # K = 2 shared causes; each moves m_B, x1 and c of every supernova
        D = np.zeros((4, 3, 2))
        D[:, :, 0] = [[0.004, 0.01, 0.001], [0.006, 0.02, 0.002], [0.005, 0.03, -0.001], [0.002, 0.01, 0.003]]
        D[:, :, 1] = [[-0.003, 0.00, 0.002], [0.002, -0.01, 0.001], [0.004, 0.02, 0.002], [0.001, 0.02, 0.000]]
        np.savez(Path(tmp) / "d.npz", d_eta=D)
        dm = D[:, 0, :] + ALPHA * D[:, 1, :] - BETA * D[:, 2, :]
        F["deriv"], F["deriv_mu"] = D, dm
        variant(
            "derivatives",
            own + dm[2] @ dm[2],
            pair + dm[1] @ dm[2],
            more(dict(type="eta_derivatives", file=str(Path(tmp) / "d.npz"))),
        )
        blocks = {}
        names = ("v0", "va", "vb", "v0a", "v0b", "vab")
        pq = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        for nm, (a, b) in zip(names, pq, strict=True):
            m = D[:, a, :] @ D[:, b, :].T
            blocks[nm] = (m + m.T) / 2
            np.save(Path(tmp) / f"{nm}.npy", blocks[nm])
        F["blocks"] = blocks
        w = dict(v0=1, va=ALPHA**2, vb=BETA**2, v0a=2 * ALPHA, v0b=-2 * BETA, vab=-2 * ALPHA * BETA)
        F["block_weights"] = w
        six = sum(w[k] * blocks[k] for k in names)
        variant(
            "six blocks",
            own + six[2, 2],
            pair + six[1, 2],
            more(dict(type="alpha_beta_blocks", files={k: str(Path(tmp) / f"{k}.npy") for k in names})),
        )
        same("derivatives and blocks agree", six, dm @ dm.T, 1e-9)
    # an N x N matrix next to the table, and the 3N x 3N matrix of m_B, x1, c
    # (this table also holds published distances; without the setting the matrix would be taken as theirs, the total)
    variant(
        "supplied systematic matrix",
        own + given[2, 2],
        pair + given[1, 2],
        None,
        files=[given],
        supplied_matrix="systematic",
    )
    big = np.zeros((12, 12))
    for i, s in enumerate(S):
        big[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = own3(s)
    common = np.array([0.006, 0.0, -0.002])
    big += np.tile(np.outer(common, common), (4, 4))
    F["big"], F["common"] = big, common
    v = np.array([1, ALPHA, -BETA])
    nine = {(i, j): np.outer(v, v) * big[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] for i, j in ((2, 2), (1, 2))}
    F["nine"] = nine
    variant("3N x 3N matrix", own - sum(q["lc"]) + nine[2, 2].sum(), pair + nine[1, 2].sum(), None, files=[big])
    F["V"] = V
    return F


def own3(s: dict) -> np.ndarray:
    """The 3 x 3 covariance of m_B, x1, c of one supernova, from its light curve."""
    return np.array(
        [[s["smb"] ** 2, s["cmx"], s["cmc"]], [s["cmx"], s["sx1"] ** 2, s["cxc"]], [s["cmc"], s["cxc"], s["sc"] ** 2]]
    )


def checks_of_the_matrix(F4: dict) -> dict:
    """Symmetry, eigenvalues, Cholesky factor, chi-square by forward substitution; repairs."""
    from sncov.cosmo import fit_cosmology
    from sncov.standardize import repair_blocks
    from sncov.validation import nearest_psd, validate

    C, S = F4["C"], F4["S"]
    n = len(C)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            rest = C[i, j] - L[i, :j] @ L[j, :j]
            L[i, j] = np.sqrt(rest) if i == j else rest / L[j, j]
    rep = validate(C)
    same("Cholesky: ln det", 2 * np.log(np.diag(L)).sum(), rep.log_det, 1e-9)
    w = np.sort(np.roots(np.poly(C)))
    same("smallest eigenvalue", w[0], rep.min_eigenvalue, 1e-6)
    same("largest eigenvalue", w[-1], rep.max_eigenvalue, 1e-6)

    def forward(b):
        y = np.zeros(n)
        for i in range(n):
            y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
        return y

    d = np.array([s["mu"] - mu_model(s["z"], s["zhel"]) for s in S])
    y1, yd = forward(np.ones(n)), forward(d)
    shift = (y1 @ yd) / (y1 @ y1)
    r = d - shift
    y = forward(r)
    fit = fit_cosmology([s["z"] for s in S], [s["mu"] for s in S], C, [s["zhel"] for s in S], fix_Om0=OM)
    same("chi-square of the four", y @ y, fit.chi2, 1e-5)
    same("common shift of the four", shift, fit.params["dM"], 1e-3, 1e-5)

    # a real 3 x 3 block that is not possible: the published numbers are rounded
    t = pd.read_csv(PANTHEON / "Pantheon+SH0ES.dat", sep=r"\s+", dtype={"CID": str})
    bad = None
    for row in t.itertuples():
        s = salt_row(row)
        if np.linalg.eigvalsh(own3(s))[0] < -1e-10 * np.trace(own3(s)):
            v = np.array([1, ALPHA, -BETA])
            if v @ own3(s) @ v < 0 or bad is None:
                bad = s
                if v @ own3(s) @ v < 0:
                    break
    B = own3(bad)
    w3, V3 = np.linalg.eigh(B)
    floor = 1e-12 * np.trace(B)
    fixed = sum(max(w3[k], floor) * np.outer(V3[:, k], V3[:, k]) for k in range(3))
    tool, idx = repair_blocks(B[None])
    same("repaired 3 x 3 block", fixed, tool[0], 1e-6, 1e-12)
    assert len(idx) == 1
    v = np.array([1, ALPHA, -BETA])

    # an impossible 3 x 3 matrix of distances: 1 agrees with 2, 2 with 3, but 1 opposes 3
    X = 0.01 * np.array([[1.0, 0.8, -0.6], [0.8, 1.0, 0.8], [-0.6, 0.8, 1.0]])
    wx, Vx = np.linalg.eigh(X)
    fx = sum(max(wx[k], 1e-12 * wx[-1]) * np.outer(Vx[:, k], Vx[:, k]) for k in range(3))
    tx, info = nearest_psd(X)
    same("repaired matrix", fx, tx, 1e-6, 1e-12)
    return dict(
        L=L, eig=w, det=rep.log_det, d=d, shift=shift, r=r, y=y, chi2=float(y @ y), corr=C / np.sqrt(np.outer(*[np.diag(C)] * 2)),
        bad=bad, B=B, w3=w3, V3=V3, fixed=fixed, var_before=float(v @ B @ v), var_after=float(v @ fixed @ v),
        X=X, wx=wx, Vx=Vx, fx=fx, change=info["relative_change"], cond=rep.condition_number,
    )  # fmt: skip


# ---------------------------------------------------------------------- other tables
def pantheon_rows(names) -> pd.DataFrame:
    t = pd.read_csv(PANTHEON / "Pantheon+SH0ES.dat", sep=r"\s+", dtype={"CID": str})
    return pd.concat([t[t.CID == n] for n in names], ignore_index=True)


def twice() -> dict:
    """2005hc was observed by two surveys: the cell between the two measurements."""
    raw = pantheon_rows(["2005hc"])
    res = sn_run([raw], fit_cosmo=False)
    p, q = (salt_row(r) for r in raw.itertuples())
    lens = np.sqrt(p["lens"] * q["lens"])
    vel = [np.sqrt(min(s["vel"], s["red"])) for s in (p, q)]
    terms = dict(int=0.01, lens=lens, vel=vel[0] * vel[1], **shared(p, q))
    same("two measurements of one supernova", sum(terms.values()), res.covariance.cov[0, 1], 1e-6)
    for i, s in enumerate((p, q)):
        same("two measurements: diagonal", s["stat"] + sum(shared(s, s).values()), res.covariance.cov[i, i], 1e-6)
    # two distances whose quoted errors are smaller than the part assumed to be shared
    t = pd.DataFrame(dict(name=["X1", "X1"], z=[0.03, 0.03], mu=[35.7, 35.8], mu_err=[0.12, 0.09]))
    out = sn_run([t], {"systematics": []}, fit_cosmo=False).covariance.cov
    parts = np.array([0.1, 0.055 * 0.03, slope(0.03) * 1.03 * 250 / CK])
    have = float(parts @ parts)
    f = [min(1.0, np.sqrt(0.9 * e**2 / have)) for e in t.mu_err]
    same("limit of the shared part", f[0] * f[1] * have, out[0, 1], 1e-6)
    return dict(p=p, q=q, terms=terms, C=res.covariance.cov, vel=vel, parts=parts, have=have, f=f, limited=out[0, 1])


def distances() -> dict:
    """Level C: the demo file without column names; and one total matrix supplied with the distances."""
    raw = [ln.split() for ln in (DEMO / "C_distances_no_header.txt").read_text().splitlines() if ln.strip()]
    rows = [dict(name=r[0], z=float(r[1]), mu=float(r[2]), err=float(r[3])) for r in raw]
    res = sn_run([DEMO / "C_distances_no_header.txt"], fit_cosmo=False)
    a, b = rows[1], rows[3]
    for r in (a, b):
        r["slope"] = slope(r["z"])
    own = a["err"] ** 2 + 0.01**2 + (a["slope"] * 4e-5) ** 2
    pair = 0.01**2 + a["slope"] * b["slope"] * 4e-5**2
    same("distances without a header: diagonal cell", own, res.covariance.cov[1, 1], 1e-6)
    same("distances without a header: pair", pair, res.covariance.cov[1, 3], 1e-6)
    t = pd.DataFrame(rows[:3]).rename(columns={"err": "mu_err"})
    given = np.array([[0.0400, 0.0012, 0.0010], [0.0012, 0.0250, 0.0011], [0.0010, 0.0011, 0.0380]])
    out = sn_run([t, given], fit_cosmo=False).covariance.cov
    same("supplied total matrix", given, out, 1e-9)
    add = sn_run([t, given], supplied_matrix="systematic", fit_cosmo=False).covariance.cov
    r0, r1 = rows[0], rows[1]
    pair0 = 0.01**2 + slope(r0["z"]) * slope(r1["z"]) * 4e-5**2
    same("supplied matrix added", pair0 + given[0, 1], add[0, 1], 1e-6)
    return dict(first=raw[:4], a=a, b=b, own=own, pair=pair, given=given, n=len(rows), pair0=pair0, added=add[0, 1])


def mixed(F4: dict) -> dict:
    """SALT parameters and distances in one run: the parameters become distances and keep all their errors."""
    dist = pd.DataFrame(dict(name=["D1", "D2"], z=[0.05, 0.3], mu=[36.8, 40.9], mu_err=[0.15, 0.12]))
    cov = sn_run([F4["raw"], dist], fit_cosmo=False).covariance
    s = F4["S"][2]
    i = cov.names.index(s["name"])
    same("mixed tables: distance", s["mu"], cov.table["mu"][i], 1e-9)
    same("mixed tables: own error", s["stat"], cov.table["mu_err"][i] ** 2, 1e-6)
    same("mixed tables: cell", F4["C"][2, 2], cov.cov[i, i], 1e-6)
    j = cov.names.index("D2")
    pair = s["shift"]["zshift"] * slope(0.3) * 4e-5
    same("mixed tables: pair", pair, cov.cov[i, j], 1e-6)
    return dict(s=s, pair=pair, dist=dist, n=cov.n)


def helio(F4: dict) -> dict:
    """Heliocentric to CMB redshift for a real supernova, with the published value as a check."""
    from sncov.cosmo import helio_to_cmb

    r = F4["raw"].iloc[0]
    v, ra0, dec0 = 369.82, 167.942, -6.944
    a, d, a0, d0 = np.radians([r.RA, r.DEC, ra0, dec0])
    cos = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    z = (1 + r.zHEL) * (1 + v * cos / CK) - 1
    same("redshift against the microwave background", z, float(helio_to_cmb(r.zHEL, r.RA, r.DEC)), 1e-9)
    return dict(name=r.CID, ra=r.RA, dec=r.DEC, zhel=r.zHEL, cos=cos, z=z, published=r.zCMB, slope=slope(z))


def scatter() -> dict:
    """The intrinsic scatter of one survey: the value for which chi-square equals the degrees of freedom."""
    names = ["2561", "16259", "1371", "5549", "12860", "19953"]
    raw = pantheon_rows(names)
    raw = raw[raw.IDSURVEY == 1].reset_index(drop=True)
    res = sn_run([raw], {"standardization": {"sigma_int": "fit"}}, fit_cosmo=False)
    S = [salt_row(r) for r in raw.itertuples()]
    n = len(S)
    K = np.array([[sum(shared(p, q).values()) for q in S] for p in S])
    fixed = np.array([s["stat"] - s["int"] for s in S]) + np.diag(K)  # diagonal without the scatter
    d = np.array([s["mu"] - mu_model(s["z"], s["zhel"]) for s in S])

    def residuals(s):
        C = K - np.diag(np.diag(K)) + np.diag(fixed + s * s)
        w = np.linalg.solve(C, np.ones(n))
        return d - w @ d / w.sum()

    total = lambda s: float(np.sum(residuals(s) ** 2 / (fixed + s * s)))
    best = brentq(lambda s: total(s) - (n - 1), 0.0, 0.3)
    tool = res.scatter_fit.values["1"]
    same("fitted scatter", best, tool, 0.0, 1.5e-3)
    trial = [(s, total(s)) for s in (0.0, 0.05, 0.10, 0.15, 0.20)]
    return dict(S=S, r=residuals(best), fixed=fixed, best=best, tool=tool, trial=trial, n=n, total=total(best))


def merging(F4: dict) -> dict:
    """New supernovae joined to a published sample: three supernovae and their published cells."""
    names = ["2005iq", "19775", "05D3mq"]
    t = pd.read_csv(PANTHEON / "Pantheon+SH0ES.dat", sep=r"\s+", dtype={"CID": str})
    idx = [int(np.flatnonzero(t.CID == n)[0]) for n in names]
    full = np.fromfile(PANTHEON / "Pantheon+SH0ES_STAT+SYS.cov", sep=" ")
    n = int(full[0])
    full = full[1:].reshape(n, n)
    base, cov = t.iloc[idx].reset_index(drop=True), full[np.ix_(idx, idx)]
    with tempfile.TemporaryDirectory() as tmp:
        base.to_csv(Path(tmp) / "base.csv", index=False)
        np.save(Path(tmp) / "base.npy", cov)
        out = sn_run([F4["raw"]], base=[str(Path(tmp) / "base.csv"), str(Path(tmp) / "base.npy")], fit_cosmo=False)
    got = out.merged.cov
    B = [salt_row(r) for r in base.itertuples()]
    X = np.array([[sum(shared(p, q).values()) for q in F4["S"]] for p in B])
    same("merge: cross block", X, got[:3, 3:], 1e-6)
    same("merge: published block", cov, got[:3, :3], 1e-9)
    same("merge: new block", F4["C"], got[3:, 3:], 1e-6)
    return dict(B=B, base_cov=cov, X=X, terms=shared(B[1], F4["S"][2]), names=names, got=got)


# ---------------------------------------------------------------------- raw light curves, SALT
def flux_integral(source, x0, x1, c, z, phase, wave_T, T, zp, step=5.0):
    """Model brightness of one observation: the sum over the wavelengths of one filter, 5 Angstrom at a time."""
    import sncosmo

    lo, hi = wave_T.min(), wave_T.max()
    n = int(np.ceil((hi - lo) / step))
    dw = (hi - lo) / n
    w = lo + (np.arange(n) + 0.5) * dw
    trans = np.interp(w, wave_T, T)
    rest = w / (1 + z)
    m0 = source._model["M0"](phase, rest).ravel()
    m1 = source._model["M1"](phase, rest).ravel()
    red = 10 ** (-0.4 * c * source.colorlaw(rest))
    spectrum = x0 * (m0 + x1 * m1) * red / (1 + z)
    photons = spectrum * trans * w * dw / sncosmo.constants.HC_ERG_AA
    # an object of magnitude 0 in the AB system: 3631 Jy at every wavelength
    ab = 3631e-23 * 2.99792458e18 / w**2
    zero = np.sum(ab * trans * w * dw / sncosmo.constants.HC_ERG_AA)
    return dict(w=w, T=trans, rest=rest, m0=m0, m1=m1, red=red, photons=photons, zero=zero,
                flux=photons.sum() / zero * 10 ** (0.4 * zp))  # fmt: skip


def light_curve(one="LC001", two="LC003") -> dict:
    """The survey of demo file E: one supernova from its measured points to its cells."""
    import sncosmo

    path = DEMO / "E_survey_lightcurves.csv"
    res = sn_run([path])
    fits, t, ab = res.lc_fits.set_index("name"), res.covariance.table.set_index("name"), res.ab_fit
    alpha, beta = res.alpha_beta["alpha"], res.alpha_beta["beta"]
    names, C, E = list(t.index), res.covariance.cov, res.eta_cov.blocks
    i, j = names.index(one), names.index(two)
    r, q = fits.loc[one], fits.loc[two]
    lc = pd.read_csv(path)
    lc = lc[lc.name == one].sort_values(["filter", "mjd"]).reset_index(drop=True)
    F = dict(one=one, two=two, r=r, q=q, n=len(t), names=names, alpha=alpha, beta=beta, ab=ab, res=res, i=i, j=j)

    # ---- the model, one point in full
    model = sncosmo.Model("salt3")
    sn = 10 ** (0.4 * 0.27)  # magnitude scale of SNANA
    best = np.array([r.t0, r.x0 / sn, r.x1, r.c])

    def fluxes(p):
        model.set(z=r.z, t0=p[0], x0=p[1], x1=p[2], c=p[3])
        return model.bandflux(lc["filter"].to_numpy(), lc.mjd.to_numpy(), zp=27.5, zpsys="ab")

    m = fluxes(best)
    k = int(np.flatnonzero(lc["filter"] == "sdssg")[4])
    band = sncosmo.get_bandpass("sdssg")
    grid = np.linspace(band.minwave(), band.maxwave(), 2001)
    phase = (lc.mjd[k] - r.t0) / (1 + r.z)
    one_pt = flux_integral(model.source, best[1], best[2], best[3], r.z, phase, grid, band(grid), 27.5)
    same("model brightness of one point", one_pt["flux"], m[k], 2e-4)
    F["point"] = {
        **one_pt,
        "k": k,
        "phase": phase,
        "mjd": lc.mjd[k],
        "seen": lc.flux[k],
        "err": lc.fluxerr[k],
        "model": m[k],
    }
    F["fit_x0"], F["scale"] = best[1], sn  # x0 before it is put on the magnitude scale of the published tables
    s_ = len(one_pt["w"]) // 2
    step = {key: float(one_pt[key][s_]) for key in ("w", "rest", "T", "m0", "m1", "red", "photons")}
    step["dw"] = float(one_pt["w"][1] - one_pt["w"][0])
    step["F"] = best[1] * (step["m0"] + r.x1 * step["m1"]) * step["red"] / (1 + r.z)
    step["hc"] = sncosmo.constants.HC_ERG_AA
    same(
        "photons in one wavelength step",
        step["F"] * step["T"] * step["w"] * step["dw"] / step["hc"],
        step["photons"],
        1e-12,
    )
    F["step"] = step

    # ---- chi-square of all points, with the errors of the model itself
    fluxes(best)
    _, Cm = model.bandfluxcov(lc["filter"].to_numpy(), lc.mjd.to_numpy(), zp=27.5, zpsys="ab")
    W = np.linalg.inv(np.diag(lc.fluxerr.to_numpy() ** 2) + Cm)
    d = lc.flux.to_numpy() - m
    chi2 = lambda p: float((lc.flux.to_numpy() - fluxes(p)) @ W @ (lc.flux.to_numpy() - fluxes(p)))
    F["chi2"] = chi2(best)
    same("chi-square of the light curve", F["chi2"], r.chi2, 1e-3)
    F["points"] = lc.assign(
        model=m, model_err=np.sqrt(np.diag(Cm)), total=np.sqrt(lc.fluxerr**2 + np.diag(Cm)), part=d * (W @ d)
    )
    F["same_band"] = Cm[k, k + 1] / (m[k] * m[k + 1])
    F["pair_of_points"] = dict(m=(m[k], m[k + 1]), cov=Cm[k, k + 1], days=(lc.mjd[k], lc.mjd[k + 1]))
    F["model_obj"] = (model, best)

    # ---- the valley of chi-square: second derivatives, then the covariance of the four numbers
    err = np.array([r.t0_err, r.x0_err / sn, r.x1_err, r.c_err])
    h = 0.5 * err
    H = np.zeros((4, 4))
    for a in range(4):
        for b in range(a, 4):
            ea, eb = np.eye(4)[a] * h, np.eye(4)[b] * h
            H[a, b] = H[b, a] = (
                chi2(best + ea + eb) - chi2(best + ea - eb) - chi2(best - ea + eb) + chi2(best - ea - eb)
            ) / (4 * h[a] * h[b])
    P = 2 * np.linalg.inv(H)
    scale = np.array([1, sn, 1, 1])
    P = P * np.outer(scale, scale)
    F["H"], F["P"] = H / np.outer(scale, scale), P
    tool = np.array(
        [[r.x0_err**2, r.cov_x0_x1, r.cov_x0_c], [r.cov_x0_x1, r.x1_err**2, r.cov_x1_c], [r.cov_x0_c, r.cov_x1_c, r.c_err**2]]
    )  # fmt: skip
    size = np.sqrt(np.outer(np.diag(tool), np.diag(tool)))
    F["fit_error_agreement"] = float(np.max(np.abs(P[1:, 1:] - tool) / size))
    if F["fit_error_agreement"] > 0.02:
        raise SystemExit(f"errors of the light-curve fit differ by {F['fit_error_agreement']:.3f}")
    F["scan"] = {
        nm: [(best[a] + s * err[a], chi2(best + np.eye(4)[a] * s * err[a])) for s in (-2, -1, 0, 1, 2)]
        for nm, a in (("x1", 2), ("c", 3))
    }
    fluxes(best)

    # ---- x0 to m_B
    kk = -2.5 / (LN10 * r.x0)
    F["k"], F["mb"], F["smb"] = kk, -2.5 * np.log10(r.x0) + 10.635, abs(kk) * r.x0_err
    F["cmx"], F["cmc"] = kk * r.cov_x0_x1, kk * r.cov_x0_c
    for what, hand, got in (
        ("m_B", F["mb"], r.mb),
        ("error of m_B", F["smb"], r.mb_err),
        ("covariance of m_B and x1", F["cmx"], r.cov_mb_x1),
        ("covariance of m_B and c", F["cmc"], r.cov_mb_c),
    ):
        same(what, hand, got, 1e-9)

    # ---- Matrix 1: the 6 x 6 part of two supernovae
    def rest(s):
        g = slope(s.z)
        return dict(
            slope=g, int=0.1**2, lens=(0.055 * s.z) ** 2, vel=(g * (1 + s.z) * 250 / CK) ** 2, cal=0.01**2, zs=(g * 4e-5) ** 2
        )  # fmt: skip

    o, o2 = rest(r), rest(q)
    F["o"], F["o2"] = o, o2
    parts = lambda x: sum(x[k] for k in ("int", "lens", "vel", "cal", "zs"))
    F["rest"], F["rest2"] = parts(o), parts(o2)
    off = F["off"] = 0.01**2 + o["slope"] * o2["slope"] * 4e-5**2
    six = np.zeros((6, 6))
    for a, (s, add) in enumerate(((r, F["rest"]), (q, F["rest2"]))):
        f = -2.5 / (LN10 * s.x0)
        six[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] = [
            [(f * s.x0_err) ** 2 + add, f * s.cov_x0_x1, f * s.cov_x0_c],
            [f * s.cov_x0_x1, s.x1_err**2, s.cov_x1_c],
            [f * s.cov_x0_c, s.cov_x1_c, s.c_err**2],
        ]
    six[0, 3] = six[3, 0] = off
    order = (("v0", "v0a", "v0b"), ("v0a", "va", "vab"), ("v0b", "vab", "vb"))
    from_tool = np.zeros((6, 6))
    for a, ia in enumerate((i, j)):
        for b, ib in enumerate((i, j)):
            for u in range(3):
                for v in range(3):
                    from_tool[3 * a + u, 3 * b + v] = E[order[u][v]][ia, ib]
    same("Matrix 1: 36 cells", six, from_tool, 1e-5, 1e-12)
    F["six"] = six

    # ---- alpha and beta: chi-square for trial values, own minimum, own errors
    T = res.eta_cov.table
    z, zhel = T.z.to_numpy(float), T.zhel.to_numpy(float)
    y = [T[k].to_numpy(float) for k in ("mb", "x1", "c")]
    free_om = z.max() >= 0.3
    zz = np.linspace(0, z.max() * 1.001, 20001)

    def model_mu(om):
        inv = 1 / np.sqrt(om * (1 + zz) ** 3 + 1 - om)
        dc = np.concatenate([[0], np.cumsum((inv[1:] + inv[:-1]) / 2 * np.diff(zz))])
        return 5 * np.log10((1 + zhel) * CK / H0 * np.interp(z, zz, dc)) + 25

    def matrix(a, b):
        return E["v0"] + a * a * E["va"] + b * b * E["vb"] + 2 * a * E["v0a"] - 2 * b * E["v0b"] - 2 * a * b * E["vab"]

    def chi2ab(a, b, om, m=None):
        D = y[0] - M0 + a * y[1] - b * y[2] - model_mu(om)
        Ci = np.linalg.inv(matrix(a, b))
        if m is None:
            m = np.sum(Ci @ D) / np.sum(Ci)
        return float((D - m) @ Ci @ (D - m)), m

    f = lambda p: chi2ab(p[0], p[1], p[2] if free_om else OM)[0]
    start = [ALPHA, BETA] + ([OM] if free_om else [])
    got = minimize(f, start, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-7, maxiter=4000))
    same("fitted alpha", got.x[0], alpha, 0, 2e-4)
    same("fitted beta", got.x[1], beta, 0, 3e-3)
    F["om"], F["free_om"], F["chi2ab"] = (got.x[2] if free_om else OM), free_om, got.fun
    same("chi-square of alpha, beta", got.fun, ab.chi2, 1e-5)
    F["scan_ab"] = [[chi2ab(a, b, F["om"])[0] for b in (beta - 0.3, beta, beta + 0.3)] for a in (alpha - 0.02, alpha, alpha + 0.02)]  # fmt: skip
    F["m_shift"] = chi2ab(alpha, beta, F["om"])[1]
    full = lambda p: chi2ab(p[0], p[1], p[2] if free_om else OM, p[-1])[0]
    x = np.r_[got.x, chi2ab(*got.x[:2], F["om"])[1]]
    st = np.array([5e-4, 5e-3] + ([2e-3] if free_om else []) + [2e-3])
    nn = len(x)
    G = np.zeros((nn, nn))
    for a in range(nn):
        for b in range(a, nn):
            ea, eb = np.eye(nn)[a] * st, np.eye(nn)[b] * st
            G[a, b] = G[b, a] = (full(x + ea + eb) - full(x + ea - eb) - full(x - ea + eb) + full(x - ea - eb)) / (4 * st[a] * st[b])  # fmt: skip
    Pab = 2 * np.linalg.inv(G)
    F["G"], F["Pab"] = G, Pab
    same("error of alpha", np.sqrt(Pab[0, 0]), ab.errors["alpha"], 0.01)
    same("error of beta", np.sqrt(Pab[1, 1]), ab.errors["beta"], 0.01)

    # ---- the distance and the cells of Matrix 2
    F["mu"] = F["mb"] - M0 + alpha * r.x1 - beta * r.c
    same("distance", F["mu"], t.mu[one], 1e-9)
    F["lc"] = [
        F["smb"] ** 2,
        alpha**2 * r.x1_err**2,
        beta**2 * r.c_err**2,
        2 * alpha * F["cmx"],
        -2 * beta * F["cmc"],
        -2 * alpha * beta * r.cov_x1_c,
    ]
    F["own"] = sum(F["lc"]) + F["rest"]
    same("diagonal cell from the light curve", F["own"], C[i, i], 1e-5)
    same("cell between two supernovae", off, C[i, j], 1e-5)
    v = np.array([1, alpha, -beta])
    F["nine"] = np.outer(v, v) * six[:3, :3]
    same("the same cell from nine products", F["nine"].sum(), C[i, i], 1e-5)
    F["other_own"], F["C"] = C[j, j], C
    return F


def own_filters() -> dict:
    """A new telescope: one brightness value with the telescope's own filter curve, and what a wrong curve does."""
    import sncosmo

    from sncov.config import Config
    from sncov.filters import load_filter_file, registered_name

    data, curves = DEMO / "F_new_telescope_lightcurves.csv", DEMO / "F_filter_curves.csv"
    own = Config()
    own.lightcurve.filters = load_filter_file(curves)
    good, wrong = sn_run([data], own), sn_run([data])
    a, b = good.lc_fits.set_index("name"), wrong.lc_fits.set_index("name")
    name = a.index[0]
    r = a.loc[name]
    lc = pd.read_csv(data)
    lc = lc[(lc.name == name) & (lc["filter"] == "g")].reset_index(drop=True)
    k = int(lc.flux.argmax())
    t = pd.read_csv(curves)
    t = t[t["filter"] == "g"].iloc[:, 1:].to_numpy(float)
    model = sncosmo.Model("salt3")
    sn = 10 ** (0.4 * 0.27)
    model.set(z=r.z, t0=r.t0, x0=r.x0 / sn, x1=r.x1, c=r.c)
    phase = (lc.mjd[k] - r.t0) / (1 + r.z)
    pt = flux_integral(model.source, r.x0 / sn, r.x1, r.c, r.z, phase, t[:, 0] * 10, t[:, 1], 27.5)
    tool = model.bandflux(registered_name("g", own.lightcurve.filters["g"]), lc.mjd[k], zp=27.5, zpsys="ab")
    same("model brightness through an own filter", pt["flux"], tool, 2e-4)
    cells = [x.covariance.cov[0, 0] for x in (good, wrong)]
    mus = [x.covariance.table["mu"][0] for x in (good, wrong)]
    return dict(name=name, r=r, w=b.loc[name], curve=t, k=k, obs=lc.iloc[k], point=pt, cells=cells, mus=mus, n=len(a))


# ---------------------------------------------------------------------- raw light curves, the direct method
def direct(one="LC001", two="LC002") -> dict:
    """MLCS2k2: the distance itself is fitted.  The sum over the grid is repeated here with sncosmo's own fluxes."""
    from sncov.config import Config
    from sncov.direct import make_model

    cfg = Config()
    cfg.lightcurve.method = "direct"
    path = DEMO / "A_raw_lightcurves.csv"
    res = sn_run([path], cfg)
    fits, t, C = res.lc_fits.set_index("name"), res.covariance.table.set_index("name"), res.covariance.cov
    r, q = fits.loc[one], fits.loc[two]
    lc = pd.read_csv(path)
    lc = lc[lc.name == one].sort_values(["filter", "mjd"]).reset_index(drop=True)
    m = make_model(cfg.lightcurve)
    phase = (lc.mjd - r.t0) / (1 + r.z)  # days from the peak, as seen at the supernova
    lc = lc[(phase >= max(-15, m.source.minphase())) & (phase <= 45)].reset_index(drop=True)
    if len(lc) != r.npts:
        raise SystemExit(f"direct method: {len(lc)} points in the window, sncov used {r.npts}")
    bands, time, f = lc["filter"].to_numpy(), lc.mjd.to_numpy(), lc.flux.to_numpy()

    def unit_flux(t0, delta, av):
        """Model brightness of every point for a distance modulus of zero."""
        m.set(z=r.z, t0=t0, amplitude=1.0, delta=delta, hostebv=av / 1.9, mwebv=0.0)
        return m.bandflux(bands, time, zp=27.5, zpsys="ab")

    # errors: the measurement, and 5 % (10 % far from the peak or outside 4000 to 7000 Angstrom) for the model
    import sncosmo

    ph = (time - r.t0) / (1 + r.z)
    mid = np.array([sncosmo.get_bandpass(b).wave_eff for b in bands]) / (1 + r.z)
    size = np.where((ph >= -7) & (ph <= 30) & (mid >= 4000) & (mid <= 7000), 0.05, 0.10)
    at_best = unit_flux(r.t0, r.mlcs_delta, r.mlcs_av) * 10 ** (-0.4 * r.mu)
    s = np.hypot(lc.fluxerr.to_numpy(), 0.4 * LN10 * size * at_best)

    # one point of the grid in full
    def amplitude(u):
        Suu, Suf = np.sum(u * u / s**2), np.sum(u * f / s**2)
        A = Suf / Suu
        chi2 = np.sum((f / s) ** 2) - Suf**2 / Suu
        return A, -2.5 * np.log10(A), 2.5 / LN10 / (A * np.sqrt(Suu)), chi2, Suu, Suf

    node = (round(r.t0, 2), round(r.mlcs_delta, 2), round(r.mlcs_av, 2))
    u = unit_flux(*node)
    A, mu, smu, chi2, Suu, Suf = amplitude(u)
    F = dict(one=one, two=two, r=r, q=q, n=len(t), node=node, A=A, mu=mu, smu=smu, chi2=chi2, Suu=Suu, Suf=Suf)
    F["points"] = lc.assign(s=s, u=u, uf=u * f / s**2, uu=u * u / s**2, size=size, best=at_best)
    F["direct_chi2"] = float(np.sum(((f - A * u) / s) ** 2))

    # the whole grid
    hi_av = min(4.0, r.mlcs_av + 4.5 * r.mlcs_av_err)
    axes = (
        r.t0 + np.linspace(-4.2, 4.2, 9) * r.t0_err,
        r.mlcs_delta + np.linspace(-4.2, 4.2, 19) * r.mlcs_delta_err,
        np.linspace(max(0.0, r.mlcs_av - 4.5 * r.mlcs_av_err), hi_av, 25),
    )
    rows = []
    for t0 in axes[0]:
        for dl in axes[1]:
            for av in axes[2]:
                a, mu_, sm, c2, *_ = amplitude(unit_flux(t0, dl, av))
                end = (0.5 if dl in (axes[1][0], axes[1][-1]) else 1) * (0.5 if av in (axes[2][0], axes[2][-1]) else 1)
                rows.append((t0, dl, av, mu_, sm, c2, end))
    G = np.array(rows)
    lnw = -G[:, 5] / 2 + np.log(G[:, 4]) - G[:, 2] / 0.33
    w = np.exp(lnw - lnw.max()) * G[:, 6]
    w /= w.sum()
    X = G[:, [3, 1, 2]]
    mean = w @ X
    P = ((X - mean) * w[:, None]).T @ (X - mean)
    F["spread"], F["inside"] = P[0, 0], float(w @ G[:, 4] ** 2)
    P[0, 0] += F["inside"]
    tool = np.array([[r.mu_err**2, r.cov_mu_delta, r.cov_mu_av], [r.cov_mu_delta, r.mlcs_delta_err**2, r.cov_delta_av], [r.cov_mu_av, r.cov_delta_av, r.mlcs_av_err**2]])  # fmt: skip
    F.update(mean=mean, P=P, tool=tool, grid=len(G), axes=axes)
    same("direct method: distance", mean[0], r.mu, 0, 0.05 * r.mu_err)
    same("direct method: error", np.sqrt(P[0, 0]), r.mu_err, 0.03)
    k = np.argsort(-w)
    pick = [k[0], *[int(np.argmin(np.abs(G[:, 0] - r.t0) * 10 + np.abs(G[:, 1] - r.mlcs_delta - a) + np.abs(G[:, 2] - b))) for a, b in ((0, 0.0), (0.05, 0.1), (-0.05, 0.2), (0.0, 0.3))]]  # fmt: skip
    F["sample"] = [(*G[i, :6], w[i]) for i in dict.fromkeys(pick)]
    # sums over t0 and A_V: how probable each shape is
    F["by_delta"] = [(d_, float(w[np.isclose(G[:, 1], d_)].sum())) for d_ in axes[1]]
    F["by_av"] = [(a_, float(w[np.isclose(G[:, 2], a_)].sum())) for a_ in axes[2]]

    # Matrix 2 from the direct distances
    names = list(t.index)
    i, j = names.index(one), names.index(two)

    def rest(x):
        g = slope(x.z)
        return dict(slope=g, fit=x.mu_err**2, int=0.01, lens=(0.055 * x.z) ** 2, vel=(g * (1 + x.z) * 250 / CK) ** 2, cal=1e-4, zs=(g * 4e-5) ** 2)  # fmt: skip

    o, o2 = rest(r), rest(q)
    F["o"], F["o2"] = o, o2
    F["own"] = sum(v for k_, v in o.items() if k_ != "slope")
    F["pair"] = 1e-4 + o["slope"] * o2["slope"] * 4e-5**2
    same("direct method: diagonal cell", F["own"], C[i, i], 1e-5)
    same("direct method: pair", F["pair"], C[i, j], 1e-5)
    F["other_own"] = C[j, j]
    return F


def in_the_files(F4: dict) -> dict:
    """Where one cell is found in the exported files."""
    from sncov.readers import load

    res = F4["res"]
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        res.export(tmp, formats=("cov", "npz", "fits", "csv"), report=False, figures=False)
        lines = (Path(tmp) / "covariance_total.cov").read_text().splitlines()
        with np.load(Path(tmp) / "covariance.npz") as z:
            npz = z["cov_total"][2, 2]
        csv = (Path(tmp) / "covariance_total.csv").read_text().splitlines()
        back = load(Path(tmp) / "covariance_total.cov")[0].matrix[2, 2]
        files = sorted(p.name for p in Path(tmp).iterdir())
    line = 1 + 2 * 4 + 2 + 1
    same("cell in the .cov file", F4["C"][2, 2], float(lines[line - 1]), 1e-6)
    same("cell in the .npz file", F4["C"][2, 2], npz, 1e-6)
    same("cell read back", F4["C"][2, 2], back, 1e-6)
    return dict(line=line, text=lines[line - 1], first=lines[0], csv=csv[:4], files=files)


def collect(show=lambda text: None) -> dict:
    CHECKS.clear()
    out = {}
    show("tables")
    f4 = out["four"] = four()
    out["checks"] = checks_of_the_matrix(f4)
    out["twice"], out["dist"], out["mixed"], out["helio"] = twice(), distances(), mixed(f4), helio(f4)
    out["scatter"], out["merge"], out["files"] = scatter(), merging(f4), in_the_files(f4)
    show("light curves with SALT")
    out["salt"] = light_curve()
    show("own filters")
    out["filters"] = own_filters()
    show("the direct method")
    out["direct"] = direct()
    out["compared"] = copy.copy(CHECKS)
    return out


if __name__ == "__main__":
    got = collect(print)
    print(f"{len(got['compared'])} numbers worked out by hand agree with sncov")
    print(json.dumps(sorted({c[0] for c in got["compared"]}), indent=1))
