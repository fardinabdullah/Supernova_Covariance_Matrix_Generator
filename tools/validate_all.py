"""Check every feature of sncov against an answer obtained independently.

    python tools/validate_all.py            (10 to 25 minutes; sections run in 3 processes)
    python tools/validate_all.py --quick    (skips the real light curves)

Writes validation/validation_report.html and validation/results.csv.
Expected values come from NumPy/SciPy/Astropy formulas written in this file, from
simulations with a known truth, or from published results; not from sncov itself.
Checks that need the downloaded datasets are marked SKIPPED when those are missing.
"""

import base64
import copy
import hashlib
import html
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sncov_test_datasets_20261202"
DEMO = ROOT / "demo"
OUT = ROOT / "validation"
C_KMS = 299792.458
A, B, M0 = 0.148, 3.112, -19.253
RESULTS, FIGS = [], {}
QUICK = "--quick" in sys.argv
PARTS = ("1 13", "2 3 4 5 6 7 8 9 11 12 14", "10")  # sections that run at the same time
ONLY = next((a.split("=")[1].split() for a in sys.argv if a.startswith("--sections=")), None)


class Skip(Exception):
    pass


def check(section, name, how):
    """Decorator: run the function now; it returns (passed, evidence text)."""

    def deco(fn):
        if ONLY and section.split(".")[0] not in ONLY:
            return fn
        t0 = time.perf_counter()
        for first_time in (True, False):
            try:
                ok, text = fn()
                status = "PASS" if ok else "FAIL"
            except Skip as e:
                status, text = "SKIPPED", str(e)
            except Exception as e:
                if first_time and getattr(e, "winerror", None) == 1450:
                    # Windows had no resources left because other programs fill the computer: wait, then once more
                    print(f"[REPEAT ] {name}: {e}", flush=True)
                    time.sleep(30)
                    continue
                status, text = "FAIL", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            break
        RESULTS.append(
            dict(
                section=section,
                check=name,
                compared_with=how,
                result=status,
                evidence=text,
                seconds=round(time.perf_counter() - t0, 1),
            )
        )
        print(f"[{status:7s}] {name}: {text}", flush=True)
        return fn

    return deco


def need(*paths):
    for p in paths:
        if not Path(p).exists():
            raise Skip(f"dataset not on this computer: {Path(p).name}")


# ------------------------------------------------------------------ independent maths
def mu_astropy(z, om, zhel=None, w=-1.0):
    from astropy.cosmology import FlatLambdaCDM, FlatwCDM

    cosmo = FlatLambdaCDM(70, om) if w == -1.0 else FlatwCDM(70, om, w0=w)
    grid = np.linspace(min(z) * 0.95, max(z) * 1.05, 6000)
    dc = np.interp(z, grid, cosmo.comoving_distance(grid).value)
    return 5 * np.log10((1 + (z if zhel is None else zhel)) * dc) + 25


def dmudz(z):
    h = 1e-5
    from astropy.cosmology import FlatLambdaCDM

    c = FlatLambdaCDM(70, 0.3)
    return (c.distmod(z + h).value - c.distmod(z - h).value) / (2 * h)


def fit_om(z, mu, C, zhel=None):
    """Best Om, its error and chi2 (flat LCDM, free offset), without using sncov."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize_scalar

    L, o = cho_factor(C), np.ones(len(z))
    Co = cho_solve(L, o)

    def chi(om):
        r = mu - mu_astropy(z, om, zhel)
        return r @ cho_solve(L, r) - (Co @ r) ** 2 / (o @ Co)

    b = minimize_scalar(chi, bounds=(0.02, 0.95), method="bounded", options={"xatol": 1e-5})
    h = 0.01
    s = np.sqrt(2 / ((chi(b.x + h) - 2 * b.fun + chi(b.x - h)) / h**2))
    return b.x, s, b.fun / (len(z) - 2)


def close(a, b, tol=1e-9):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) <= tol


def maxdiff(a, b):
    return f"largest difference {np.max(np.abs(np.asarray(a) - np.asarray(b))):.1e}"


def main():
    warnings.filterwarnings("ignore")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tools"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import sncov
    from sncov.config import Config

    def run_at_settings(files, cfg=None, **kw):
        """A run with alpha, beta exactly as configured: the formulas and published matrices need fixed values."""
        c = copy.deepcopy(cfg) if cfg is not None else Config()
        c.fit.enabled = False
        return sncov.run(files, c, **kw)

    from sncov.readers import LoadedMatrix, load
    from sncov.simulate import simulate_distance_table, simulate_lightcurves, simulate_salt_sample

    tmp = Path(tempfile.mkdtemp(prefix="sncov_validation_"))
    OUT.mkdir(exist_ok=True)

    def png(name, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        plt.close(fig)
        FIGS[name] = base64.b64encode(buf.getvalue()).decode()

    # ================================================================== 1. main task
    S1 = "1. Main task: is the covariance matrix right, and usable for cosmology?"

    @check(S1, "Union3: every entry of the matrix", "the equation calculated separately in NumPy")
    def _():
        import verify_matrix as vm

        tool, hand = vm.tool_calculation(), vm.hand_calculation(vm.ALPHA, vm.BETA, vm.SIGMA_INT)
        return close(
            tool, hand, 1e-10
        ), f"{tool.shape[0]}x{tool.shape[0]} = {tool.size:,} entries, {maxdiff(tool, hand)} mag²"

    @check(S1, "JLA: every entry of the matrix", "JLA's published recipe and component files")
    def _():
        J, V = DATA / "B_salt_parameters/JLA", DATA / "covariance_components_JLA"
        need(J, V)
        r = run_at_settings(
            [str(J / "jla_lcparams.txt"), str(J / "jla_C_mu_systematic.npy")], Config.from_yaml(J / "jla_config.yaml")
        )
        t = pd.read_csv(J / "jla_lcparams.txt", sep=r"\s+")
        n = len(t)

        def m(k):
            return np.loadtxt(V / f"jla_{k}_covmatrix.dat").ravel()[1:].reshape(n, n)

        a, b = 0.141, 3.101
        P = m("v0") + a * a * m("va") + b * b * m("vb") + 2 * a * m("v0a") - 2 * b * m("v0b") - 2 * a * b * m("vab")
        P = P + np.diag(
            t.dmb**2
            + a * a * t.dx1**2
            + b * b * t.dcolor**2
            + 2 * a * t.cov_m_s
            - 2 * b * t.cov_m_c
            - 2 * a * b * t.cov_s_c
        )
        return close(
            r.covariance.cov, P, 1e-10
        ), f"{n}x{n}, {maxdiff(r.covariance.cov, P)} mag² (systematics are JLA's own files)"

    @check(
        S1,
        "JLA: α, β and Ωm fitted with the matrix",
        "Betoule+2014: α 0.141 ± 0.006, β 3.101 ± 0.075, Ωm 0.295 ± 0.034",
    )
    def _():
        J, V = DATA / "B_salt_parameters/JLA", DATA / "covariance_components_JLA"
        need(J, V)
        cfg = Config.from_yaml(J / "jla_config.yaml")
        cfg.systematics = [
            {
                "name": "jla_blocks",
                "type": "alpha_beta_blocks",
                "files": {k: str(V / f"jla_{k}_covmatrix.dat") for k in ("v0", "va", "vb", "v0a", "v0b", "vab")},
            }
        ]
        f = sncov.run([str(J / "jla_lcparams.txt")], cfg, fit_cosmo=False).ab_fit
        p, e = {**f.params, **f.nuisance}, {**f.errors, **f.nuisance_errors}
        ok = abs(p["alpha"] - 0.141) < 0.003 and abs(p["beta"] - 3.101) < 0.04 and abs(p["Om0"] - 0.295) < 0.01
        return ok, (
            f"α {p['alpha']:.4f} ± {e['alpha']:.4f}, β {p['beta']:.3f} ± {e['beta']:.3f}, "
            f"Ωm {p['Om0']:.3f} ± {e['Om0']:.3f}"
        )

    @check(
        S1,
        "α and β from raw light curves alone (blind test, level A)",
        "simulated with α 0.165, β 2.90: not the defaults of the tool",
    )
    def _():
        r = sncov.run([str(ROOT / "demo/E_survey_lightcurves.csv")], Config(), fit_cosmo=False)
        p, e = r.ab_fit.params, r.ab_fit.errors
        ok = abs(p["alpha"] - 0.165) < 2.5 * e["alpha"] and abs(p["beta"] - 2.9) < 2.5 * e["beta"]
        return ok and r.alpha_beta["source"] == "fitted" and r.covariance.validation.passed, (
            f"α {p['alpha']:.3f} ± {e['alpha']:.3f}, β {p['beta']:.2f} ± {e['beta']:.2f}; "
            f"{r.covariance.n} light curves, valid {r.covariance.n}x{r.covariance.n} matrix"
        )

    pp = {}

    @check(S1, "Pantheon+: full matrix", "the published STAT+SYS matrix")
    def _():
        P, D = DATA / "C_distances/PantheonPlus", DATA / "covariance_components_PantheonPlus"
        need(P, D / "pantheon_published_systematics.yaml")
        r = run_at_settings(
            [str(P / "Pantheon+SH0ES.dat")], Config.from_yaml(D / "pantheon_published_systematics.yaml")
        )
        raw = load(P / "Pantheon+SH0ES.dat", prefer="B")[0].df
        T = load(P / "Pantheon+SH0ES_STAT+SYS.cov")[0].matrix
        key = lambda t: [
            f"{n}|{s}|{z:.5f}" for n, s, z in zip(t["name"].astype(str), t["survey"].astype(str), t["z"], strict=True)
        ]
        row = {k: i for i, k in enumerate(key(raw))}
        ix = np.array([row[k] for k in key(r.covariance.table)])
        assert len(set(ix)) == len(ix)
        C, T = r.covariance.cov, T[np.ix_(ix, ix)]
        iu = np.triu_indices(len(C), 1)
        ratio = np.sqrt(np.diag(C) / np.diag(T))
        cc = np.corrcoef(C[iu], T[iu])[0, 1]
        pp.update(C=C, T=T, t=r.covariance.table)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
        ax[0].plot(np.sqrt(np.diag(T)), np.sqrt(np.diag(C)), ".", ms=3, color="#2a78d6")
        lim = [0.08, 0.5]
        ax[0].plot(lim, lim, "-", color="#52514e", lw=1)
        ax[0].set(
            xlim=lim,
            ylim=lim,
            xlabel="published error [mag]",
            ylabel="our error [mag]",
            title="Error sizes (diagonal), 1590 supernovae",
        )
        pick = np.random.default_rng(0).choice(len(iu[0]), 60000, replace=False)
        x, y = T[iu][pick], C[iu][pick]
        ax[1].plot(x * 1e3, y * 1e3, ".", ms=2, color="#2a78d6")
        l2 = [min(x.min(), y.min()) * 1e3, max(x.max(), y.max()) * 1e3]
        ax[1].plot(l2, l2, "-", color="#52514e", lw=1)
        ax[1].set(
            xlabel="published covariance [10⁻³ mag²]",
            ylabel="our covariance [10⁻³ mag²]",
            title="Links between supernovae (60,000 random pairs)",
        )
        png("Pantheon+: our matrix against the published matrix. On the line = identical.", fig)
        return abs(np.median(ratio) - 1) < 0.03 and cc > 0.98, (
            f"1590x1590: error sizes ours/published {np.median(ratio):.3f} (68%: {np.percentile(ratio, 16):.3f} to "
            f"{np.percentile(ratio, 84):.3f}); links correlation {cc:.4f} (COVSCALE/COVADD and systematics are Pantheon+'s own)"
        )

    @check(
        S1,
        "Pantheon+: same cosmology from our matrix as from the published one",
        "published matrix on the same distances, same separate fit",
    )
    def _():
        if not pp:
            raise Skip("needs the Pantheon+ comparison above")
        t = pp["t"]
        z, zh, mu = t.z.to_numpy(), t.zhel.to_numpy(), t.mu.to_numpy()
        a, b = fit_om(z, mu, pp["C"], zh), fit_om(z, mu, pp["T"], zh)
        return (
            abs(a[0] - b[0]) < 0.3 * b[1] and abs(a[1] / b[1] - 1) < 0.1,
            f"Ωm with our matrix {a[0]:.3f} ± {a[1]:.3f}; with the published matrix {b[0]:.3f} ± {b[1]:.3f}; paper 0.334 ± 0.018",
        )

    @check(
        S1,
        "Ωm from our exported files agrees with the published papers",
        "separate Astropy fit that reads only covariance_total.cov and hubble_table.csv",
    )
    def _():
        BB = DATA / "B_salt_parameters"
        need(BB)
        sets = [
            (
                "JLA",
                [BB / "JLA/jla_lcparams.txt", BB / "JLA/jla_C_mu_systematic.npy"],
                BB / "JLA/jla_config.yaml",
                0.295,
                0.034,
            ),
            (
                "Union3",
                [BB / "Union3_pickle/converted/union3_salt.csv"],
                BB / "Union3_pickle/converted/union3_config.yaml",
                0.356,
                0.027,
            ),
        ]
        rows, ok = [], True
        for n, f, c, om0, s0 in sets:
            r = run_at_settings([str(x) for x in f], Config.from_yaml(c), fit_cosmo=False)
            d = tmp / n
            r.export_data(d)
            v = np.loadtxt(d / "covariance_total.cov")
            N = int(v[0])
            t = pd.read_csv(d / "hubble_table.csv")
            om, s, x2 = fit_om(
                t.z.to_numpy(), t.mu.to_numpy(), v[1:].reshape(N, N), t.zhel.to_numpy() if "zhel" in t else None
            )
            ok &= abs(om - om0) < s0 and 0.8 < x2 < 1.2
            rows.append(f"{n} ({N}): {om:.3f} ± {s:.3f}, published {om0} ± {s0}, χ²/dof {x2:.2f}")
        return ok, "; ".join(rows)

    @check(
        S1,
        "100 simulated surveys with known Ωm = 0.3 and deliberate telescope errors",
        "the true value used in the simulation",
    )
    def _():
        rng = np.random.default_rng(2026)
        sig_cal = 0.03
        full, stat = [], []
        for seed in range(100):
            df = simulate_salt_sample(seed=1000 + seed)
            for s in df.SURVEY.unique():  # hidden zero-point error of each telescope
                df.loc[df.SURVEY == s, "mB"] += rng.normal(0, sig_cal)
            p = tmp / "mc.csv"
            df.to_csv(p, index=False)
            cfg = Config()
            cfg.cuts.enabled = False
            cfg.systematics = [{"name": "calibration", "type": "calibration", "sigma": sig_cal, "per_survey": True}]
            cv = run_at_settings([str(p)], cfg, fit_cosmo=False).covariance
            t = cv.table
            for C, out in ((cv.cov, full), (cv.cov_stat, stat)):
                om, s, x2 = fit_om(t.z.to_numpy(), t.mu.to_numpy(), C, t.zhel.to_numpy())
                out.append(((om - 0.3) / s, om, s, x2))
        f, s = np.array(full), np.array(stat)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, sharey=True)
        g = np.linspace(-6, 6, 300)
        for a, d, ttl in ((ax[0], f, "Full matrix (statistical + systematic)"), (ax[1], s, "Statistical errors only")):
            a.hist(d[:, 0], bins=np.arange(-6, 6.5, 0.5), density=True, color="#2a78d6", alpha=0.85)
            a.plot(g, np.exp(-g * g / 2) / np.sqrt(2 * np.pi), color="#0b0b0b", lw=1.5)
            a.set(
                title=f"{ttl}\nwidth {d[:, 0].std(ddof=1):.2f} (ideal 1.00)",
                xlabel="(Ωm found − true Ωm) / its error bar",
            )
        png("100 simulated surveys. Black curve: what correct error bars must give.", fig)
        w, m = f[:, 0].std(ddof=1), f[:, 0].mean()
        return abs(m) < 0.35 and 0.78 < w < 1.22 and s[:, 0].std(ddof=1) > w, (
            f"mean Ωm {f[:, 1].mean():.3f} (true 0.300); {np.mean(np.abs(f[:, 0]) < 1):.0%} within 1σ (ideal 68%), width {w:.2f} (ideal 1.00), "
            f"χ²/dof {f[:, 3].mean():.2f}. Without the systematic part the error bars are too small: width {s[:, 0].std(ddof=1):.2f}"
        )

    # ================================================================== 2. formats
    S2 = "2. Input formats: the same supernovae must give the same matrix"
    df = simulate_salt_sample(seed=3)
    fdir = tmp / "formats"
    fdir.mkdir()
    ref_csv = fdir / "ref.csv"
    df.to_csv(ref_csv, index=False)
    ref = run_at_settings([str(ref_csv)], Config(), fit_cosmo=False).covariance

    def writers():
        from astropy.table import Table

        T = Table.from_pandas(df)

        def fitres(p):
            c = list(df.columns)
            Path(p).write_text(
                "VARNAMES: "
                + " ".join(c)
                + "\n"
                + "\n".join("SN: " + " ".join(map(str, r)) for r in df.itertuples(index=False))
            )

        def gz(p):
            import gzip

            with gzip.open(p, "wt") as f:
                f.write(df.to_csv(index=False))

        def zp(p):
            import zipfile

            with zipfile.ZipFile(p, "w") as z:
                z.writestr("table.csv", df.to_csv(index=False))

        return {
            "CSV (;)": ("a.csv", lambda p: df.to_csv(p, index=False, sep=";")),
            "TSV": ("a.tsv", lambda p: df.to_csv(p, index=False, sep="\t")),
            "Plain text": ("a.txt", lambda p: df.to_csv(p, index=False, sep=" ")),
            "SNANA FITRES": ("a.FITRES", fitres),
            "JSON": ("a.json", lambda p: df.to_json(p, orient="records", double_precision=15)),
            "Excel": ("a.xlsx", lambda p: df.to_excel(p, index=False)),
            "Parquet": ("a.parquet", lambda p: df.to_parquet(p)),
            "HDF5 (pandas)": ("a.h5", lambda p: df.to_hdf(p, key="t")),
            "HDF5 (Astropy)": ("b.h5", lambda p: T.write(p, path="t", format="hdf5")),
            "FITS table": ("a.fits", lambda p: T.write(p)),
            "ECSV": ("a.ecsv", lambda p: T.write(p)),
            "VOTable": ("a.vot", lambda p: T.write(p, format="votable")),
            "IPAC": ("a.tbl", lambda p: T.write(p, format="ipac")),
            "gzip": ("c.csv.gz", gz),
            "ZIP": ("d.zip", zp),
        }

    for label, (fn, w) in writers().items():

        @check(S2, f"Format: {label}", "the matrix built from the CSV file")
        def _(fn=fn, w=w):
            w(fdir / fn)
            c = run_at_settings([str(fdir / fn)], Config(), fit_cosmo=False).covariance
            same = c.names == ref.names
            return same and close(c.cov, ref.cov, 1e-9), f"{c.n} supernovae, {maxdiff(c.cov, ref.cov)} mag²"

    @check(S2, "Distance table without any column names", "the input distances and errors")
    def _():
        t = simulate_distance_table(df)
        p = fdir / "noheader.txt"
        t[["name", "z", "mu", "sigma_mu"]].to_csv(p, sep="\t", header=False, index=False)
        cfg = Config()
        cfg.systematics, cfg.duplicates.enabled = [], False
        c = run_at_settings([str(p)], cfg, fit_cosmo=False)
        return c.level.value == "C" and close(np.sqrt(np.diag(c.covariance.cov)), t.sigma_mu, 1e-9) and close(
            c.covariance.table.mu, t.mu, 1e-9
        ), f"recognised as level {c.level.value}, {c.covariance.n} supernovae, errors identical"

    @check(S2, "Matrix files: .cov, .npy, .npz, FITS, square text", "the same matrix in memory")
    def _():
        from astropy.io import fits

        from sncov.export import write_cov

        C = ref.cov[:50, :50]
        write_cov(fdir / "m.cov", C)
        np.save(fdir / "m.npy", C)
        np.savez(fdir / "m.npz", cov=C)
        fits.PrimaryHDU(C).writeto(fdir / "m.fits")
        np.savetxt(fdir / "mat.txt", C, fmt="%.12e")
        d = {
            e: np.max(np.abs(next(x for x in load(fdir / e) if isinstance(x, LoadedMatrix)).matrix - C))
            for e in ("m.cov", "m.npy", "m.npz", "m.fits", "mat.txt")
        }
        return max(d.values()) < 1e-9, "largest difference " + ", ".join(f"{k} {v:.0e}" for k, v in d.items())

    @check(S2, "Unknown column names, mapped by hand", "the matrix built from the CSV file")
    def _():
        mp = load(ref_csv)[0].mapping
        ren = {c: f"column_{i}" for i, c in enumerate(df.columns)}
        p = fdir / "unknown.csv"
        df.rename(columns=ren).to_csv(p, index=False)
        try:
            run_at_settings([str(p)], Config())
            return False, "accepted without a mapping"
        except sncov.pipeline.PipelineError:
            pass
        cfg = Config()
        cfg.columns = {canon: ren[src] for src, canon in mp.items()}
        c = run_at_settings([str(p)], cfg, fit_cosmo=False).covariance
        return close(c.cov, ref.cov, 1e-12), f"refused without a mapping; with it: {maxdiff(c.cov, ref.cov)} mag²"

    @check(S2, "Unusable files are refused with a message", "an error, not a wrong matrix")
    def _():
        (fdir / "x.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))
        df.drop(columns=["zHD", "zHEL", "zHDERR"]).to_csv(fdir / "no_redshift.csv", index=False)
        (fdir / "empty.csv").write_text("")
        out = []
        for f in ("x.png", "no_redshift.csv", "empty.csv"):
            try:
                run_at_settings([str(fdir / f)], Config())
                out.append(f"{f} ACCEPTED")
            except Exception as e:
                out.append(f"{f}: {type(e).__name__}")
        return not any("ACCEPTED" in o for o in out), "; ".join(out)

    # ================================================================== 3. light curves
    S3 = "3. Raw light curves (SALT3 fit)"

    @check(S3, "Fit recovers the true m_B, x1 and c of 40 simulated supernovae", "the values used in the simulation")
    def _():
        lc = simulate_lightcurves(n=40, seed=11)
        p = tmp / "lc.csv"
        lc.to_csv(p, index=False)
        cfg = Config()
        cfg.cuts.enabled = False
        r = run_at_settings([str(p)], cfg, fit_cosmo=False)
        t = r.covariance.table.set_index("name")
        tr = lc.groupby("name")[["mb_true", "x1_true", "c_true"]].first().loc[t.index]
        out, ok = [], True
        for k, e in (("mb", "mb_err"), ("x1", "x1_err"), ("c", "c_err")):
            d = t[k] - tr[f"{k}_true"]
            q = d / t[e]
            ok &= abs(q.mean()) < 0.6 and q.std() < 1.5 and abs(d.mean()) < {"mb": 0.02, "x1": 0.15, "c": 0.02}[k]
            out.append(f"{k}: mean offset {d.mean():+.3f}, pull width {q.std():.2f}")
        return ok and len(t) == 40, f"{len(t)}/40 fitted; " + "; ".join(
            out
        ) + " (below 1 = cautious errors, which include SALT3 model error)"

    @check(S3, "SNANA files in a ZIP give the same fits as the CSV (demo files)", "the fits of the CSV version")
    def _():
        a, b = (
            run_at_settings([str(DEMO / f)], Config(), fit_cosmo=False).covariance.table.set_index("name")[
                ["mb", "x1", "c"]
            ]
            for f in ("A_raw_lightcurves.csv", "A_raw_lightcurves_SNANA.zip")
        )
        d = (a - b.loc[a.index]).abs().max()
        return (
            len(a) == len(b) == 8 and d.mb < 0.005 and d.x1 < 0.03 and d.c < 0.005,
            f"8 supernovae, largest difference m_B {d.mb:.4f}, x1 {d.x1:.4f}, c {d.c:.4f}",
        )

    @check(S3, "Redshift taken from a separate metadata file", "the fits with the redshift inside the file")
    def _():
        lc = pd.read_csv(tmp / "lc.csv")
        lc = lc[lc.name.isin(lc.name.unique()[:3])]
        lc.to_csv(tmp / "withz.csv", index=False)
        lc.drop(columns=["z"]).to_csv(tmp / "noz.csv", index=False)
        lc.groupby("name").z.first().reset_index().to_csv(tmp / "meta.csv", index=False)
        cfg = Config()
        cfg.cuts.enabled = False
        a = run_at_settings([str(tmp / "withz.csv")], cfg, fit_cosmo=False).covariance
        b = run_at_settings([str(tmp / "noz.csv")], cfg, metadata=[str(tmp / "meta.csv")], fit_cosmo=False).covariance
        return close(a.cov, b.cov, 1e-9), f"3 supernovae, {maxdiff(a.cov, b.cov)} mag²"

    @check(
        S3, "Real CfA3 light curves: fitted brightness and colour", "Pantheon+'s published fits of the same supernovae"
    )
    def _():
        if QUICK:
            raise Skip("--quick")
        F = DATA / "A_raw_lightcurves/PantheonPlus_CfA3"
        P = DATA / "C_distances/PantheonPlus/Pantheon+SH0ES.dat"
        need(F, P)
        r = run_at_settings([str(F / "CfA3_DJ20_lightcurves.zip")], Config.from_yaml(F / "cfa3_config.yaml"))
        t = r.covariance.table.copy()
        pub = pd.read_csv(P, sep=r"\s+")
        pub = pub[pub.IDSURVEY.isin([63, 64])].copy()
        norm = lambda s: s.astype(str).str.lower().str.replace(r"^sn", "", regex=True)
        t["k"], pub["k"] = norm(t["name"]), norm(pub.CID)
        j = t.merge(pub.drop_duplicates("k"), on="k", suffixes=("", "_pub"))
        if len(j) < 20:
            return False, f"only {len(j)} supernovae matched by name"
        dm, dc = j.mb - j.mB, j.c - j.c_pub
        return abs(dm.median()) < 0.06 and abs(dc.median()) < 0.06 and r.covariance.validation.passed, (
            f"{r.covariance.n} supernovae, valid matrix; {len(j)} in common: median difference m_B {dm.median():+.3f}, colour {dc.median():+.3f} mag "
            "(SALT3 here, SALT2 there)"
        )

    # ================================================================== 4. statistical terms
    S4 = "4. Statistical errors: each term against its formula"
    base = Config()
    base.cuts.enabled = False
    r4 = run_at_settings([str(ref_csv)], base, fit_cosmo=False)
    c4, t4 = r4.covariance, r4.covariance.table
    z = df.zHD.to_numpy()
    dz = dmudz(z)
    vpec = dz * (1 + z) * 250 / C_KMS
    lens = 0.055 * z
    lcv = (
        df.mBERR**2
        + (A * df.x1ERR) ** 2
        + (B * df.cERR) ** 2
        + 2 * A * df.COV_mB_x1
        - 2 * B * df.COV_mB_c
        - 2 * A * B * df.COV_x1_c
    ).to_numpy()
    assert list(t4["name"]) == list(df.CID)
    exp = {
        "light_curve": ("a^T Σ a with a = (1, α, −β)", lcv),
        "intrinsic": ("σ_int² = 0.10²", np.full(len(df), 0.01)),
        "lensing": ("(0.055 z)²", lens**2),
        "peculiar_velocity": ("(dμ/dz (1+z) 250/c)², Astropy derivative", vpec**2),
        "redshift_error": ("(dμ/dz σ_z)², Astropy derivative", (dz * df.zHDERR.to_numpy()) ** 2),
    }
    for k, (f, v) in exp.items():

        @check(S4, f"Term: {k.replace('_', ' ')}", f)
        def _(k=k, v=v):
            d = np.diag(c4.stat_components[k])
            rel = np.max(np.abs(d / v - 1))
            return rel < 1e-4, f"{len(d)} supernovae, largest relative difference {rel:.1e}"

    @check(S4, "Distance of every supernova", "Tripp equation μ = m_B − M + α x1 − β c")
    def _():
        mu = df.mB - M0 + A * df.x1 - B * df.c
        return close(t4.mu, mu, 1e-10), maxdiff(t4.mu, mu) + " mag"

    @check(S4, "Same supernova seen by two telescopes is correlated", "σ_int² + shared lensing + shared velocity")
    def _():
        E = np.zeros_like(c4.cov)
        nm = df.CID.to_numpy()
        i, j = np.where((nm[:, None] == nm[None, :]) & ~np.eye(len(nm), dtype=bool))
        E[i, j] = 0.01 + lens[i] * lens[j] + vpec[i] * vpec[j]
        d = df.copy()
        d.CID = [f"{n}_{i}" for i, n in enumerate(d.CID)]
        d.to_csv(tmp / "pos.csv", index=False)
        cp = run_at_settings([str(tmp / "pos.csv")], base, fit_cosmo=False).covariance.stat_components["duplicates"]
        return (
            close(c4.stat_components["duplicates"], E, 1e-6) and close(cp, E, 1e-6) and len(i) == 10,
            f"5 pairs found by name, and again by sky position with different names; {maxdiff(c4.stat_components['duplicates'], E)} mag²",
        )

    @check(S4, "Fitting the intrinsic scatter per survey", "scatter put into the simulation")
    def _():
        parts, truth = [], {"AAA": 0.06, "BBB": 0.12, "CCC": 0.20}
        for i, (s, v) in enumerate(truth.items()):
            d = simulate_salt_sample(surveys={s: (0.05, 0.6, 500)}, sigma_int=v, n_duplicates=0, seed=50 + i)
            d.CID = s + d.CID
            parts.append(d)
        pd.concat(parts).to_csv(tmp / "scatter.csv", index=False)
        cfg = copy.deepcopy(base)
        cfg.standardization.sigma_int, cfg.systematics = "fit", []
        v = run_at_settings([str(tmp / "scatter.csv")], cfg).scatter_fit.values
        return all(abs(v[k] - truth[k]) < 0.025 for k in truth), "; ".join(
            f"{k}: true {truth[k]:.2f}, found {v[k]:.3f}" for k in truth
        )

    @check(S4, "Survey error model (COVSCALE, COVADD)", "COVSCALE × light-curve² + COVADD")
    def _():
        rng = np.random.default_rng(5)
        d = df.copy()
        d["biasCor_muCOVSCALE"], d["biasCor_muCOVADD"] = rng.uniform(0.3, 1, len(d)), rng.uniform(0.005, 0.03, len(d))
        d.to_csv(tmp / "sem.csv", index=False)
        cfg = copy.deepcopy(base)
        cfg.uncertainties.use_survey_error_model, cfg.systematics = True, []
        c = run_at_settings([str(tmp / "sem.csv")], cfg, fit_cosmo=False).covariance
        e = lcv * d.biasCor_muCOVSCALE + d.biasCor_muCOVADD + vpec**2 + (dz * d.zHDERR) ** 2
        return close(np.diag(c.cov), e, 1e-6), maxdiff(np.diag(c.cov), e) + " mag²"

    # ================================================================== 5. systematics
    S5 = "5. Systematic errors: each type against Δμ Δμᵀ calculated separately"
    d5 = df.copy()
    rng = np.random.default_rng(9)
    d5["biasCor_mu"], d5["my_shift"] = rng.normal(0, 0.03, len(d5)), rng.normal(0, 0.02, len(d5))
    d5.to_csv(tmp / "sys.csv", index=False)
    n5 = len(d5)
    X = rng.normal(size=(n5, 4)) * 0.01
    np.save(tmp / "ext.npy", X @ X.T)
    D = rng.normal(size=(n5, 3, 6)) * 0.005
    np.savez(tmp / "deriv.npz", d_eta=D)
    sv = d5.SURVEY.to_numpy()
    side = np.where(d5.HOST_LOGMASS >= 10, 1.0, -1.0)
    o = np.outer
    Dm = D[:, 0] + A * D[:, 1] - B * D[:, 2]
    per = {"LOWZ": 0.02}
    sigs = np.array([per.get(s, 0.01) for s in sv])
    moved = ((d5.HOST_LOGMASS >= 10) & (d5.HOST_LOGMASS < 10.2)).to_numpy(float)
    cases = [
        (
            "calibration, per survey",
            dict(type="calibration", sigma=0.01, per_survey=True, surveys=per),
            (sv[:, None] == sv[None, :]) * o(sigs, sigs),
            {},
        ),
        ("redshift offset", dict(type="redshift", sigma=4e-5), o(dz, dz) * 4e-5**2, {}),
        (
            "Milky Way dust",
            dict(type="mwebv", fraction=0.05, R_B=4.1),
            o(d5.MWEBV, d5.MWEBV) * (0.05 * (4.1 - B)) ** 2,
            {},
        ),
        ("bias correction", dict(type="biascor", fraction=0.1), o(d5.biasCor_mu, d5.biasCor_mu) * 0.01, {}),
        ("α uncertainty", dict(type="parameter", parameter="alpha", sigma=0.01), o(d5.x1, d5.x1) * 1e-4, {}),
        ("β uncertainty", dict(type="parameter", parameter="beta", sigma=0.05), o(d5.c, d5.c) * 0.05**2, {}),
        ("M uncertainty", dict(type="parameter", parameter="M", sigma=0.03), np.full((n5, n5), 0.03**2), {}),
        ("host-mass step size", dict(type="parameter", parameter="gamma", sigma=0.01), o(side, side) * 0.005**2, {}),
        (
            "host-mass step location",
            dict(type="parameter", parameter="mass_step", sigma=0.2),
            o(moved, moved) * 0.06**2,
            {"gamma": 0.06},
        ),
        ("your own shift column", dict(type="column", column="my_shift"), o(d5.my_shift, d5.my_shift), {}),
        ("external matrix file", dict(type="matrix", file=str(tmp / "ext.npy")), X @ X.T, {}),
        (
            "calibration derivatives (Union3 style)",
            dict(type="eta_derivatives", file=str(tmp / "deriv.npz")),
            Dm @ Dm.T,
            {},
        ),
    ]
    for label, spec, E, st in cases:

        @check(S5, f"Systematic: {label}", "outer product calculated in NumPy")
        def _(spec=spec, E=E, st=st):
            cfg = copy.deepcopy(base)
            cfg.systematics = [{"name": "test", **spec}]
            for k, v in st.items():
                setattr(cfg.standardization, k, v)
            c = run_at_settings([str(tmp / "sys.csv")], cfg, fit_cosmo=False).covariance
            if not c.systematics[0].applied:
                return False, "not applied: " + c.systematics[0].note
            scale = np.abs(E).max()
            dmax = np.max(np.abs(c.cov_sys - E))
            return dmax < 1e-4 * scale, f"{n5}x{n5}, largest difference {dmax:.1e} of {scale:.1e} mag²"

    @check(S5, "Total = statistical + all systematics", "sum of the separate parts")
    def _():
        s = sum(c4.stat_components.values()) + sum(x.matrix for x in c4.systematics if x.applied)
        return close(c4.cov, s, 1e-14), maxdiff(c4.cov, s) + " mag²"

    @check(S5, "Systematics without the needed data are skipped and reported", "skipped with a reason")
    def _():
        sk = [x for x in c4.systematics if not x.applied]
        return len(sk) == 1 and sk[0].name == "bias_correction" and bool(sk[0].note), "; ".join(
            f"{x.name}: {x.note}" for x in sk
        )

    # ================================================================== 6. quality control
    S6 = "6. Quality control"

    @check(S6, "Quality cuts", "cuts applied with pandas")
    def _():
        d = df.copy()
        d.loc[3, "x1"], d.loc[7, "c"], d.loc[11, "x1ERR"], d.loc[15, "mB"] = 4.2, 0.5, 2.0, np.nan
        d["FITPROB"] = 0.5
        d.loc[20, "FITPROB"] = 1e-5
        d.to_csv(tmp / "cuts.csv", index=False)
        keep = (d.x1.abs() <= 3) & d.c.between(-0.3, 0.3) & (d.x1ERR <= 1.5) & d.mB.notna() & (d.FITPROB >= 0.001)
        r = run_at_settings([str(tmp / "cuts.csv")], Config(), fit_cosmo=False)
        return list(r.covariance.names) == list(d.CID[keep]) and len(r.removed) == (
            ~keep
        ).sum(), f"{(~keep).sum()} removed, each listed with a reason; e.g. {r.removed.reason.iloc[0]}"

    @check(
        S6,
        "Broken matrices are detected, and repaired when possible",
        "matrices broken on purpose; eigenvalues from NumPy",
    )
    def _():
        from sncov.validation import nearest_psd, validate

        C = ref.cov[:60, :60]
        asy, neg, nan = C.copy(), C.copy(), C.copy()
        asy[0, 1] += 0.01
        neg[0, 1] = neg[1, 0] = 2 * np.sqrt(C[0, 0] * C[1, 1])
        nan[2, 2] = np.nan
        flags = [validate(x).passed for x in (C, asy, neg, nan)]
        R, _i = nearest_psd(neg)
        return (
            flags == [True, False, False, False] and validate(R).passed and np.linalg.eigvalsh(R)[0] > 0,
            f"good: accepted; asymmetric, negative eigenvalue ({np.linalg.eigvalsh(neg)[0]:.3f}) and NaN: rejected; repaired one is valid",
        )

    @check(S6, "Validation numbers (eigenvalues, condition number)", "NumPy")
    def _():
        w = np.linalg.eigvalsh(c4.cov)
        v = c4.validation
        return v.passed and abs(v.min_eigenvalue / w[0] - 1) < 1e-6 and abs(
            v.condition_number / (w[-1] / w[0]) - 1
        ) < 1e-6, f"smallest eigenvalue {w[0]:.5f}, condition number {w[-1] / w[0]:.0f}: identical"

    @check(S6, "Built-in consistency fit (ΛCDM)", "separate Astropy fit")
    def _():
        r = run_at_settings([str(ref_csv)], base)
        a = fit_om(t4.z.to_numpy(), t4.mu.to_numpy(), c4.cov, t4.zhel.to_numpy())
        f = r.cosmology
        e = f.errors["Om0"] if hasattr(f, "errors") else np.nan
        return (
            abs(f.params["Om0"] - a[0]) < 2e-3 and abs(f.chi2_red - a[2]) < 5e-3 and abs(e / a[1] - 1) < 0.05,
            f"tool Ωm {f.params['Om0']:.4f} ± {e:.4f}, χ²/dof {f.chi2_red:.3f}; separate {a[0]:.4f} ± {a[1]:.4f}, {a[2]:.3f}",
        )

    @check(S6, "Built-in consistency fit (wCDM)", "Astropy + SciPy minimisation")
    def _():
        from scipy.linalg import cho_factor, cho_solve
        from scipy.optimize import minimize

        f = run_at_settings([str(ref_csv)], base, cosmo_model="wCDM").cosmology
        L = cho_factor(c4.cov)
        zz, zh, mu = t4.z.to_numpy(), t4.zhel.to_numpy(), t4.mu.to_numpy()

        def chi(p):
            if not (0.01 < p[0] < 0.95 and -3 < p[1] < 0):
                return 1e9
            q = mu - mu_astropy(zz, p[0], zh, p[1]) - p[2]
            return q @ cho_solve(L, q)

        m = minimize(chi, [0.3, -1.01, 0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=1500))
        return (
            abs(f.chi2_red * (c4.n - 3) - m.fun) < 0.5,
            f"tool Ωm {f.params['Om0']:.3f}, w {f.params['w0']:.3f}; separate {m.x[0]:.3f}, {m.x[1]:.3f}; χ² {m.fun:.2f}",
        )

    # ================================================================== 7. merge
    S7 = "7. Merging with a published sample"

    @check(S7, "New supernovae added to the real Pantheon+ matrix", "block matrix assembled in NumPy")
    def _():
        bt, bc = (
            DEMO / "D_merge_with_pantheon/Pantheon+SH0ES.dat",
            DEMO / "D_merge_with_pantheon/Pantheon+SH0ES_STAT+SYS.cov",
        )
        need(bt, bc)
        cfg = Config()
        cfg.systematics = [
            {"name": "redshift_shift", "type": "redshift", "sigma": 4e-5},
            {"name": "mw", "type": "mwebv", "fraction": 0.05, "R_B": 4.1},
        ]
        r = run_at_settings([str(DEMO / "B_salt_parameters.FITRES")], cfg, base=[str(bt), str(bc)], fit_cosmo=False)
        m = r.merged
        v = np.loadtxt(bc)
        P = v[1:].reshape(1701, 1701)
        raw = pd.read_csv(bt, sep=r"\s+")
        tn = r.covariance.table
        XX = (
            o(dmudz(raw.zHD.to_numpy()), dmudz(tn.z.to_numpy())) * 4e-5**2
            + o(raw.MWEBV, tn.mwebv) * (0.05 * (4.1 - B)) ** 2
        )
        E = np.block([[(P + P.T) / 2, XX], [XX.T, r.covariance.cov]])
        return close(
            m.cov, E, 1e-7
        ) and m.validation.passed, f"1701 + {m.n_new} = {len(m.cov)}x{len(m.cov)}, valid, {maxdiff(m.cov, E)} mag²"

    # ================================================================== 8. outputs
    S8 = "8. Outputs, viewer and reproducibility"
    od = tmp / "full_output"
    rr = sncov.run([str(ref_csv)], Config())
    rr.export(od, formats=("cov", "cov_parts", "npz", "fits", "csv"))
    C8 = rr.covariance.cov

    @check(S8, "Files .cov, .npz, .fits, .csv read back", "the matrix in memory")
    def _():
        from astropy.io import fits

        v = np.loadtxt(od / "covariance_total.cov")
        with np.load(od / "covariance.npz", allow_pickle=False) as f:
            nz, nm = f["cov_total"], f["names"]
            stat_plus_sys = f["cov_stat"] + f["cov_sys"]
        with fits.open(od / "covariance.fits") as h:
            ff = np.array(h[0].data, float)
        cs = pd.read_csv(od / "covariance_total.csv", index_col=0)
        d = [np.abs(x - C8).max() for x in (v[1:].reshape(int(v[0]), -1), nz, ff, cs.to_numpy(), stat_plus_sys)]
        order = (
            list(pd.read_csv(od / "hubble_table.csv")["name"].astype(str))
            == list(map(str, nm))
            == list(cs.index.astype(str))
        )
        return max(
            d
        ) < 1e-8 and order, f"largest difference {max(d):.0e} mag²; supernovae in the same order in every file"

    @check(S8, "All output files are written", "list in the README")
    def _():
        want = [
            "report.html",
            "error_budget.csv",
            "validation.json",
            "provenance.json",
            "config_used.yaml",
            "removed_by_cuts.csv" if len(rr.removed) else "report.html",
            "figures/hubble_diagram.png",
            "figures/correlation_matrix.png",
            "figures/covariance_matrix.png",
            "figures/error_budget.png",
            "figures/eigenvalues.png",
        ]
        miss = [w for w in want if not (od / w).exists() or (od / w).stat().st_size < 50]
        return not miss and (od / "report.html").read_text(encoding="utf-8").count(
            "data:image/png"
        ) >= 4, "missing: " + ", ".join(
            miss
        ) if miss else f"{len(set(want))} files checked, report contains its figures"

    @check(S8, "Error budget adds up", "mean variance of each part")
    def _():
        b = pd.read_csv(od / "error_budget.csv")
        s = b.variance_fraction.sum()
        return abs(s - 1) < 1e-4, f"shares sum to {s:.5f}"

    @check(S8, "Rerun from the saved configuration", "the first matrix")
    def _():
        c = sncov.run([str(ref_csv)], Config.from_yaml(od / "config_used.yaml")).covariance.cov
        return np.array_equal(c, C8), "bit-for-bit identical" if np.array_equal(c, C8) else maxdiff(c, C8)

    @check(S8, "Input fingerprint and software versions recorded", "SHA-256 calculated separately")
    def _():
        txt = (od / "provenance.json").read_text(encoding="utf-8")
        h = hashlib.sha256(ref_csv.read_bytes()).hexdigest()
        return h in txt and np.__version__ in txt, f"{h[:16]}… found in provenance.json"

    @check(S8, "10x10 value viewer (covariance, correlation, off-diagonal, by redshift)", "NumPy indexing")
    def _():
        from sncov.viewer import matrix_window, order_index

        nm = rr.covariance.names
        zz = rr.covariance.table.z.to_numpy()
        s = np.sqrt(np.diag(C8))
        od_ = np.argsort(zz, kind="stable")
        ok = (
            np.array_equal(matrix_window(C8, nm, 20), C8[20:30, 20:30])
            and np.array_equal(matrix_window(C8, nm, 5, 300), C8[5:15, 300:310])
            and close(matrix_window(C8, nm, 20, kind="correlation"), (C8 / o(s, s))[20:30, 20:30], 1e-14)
            and close(
                matrix_window(C8, nm, 40, order=order_index(zz, len(zz), "z")), C8[np.ix_(od_[40:50], od_[40:50])], 0
            )
        )
        return bool(ok), "4 windows identical" if ok else "differs"

    # ================================================================== 9. command line
    S9 = "9. Command line"
    exe = Path(sys.executable).with_name("sncov.exe" if os.name == "nt" else "sncov")

    def cli(*a):
        p = subprocess.run(
            [str(exe), *map(str, a)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return p.returncode, p.stdout + p.stderr

    @check(S9, "sncov build", "the matrix from Python")
    def _():
        rc, s = cli("build", ref_csv, "-o", tmp / "cli")
        v = np.loadtxt(tmp / "cli/covariance_total.cov")
        return rc == 0 and close(
            v[1:].reshape(int(v[0]), -1), C8, 1e-8
        ), f"exit code {rc}, {maxdiff(v[1:].reshape(int(v[0]), -1), C8)} mag²"

    @check(S9, "sncov inspect, config, simulate, validate, view", "exit codes and content")
    def _():
        broken = C8[:5, :5].copy()
        broken[0, 1] = broken[1, 0] = 1
        np.save(tmp / "broken.npy", broken)
        res = {
            "inspect": cli("inspect", ref_csv),
            "config": cli("config", "-o", tmp / "c.yaml"),
            "simulate": cli("simulate", "-o", tmp / "sim"),
            "validate": cli("validate", tmp / "cli/covariance_total.cov"),
            "view": cli("view", tmp / "cli/covariance_total.cov", "--table", tmp / "cli/hubble_table.csv", "--size", 5),
        }
        bad = cli("validate", tmp / "broken.npy")
        ok = all(v[0] == 0 for v in res.values()) and "PASSED" in res["validate"][1] and "FAILED" in bad[1]
        ok &= (
            Config.from_yaml(tmp / "c.yaml").to_dict() == Config().to_dict() and len(list((tmp / "sim").iterdir())) >= 3
        )
        return ok, ", ".join(
            f"{k} {'ok' if v[0] == 0 else 'exit ' + str(v[0])}" for k, v in res.items()
        ) + "; broken matrix reported as FAILED"

    # ================================================================== 10. web app
    S10 = "10. Web app: the demo scenarios, clicked through automatically"
    from streamlit.testing.v1 import AppTest

    def app_run(files, cfg=None, base=None, own_model=False):
        at = AppTest.from_file(str(ROOT / "src/sncov/app.py"), default_timeout=1200).run()  # catches a hang

        def up(key, p):
            next(u for u in at.file_uploader if u.key == key).upload(
                p.name, p.read_bytes(), "application/octet-stream"
            ).run()

        if cfg:
            up("cfgup", cfg)
        for f in files:
            up("data", f)
        if base:
            up("btab", base[0])
            up("bcov", base[1])
        if own_model:
            next(c for c in at.checkbox if c.label.startswith("use the survey's own")).check().run()
        next(b for b in at.button if b.label == "Build covariance matrix").click().run()
        at.session_state["report_thread"].join(200)
        at.run()
        problems = [e.value for e in at.error] + [e.value for e in at.exception]
        has_zip = any("Download everything" in b.label for b in at.get("download_button"))
        report = (Path(at.session_state["outdir"]) / "report.html").exists()
        return at, at.session_state["result"], problems, has_zip and report

    DP = DEMO / "D_merge_with_pantheon"
    PT = DEMO / "D_merge_with_pantheon/Pantheon+SH0ES.dat"
    scen = [
        ("1: raw light curves", dict(files=[DEMO / "A_raw_lightcurves.csv"])),
        ("1 (optional): SNANA zip", dict(files=[DEMO / "A_raw_lightcurves_SNANA.zip"])),
        (
            "2: SALT parameters with a survey configuration",
            dict(files=[DEMO / "B_salt_parameters.FITRES"], cfg=DEMO / "survey_config.yaml"),
        ),
        ("3: distances without a header", dict(files=[DEMO / "C_distances_no_header.txt"])),
        (
            "4: merge with Pantheon+",
            dict(
                files=[DEMO / "B_salt_parameters.FITRES"],
                base=[DP / "Pantheon+SH0ES.dat", DP / "Pantheon+SH0ES_STAT+SYS.cov"],
            ),
        ),
        (
            "Union3 (2087 supernovae)",
            dict(files=[ROOT / "external/union3/union3_salt.csv"], cfg=ROOT / "external/union3/union3_config.yaml"),
        ),
        ("Pantheon+ with its own error model", dict(files=[PT], own_model=True)),
    ]
    for label, kw in scen:

        @check(S10, f"Scenario {label}", "the matrix from Python with the same settings")
        def _(kw=kw):
            need(*kw["files"])
            at, res, problems, files_ok = app_run(**kw)
            c = Config.from_yaml(kw["cfg"]) if kw.get("cfg") else Config()
            c.uncertainties.use_survey_error_model = kw.get("own_model", False)
            p = sncov.run(
                [str(f) for f in kw["files"]], c, base=[str(x) for x in kw["base"]] if kw.get("base") else None
            )
            same = close(res.covariance.cov, p.covariance.cov, 1e-7) and (
                res.merged is None or close(res.merged.cov, p.merged.cov, 1e-7)
            )
            n = len(res.merged.cov) if res.merged is not None else res.covariance.n
            return (
                same and not problems and files_ok and res.covariance.validation.passed,
                f"{n}x{n}, valid, {maxdiff(res.covariance.cov, p.covariance.cov)} mag², built in {res.wall_seconds:.0f} s, report and downloads present"
                + (f"; PROBLEMS: {problems}" if problems else ""),
            )

    @check(S10, "Every matrix view and the 10x10 window controls", "no error; window shows the chosen supernova")
    def _():
        at, res, problems, _f = app_run([DEMO / "B_salt_parameters.FITRES"])
        w = lambda kind, key: next(x for x in getattr(at, kind) if x.key == key)
        n = 0
        for opt in list(next(s for s in at.selectbox if s.label == "Matrix" and s.key is None).options):
            for k in ("correlation", "covariance"):
                next(s for s in at.selectbox if s.label == "Matrix" and s.key is None).set_value(opt)
                next(r for r in at.radio if r.label == "Show").set_value(k).run()
                problems += [e.value for e in at.exception]
                n += 1
        for opt in list(w("selectbox", "win_matrix").options):
            w("selectbox", "win_matrix").set_value(opt).run()
            problems += [e.value for e in at.exception]
            n += 1
        name = res.covariance.names[200]
        w("selectbox", "win_jump").set_value(name).run()
        row = at.session_state["win_row"]
        w("radio", "win_kind").set_value("correlation").run()
        w("radio", "win_order").set_value("redshift").run()
        w("checkbox", "win_diag").uncheck().run()
        w("number_input", "win_col").set_value(300).run()
        problems += [e.value for e in at.exception]
        return (
            not problems and row <= 200 < row + 10,
            f"{n} views, jump to {name} (row 200) opened rows {row} to {row + 9}, off-diagonal block at column 300"
            + (f"; PROBLEMS {problems}" if problems else ""),
        )

    # ================================================================== 11. direct method
    S11 = "11. Direct method (MLCS2k2): distances without α and β"
    direct = Config()
    direct.lightcurve.method = "direct"
    direct.cuts.enabled = False
    direct.lightcurve.direct_model_err = 0.0  # the simulated supernovae follow the model exactly
    mlcs_run = {}

    def mlcs(n, seed, snr=40.0):
        """Light curves drawn from sncosmo's own MLCS2k2 model: (table, true mu, Delta, A_V, the model)."""
        import sncosmo

        m = sncosmo.Model(
            "mlcs2k2",
            effects=[sncosmo.CCM89Dust(), sncosmo.CCM89Dust()],
            effect_names=["host", "mw"],
            effect_frames=["rest", "obs"],
        )
        m.set(hostr_v=1.9, mwr_v=3.1)
        rng, rows, truth = np.random.default_rng(seed), [], []
        for i in range(n):
            zi, ebv = rng.uniform(0.02, 0.1), rng.uniform(0.01, 0.1)
            mu_i, delta, av = mu_astropy(np.array([zi, 0.5]), 0.3)[0], rng.uniform(-0.25, 0.5), rng.exponential(0.33)
            m.set(z=zi, t0=60000.0, delta=delta, hostebv=av / 1.9, mwebv=ebv, amplitude=10 ** (-0.4 * mu_i))
            t = 60000.0 + np.arange(-9, 42, 3.0) * (1 + zi)
            for b in ("sdssg", "sdssr", "sdssi"):
                f = m.bandflux(b, t, zp=27.5, zpsys="ab")
                e = np.full(len(t), f.max() / snr)
                rows.append(
                    pd.DataFrame(
                        dict(name=f"SN{i:03d}", z=zi, mjd=t, band=b, flux=f + rng.normal(0, e), fluxerr=e)
                    ).assign(zp=27.5, zpsys="ab", mwebv=ebv)
                )
            truth.append((mu_i, delta, av))
        return pd.concat(rows, ignore_index=True), np.array(truth), m

    @check(S11, "Distance, shape and dust of 60 simulated supernovae", "the values used in the simulation")
    def _():
        table, truth, _m = mlcs(60, 21)
        table.to_csv(tmp / "mlcs.csv", index=False)
        mlcs_run["result"] = sncov.run([str(tmp / "mlcs.csv")], direct, fit_cosmo=False)
        t = mlcs_run["result"].lc_fits
        assert list(t["name"]) == sorted(table["name"].unique())
        p = np.column_stack(
            [(t[c] - truth[:, k]) / t[c + "_err"] for k, c in enumerate(("mu", "mlcs_delta", "mlcs_av"))]
        )
        mean, width = p.mean(0), p.std(0, ddof=1)
        return bool(np.all(np.abs(mean) < 0.45) and np.all(np.abs(width - 1) < 0.35)), (
            "pull (error/quoted error) mean and width: "
            + ", ".join(f"{n} {a:+.2f} and {b:.2f}" for n, a, b in zip(("μ", "Δ", "A_V"), mean, width, strict=True))
            + f"; mean error of μ {np.mean(t['mu'] - truth[:, 0]):+.4f} mag"
        )

    @check(S11, "Mean and 3x3 covariance of one fit", "brute-force sum over 4 numbers with sncosmo's own fluxes")
    def _():
        table, _t, m = mlcs(2, 5)
        table.to_csv(tmp / "two.csv", index=False)
        f = sncov.run([str(tmp / "two.csv")], direct, fit_cosmo=False).lc_fits.set_index("name").loc["SN000"]
        table = table[table["name"] == "SN000"]
        m.set(z=f["z"], mwebv=table["mwebv"].iloc[0], amplitude=1.0)
        y, iv = table["flux"].to_numpy(), 1 / table["fluxerr"].to_numpy() ** 2
        axis = lambda k, n, lo=-np.inf: np.linspace(max(lo, f[k] - 5 * f[k + "_err"]), f[k] + 5 * f[k + "_err"], n)
        t0s, ds, avs, mus = (
            axis("t0", 11),
            axis("mlcs_delta", 13),
            axis("mlcs_av", 25, 0.0),
            axis("mu", 61),
        )
        a = 10 ** (-0.4 * mus)
        lnp = np.empty((len(t0s), len(ds), len(avs), len(mus)))
        for i, t0 in enumerate(t0s):
            for j, d in enumerate(ds):
                for k, av in enumerate(avs):
                    m.set(t0=t0, delta=d, hostebv=av / 1.9)
                    g = m.bandflux(table["band"].to_numpy(), table["mjd"].to_numpy(), zp=27.5, zpsys="ab")
                    chi2 = np.sum(y * y * iv) - 2 * a * np.sum(g * y * iv) + a * a * np.sum(g * g * iv)
                    lnp[i, j, k] = -0.5 * chi2 - av / 0.33
        w = np.exp(lnp - lnp.max())
        for ax in range(4):  # trapezoid rule: half weight at both ends
            s = [slice(None)] * 4
            for end in (0, -1):
                s[ax] = end
                w[tuple(s)] *= 0.5
        w /= w.sum()
        x = np.stack([q.ravel() for q in np.meshgrid(t0s, ds, avs, mus, indexing="ij")])[[3, 1, 2]]
        mean = x @ w.ravel()
        V = ((x - mean[:, None]) * w.ravel()) @ (x - mean[:, None]).T
        ours = f[["mu", "mlcs_delta", "mlcs_av"]].to_numpy(float)
        ov = np.array(
            [
                [f["mu_err"] ** 2, f["cov_mu_delta"], f["cov_mu_av"]],
                [f["cov_mu_delta"], f["mlcs_delta_err"] ** 2, f["cov_delta_av"]],
                [f["cov_mu_av"], f["cov_delta_av"], f["mlcs_av_err"] ** 2],
            ]
        )
        s = np.sqrt(np.diag(V))
        dm, dv = np.max(np.abs(ours - mean) / s), np.max(np.abs(ov - V) / np.outer(s, s))
        return dm < 0.05 and dv < 0.05, (
            f"{lnp.size:,} grid points: means differ by at most {dm:.3f} of their error, the covariances by "
            f"{dv:.3f} (as a correlation); μ {ours[0]:.4f} ± {np.sqrt(ov[0, 0]):.4f}, by brute force {mean[0]:.4f} ± {s[0]:.4f}"
        )

    @check(S11, "Matrix 2 of direct distances: every entry", "the same terms calculated in NumPy")
    def _():
        c = mlcs_run["result"].covariance
        t = c.table
        zz, slope = t["z"].to_numpy(), dmudz(t["z"].to_numpy())
        P = np.diag(t["mu_err"].to_numpy() ** 2 + 0.10**2 + (0.055 * zz) ** 2 + (slope * (1 + zz) * 250 / C_KMS) ** 2)
        dust = 0.05 * t["mwebv"].to_numpy() * t["dmu_debv"].to_numpy()
        P += 0.01**2 + o(slope * 4e-5, slope * 4e-5) + o(dust, dust)
        return close(c.cov, P, 1e-8) and c.validation.passed, f"{c.n}x{c.n}, {maxdiff(c.cov, P)} mag²"

    @check(S11, "Real CfA3 light curves: direct distances", "Pantheon+'s published distances of the same supernovae")
    def _():
        if QUICK:
            raise Skip("--quick")
        F = DATA / "A_raw_lightcurves/PantheonPlus_CfA3"
        P = DATA / "C_distances/PantheonPlus/Pantheon+SH0ES.dat"
        need(F, P)
        cfg = Config.from_yaml(F / "cfa3_config.yaml")
        cfg.lightcurve.method = "direct"
        r = sncov.run([str(F / "CfA3_DJ20_lightcurves.zip")], cfg, fit_cosmo=False)
        t = r.covariance.table.copy()
        pub = pd.read_csv(P, sep=r"\s+")
        pub = pub[pub.IDSURVEY.isin([63, 64])].copy()
        norm = lambda s: s.astype(str).str.lower().str.replace(r"^sn", "", regex=True)
        t["k"], pub["k"] = norm(t["name"]), norm(pub.CID)
        j = t.merge(pub.drop_duplicates("k"), on="k")
        d = j["mu"] - j["MU_SH0ES"]
        d = d - d.median()  # the zero point of the direct method is a convention
        robust = 1.4826 * d.abs().median()
        slope, _c = np.polyfit(np.log10(j["z"]), d, 1)
        return len(j) > 40 and robust < 0.15 and abs(slope) < 0.15 and r.covariance.validation.passed, (
            f"{r.covariance.n} supernovae, valid matrix; {len(j)} in common: they scatter by {robust:.3f} mag (robust) or "
            f"{d.std():.3f} mag (standard deviation) around Pantheon+'s distances, trend with redshift "
            f"{slope:+.3f} mag per factor 10 in z"
        )

    # ================================================================== 12. a new telescope
    S12 = "12. A new telescope with its own filter curves"

    @check(S12, "m_B, x1, c through invented filters (command line, --filters)", "the values used in the simulation")
    def _():
        import sncosmo

        d = tmp / "filters"
        d.mkdir()
        own = {}
        for b, (centre, half) in {"g": (4900, 500), "r": (6300, 700), "i": (8000, 650)}.items():
            w = np.linspace(centre - half - 200, centre + half + 200, 91)
            q = 0.4 / (1 + np.exp((np.abs(w - centre) - half) / 35.0)) * (1 + 0.2 * (w - centre) / half)
            np.savetxt(d / f"{b}.dat", np.column_stack([w, q]))
            own[b] = sncosmo.Bandpass(w, q, name=f"own_{b}")
        model, rng, rows, truth = sncosmo.Model("salt3"), np.random.default_rng(8), [], []
        for i in range(12):
            zi, x1, c = rng.uniform(0.03, 0.12), rng.normal(0, 1), rng.normal(0, 0.08)
            mb = mu_astropy(np.array([zi, 0.5]), 0.3)[0] + M0 - A * x1 + B * c
            # sncov gives m_B on the SNANA scale, 0.27 mag brighter than sncosmo's
            model.set(z=zi, t0=60000, x0=10 ** (-0.4 * (mb + 0.27 - 10.635)), x1=x1, c=c)
            t = 60000 + np.arange(-12, 40, 3.0) * (1 + zi)
            for b, band in own.items():
                f = model.bandflux(band, t, zp=27.5, zpsys="ab")
                e = np.full(len(t), f.max() / 60)
                rows.append(
                    pd.DataFrame(dict(name=f"T{i:02d}", z=zi, mjd=t, band=b, flux=f + rng.normal(0, e), fluxerr=e))
                )
            truth.append((mb, x1, c))
        pd.concat(rows).assign(zp=27.5, zpsys="ab").to_csv(tmp / "own.csv", index=False)
        truth = np.array(truth)
        p = {}
        for label, extra in {"own": ["--filters", *(d / f"{b}.dat" for b in own)], "SDSS": []}.items():
            rc, s = cli("build", tmp / "own.csv", "-o", tmp / label, "--no-cuts", "--no-report", "--no-figures", *extra)
            assert rc == 0, s[-400:]
            t = pd.read_csv(tmp / label / "lightcurve_fits.csv").set_index("name").sort_index()
            p[label] = np.column_stack([t[k] - truth[:, i] for i, k in enumerate(("mb", "x1", "c"))])
            if label == "own":
                err = t[["mb_err", "x1_err", "c_err"]].to_numpy()
        pull = p["own"] / err
        good, wrong = np.abs(p["own"].mean(0)), np.abs(p["SDSS"].mean(0))
        return bool(np.all(np.abs(pull.mean(0)) < 0.9) and np.abs(pull).max() < 4 and wrong[2] > 3 * good[2]), (
            f"12 supernovae: mean error m_B {good[0]:.3f} mag, x1 {good[1]:.3f}, colour {good[2]:.3f} mag, all within their "
            f"errors; with the curves of another telescope (SDSS) the colour is wrong by {wrong[2]:.3f} mag"
        )

    # ================================================================== 13. simulated surveys
    S13 = "13. Does Matrix 2 describe the errors that really occur?"

    @check(S13, "100,000 simulated surveys, 80 supernovae each", "the measured covariance of the distance errors")
    def _():
        sys.path.insert(0, str(ROOT / "tests"))
        import simulated_surveys as sim

        t, S, who = sim.true_supernovae()
        E, C = sim.measured_covariance(t, S, who), sim.matrix_2(t)
        ratio, p = np.diag(E) / np.diag(C), sim.pulls(E, C)
        wrong = sim.mismatch(E, sim.matrix_2(t, leave_out=["calibration"]))
        iu = np.triu_indices(len(C), 1)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
        for a, x, y, name in (
            (ax[0], np.diag(C), np.diag(E), "Diagonal: error² of each supernova"),
            (ax[1], C[iu], E[iu], "Off-diagonal: shared error of every pair"),
        ):
            a.plot(x * 1e3, y * 1e3, ".", ms=4, color="#2a78d6")
            line = [min(x.min(), y.min()) * 1e3, max(x.max(), y.max()) * 1e3]
            a.plot(line, line, "-", color="#52514e", lw=1)
            a.set(xlabel="Matrix 2 [10⁻³ mag²]", ylabel="measured in the simulations [10⁻³ mag²]", title=name)
        png("100,000 simulated surveys: the errors that occurred against the errors Matrix 2 claims.", fig)
        return abs(ratio.mean() - 1) < 0.005 and sim.mismatch(E, C) < 1.5 and wrong > 10, (
            f"variances: measured/claimed {ratio.mean():.4f} (range {ratio.min():.3f} to {ratio.max():.3f}); shared errors: "
            f"pull width {p.std():.2f} (1 = perfect); without the calibration term the mismatch is {wrong:.0f} times too large"
        )

    @check(S13, "α, β fitted again in every simulated survey (level B)", "the true α, β and the true distances")
    def _():
        from sncov.covariance import build_covariance
        from sncov.etacov import build_eta_covariance
        from sncov.paramfit import fit_alpha_beta
        from sncov.schema import DataLevel

        rng, n, surveys = np.random.default_rng(12), 120, 40 if QUICK else 150
        z = np.sort(rng.uniform(0.02, 0.8, n))
        x1, c, ebv = rng.normal(0, 1, n), rng.normal(0, 0.09, n), np.abs(rng.normal(0.03, 0.02, n))
        site = np.searchsorted([0.1, 0.4], z)
        s = np.column_stack([0.03 + 0.05 * z, 0.15 + 0.4 * z, 0.02 + 0.03 * z])
        S = s[:, :, None] * s[:, None, :] * np.array([[1, 0.1, 0.5], [0.1, 1, 0.1], [0.5, 0.1, 1]])
        L, truth, slope = np.linalg.cholesky(S), mu_astropy(z, 0.3), dmudz(z)
        cfg, out, sq, twice = Config(), [], [], []
        for _i in range(surveys):
            e = np.einsum("nij,nj->ni", L, rng.normal(size=(n, 3)))
            dust = rng.normal(0, 0.05) * ebv
            T = pd.DataFrame(
                dict(
                    name=[f"S{i}" for i in range(n)],
                    survey=np.array(["LOW", "MID", "HIGH"])[site],
                    z=z + rng.normal(size=n) * (1 + z) * 250 / C_KMS + rng.normal(0, 1e-4, n) + rng.normal(0, 4e-5),
                    zerr=1e-4,
                    mb=truth + M0 - A * x1 + B * c + e[:, 0] + rng.normal(0, 0.1, n) + rng.normal(size=n) * 0.055 * z
                    + rng.normal(0, 0.01, 3)[site] + 4.1 * dust,
                    x1=x1 + e[:, 1],
                    c=c + e[:, 2] + dust,
                    mb_err=s[:, 0], x1_err=s[:, 1], c_err=s[:, 2], mwebv=ebv,
                    cov_mb_x1=S[:, 0, 1], cov_mb_c=S[:, 0, 2], cov_x1_c=S[:, 1, 2],
                )
            )  # fmt: skip
            eta = build_eta_covariance(build_covariance(T, DataLevel.SALT, cfg), cfg)
            f = fit_alpha_beta(eta, cfg.fit, cfg.standardization, cfg.fiducial)
            a, b = f.params["alpha"], f.params["beta"]
            d = eta.mu(a, b, M0) - (truth + slope * (T["z"].to_numpy() - z))
            V, again = np.diag(eta.cov(a, b)), T.x1**2 * f.errors["alpha"] ** 2 + T.c**2 * f.errors["beta"] ** 2
            sq.append(np.mean(d**2 / V))
            twice.append(np.mean(d**2 / (V + again)))  # if the errors of alpha and beta were added as well
            out.append((a, b, f.errors["alpha"], f.errors["beta"]))
        v = np.array(out)
        m, sd = v[:, :2].mean(0), v[:, :2].std(0, ddof=1)
        pull = (v[:, :2] - [A, B]) / v[:, 2:]
        off, r, dr = (m - [A, B]) / (sd / surveys**0.5), np.mean(sq), np.std(sq) / surveys**0.5
        return bool(np.all(np.abs(off) < 3.5) and np.all(np.abs(pull.std(0) - 1) < 0.25) and abs(r - 1) < 0.06), (
            f"{surveys} surveys of {n} supernovae: α {m[0]:.4f} ± {sd[0] / surveys**0.5:.4f} (true {A}), β {m[1]:.3f} ± "
            f"{sd[1] / surveys**0.5:.3f} (true {B}); pull widths {pull[:, 0].std():.2f} and {pull[:, 1].std():.2f}; "
            f"(distance error)² / Matrix 2 = {r:.3f} ± {dr:.3f}, and {np.mean(twice):.3f} if the errors of α, β were added as well"
        )

    # ================================================================== 14. further options
    S14 = "14. Further ways to give the data"

    @check(S14, "Published α, β with their errors", "outer products x1 x1ᵀ σ_α² + c cᵀ σ_β² in NumPy")
    def _():
        cfg = copy.deepcopy(base)
        a = run_at_settings([str(ref_csv)], cfg, fit_cosmo=False).covariance.cov
        cfg.standardization.alpha_err, cfg.standardization.beta_err = 0.006, 0.075
        b = run_at_settings([str(ref_csv)], cfg, fit_cosmo=False).covariance.cov
        x, c = df.x1.to_numpy(), df.c.to_numpy()
        P = a + 0.006**2 * o(x, x) + 0.075**2 * o(c, c)
        return close(b, P, 1e-12), maxdiff(b, P) + " mag²"

    @check(S14, "A supplied 3N x 3N matrix of (m_B, x1, c)", "A C Aᵀ calculated in NumPy")
    def _():
        few = df.head(40)
        few.to_csv(tmp / "few.csv", index=False)
        n = len(few)
        rng = np.random.default_rng(4)
        G = rng.normal(size=(3 * n, 3 * n + 20)) * np.tile([0.05, 0.3, 0.03], n)[:, None]
        eta = G @ G.T / G.shape[1]
        np.save(tmp / "eta.npy", eta)
        cfg = copy.deepcopy(base)
        cfg.systematics = []
        c = run_at_settings([str(tmp / "few.csv"), str(tmp / "eta.npy")], cfg, fit_cosmo=False).covariance
        J = np.kron(np.eye(n), np.array([[1.0, A, -B]]))
        P = J @ eta @ J.T
        lc = c.stat_components["light_curve"]
        return close(lc, P, 1e-12), f"{3 * n}x{3 * n} matrix given, {n}x{n} light-curve part: {maxdiff(lc, P)} mag²"

    @check(
        S14,
        "Heliocentric redshifts turned into CMB redshifts",
        "Pantheon+'s published zCMB, and Astropy's dipole direction",
    )
    def _():
        from astropy.coordinates import SkyCoord

        from sncov.cosmo import CMB_DIPOLE, helio_to_cmb

        P = DEMO / "D_merge_with_pantheon/Pantheon+SH0ES.dat"
        need(P)
        t = pd.read_csv(P, sep=r"\s+")
        d = np.abs(helio_to_cmb(t.zHEL.to_numpy(), t.RA.to_numpy(), t.DEC.to_numpy()) - t.zCMB.to_numpy())
        raw = np.abs(t.zHEL - t.zCMB).median()
        where = SkyCoord(l=264.021, b=48.253, unit="deg", frame="galactic").icrs  # Planck 2018
        sep = where.separation(SkyCoord(CMB_DIPOLE[1], CMB_DIPOLE[2], unit="deg")).deg
        return np.median(d) < 1e-5 and d.max() < 2e-5 and sep < 0.01, (
            f"{len(t)} supernovae: median difference {np.median(d):.1e}, largest {d.max():.1e} (without the conversion "
            f"{raw:.1e}); dipole direction agrees to {sep:.4f}°"
        )

    @check(S14, "σ_int per survey and α, β fitted together", "χ²/dof = 1 for every survey, calculated in NumPy")
    def _():
        cfg = Config()
        cfg.standardization.sigma_int = "fit"
        r = sncov.run([str(ref_csv)], cfg)
        c, f = r.covariance, r.cosmology
        rows, res = [], f.residuals
        for s in pd.unique(c.table["survey"]):
            k = (c.table["survey"] == s).to_numpy()
            if k.sum() >= 5:
                rows.append((s, np.sum(res[k] ** 2 / np.diag(c.cov_stat)[k]) / (k.sum() - 2 * k.sum() / len(k))))
        worst = max(abs(x - 1) for _s, x in rows)
        return worst < 0.05 and r.alpha_beta["source"] == "fitted", ", ".join(f"{s}: {x:.3f}" for s, x in rows)

    # ================================================================== report
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    part = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--part-file=")), None)
    if part:
        Path(part).write_text(json.dumps([RESULTS, FIGS]), encoding="utf-8")
        return 0
    return finish(sncov.__version__)


def run_parts():
    """Every section, in three processes at the same time; then one report."""
    with tempfile.TemporaryDirectory() as d:
        files = [Path(d) / f"{i}.json" for i in range(len(PARTS))]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
        jobs = [
            subprocess.Popen(
                [sys.executable, __file__, f"--sections={p}", f"--part-file={f}"] + ["--quick"] * QUICK, env=env
            )
            for p, f in zip(PARTS, files, strict=True)
        ]
        for p, j, f in zip(PARTS, jobs, files, strict=True):
            if j.wait() or not f.exists():
                RESULTS.append(
                    dict(
                        section=f"{p}. sections that stopped early",
                        check="run",
                        compared_with="-",
                        result="FAIL",
                        evidence=f"the process ended with code {j.returncode}",
                        seconds=0,
                    )
                )
                continue
            r, figs = json.loads(f.read_text(encoding="utf-8"))
            RESULTS.extend(r)
            FIGS.update(figs)
    sys.path.insert(0, str(ROOT / "src"))
    import sncov

    return finish(sncov.__version__)


def finish(version):
    write_report(version)
    R = pd.DataFrame(RESULTS)
    n = R.result.value_counts()
    print(
        f"\n{n.get('PASS', 0)} passed, {n.get('FAIL', 0)} failed, {n.get('SKIPPED', 0)} skipped\nReport: {OUT / 'validation_report.html'}"
    )
    return 1 if n.get("FAIL", 0) else 0


def write_report(version):
    R = pd.DataFrame(RESULTS)
    R.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
    n = R.result.value_counts()
    e = html.escape
    parts = []
    for sec, g in R.groupby("section", sort=False):
        rows = "".join(
            f"<tr><td class='{r.result}'>{r.result}</td><td>{e(r.check)}</td><td>{e(r.compared_with)}</td><td>{e(r.evidence)}</td></tr>"
            for r in g.itertuples()
        )
        parts.append(f"<h2>{e(sec)}</h2>")
        parts.append(
            f"<div class='wrap'><table><tr><th>Result</th><th>What was checked</th><th>Compared with</th><th>Evidence</th></tr>{rows}</table></div>"
        )
        if sec.startswith("1."):
            parts += [
                f"<figure><img alt='{e(k)}' src='data:image/png;base64,{v}'><figcaption>{e(k)}</figcaption></figure>"
                for k, v in FIGS.items()
            ]
    (OUT / "validation_report.html").write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Validation report: SN Covariance Toolkit</title><style>
body{{font:15px/1.5 system-ui,Segoe UI,sans-serif;max-width:1180px;margin:0 auto;padding:28px 20px;color:#0b0b0b;background:#fcfcfb}}
h1{{font-size:26px;margin:0}} h2{{font-size:18px;margin:34px 0 10px}} .wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid #e1e0d9}} th{{color:#52514e;font-weight:600}}
td:first-child{{font-weight:700;white-space:nowrap}} .PASS{{color:#006300}} .FAIL{{color:#b3261e}} .SKIPPED{{color:#7a5a00}}
td:nth-child(2){{width:25%}} td:nth-child(3){{width:22%;color:#52514e}} figure{{margin:22px 0}} img{{max-width:100%}} figcaption{{color:#52514e;font-size:13px}}
.sum{{font-size:18px;margin:10px 0 4px}} .lim{{border-top:1px solid #e1e0d9;margin-top:36px}}</style>
<h1>Validation report: Supernova Covariance Toolkit</h1>
<p class="sum"><b>{n.get("PASS", 0)} passed, {n.get("FAIL", 0)} failed, {n.get("SKIPPED", 0)} skipped</b></p>
<p>Made on {time.strftime("%d %B %Y, %H:%M")} with sncov {e(version)}, Python {platform.python_version()}, NumPy {np.__version__}.
Every expected value comes from a formula written separately (NumPy, SciPy, Astropy), a simulation with a known answer, or a published result.
Repeat it with <code>python tools/validate_all.py</code>.</p>
{"".join(parts)}
<div class="lim"><h2>What this does not show</h2><ul>
<li>The systematic part is only as realistic as the systematic errors supplied. The general default values do not reproduce the Pantheon+ systematics;
the close match above uses Pantheon+'s own error columns and systematic matrices.</li>
<li>Selection bias is not calculated, only applied when the table provides it.</li>
<li>Outliers and non-Ia supernovae are not removed automatically beyond the quality cuts.</li></ul></div></html>""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    sys.exit(main() if ONLY else run_parts())
