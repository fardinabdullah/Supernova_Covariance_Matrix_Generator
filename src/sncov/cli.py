"""Command-line interface.

    sncov inspect   FILE ...            show detected format, level and column mapping
    sncov build     FILE ... -o OUT     build the covariance (all outputs + report)
    sncov validate  MATRIX [--repair]   check a covariance matrix
    sncov view      MATRIX [--table T]  print a window (max 10x10) of the matrix values
    sncov config    [-o FILE]           write a commented configuration template
    sncov simulate  -o DIR              write a demo dataset in several formats
    sncov app                           launch the web interface
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

from . import __version__


def _cfg(args):
    from .config import Config
    cfg = Config.from_yaml(args.config) if getattr(args, "config", None) else Config()
    for m in getattr(args, "map", None) or []:
        if "=" not in m:
            raise SystemExit(f"--map expects canonical=source, got '{m}'")
        k, v = m.split("=", 1)
        cfg.columns[k.strip()] = v.strip()
    if getattr(args, "no_cuts", False):
        cfg.cuts.enabled = False
    return cfg


def cmd_inspect(args) -> int:
    from .readers import LoadedMatrix, load
    from .schema import missing_for, DataLevel
    from .validation import validate
    cfg = _cfg(args)
    for f in args.files:
        print(f"\n=== {f}")
        for item in load(f, overrides=cfg.columns, prefer=cfg.prefer_level):
            print("  " + item.summary())
            if isinstance(item, LoadedMatrix):
                print("  " + validate(item.matrix).summary())
                continue
            if item.mapping:
                print("  column mapping:")
                for src, canon in item.mapping.items():
                    if src != canon:
                        print(f"    {src:>22} -> {canon}")
                    else:
                        print(f"    {src:>22}    (canonical)")
            other = [c for c in item.df.columns if c not in item.mapping.values()]
            if other:
                print(f"  unmapped columns (kept): {', '.join(map(str, other[:30]))}")
            if item.level is DataLevel.UNKNOWN:
                print(f"  missing for level B: {missing_for(item.df, DataLevel.SALT)}")
                print(f"  missing for level C: {missing_for(item.df, DataLevel.DISTANCE)}")
            if item.level is DataLevel.LIGHTCURVE:
                for lc in item.lightcurves[:10]:
                    print(f"    {lc.name}: {len(lc.data)} points, bands {lc.bands}, z={lc.meta.get('z', lc.meta.get('zhel', '?'))}")
                if len(item.lightcurves) > 10:
                    print(f"    ... {len(item.lightcurves) - 10} more")
    return 0


def cmd_build(args) -> int:
    from .pipeline import PipelineError, run
    cfg = _cfg(args)
    if getattr(args, "no_fit", False):
        cfg.fit.enabled = False
    if getattr(args, "keep_alpha_beta", False):
        cfg.fit.use_fitted_alpha_beta = False
    if getattr(args, "m_prior", None):
        cfg.fit.M_prior = list(args.m_prior)
    if args.wcdm:
        cfg.fit.model = "wCDM"

    def prog(msg, frac):
        print(f"[{'%3d' % int(100 * frac) if frac is not None else '...'}%] {msg}", flush=True)

    import time
    from .timing import format_seconds
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    t0 = time.perf_counter()
    try:
        res = run(args.files, cfg, metadata=args.meta, base=args.base, supplied_matrix=args.supplied_matrix,
                  fit_cosmo=not args.no_cosmo, cosmo_model="wCDM" if args.wcdm else "LCDM", progress=prog)
    except PipelineError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    files = res.export(args.output, formats=formats, report=not args.no_report, figures=not args.no_figures)
    res.wall_seconds = time.perf_counter() - t0
    v = res.covariance.validation
    print(f"\nN = {res.covariance.n} supernovae   {v.summary()}")
    print(res.covariance.error_budget().to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if res.scatter_fit is not None:
        print("\n" + res.scatter_fit.summary())
    if res.param_fit is not None:
        pf = res.param_fit
        print(f"\nParameter fit ({pf.model}, {pf.n_sn} SNe, chi2/dof = {pf.chi2_red:.3f}, H0 from: {pf.h0_method})")
        print(pf.table().to_string(index=False, float_format=lambda x: f"{x:.5g}"))
        for n in pf.notes:
            print(f"  {n}")
    if res.alpha_beta:
        ab = res.alpha_beta
        print(f"\nDistances and matrix use alpha = {ab['alpha']:.4f}, beta = {ab['beta']:.4f} (from the "
              + ("fit)" if ab["source"] == "fitted" else "settings)"))
    print(f"\nwrote {len(files)} products to {Path(args.output).resolve()}")
    for k, p in files.items():
        print(f"  {k:>14}: {Path(p).name}")
    steps = " · ".join(f"{k} {format_seconds(s)}" for k, s in res.timings.items() if s >= 0.005)
    print(f"\nDone in {format_seconds(res.wall_seconds)}\n  {steps}")
    return 0 if v.passed else 1


def cmd_validate(args) -> int:
    from .export import write_cov
    from .readers import LoadedMatrix, load
    from .validation import nearest_psd, validate
    mats = [m for m in load(args.matrix, matrix_is_inverse=args.inverse) if isinstance(m, LoadedMatrix)]
    if not mats:
        print("no matrix found", file=sys.stderr)
        return 2
    rc = 0
    for m in mats:
        r = validate(m.matrix)
        print(m.summary()); print(r.summary())
        for msg in r.messages:
            print("  - " + msg)
        if not r.passed:
            rc = 1
            if args.repair:
                R, info = nearest_psd(m.matrix)
                write_cov(args.repair, R)
                print(f"repaired matrix written to {args.repair}: {info}")
    return rc


def cmd_view(args) -> int:
    """Print a window (max 10 x 10) of a covariance matrix with SN labels."""
    import numpy as np
    from .readers import LoadedMatrix, LoadedTable, load
    from .viewer import format_window, matrix_window, order_index
    mats = [m for m in load(args.matrix) if isinstance(m, LoadedMatrix)]
    if not mats:
        print("no matrix found", file=sys.stderr)
        return 2
    C = mats[0].matrix
    n = C.shape[0]
    names = [str(i) for i in range(n)]
    z = None
    if args.table:
        tabs = [t for t in load(args.table, prefer="C") if isinstance(t, LoadedTable)]
        if tabs and len(tabs[0].df) == n:
            df = tabs[0].df
            names = df["name"].astype(str).tolist() if "name" in df.columns else names
            z = df["z"].to_numpy() if "z" in df.columns else None
        else:
            print(f"warning: table rows do not match N={n}; using indices", file=sys.stderr)
    order = order_index(z, n, "z" if args.sort_z else "input")
    row = args.row
    if args.sn:
        names_o = np.asarray(names)[order]
        hit = np.where(names_o == args.sn)[0]
        if not hit.size:
            print(f"supernova '{args.sn}' not found", file=sys.stderr)
            return 2
        row = int(hit[0]) - args.size // 2
    W = matrix_window(C, names, row, args.col, args.size,
                      "correlation" if args.correlation else "covariance", order)
    print(format_window(W))
    if args.csv:
        W.to_csv(args.csv, float_format="%.10e")
        print(f"window written to {args.csv}")
    return 0


def cmd_config(args) -> int:
    text = resources.files("sncov").joinpath("data/default_config.yaml").read_text(encoding="utf-8")
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text)
    return 0


def cmd_simulate(args) -> int:
    from .simulate import simulate_distance_table, simulate_salt_sample
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = simulate_salt_sample(seed=args.seed)
    df.to_csv(out / "demo_salt_params.csv", index=False)
    # SNANA FITRES flavour of the same data
    with open(out / "demo_salt_params.FITRES", "w") as f:
        f.write("# simulated SNANA-style FITRES file\nVARNAMES: " + " ".join(df.columns) + "\n")
        for _, r in df.iterrows():
            f.write("SN: " + " ".join(str(v) for v in r.values) + "\n")
    dist = simulate_distance_table(df)
    dist.to_csv(out / "demo_hubble_diagram.txt", sep=" ", index=False)
    # Union2.1-style header-less file
    dist[["name", "z", "mu", "sigma_mu"]].assign(p=0.5).to_csv(out / "demo_union_style.txt", sep="\t",
                                                               index=False, header=False)
    print(f"wrote demo files to {out.resolve()}")
    if args.lightcurves:
        from .simulate import simulate_lightcurves
        lc = simulate_lightcurves(n=args.lightcurves, seed=args.seed)
        lc.to_csv(out / "demo_lightcurves.csv", index=False)
        print(f"  + demo_lightcurves.csv ({args.lightcurves} SNe)")
    return 0


def cmd_app(args) -> int:
    app = Path(__file__).with_name("app.py")
    exe = shutil.which("streamlit")
    cmd = [exe, "run", str(app)] if exe else [sys.executable, "-m", "streamlit", "run", str(app)]
    cmd += ["--server.port", str(args.port)]
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sncov", description="Type Ia supernova distance covariance toolkit")
    p.add_argument("--version", action="version", version=f"sncov {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect", help="show how files are interpreted")
    s.add_argument("files", nargs="+")
    s.add_argument("--config"); s.add_argument("--map", action="append", metavar="CANON=SOURCE")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("build", help="build the covariance matrix")
    s.add_argument("files", nargs="+", help="data files: light curves, SALT tables, distance tables, matrices, zip")
    s.add_argument("-o", "--output", default="sncov_output")
    s.add_argument("-c", "--config", help="YAML configuration (see `sncov config`)")
    s.add_argument("--meta", action="append", help="metadata table (name, z, mwebv, ...) for light curves")
    s.add_argument("--base", nargs=2, metavar=("TABLE", "COV"), help="published sample to merge with")
    s.add_argument("--supplied-matrix", default="auto", choices=["auto", "total", "systematic", "ignore"])
    s.add_argument("--map", action="append", metavar="CANON=SOURCE", help="force a column mapping, e.g. z=zcmb")
    s.add_argument("--formats", default="cov,npz,fits", help="any of cov,cov_parts,npz,fits,csv (cov_parts = stat/sys as text; csv = labelled N x N)")
    s.add_argument("--no-cuts", action="store_true"); s.add_argument("--no-cosmo", action="store_true")
    s.add_argument("--wcdm", action="store_true", help="sanity fit with flat wCDM instead of LCDM")
    s.add_argument("--no-report", action="store_true"); s.add_argument("--no-figures", action="store_true")
    s.add_argument("--no-fit", action="store_true", help="skip the parameter fit (H0, Omega_m, alpha, beta, M)")
    s.add_argument("--keep-alpha-beta", action="store_true",
                   help="build the distances and matrix with alpha, beta from the settings, not the fitted ones")
    s.add_argument("--M-prior", nargs=2, type=float, metavar=("MEAN", "SIGMA"), dest="m_prior",
                   help="prior on M to measure H0 without calibrators, e.g. -19.253 0.027 (SH0ES)")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("validate", help="validate a covariance matrix")
    s.add_argument("matrix"); s.add_argument("--repair", metavar="OUT.cov")
    s.add_argument("--inverse", action="store_true", help="file stores an inverse covariance")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("view", help="print a window (max 10x10) of a covariance matrix")
    s.add_argument("matrix", help="matrix file (.cov, .npz, .fits, ...)")
    s.add_argument("--table", help="SN table in the same row order, for names and redshifts")
    s.add_argument("--row", type=int, default=0, help="first row of the window")
    s.add_argument("--col", type=int, default=None, help="first column (default: same as --row)")
    s.add_argument("--size", type=int, default=10, help="window size, max 10")
    s.add_argument("--sn", help="centre the window on this supernova name (needs --table)")
    s.add_argument("--sort-z", action="store_true", help="order rows by redshift")
    s.add_argument("--correlation", action="store_true", help="show correlation coefficients")
    s.add_argument("--csv", help="also save the window as CSV")
    s.set_defaults(func=cmd_view)

    s = sub.add_parser("config", help="write the commented configuration template")
    s.add_argument("-o", "--output"); s.set_defaults(func=cmd_config)

    s = sub.add_parser("simulate", help="write a demo dataset")
    s.add_argument("-o", "--output", default="demo_data"); s.add_argument("--seed", type=int, default=42)
    s.add_argument("--lightcurves", type=int, default=0, metavar="N", help="also simulate N light curves (needs sncosmo)")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("app", help="launch the web interface")
    s.add_argument("--port", type=int, default=8501); s.set_defaults(func=cmd_app)
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
