"""Write every product of a run to an output directory, including a
self-contained HTML report (figures embedded, no external resources)."""

from __future__ import annotations

import base64
import html
import io
import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Sequence

import numpy as np
import pandas as pd

from . import export, plots

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import RunResult


FIGURES = (
    "hubble_diagram",
    "correlation_matrix",
    "covariance_matrix",
    "error_budget",
    "errors_vs_redshift",
    "eigenvalues",
    "merged_correlation",
)
RESULTS = (  # every file that a run can write
    "covariance_total.cov",
    "covariance_stat.cov",
    "covariance_sys.cov",
    "covariance.npz",
    "covariance.fits",
    "covariance_total.csv",
    "hubble_table.csv",
    "error_budget.csv",
    "removed_by_cuts.csv",
    "lightcurve_fits.csv",
    "lightcurve_failures.csv",
    "merged_covariance.cov",
    "merged_table.csv",
    "covariance_mB_x1_c.npz",
    "covariance_per_supernova.csv",
    "alpha_beta_fit.json",
    "validation.json",
    "provenance.json",
    "config_used.yaml",
    "report.html",
    *(f"figures/{name}.png" for name in FIGURES),
)


def check_output(outdir, inputs: Sequence = ()) -> None:
    """Stop when the results cannot be written to this folder, or would replace an input file of the run."""
    out = Path(outdir).resolve()
    place = next((p for p in (out, *out.parents) if p.exists()), out)  # the folder may not exist yet
    if place.is_file():
        raise ValueError(f"cannot write results to {outdir}: {place.name} is a file, not a folder")
    test = place / f".sncov_{os.getpid()}"
    try:
        test.touch()
        test.unlink()
    except OSError as e:
        raise ValueError(f"cannot write results to {outdir}: {e.strerror}") from None
    old = {out / name for name in RESULTS if (out / name).exists()}
    for p in inputs:
        if Path(p).resolve() in old:
            raise ValueError(f"the results would replace the input file {p}: choose another output folder")
    for p in sorted(old):
        try:
            open(p, "r+b").close()
        except OSError:  # Excel, for example, locks the files it shows
            raise ValueError(f"cannot replace {p}: it is open in another program or write-protected") from None


def clear_results(outdir) -> None:
    """Delete the results of an earlier run, so that a folder never holds a mixture of two. Other files stay."""
    for name in RESULTS:
        (Path(outdir) / name).unlink(missing_ok=True)


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=plots.SURFACE)
    plots.plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_figures(run: "RunResult") -> Dict[str, object]:
    cov, t = run.covariance, run.covariance.table
    zhel = t["zhel"] if "zhel" in t.columns else None
    figs = {
        "hubble_diagram": plots.hubble_diagram(
            t["z"], t["mu"], t["mu_err_total"], run.cosmology, zhel, run.config.fiducial.H0
        ),
        "correlation_matrix": plots.matrix_image(cov.cov, t["z"].to_numpy(), "correlation"),
        "covariance_matrix": plots.matrix_image(cov.cov, t["z"].to_numpy(), "covariance"),
        "error_budget": plots.error_budget(cov.error_budget()),
        "errors_vs_redshift": plots.errors_vs_z(
            t["z"],
            t["mu_err_stat"] if "mu_err_stat" in t else t["mu_err_total"],
            t["mu_err_sys"] if "mu_err_sys" in t else np.zeros(len(t)),
        ),
        "eigenvalues": plots.eigen_spectrum(cov.cov),
    }
    if run.merged is not None:
        figs["merged_correlation"] = plots.matrix_image(
            run.merged.cov, run.merged.table["z"].to_numpy(), "correlation", "Merged sample - correlation"
        )
    return figs


def export_run(
    run: "RunResult", outdir, formats: Sequence[str] = export.DEFAULT_FORMATS, report: bool = True, figures: bool = True
) -> Dict[str, Path]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    cov = run.covariance
    names = cov.names
    files: Dict[str, Path] = {}

    mats = {"cov_total": cov.cov, "cov_stat": cov.cov_stat, "cov_sys": cov.cov_sys}
    comps = {f"stat_{k}": v for k, v in cov.stat_components.items()}
    comps.update({f"sys_{s.name}": s.matrix for s in cov.systematics if s.applied and s.matrix is not None})
    # exact low-rank factors V (C = V V^T) for systematics built from shift vectors
    vecs = {}
    for s in cov.systematics:
        if s.applied and s.matrix is not None and s.vectors:
            V = np.column_stack([np.nan_to_num(v) for v in s.vectors])
            tr = float(np.trace(V @ V.T))
            if tr > 0:
                V = V * np.sqrt(float(np.trace(s.matrix)) / tr)
                if np.allclose(V @ V.T, s.matrix, rtol=1e-9, atol=1e-15):
                    vecs[f"sys_{s.name}"] = V
    comps = export.compact_components(comps, vecs)

    if "cov" in formats:
        files["cov_total"] = export.write_cov(out / "covariance_total.cov", cov.cov)
    if "cov_parts" in formats:  # stat/sys are always inside the .npz and .fits; text copies on request
        files["cov_stat"] = export.write_cov(out / "covariance_stat.cov", cov.cov_stat)
        files["cov_sys"] = export.write_cov(out / "covariance_sys.cov", cov.cov_sys)
    if "npz" in formats:
        files["npz"] = export.write_npz(out / "covariance.npz", {**mats, **comps}, cov.table)
    if "fits" in formats:
        files["fits"] = export.write_fits(
            out / "covariance.fits",
            {**mats, **comps},
            cov.table,
            {"N_SN": cov.n, "LEVEL": run.level.value, "SNCOVVER": run.provenance.get("version")},
        )
    if "csv" in formats:
        files["csv"] = export.write_csv_matrix(out / "covariance_total.csv", cov.cov, names)

    files["table"] = export.write_table(out / "hubble_table.csv", cov.table)
    files["budget"] = export.write_table(out / "error_budget.csv", cov.error_budget())
    if len(run.removed):
        files["removed"] = export.write_table(out / "removed_by_cuts.csv", run.removed)
    if run.lc_fits is not None:
        files["lc_fits"] = export.write_table(out / "lightcurve_fits.csv", run.lc_fits)
        if run.lc_failures is not None and len(run.lc_failures):
            files["lc_failures"] = export.write_table(out / "lightcurve_failures.csv", run.lc_failures)
    if run.merged is not None:
        files["merged_cov"] = export.write_cov(out / "merged_covariance.cov", run.merged.cov)
        files["merged_table"] = export.write_table(out / "merged_table.csv", run.merged.table)
    if run.eta_cov is not None and "npz" in formats:
        # the matrix before alpha and beta: six N x N blocks (JLA form) + the light-curve parameters
        files["eta_cov"] = run.eta_cov.save(out / "covariance_mB_x1_c.npz")
        files["eta_per_sn"] = export.write_table(out / "covariance_per_supernova.csv", run.eta_cov.per_supernova())
    if run.ab_fit is not None and formats:
        files["alpha_beta_fit"] = export.write_json(out / "alpha_beta_fit.json", run.ab_fit.to_dict())
    files["validation"] = export.write_json(
        out / "validation.json",
        {
            "total": cov.validation.to_dict(),
            "repair": cov.repair,
            "merged": run.merged.validation.to_dict() if run.merged else None,
        },
    )
    files["provenance"] = export.write_json(out / "provenance.json", {**run.provenance, "log": run.log})
    files["config"] = out / "config_used.yaml"
    run.config.to_yaml(files["config"])

    figs = make_figures(run) if (figures or report) else {}
    imgs = {}
    if figures:
        fdir = out / "figures"
        fdir.mkdir(exist_ok=True)
        for k, f in figs.items():
            buf = io.BytesIO()
            f.savefig(buf, format="png", dpi=130, facecolor=plots.SURFACE)
            (fdir / f"{k}.png").write_bytes(buf.getvalue())
            imgs[k] = base64.b64encode(buf.getvalue()).decode()
            plots.plt.close(f)
    elif report:
        imgs = {k: _fig_b64(f) for k, f in figs.items()}
    if report:
        files["report"] = out / "report.html"
        files["report"].write_text(render_html(run, imgs), encoding="utf-8")
    return files


# ---------------------------------------------------------------------------
def _table(df: pd.DataFrame, max_rows: int = 200, floatfmt: str = "{:.5g}") -> str:
    if df is None or len(df) == 0:
        return "<p class='muted'>none</p>"
    d = df.head(max_rows)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in d.columns)
    rows = []
    for _, r in d.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                s = floatfmt.format(v) if np.isfinite(v) else "-"
                cells.append(f"<td class='num'>{s}</td>")
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    more = f"<p class='muted'>showing {max_rows} of {len(df)} rows</p>" if len(df) > max_rows else ""
    return f"<div class='tw'><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>{more}"


def _timing_line(run) -> str:
    from .timing import format_seconds

    total = sum(run.timings.values())
    line = f"Total {format_seconds(total)} on {run.provenance.get('host', 'this computer')}"
    return line + ". The figures and this report are timed up to the moment they started being written."


def render_html(run: "RunResult", imgs: Dict[str, str]) -> str:
    cov = run.covariance
    v = cov.validation
    prov = run.provenance
    badge = "<span class='badge ok'>✓ passed</span>" if v.passed else "<span class='badge bad'>✕ failed</span>"
    budget = cov.error_budget().copy()
    budget["variance_fraction"] = (budget["variance_fraction"] * 100).map(lambda x: f"{x:.1f}%")
    syst = pd.DataFrame(
        [
            {
                "systematic": s.name,
                "type": s.type,
                "applied": "yes" if s.applied else "no",
                "rms σ [mag]": s.rms_mag if s.applied else float("nan"),
                "note": s.note or s.doc,
            }
            for s in cov.systematics
        ]
    )
    inputs = pd.DataFrame(prov.get("inputs", []))
    sw = pd.DataFrame([prov.get("software", {})])
    tiles = [
        ("Supernovae in matrix", f"{cov.n}"),
        ("Data level", run.level.value),
        ("Median σ<sub>μ</sub> total", f"{np.median(cov.table['mu_err_total']):.3f} mag"),
        ("Condition number", f"{v.condition_number:.2e}"),
    ]
    tiles_html = "".join(
        f"<div class='tile'><div class='tl'>{a}</div><div class='tv'>{b}</div></div>" for a, b in tiles
    )
    fig_html = "".join(
        f"<figure><img alt='{k.replace('_', ' ')}' src='data:image/png;base64,{b}'/>"
        f"<figcaption>{k.replace('_', ' ').capitalize()}</figcaption></figure>"
        for k, b in imgs.items()
    )
    cosmo = (
        f"<p>{html.escape(run.cosmology.summary())}</p>"
        + (f"<p class='muted'>{html.escape(run.cosmology.reason)}</p>" if run.cosmology.reason else "")
        + "<p class='muted'>This tests the matrix: χ²/dof near 1 means the errors have the right size. It is not a cosmological result; dM is the common zero point of all distances.</p>"
        if run.cosmology
        else "<p class='muted'>not run</p>"
    )
    pf, ab = run.ab_fit, run.alpha_beta
    pfit = ""
    if pf is not None:
        pfit = (
            f"<p>{pf.n_sn} supernovae; χ²/dof = {pf.chi2:.1f}/{pf.ndof} = {pf.chi2_red:.3f}.</p>"
            f"{_table(pf.table(), floatfmt='{:.5g}')}"
            + "".join(f"<p class='muted'>{html.escape(x)}</p>" for x in pf.notes)
        )
    if ab:
        src = "fitted from these data" if ab["source"] == "fitted" else "from the settings"
        pfit += (
            f"<p>The distances and their covariance matrix use α = {ab['alpha']:.4f}, β = {ab['beta']:.4f} ({src}).</p>"
        )
    pfit = pfit or "<p class='muted'>not used: the distances were given or came straight from the light curves</p>"
    merged = ""
    if run.merged is not None:
        m = run.merged
        merged = (
            f"<h2>Merge with published sample</h2><p>{m.n_base} base + {m.n_new} new = {m.n_base + m.n_new} SNe. "
            f"Validation: {html.escape(m.validation.summary())}</p>"
            f"<p>Cross-sample terms from: {html.escape(', '.join(m.cross_terms) or 'none')}</p>"
            f"<ul>{''.join(f'<li>{html.escape(s)}</li>' for s in m.skipped)}</ul>"
        )
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in cov.notes + (run.merged.notes if run.merged else []))
    dups = "".join(f"<li>{html.escape(' = '.join(d))}</li>" for d in cov.duplicates)
    log = html.escape("\n".join(run.log))
    cfg = html.escape(run.config.to_yaml())
    vmsg = "".join(f"<li>{html.escape(m)}</li>" for m in v.messages)
    lc = ""
    if run.lc_fits is not None:
        lc = (
            f"<h2>Light-curve fits</h2><p>{len(run.lc_fits)} fitted, "
            f"{0 if run.lc_failures is None else len(run.lc_failures)} failed "
            f"({'direct distances, model MLCS2k2' if run.method == 'direct' else 'model ' + html.escape(run.config.lightcurve.model)}).</p>"
            + _table(run.lc_failures)
        )

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SN Covariance Report</title>
<style>
:root{{--bg:#fcfcfb;--panel:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--ok:#0b7a0b;--bad:#c62f2f;--accent:#2a78d6}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#1a1a19;--panel:#222220;--ink:#f0efec;--ink2:#c3c2b7;--line:#383835;--ok:#3dbb3d;--bad:#e66767;--accent:#3987e5}}}}
:root[data-theme="dark"]{{--bg:#1a1a19;--panel:#222220;--ink:#f0efec;--ink2:#c3c2b7;--line:#383835;--ok:#3dbb3d;--bad:#e66767;--accent:#3987e5}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:32px 16px 64px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:36px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}}
.muted{{color:var(--ink2)}} .tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:20px 0}}
.tile{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.tl{{font-size:12px;color:var(--ink2);text-transform:uppercase;letter-spacing:.04em}} .tv{{font-size:24px;font-weight:600;margin-top:4px;font-variant-numeric:tabular-nums}}
.badge{{display:inline-block;padding:2px 10px;border-radius:999px;font-size:13px;font-weight:600;border:1px solid currentColor}}
.ok{{color:var(--ok)}} .bad{{color:var(--bad)}}
.tw{{overflow-x:auto;border:1px solid var(--line);border-radius:8px}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}} th{{background:var(--panel);color:var(--ink2);font-weight:600}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px}}
figure{{margin:0;background:#fcfcfb;border:1px solid var(--line);border-radius:10px;padding:8px}} figure img{{width:100%;height:auto;display:block}}
figcaption{{color:#52514e;font-size:12px;padding:4px 6px}}
pre{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;overflow:auto;font-size:12px}}
</style></head><body><main>
<h1>Supernova distance covariance report</h1>
<p class="muted">sncov {html.escape(str(prov.get("version")))} · {html.escape(str(prov.get("timestamp_utc")))} · {html.escape(run.level.label)}</p>
<div class="tiles">{tiles_html}</div>
<h2>Validation {badge}</h2><p>{html.escape(v.summary())}</p><ul>{vmsg}</ul>
<h2>Figures</h2><div class="figs">{fig_html}</div>
<h2>Error budget</h2>{_table(budget)}
<h2>Systematics</h2>{_table(syst)}
<h2>α and β</h2>{pfit}
<h2>Consistency check</h2>{cosmo}
{merged}
{lc}
<h2>Quality cuts</h2><p>{prov.get("n_input")} input rows, {prov.get("n_removed")} removed.</p>{_table(run.removed)}
<h2>Duplicate supernovae</h2>{("<ul>" + dups + "</ul>") if dups else "<p class='muted'>none</p>"}
<h2>Notes</h2><ul>{notes or "<li>none</li>"}</ul>
<h2>Run time</h2><p>{html.escape(_timing_line(run))}</p>{_table(pd.DataFrame([{"step": k, "seconds": round(v, 3)} for k, v in run.timings.items()]))}
<h2>Provenance</h2><h3 class="muted">Inputs</h3>{_table(inputs)}<h3 class="muted">Software</h3>{_table(sw)}
<h2>Run log</h2><pre>{log}</pre>
<h2>Configuration</h2><pre>{cfg}</pre>
</main></body></html>"""
