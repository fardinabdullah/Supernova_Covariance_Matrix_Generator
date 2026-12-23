# sncov — Supernova Distance Covariance Toolkit

`sncov` builds the **N × N covariance matrix of Type Ia supernova distance moduli**
(statistical + systematic) from whatever data a survey hands you — raw light curves,
SALT2/SALT3 fit parameters, or a finished Hubble diagram — in essentially any file
format used in the field. Every matrix is mathematically validated, and every run is
fully reproducible (exact config, input checksums and software versions are saved
with the output).
With the matrix it then fits the **Hubble constant H₀**, the matter density **Ωm**, the
dark-energy parameter **w** and the standardisation coefficients **α, β** (Level A raw light
curves → SALT fits → matrix → parameters, all in one run).

It ships three interfaces over one engine:

| Interface | For | Start with |
|---|---|---|
| **Web app** | researchers uploading new data | `sncov app` |
| **Command line** | pipelines, batch jobs, clusters | `sncov build data.csv -o out/` |
| **Python API** | notebooks, custom analyses | `sncov.run(["data.csv"])` |

---

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

Minimal install (no light-curve fitting, no web app): `pip install -e .`
Optional extras: `lightcurves` (sncosmo + iminuit), `app` (streamlit + plotly), `excel`, `hdf5`, `parquet`, `dev`.

Light-curve fitting downloads the SALT model and filter curves from the sncosmo
data server the first time they are used (they are cached afterwards).

## Quick start

```powershell
sncov inspect demo\B_salt_parameters.FITRES   # see how a file is interpreted
sncov build demo\B_salt_parameters.FITRES -o results
sncov simulate -o sim --lightcurves 5      # write extra simulated files in several formats
sncov app                                  # open the web interface (http://localhost:8501)
sncov view results\covariance_total.cov --table results\hubble_table.csv --size 10   # print matrix values
```

```python
import sncov
res = sncov.run(["my_supernovae.fitres"])      # any supported format
C = res.covariance.cov                         # N x N, mag^2
print(res.covariance.validation.summary())
print(res.covariance.error_budget())
res.export("results/")                         # matrices + table + report.html
```

## Test it with public data

[examples/public_datasets](examples/public_datasets/README.md) has download links for Pantheon+, Union2.1, DES-SN5YR and JLA,
the settings file for each, and the result to expect. Union3 and the demo files are already in this repository.

## What goes in

`sncov` recognises three **data levels** automatically:

| Level | Content | Typical formats |
|---|---|---|
| **A** raw light curves | time, band, flux & error (or mag & error) | CSV/TSV/text, SNANA `.DAT`, SNANA `HEAD`+`PHOT` FITS, FITS tables, `.zip` of many files |
| **B** SALT parameters | z, mB (or x0), x1, c, errors, covariances | CSV, whitespace text, SNANA **FITRES**, JLA `jla_lcparams.txt`, FITS, ECSV, VOTable, NASA/IPAC `.tbl`, HDF5, Parquet, Excel, JSON |
| **C** distances | z, μ, σμ | everything in B, incl. Pantheon+ `.dat`, DES-SN5YR `HD.csv`, header-less Union2.1 |
| matrices | covariance | Pantheon `.cov` (N then N² values), square text, `.npy`, `.npz`, FITS image; JLA 3N×3N (mB, x1, c) |

Column names are matched against a dictionary of the names used by Pantheon+, DES,
JLA, Union, SNANA and common variants (`zHD`/`zcmb`/`z`, `MU`/`MU_SH0ES`/`mu`,
`mBERR`/`dmb`, `COV_x1_c`/`cov_s_c`, …). If a column is not recognised, map it
yourself: `--map z=my_redshift` (CLI), the column selectors (web app), or
`columns:` in the config.

**Raw light curves** are fitted with SALT3 (or SALT2) through sncosmo. Redshifts can
come from the light-curve file header, a `z` column, or a separate metadata table
(`--meta targets.csv`). Map your filter names with `lightcurve.band_map`
(e.g. `{g: desg, r: desr}`) or pick a `band_prefix` (`sdss`, `des`, `lsst`, `ztf`, …).
If your fluxes are not AB, set the magnitude system with `lightcurve.zpsys`, or per filter with `band_zpsys`
(wildcards allowed, e.g. `{"CSP-*": csp, "CFA*": vega2}`): the wrong system biases colours and inflates the scatter.
Fits run in parallel on all cores but one (`n_jobs`), and m_B is reported on the SNANA scale (`snana_mag_offset`).

## What comes out

| File | Content |
|---|---|
| `covariance_total.cov` | Pantheon/SNANA-format matrix (first line N); `_stat.cov` / `_sys.cov` with `--formats ...,cov_parts` |
| `covariance.npz` | total, stat, sys and every component (diagonal ones as `_diag`, low-rank systematics as exact `_vectors` V with C = VVᵀ), plus names, z, μ |
| `covariance.fits` | same, as FITS image HDUs + a `SNTABLE` binary table |
| `covariance_total.csv` | labelled N × N matrix (optional: `--formats ...,csv`) |
| `hubble_table.csv` | per-SN z, μ, σμ (stat / sys / total) and all inputs |
| `error_budget.csv` | RMS contribution of every statistical and systematic term |
| `validation.json` | symmetry, eigenvalues, condition number, Cholesky, repairs |
| `provenance.json` | inputs with SHA-256, software versions, timestamp, run log |
| `config_used.yaml` | the exact configuration — rerun with `-c config_used.yaml` for an identical matrix |
| `report.html` | self-contained report with figures, tables and all of the above |
| `figures/*.png` | Hubble diagram, correlation & covariance maps, error budget, eigen-spectrum |
| `lightcurve_fits.csv`, `removed_by_cuts.csv`, `merged_*` | when applicable |

## Main features

- **Format-agnostic ingestion** with automatic format, header and level detection.
- **SALT3/SALT2 light-curve fitting** (sncosmo) with Milky Way dust, model covariance and
  a two-pass phase-window fit.
- **Full statistical error model**: light-curve covariance propagated through the Tripp
  relation, intrinsic scatter (global or per survey), lensing, peculiar velocities,
  redshift errors, bias-correction errors, and **correlated errors for the same SN
  observed by several surveys**.
- **Systematics framework**: per-survey calibration, coherent redshift offset, Milky Way
  extinction scale, bias-correction scale, any standardisation parameter, user-supplied
  per-SN shifts, or external matrices — each one reported separately.
- **Validation and minimal repair**: symmetry, positive-definiteness, conditioning,
  Cholesky; nearest positive-definite repair (Higham 1988), always reported.
- **Merge mode**: append new supernovae to Pantheon+, DES-SN5YR, … with the cross-sample
  covariance from shared systematics.
- **Matrix value viewer**: inspect the actual numbers through a movable window of up to 10×10
  (covariance or correlation, any component, diagonal or off-diagonal blocks, jump to a SN by name),
  as an annotated heatmap in the web app or with `sncov view` on the command line.
- **Parameter fit: H₀, Ωm, w, α, β, M** with the covariance matrix. α and β are fitted together with the
  cosmology (JLA method): the matrix is kept as six (m_B, x1, c) blocks and rebuilt for every trial α, β.
  H₀ is measured from calibrator supernovae (Cepheid distances, `IS_CALIBRATOR` + `CEPH_DIST`) or a prior on M.
  The exported distances and matrix are then built with the **fitted** α and β, not with assumed values.
  Blind test from raw light curves (`demo/E_H0_from_raw_lightcurves.csv`, true H₀ = 73): 73.7 ± 1.1.
  On Pantheon+SH0ES it gives H₀ = 73.5 ± 1.0, Ωm = 0.332 ± 0.018 (published 73.6 ± 1.1, 0.334 ± 0.018); on JLA
  α = 0.141, β = 3.10, Ωm = 0.294 (published 0.141, 3.101, 0.295).
- **Consistency check**: a flat ΛCDM or wCDM fit with the full matrix. This tests the matrix, not the
  cosmology: χ²/dof ≈ 1 means the error sizes are right; the app warns when it is far from 1 or Ωm is implausible.
- **Per-sample intrinsic scatter fitting** (`sigma_int: fit`): each sample's σ_int is set so its Hubble
  residuals have χ²/dof = 1 (Pantheon+/JLA practice); fitted values are reported and saved in provenance.
- **Build time**: every run reports how long it took, step by step, in the app, the CLI, the report and `provenance.json`.
- **Survey error model** (`use_survey_error_model: true`): uses the per-supernova COVSCALE/COVADD columns of
  Pantheon+ and DES tables, needed to match their published error sizes (docs/METHOD.md §12).
- **Reproducibility**: config + checksums + versions saved with every product.

## Configuration

`sncov config -o my_config.yaml` writes a fully commented template. Every key is
optional. The most important ones:

```yaml
standardization: {alpha: 0.148, beta: 3.112, M: -19.253, sigma_int: 0.10, gamma: 0.0}
uncertainties:   {sigma_vpec_kms: 250, lensing_coeff: 0.055}
fit:             {model: LCDM, H0: auto, M_prior: null}   # or M_prior: [-19.253, 0.027]
systematics:
  - {name: calibration, type: calibration, sigma: 0.01, per_survey: true}
  - {name: beta_unc, type: parameter, parameter: beta, sigma: 0.05}
```

## Validation of the tool itself

`pytest` runs 92 tests, including:
- column mapping for real catalogue layouts (Pantheon+, JLA, DES), every reader;
- analytic checks (distance modulus vs. astropy, dμ/dz vs. numerical derivative, the
  Tripp-relation variance vs. the explicit formula, JLA-style 3N propagation, x0→mB Jacobian);
- a **calibration test against simulated truth**: pulls (μ − μ_true)/σ are N(0, 1) and the
  ΛCDM fit recovers the input Ωm with χ²/dof ≈ 1;
- a light-curve test that simulates SALT3 photometry and recovers mB, x1, c;
- **real-data validation on Pantheon+**: with the published distances and matrix, the same 1590 SNe
  and Ωm = 0.332 ± 0.018 (published 0.334 ± 0.018); rebuilt from SALT parameters, the light-curve
  error matches Pantheon+ to 0.04% in the median (see docs/METHOD.md §12);
- the **parameter fit**: the (m_B, x1, c) blocks reproduce the matrix, simulated α, β, Ωm are recovered, and
  Pantheon+SH0ES gives H₀ = 73.5 ± 1.0.

```powershell
pip install -e ".[dev]"
pytest
python tools/validate_all.py     # every feature against an independent answer -> validation/validation_report.html
```

## Union3 (pickle input)

The Union3 release ships its 2087 supernovae as a gzip-compressed Python pickle. Loading a pickle can
run code, so sncov never does it directly: `tools/union3_to_sncov.py` loads it with a **whitelist
unpickler** (only NumPy array rebuilding is allowed; anything else aborts) and writes plain files:

```powershell
.\.venv\Scripts\python.exe -I tools\union3_to_sncov.py "<path>\inputs_...Krisciunas.pickle" external\union3
.\.venv\Scripts\sncov.exe build external\union3\union3_salt.csv -c external\union3\union3_config.yaml -o external\union3\sncov_output
```

It produces `union3_salt.csv` (mB, x1, c and their 3x3 covariance per SN), `union3_calib_derivs.npz`
(Union3's 517 one-sigma systematic shifts of (mB, x1, c), used by the `eta_derivatives` systematic)
and `union3_config.yaml`, which switches off sncov's own lensing, velocity and default systematics because
Union3 already includes them. Union3 keeps outliers and has very different scatter per sample (UNITY models
both), so set `sigma_int` per sample (e.g. `{default: 0.1, LOSS_v1: 0.3, ...}`) before reading the consistency check.
Result: a valid 2087x2087 matrix with Om = 0.348 +- 0.030 using per-sample scatter; Union3's own binned matrix
gives 0.356 +- 0.027 in sncov (published 0.356 +0.028/-0.026).

## Documentation

- [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) — the whole project in one place: installation, use, input and output, how the
  matrix is calculated, how it was checked, limits and common problems.
- [docs/METHOD.md](docs/METHOD.md) — the mathematics, every formula and where it is in the code.
- [docs/sncov_visual_guide.pdf](docs/sncov_visual_guide.pdf) — an illustrated, step-by-step explanation of every level and
  every tab, with real numbers, for readers without a physics background.
- [docs/sncov_documentation.pdf](docs/sncov_documentation.pdf) — DOCUMENTATION.md as a printable PDF.
- [docs/sncov_beginners_guide.pdf](docs/sncov_beginners_guide.pdf) — a short beginner's guide to using the app.
- [docs/sncov_study_guide.pdf](docs/sncov_study_guide.pdf) — a 70-page study guide: the physics, the software, every
  feature and the mathematics, written to prepare a presentation (state of 5 December 2026).

Rebuild the PDFs with `python docs/build/build_docs.py`.

## Project layout

```
src/sncov/
  schema.py        canonical column names, alias dictionary, data levels
  readers.py       every input format -> canonical tables / matrices
  lightcurve.py    level A -> B: SALT fitting with sncosmo
  standardize.py   Tripp relation, x0 -> mB, per-SN (mB, x1, c) covariance
  covariance.py    statistical covariance + assembly C = C_stat + C_sys
  systematics.py   Δμ Δμᵀ systematic framework
  quality.py       quality cuts, duplicate-SN detection
  validation.py    matrix checks, nearest-PD repair
  merge.py         merging with a published compilation
  cosmo.py         distances, dμ/dz, ΛCDM/wCDM sanity fit
  pipeline.py      orchestration + provenance
  export.py        .cov / .npz / .fits / .csv writers
  plots.py         figures        report.py  HTML report
  cli.py           command line   app.py     web interface
  simulate.py      synthetic samples with known truth
tests/             pytest suite
examples/          configurations and download links for public datasets
```

## References

Betoule et al. 2014 (JLA, A&A 568, A22) · Conley et al. 2011 (SNLS3, ApJS 192, 1) ·
Scolnic et al. 2022 & Brout et al. 2022 (Pantheon+, ApJ 938) · DES Collaboration 2024
(DES-SN5YR, ApJL 973, L14) · Rubin et al. 2023 (Union3/UNITY1.5) · Kenworthy et al. 2021
(SALT3) · Tripp 1998 · Jönsson et al. 2010 (lensing) · Higham 1988 (nearest PSD matrix) ·
Barbary et al. (sncosmo).
