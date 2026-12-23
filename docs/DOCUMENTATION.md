# sncov — Supernova Distance Covariance Toolkit

**Reference documentation · version 1.0.0 · December 2026**

`sncov` turns Type Ia supernova data, in any common format and at any processing level, into a table of distance
moduli and the **N × N covariance matrix** of those distances (statistical + systematic). Every matrix is
mathematically validated, checked for realistic error sizes, and written together with everything needed to
reproduce it. With the matrix, the tool then fits the **Hubble constant H₀**, the matter density **Ωm**, the
dark-energy parameter **w** and the standardisation coefficients **α, β** (section 15).

| Document | Purpose |
|---|---|
| **This document** | what the tool does, how to use it, how it works, how it was verified |
| [METHOD.md](METHOD.md) | the complete mathematics, with derivations and references |
| [sncov_visual_guide.pdf](sncov_visual_guide.pdf) | an illustrated, step-by-step explanation for readers without a physics background |
| [sncov_documentation.pdf](sncov_documentation.pdf) | this document as a printable PDF |
| [sncov_beginners_guide.pdf](sncov_beginners_guide.pdf) | installation and a screen-by-screen tour of the app |
| [demo/DEMO_GUIDE.md](../demo/DEMO_GUIDE.md) | a click-by-click demonstration script |

## Contents

1. [Overview](#1-overview)
2. [Concepts](#2-concepts)
3. [Installation](#3-installation)
4. [Quick start](#4-quick-start)
5. [The web application](#5-the-web-application)
6. [Command line](#6-command-line)
7. [Python API](#7-python-api)
8. [Input data](#8-input-data)
9. [Processing pipeline](#9-processing-pipeline)
10. [The covariance model](#10-the-covariance-model)
11. [Validation and repair](#11-validation-and-repair)
12. [Consistency check](#12-consistency-check)
13. [Configuration reference](#13-configuration-reference)
14. [Output files](#14-output-files)
15. [Parameter fit: H₀, Ωm, w, α, β](#15-parameter-fit-h0-ωm-w-α-β)
16. [Verification](#16-verification)
17. [Performance](#17-performance)
18. [Limitations](#18-limitations)
19. [Troubleshooting](#19-troubleshooting)
20. [Code structure and extension](#20-code-structure-and-extension)
21. [Glossary](#21-glossary)
22. [References](#22-references)

---

## 1. Overview

### 1.1 Purpose

Cosmological analyses of Type Ia supernovae need two things: the **distance modulus μ** of every supernova and
the **covariance matrix C** that describes how uncertain those distances are and how their errors are shared.
Producing C is normally a survey-specific, hand-built step. `sncov` makes it a general, repeatable one: the same
engine accepts raw photometry, fitted light-curve parameters or finished distances, and always produces a validated
matrix in standard formats.

```
 INPUT (any level, any format)          sncov                                   OUTPUT
 ─────────────────────────────    ───────────────────────────────────────    ────────────────────────
 A  raw light curves         ──►   read · recognise columns · detect level     distances μ (N)
 B  SALT parameters          ──►   [A only] fit SALT model to light curves ──► covariance C (N × N)
 C  distance moduli          ──►   quality cuts · distances (Tripp)            validation report
    (+ optional matrices)          C = C_stat + C_sys · validate · check       H₀, Ωm, w, α, β, M
                                   fit H₀, Ωm, w, α, β with C                  error budget, report,
                                                                               provenance
```

### 1.2 Scope

| In scope | Out of scope |
|---|---|
| Distances and their full covariance for SNe Ia | Classifying transients or rejecting non-Ia objects |
| Statistical and systematic error propagation | Deriving a survey's calibration uncertainties from raw images |
| Validation, repair and a goodness-of-fit check of the matrix | Full Bayesian inference (MCMC posteriors, combination with CMB or BAO) |
| Fitting H₀, Ωm, w, α, β and M with the matrix | Measuring the Cepheid distances of calibrator hosts |
| Merging a new sample with a published one | Simulating selection bias (a supplied bias correction is used) |

Two fits use the matrix. The **consistency check** (section 12) only tests whether the error sizes are right.
The **parameter fit** (section 15) is the measurement: it fits H₀, Ωm, w, α, β and M together, with the matrix
rebuilt for every trial α and β. On published data it reproduces the published values (section 16.2).

### 1.3 Interfaces

All three interfaces call the same engine (`sncov.pipeline.run`) and give identical results.

| Interface | Typical user | Start with |
|---|---|---|
| Web application | researchers exploring or demonstrating data | `sncov app` or `Start_SN_Covariance_App.bat` |
| Command line | pipelines, batch jobs, clusters | `sncov build data.fitres -o results` |
| Python API | notebooks and custom analyses | `sncov.run(["data.fitres"])` |

## 2. Concepts

### 2.1 Distance modulus

A Type Ia supernova reaches a nearly standard peak luminosity, so its apparent brightness indicates its distance.
Astronomers express the distance d as the **distance modulus**

> μ = 5 log₁₀(d / 10 pc)   (in magnitudes)

A larger μ means a more distant object. An error of δμ magnitudes corresponds to a fractional distance error of
about 0.46 · δμ (from ln 10 / 5): a typical δμ of 0.15 mag is a 7 % distance error.

### 2.2 Covariance matrix

For N supernovae, **C** is an N × N table in mag²:

- **Diagonal entry C_ii** — the total error² (variance) of supernova i. Its error is σ_i = √C_ii.
- **Off-diagonal entry C_ij** — the part of the error that supernovae i and j **share** (covariance). Zero means
  their errors are independent.
- **Correlation** ρ_ij = C_ij / (σ_i σ_j) expresses the same sharing on a scale from −1 to +1. A supernova's
  correlation with itself is always 1.

**Example.** Two supernovae from one telescope, both at z = 0.3:

| Error source | Size (mag) | Squared (mag²) | Shared? |
|---|---|---|---|
| Light-curve measurement | 0.12 | 0.014400 | no |
| Intrinsic scatter | 0.10 | 0.010000 | no |
| Gravitational lensing, 0.055 × 0.3 | 0.0165 | 0.000272 | no |
| Telescope calibration | 0.01 | 0.000100 | **yes** |

```
C = | 0.024772   0.000100 |      σ = √0.024772 = 0.157 mag for each supernova
    | 0.000100   0.024772 |      ρ = 0.000100 / 0.024772 = 0.004
```

The shared term looks negligible but does not average away. With 1000 such supernovae the independent errors of
the mean shrink to 0.157/√1000 = 0.005 mag, while the shared calibration error stays at 0.01 mag. Ignoring the
off-diagonal entries would therefore make cosmological errors far too small.

### 2.3 Statistical and systematic errors

| | Statistical | Systematic |
|---|---|---|
| Cause | random, belongs to one supernova | one cause affecting many supernovae |
| Examples | photometric noise, intrinsic scatter, lensing | calibration, dust map, redshift system |
| Where it appears | mainly the diagonal | diagonal **and** off-diagonal |
| Reduced by more supernovae? | yes | no |

> **C = C_stat + C_sys**

### 2.4 Data levels

| Level | Contents | What `sncov` does |
|---|---|---|
| **A** | raw light curves: flux (or magnitude) against time, per filter | fits the SALT model → level B |
| **B** | SALT parameters m_B, x1, c with errors and covariances | computes μ (Tripp relation) and every error term |
| **C** | distance moduli μ with errors | keeps the quoted errors and adds systematics |

All levels end in the same place: a table of μ plus **C**.

## 3. Installation

Python 3.10 or newer is required. In PowerShell, inside the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

On Linux or macOS activate with `source .venv/bin/activate`.

| Install target | Adds |
|---|---|
| `pip install -e .` | core only: text, FITS, JSON and NumPy files; no light-curve fitting, no web app |
| `.[lightcurves]` | SALT light-curve fitting (sncosmo, iminuit) |
| `.[app]` | the web application (Streamlit, Plotly) |
| `.[excel]`, `.[hdf5]`, `.[parquet]` | these file formats |
| `.[dev]` | pytest, for the test suite |
| `.[docs]` | ReportLab and pypdfium2, to rebuild the PDF documents (the visual guide also needs `.[lightcurves]`) |
| `.[all]` | everything except `docs` |

The first light-curve fit downloads the SALT model and filter curves from the sncosmo data server; they are cached
afterwards, so later fits work offline.

## 4. Quick start

The `demo/` folder contains one small file per data level. Each command below was run for this release; the
result columns show what to expect.

```powershell
sncov build demo\A_raw_lightcurves.csv -o results_A
sncov build demo\B_salt_parameters.FITRES -c demo\survey_config.yaml -o results_B
sncov build demo\C_distances_no_header.txt -o results_C
```

| Input | Level | Supernovae | Validation | χ²/dof | Ωm | Time |
|---|---|---|---|---|---|---|
| `A_raw_lightcurves.csv` | A (8 light curves) | 8 of 8 | passed | 4.3 / 7 = 0.61 | held at 0.3 (too few SNe) | 24 s, mostly fitting |
| `A_raw_lightcurves_SNANA.zip` | A (SNANA `.DAT` in a zip) | 8 of 8 | passed | 4.3 / 7 = 0.61 | held at 0.3 | 14 s |
| `B_salt_parameters.FITRES` + config | B | 401 of 405 | passed | 359.4 / 399 = 0.90 | 0.325 ± 0.025 | 7 s |
| `C_distances_no_header.txt` | C (no header line) | 400 of 400 | passed | 417.5 / 398 = 1.05 | 0.309 ± 0.022 | 4 s |

Times include figures and the HTML report.

To start the web application instead:

```powershell
sncov app
```

It opens at <http://localhost:8501>. On Windows, double-clicking `Start_SN_Covariance_App.bat` does the same.

## 5. The web application

The application runs locally; uploaded data never leaves the computer. The screen has a **sidebar** for settings
and four **tabs**.

### 5.1 Sidebar: configuration

| Group | Controls | Notes |
|---|---|---|
| Load a YAML config | file upload | fills every control below; *Download this config (YAML)* saves the current values |
| Standardisation (Tripp relation) | α, β, M; **Fit σ_int per sample** or a fixed σ_int; γ host-mass step and its location | σ_int per survey from a config file is shown under the field |
| Statistical error model | σ_v peculiar velocity, lensing coefficient, propagate redshift errors, *distance tables: μ errors are already total*, *use the survey's own error model (COVSCALE, COVADD)*, correlate duplicate SNe | |
| Quality cuts | apply SALT cuts, \|x1\| max, colour range, z min | all cuts are in the config (section 13) |
| Systematics | one checkbox and size per systematic | a systematic whose data are missing is skipped and reported |
| Parameter fit (H₀, Ωm, α, β) | on/off, fit α and β, how H₀ is measured (`auto`, `calibrators`, `M_prior`, `none`), prior on M, lowest Hubble-flow redshift | section 15 |
| Light-curve fitting | SALT model, single-letter band system, band map, Milky Way dust | level A only |

### 5.2 Tab 1 · Data

| Element | Purpose |
|---|---|
| **Supernova data** | drop any number of files, or a zip; matrices (`.cov`, `.npy`, `.npz`, FITS image) can be dropped here too |
| **Light-curve metadata** | optional table of name, z, MWEBV, host mass… for raw light curves whose files lack them |
| **Merge with a published sample** | a published table plus its matrix (e.g. Pantheon+), to append the new supernovae to it |
| **Detected inputs** | one line per table: format, data level and number of rows or light curves; expand it to see and correct the column mapping |
| **A supplied N×N matrix is…** | `auto` (total for level C, systematic for level B), `total`, `systematic` or `ignore` |
| **Consistency-check fit** | `LCDM`, `wCDM` or `none` |
| **Also write CSV matrix** | an extra N × N CSV with names (large for big samples) |
| **Build covariance matrix** | runs the pipeline; a progress bar, then a green message with the measured time |

### 5.3 Tab 2 · Results

**Summary tiles**

| Tile | Meaning |
|---|---|
| Supernovae | N, the size of the matrix, and how many supernovae the cuts removed |
| Validation | *passed ✓* when every required check of section 11 succeeds; otherwise the failing checks are listed |
| Median σμ (total) | the median of √C_ii: the error of a typical supernova (0.46 × this value ≈ fractional distance error) |
| Condition number | λ_max / λ_min, the numerical stability of inverting C (section 11.3) |
| Data level | the level the matrix was built from (raw light curves are reported as B after fitting) |
| Build time | the measured wall-clock time, including writing the matrix files |

**Sections, top to bottom**

| Section | Content |
|---|---|
| Notes | one line per automatic decision (duplicates found, redshift errors that already include velocities, repaired covariances…) |
| Where the time went | seconds and share for each pipeline stage |
| Fitted intrinsic scatter per sample | only with *Fit σ_int per sample*: each sample's σ_int and its count; samples at the upper bound usually contain outliers |
| Covariance of m_B, x1 and c | the first matrix, before α and β: correlations of the light-curve parameters (levels A, B; 30 supernovae drawn, spread over redshift) |
| Covariance matrix of μ | the α and β it was built with, and a heatmap of the total, statistical, systematic or any single component, as covariance or correlation, sorted by redshift; very large matrices are thinned for display only |
| Hubble diagram | μ against z, coloured by survey, with error bars and the best-fit line of the consistency check |
| Parameter fit | H₀, Ωm (w), α, β and M with their errors (or "held fixed"), χ²/dof, how H₀ was measured, and the correlations between the parameters (section 15) |
| Consistency check | χ²/dof with its accepted range, Ωm ± error (or "held fixed"), and the model (section 12) |
| Matrix values | the actual numbers through a movable window of up to 10 × 10, in mag² (covariance) or ρ (correlation), in input or redshift order; *Jump to supernova*, *First row*, *Diagonal block*; *Values as a table* exports the window as CSV |
| Error budget | the RMS contribution of every component (blue statistical, orange systematic) and a table of the systematics with *applied* / *skipped* and the reason |
| Hubble-diagram table | every supernova with z, μ and all error columns, in matrix order |
| Removed by quality cuts, Light-curve fits, Duplicate supernovae | shown when relevant |
| Merged with published sample | shown after a merge: size, validation and the shared systematics used for the cross terms |
| Run log & provenance | the full log and the provenance record |

### 5.4 Tab 3 · Downloads

*Download everything (zip)* or any single file (section 14). Each button shows the file size. For large samples
the figures, HTML report and zip are finished in the background; until then the button reads *Preparing the zip
of everything…* and *Refresh downloads* updates the page. The individual matrix files are available at once.

### 5.5 Tab 4 · Method & formats

A summary of the method and the table of accepted formats and column names.

## 6. Command line

| Command | Purpose |
|---|---|
| `sncov inspect FILE` | show how a file is read (format, level, column mapping) without building |
| `sncov build FILE ... -o DIR` | build the matrix and write every output |
| `sncov validate MATRIX` | run the checks of section 11 on any matrix file |
| `sncov view MATRIX [--table T] [--size 10]` | print up to 10 × 10 values |
| `sncov config -o my_config.yaml` | write a fully commented settings file |
| `sncov simulate -o DIR` | write simulated example data |
| `sncov app [--port 8502]` | start the web application |

Options of `sncov build`:

| Option | Meaning |
|---|---|
| `-c FILE` | settings file |
| `--map field=column` | column mapping, repeatable (e.g. `--map z=zCMB`) |
| `--meta FILE` | metadata for raw light curves |
| `--base TABLE MATRIX` | merge with a published sample |
| `--supplied-matrix auto\|total\|systematic\|ignore` | how to use a matrix loaded with the data |
| `--formats cov,cov_parts,npz,fits,csv` | which matrix files to write |
| `--no-cuts` | keep every supernova with valid values |
| `--wcdm` | fit flat wCDM (w free) instead of flat ΛCDM |
| `--M-prior MEAN SIGMA` | prior on M, to measure H₀ without calibrators, e.g. `--M-prior -19.253 0.027` |
| `--no-fit` | skip the parameter fit |
| `--keep-alpha-beta` | build the distances and matrix with α, β from the settings instead of the fitted ones |
| `--no-cosmo`, `--no-report`, `--no-figures` | skip these stages |

`sncov build` returns exit code 0 only when a valid matrix was produced, so scripts can rely on it.

## 7. Python API

```python
import sncov

result = sncov.run(["demo/B_salt_parameters.FITRES"])

C = result.covariance.cov                        # N x N matrix in mag^2
table = result.covariance.table                  # supernovae, same order as C
print(result.covariance.validation.summary())    # validation result
print(result.covariance.error_budget())          # size of each component
print(result.cosmology.summary())                # consistency check
print(result.param_fit.summary())                # H0, Omega_m, (w), alpha, beta, M with errors
print(result.param_fit.table())                  # the same as a table
C_ab = result.eta_cov.cov(0.14, 3.1)             # the matrix for any other alpha, beta (levels A, B)
result.export("results")                         # every output file
```

With custom settings:

```python
from sncov import Config, run

config = Config.from_yaml("demo/survey_config.yaml")   # or Config()
config.standardization.sigma_int = "fit"
config.cuts.z_min = 0.01
result = run(["demo/B_salt_parameters.FITRES"], config)
```

`result.covariance.stat_components` and `result.covariance.systematics` give every individual component.

## 8. Input data

### 8.1 Required columns per level

| Level | Required | Useful optional columns |
|---|---|---|
| A | time, band, flux + error (or mag + error); redshift per supernova (file header, metadata table or column) | MWEBV, host mass, survey |
| B | z; m_B (or x0), x1, c; their errors | covariances of (m_B, x1, c) or of x0, survey, redshift error, MWEBV, host mass, bias correction and its error, peculiar-velocity error |
| C | z; μ (or a corrected m_B); its error | survey, redshift error, MWEBV |

Surveys name columns differently; `zHD`, `zCMB` and `z` are all recognised as redshift, for example. The full list
of aliases is `ALIASES` in [schema.py](../src/sncov/schema.py). Unrecognised names can be mapped in the app, with
`--map`, or with `columns:` in the config. Missing required columns stop the run with a message; nothing is guessed.

### 8.2 File formats

| Type | Formats |
|---|---|
| Text tables | CSV, TSV, whitespace-separated, with or without a header line (e.g. Union2.1) |
| Astronomy | FITS tables, SNANA `.DAT`, SNANA FITRES, SNANA HEAD + PHOT FITS pairs, ECSV, VOTable, IPAC `.tbl`, JLA `lcparams`, Pantheon+ `.dat`, DES `HD.csv` |
| General | Excel, HDF5, Parquet, JSON |
| Matrices | Pantheon `.cov` (N on the first line), square text, `.npy`, `.npz`, FITS image |
| Containers | `.gz` files and `.zip` archives holding any of the above |

SNANA `HEAD` and `PHOT` files must keep their original names: the second file is found from the first.
Housekeeping files shipped in SNANA releases (`.LIST`, `.README`, `.IGNORE`) are skipped inside zips.

### 8.3 Supplied matrices

A matrix uploaded together with a table is used according to its size:

| Matrix size | Interpretation |
|---|---|
| N × N | added as `total` or `systematic` (setting *A supplied N×N matrix is…*; `auto` = total for level C, systematic for level B) |
| 3N × 3N | a JLA-style covariance of (m_B, x1, c) for all supernovae, propagated as **A C_η Aᵀ** |
| any other size | ignored, with a note in the log |

A table that carries both SALT parameters and distances, uploaded with a matching N × N total matrix (Pantheon+),
is processed at level C so that the published errors are used as they are.

## 9. Processing pipeline

`sncov.pipeline.run` executes these stages; each is timed and logged.

| # | Stage | Levels | What happens |
|---|---|---|---|
| 1 | Read | all | each file is opened, its format and columns recognised, and its level decided |
| 2 | Light-curve fit | A | the SALT model is fitted to every light curve (sncosmo + iminuit), giving m_B, x1, c, their 3 × 3 covariance and the fit quality; failures are listed with the reason |
| 3 | Harmonise | all | columns renamed to standard names; m_B and its covariances derived from x0 if needed; invalid per-supernova covariance blocks repaired |
| 4 | Quality cuts | B (and A after fitting) | defaults: \|x1\| < 3, −0.3 < c < 0.3, σ_x1 < 1.5, σ_peak < 2 days, fit probability > 0.001, z ≥ z_min; rows without a valid error are always removed |
| 5 | Supplied matrices | all | applied by size (section 8.3) |
| 6 | Error terms | all | statistical part, systematic part, optional per-sample σ_int fit (with the starting α, β at levels A, B) |
| 7 | Covariance of (m_B, x1, c) | A, B | every term expressed for the measured parameters, independent of α and β (section 15.1) |
| 8 | Parameter fit | all | α, β, M, H₀, Ωm, w fitted with that covariance (section 15) |
| 9 | Distances and their covariance | A, B | μ and C_μ rebuilt with the fitted α, β, and validated |
| 10 | Merge | optional | block matrix with a published sample |
| 11 | Consistency check | all | χ² fit of the Hubble diagram (section 12) |
| 12 | Export | all | matrices, tables, report, configuration and provenance |

Flow per level:

```
Level A   light curves → SALT fit → m_B, x1, c → continue as level B
Level B   m_B, x1, c → cuts → covariance of (m_B, x1, c)
          → fit α, β, H₀, Ωm → μ and C_μ → validate → export
Level C   μ as given → cuts → C_stat + C_sys
          → fit H₀, Ωm → validate → export
```

## 10. The covariance model

The complete derivations are in [METHOD.md](METHOD.md); this section summarises them.

### 10.1 Distances

> μ = m_B − M + α·x1 − β·c + δ_host − δ_bias

with defaults α = 0.148, β = 3.112, M = −19.253 (Pantheon+), host-mass step δ_host = γ(S − ½) at log M★ = 10
(γ = 0 by default) and δ_bias a supplied bias correction. Level C uses μ from the file.

### 10.2 Statistical part (diagonal)

| Term | Formula | Origin |
|---|---|---|
| Light curve | σ²_mB + α²σ²_x1 + β²σ²_c + 2α C(m_B,x1) − 2β C(m_B,c) − 2αβ C(x1,c) | photometric measurement errors, including their correlations |
| Intrinsic scatter | σ_int² (one value, per survey, or fitted per sample) | real brightness differences the corrections do not remove |
| Lensing | (0.055 z)² | magnification by matter along the line of sight |
| Redshift error | (dμ/dz · σ_z)² | measured redshift uncertainty |
| Peculiar velocity | (dμ/dz · (1+z) · σ_v / c)², σ_v = 250 km/s | galaxy motions; omitted when the quoted σ_z already includes it (median σ_z·c > 100 km/s) |
| Bias-correction error | σ²_bias | when supplied |

dμ/dz is computed exactly for the fiducial cosmology; at low redshift it tends to 2.17 / z. A supernova observed by
several surveys receives off-diagonal terms for its shared intrinsic, lensing and velocity errors. At level C the
quoted σμ is taken as the full statistical error.

### 10.3 Systematic part

For every systematic source k, the source is shifted by one standard deviation, every distance is recomputed, and
the change Δμ_k (one number per supernova) is recorded:

> C_sys = Σ_k Δμ_k Δμ_kᵀ

| Default systematic | Size | Δμ per supernova |
|---|---|---|
| Calibration | 0.01 mag per survey | 0.01 for the survey's supernovae, 0 otherwise |
| Redshift shift | 4 × 10⁻⁵ | dμ/dz · 4 × 10⁻⁵ |
| Milky Way dust | 5 % of E(B−V) | 0.05 · E(B−V) · (R_B − β), R_B = 4.1 |
| Bias correction | 10 % | 0.1 · δ_bias |
| Host-mass step | σ_γ = 0.01 mag | −0.005 below the mass step, +0.005 above (γ · (S − ½)) |

Further types: `parameter` (α, β, M, γ), `column` (your own shifts), `matrix` (an external N × N matrix) and
`eta_derivatives` (per-supernova derivatives of m_B, x1, c, as published by Union3). Systematics whose input
columns are missing are skipped and reported.

## 11. Validation and repair

### 11.1 Required checks

A matrix **passes** only when all five hold ([validation.py](../src/sncov/validation.py)):

| Check | Requirement | Why |
|---|---|---|
| Finite | no NaN or infinite value | any undefined entry makes every later result undefined |
| Symmetric | \|C_ij − C_ji\| / √(C_ii C_jj) ≤ 10⁻⁵ | shared error is mutual; the tolerance accepts matrices stored as rounded text |
| Positive diagonal | C_ii > 0 for every i | every supernova has a non-zero error |
| Positive definite | every eigenvalue > 0 | every combination of distances has a positive variance — no group shares more error than it has |
| Cholesky factorisation | C = L Lᵀ exists | the factorisation used to evaluate χ²; confirms the matrix is usable in practice |

After the symmetry test the matrix is symmetrised, (C + Cᵀ)/2, before the remaining checks.

### 11.2 Additional diagnostics

| Diagnostic | Action |
|---|---|
| Correlations outside [−1, 1] | warning |
| Condition number above 10¹² | warning: inversion may lose precision |
| log det C | recorded in `validation.json` for likelihood use |

### 11.3 Condition number

The condition number λ_max / λ_min measures how strongly rounding errors can be amplified when C is inverted.
Roughly log₁₀(condition number) of the computer's 16 significant digits are lost. Typical values: 13–16 (demo B),
147 (Union3), 256 (JLA), 2977 (Pantheon+ published matrix); all are far from the 10¹² warning level.

### 11.4 Repair

If rounding or an inconsistent external matrix leaves tiny negative eigenvalues, the matrix is replaced by the
nearest positive-definite matrix (Higham 1988): eigenvalues below 10⁻¹² λ_max are raised to that floor. The number
of corrected eigenvalues and the relative change are reported. Individual (m_B, x1, c) covariance blocks with
|ρ| > 1, which occur in rounded catalogues, are repaired before the matrix is built (14 rows in Pantheon+).

## 12. Consistency check

### 12.1 Purpose

A matrix can be valid yet have unrealistic error sizes. The consistency check fits a cosmological model to the
Hubble diagram with the full matrix and asks whether the scatter of the data matches the errors the matrix claims.
It tests the matrix; it is not a measurement of cosmology.

### 12.2 Method

> χ² = rᵀ C⁻¹ r,   r_i = μ_i − μ_model(z_i; Ωm[, w]) − dM

- **Models:** flat ΛCDM (parameter Ωm) or flat wCDM (Ωm, w); H₀ = 70 km/s/Mpc is fixed and the free offset dM
  absorbs the degeneracy between H₀ and M.
- **Minimisation:** L-BFGS-B followed by Nelder–Mead, starting at Ωm = 0.3, Ωm limited to 0.01–0.99
  ([cosmo.py](../src/sncov/cosmo.py)). Union3 needs about 120 χ² evaluations.
- **Uncertainty:** from the numerical Hessian of χ²/2, equivalent to the range where χ² rises by 1.
- **Fixed Ωm:** with fewer than 20 supernovae or a maximum redshift below 0.3, Ωm is held at 0.3 and only dM is
  fitted; χ²/dof remains a valid test of the error sizes.
- **Degrees of freedom:** dof = N − number of fitted parameters (2 for ΛCDM, 3 for wCDM, 1 with Ωm fixed).

### 12.3 Interpretation

| Result | Accepted range | Meaning outside the range |
|---|---|---|
| χ²/dof | 1 ± max(0.2, 3√(2/dof)) | above: errors underestimated, outliers or a wrong column; below: errors overestimated, e.g. a term counted twice |
| Ωm | 0.2 – 0.45 | a column mapping or sign problem |

Example (Union3): χ²/dof = 2159.3 / 2085 = 1.036, accepted range 1 ± 0.20; Ωm = 0.349 ± 0.030.

## 13. Configuration reference

`sncov config -o my_config.yaml` writes every setting with comments. Omitted settings keep their defaults.

| Setting | Default | Meaning |
|---|---|---|
| `standardization.alpha`, `beta`, `M` | 0.148, 3.112, −19.253 | Tripp coefficients and absolute magnitude |
| `standardization.sigma_int` | 0.10 | a number, `{default: …, SURVEY: …}`, or `fit` |
| `standardization.gamma`, `mass_step` | 0, 10 | host-mass step size and location |
| `uncertainties.sigma_vpec_kms` | 250 | peculiar-velocity dispersion |
| `uncertainties.lensing_coeff` | 0.055 | lensing σ / z |
| `uncertainties.zerr_includes_vpec` | auto | whether quoted redshift errors already contain velocities |
| `uncertainties.level_c_err_is_total` | true | level-C errors are complete |
| `uncertainties.use_survey_error_model` | false | use COVSCALE / COVADD columns (Pantheon+, DES) |
| `cuts.*` | section 9 | quality cuts |
| `duplicates.enabled` | true | correlate repeated supernovae |
| `lightcurve.model`, `band_map`, `band_prefix` | salt3, {}, sdss | light-curve fitting |
| `prefer_level` | auto | force `B` or `C` for tables carrying both |
| `columns` | {} | column mapping, e.g. `{z: my_redshift}` |
| `systematics` | the five of section 10.3 | list of systematics |
| `fiducial.H0`, `Om0` | 70, 0.3 | cosmology for dμ/dz and the fixed-Ωm check |
| `fit.enabled`, `fit.model` | true, LCDM | parameter fit; `wCDM` frees w |
| `fit.fit_alpha_beta` | auto | fit α and β when m_B, x1, c are available (levels A, B) |
| `fit.use_fitted_alpha_beta` | true | build the exported distances and matrix with the fitted α, β; false keeps `standardization.alpha`, `beta` (use this to reproduce a published matrix) |
| `fit.H0`, `fit.M_prior` | auto, none | how H₀ is measured: calibrators, a prior `[mean, σ]` on M, or not at all |
| `fit.z_min`, `fit.min_sn` | 0.01, 20 | lowest Hubble-flow redshift; below `min_sn` SNe, Ωm, w, α, β are held fixed |

Example:

```yaml
standardization:
  sigma_int: {default: 0.10, LOWZ: 0.12}
systematics:
  - {name: calibration, type: calibration, sigma: 0.01, surveys: {DES: 0.005, LOWZ: 0.015}}
  - {name: beta_error, type: parameter, parameter: beta, sigma: 0.05}
```

A `systematics` list **replaces** the default list, so it must contain every term wanted. For existing public
samples the settings come from the survey's own documentation; ready-made configurations for Pantheon+, JLA,
Union2.1, DES-SN5YR and Union3 are in [examples/public_datasets](../examples/public_datasets/README.md). For a new
survey they are set from its instrument calibration and analysis choices.

## 14. Output files

| File | Content |
|---|---|
| `covariance_total.cov` | total matrix as text: N on the first line, then N × N values (Pantheon+ format) |
| `covariance.npz` | NumPy archive: total, statistical, systematic and every component |
| `covariance.fits` | the same as FITS, with the supernova table |
| `hubble_table.csv` | name, z, μ and every error column, **in matrix order** |
| `error_budget.csv` | RMS size of every component |
| `removed_by_cuts.csv` | removed supernovae with the reason |
| `lightcurve_fits.csv` | fitted SALT parameters (level A) |
| `merged_covariance.cov`, `merged_table.csv` | merged sample (after a merge) |
| `validation.json` | every check of section 11, and repair details |
| `report.html`, `figures/` | self-contained report with all figures |
| `parameter_fit.json`, `parameter_fit.csv` | fitted H₀, Ωm, w, α, β, M with errors, χ², and the parameter correlations |
| `covariance_mB_x1_c.npz` | the matrix **before** α and β are chosen: the six blocks v0, va, vb, v0a, v0b, vab and the table of m_B, x1, c (levels A, B; section 15.1) |
| `config_used.yaml` | every setting of the run; rerunning with it reproduces the matrix exactly |
| `provenance.json` | SHA-256 of every input, software versions, time, host and run log |

`--formats` adds `covariance_stat.cov` and `covariance_sys.cov` (`cov_parts`) and `covariance_total.csv` (`csv`).

## 15. Parameter fit: H0, Ωm, w, α, β

The aim of a supernova analysis is to measure the expansion of the Universe: mainly the **Hubble constant H₀**, and
also the matter density **Ωm** and the dark-energy equation of state **w**. The parameter fit does this with the
covariance matrix ([paramfit.py](../src/sncov/paramfit.py)).

### 15.1 Why the matrix is also kept before α and β

The matrix of section 10 is the covariance of the distance errors. But each distance depends on α and β:

> μ = m_B − M + α·x1 − β·c + δ_host − δ_bias

Fixing α and β first and then fitting the cosmology ignores their uncertainty and their correlation with Ωm. The
standard approach (JLA, Betoule et al. 2014) fits α and β **together with** the cosmology. For that the tool also
keeps the matrix one step earlier, in terms of the measured m_B, x1 and c. For any α, β the distance matrix is

> C_μ(α, β) = V₀ + α²·V_a + β²·V_b + 2α·V₀a − 2β·V₀b − 2αβ·V_ab

where V₀, V_a and V_b hold the errors of m_B, x1 and c and the V₀a, V₀b, V_ab blocks their correlations. The
light-curve fit errors, and the systematics that shift m_B, x1 or c (calibration, Milky Way dust, supplied
derivatives), go into these blocks. Terms that act on μ directly (intrinsic scatter, lensing, velocities,
redshift, bias correction) go into V₀. At the configured α and β the blocks give back the matrix of section 10
exactly (to 10⁻¹⁵, reported in the log). A systematic that describes the uncertainty of α or β themselves is left
out of the fit, because α and β are now fitted. The blocks are written to `covariance_mB_x1_c.npz`.

**The final distances use the fitted values.** After the fit, μ and C_μ are rebuilt with the fitted α and β, so
the order is: light curves → covariance of (m_B, x1, c) → α, β → μ and its covariance. The α and β in the
settings are only starting values; other starting values give the same result (tested). They are kept when the
fit is off, does not converge, or has fewer than `fit.min_sn` supernovae; the app, log and `provenance.json` state which were
used. M keeps its configured value in the exported μ, as it only shifts all distances together.

Levels A and B have m_B, x1 and c, so α and β are fitted. At level C (finished distances) α and β are already
applied, so only H₀, Ωm, w and M are fitted with the matrix as it is.

### 15.2 Measuring H₀

Supernovae measure **relative** distances: their brightness fixes only the combination M + 5 log₁₀ H₀, so H₀
cannot be found from supernovae alone. One of two extra pieces of information is needed:

| Method | What is needed | Example |
|---|---|---|
| **Calibrators** (preferred) | some supernovae in galaxies with an independent distance (Cepheids or TRGB): columns `IS_CALIBRATOR` = 1 and `CEPH_DIST` = μ of the host | Pantheon+SH0ES: 77 calibrators, H₀ = 73.5 ± 1.0 |
| **Prior on M** | a value of M with its error from another analysis | SH0ES: M = −19.253 ± 0.027 gives σ(H₀) ≈ 1 km/s/Mpc |
| none | — | H₀ is reported as "held fixed" at 70; M is then the value for H₀ = 70 |

With `fit.H0: auto` the tool uses the calibrators if the data have them, otherwise the M prior if one is set,
otherwise neither. A survey that observes its own calibrator galaxies supplies the two columns in its table.
The columns can be in a raw light-curve table, SNANA headers, the metadata file, or a SALT or distance table. The error of
each independent distance goes in `CEPH_DIST_ERR` (supernovae with the same distance share it); without it the
error of H₀ is too small, and the tool says so. Peculiar-velocity and redshift errors are not applied to
calibrators in the fit, because their distance is not taken from their redshift.
The calibrators are kept at any redshift. Hubble-flow supernovae below `fit.z_min` (0.01) are left out because
their peculiar velocities are too large compared with their redshift.

Magnitudes must be on the same scale as M. The tool reports SALT fits of raw light curves on the SNANA scale used
by Pantheon+ and SH0ES, so M = −19.253 applies.

### 15.3 Method

> χ² = rᵀ C⁻¹ r (+ ((M − M_prior)/σ_M)²),   r = μ_obs(α, β, M) − μ_model

- **Model:** for Hubble-flow supernovae μ_model = 5 log₁₀(d_L(z; H₀, Ωm, w) / 10 pc), flat ΛCDM or flat wCDM.
  For calibrators μ_model is their independent distance. This is what ties M, and so H₀, down.
- **Linear parameters:** M and 5 log₁₀(H₀/70) enter linearly and are solved exactly for every trial of the
  others (generalised least squares).
- **Nonlinear parameters:** Ωm, w, α and β are found with the Nelder–Mead method. For every trial α, β the
  matrix C_μ(α, β) is rebuilt from the blocks and factorised (Cholesky).
- **Errors:** from the curvature (numerical Hessian) of χ² at the minimum, so they include the correlations
  between all parameters (shown in the app and in `parameter_fit.json`). The error of H₀ follows from that of
  5 log₁₀(H₀/70).
- **Small samples:** with fewer than `fit.min_sn` (20) supernovae, Ωm, w, α and β are held fixed; with a maximum
  redshift below 0.3, Ωm and w are held fixed, because nearby supernovae cannot measure them.
- **Convention:** as in JLA, the term ln det C(α, β) is not added to χ².

### 15.4 Results on published data

| Data | Fitted by sncov | Published |
|---|---|---|
| Pantheon+SH0ES, 1657 SNe incl. 77 Cepheid calibrators, published matrix | H₀ = 73.53 ± 1.0, Ωm = 0.332 ± 0.018, M = −19.24 ± 0.03 | H₀ = 73.6 ± 1.1, Ωm = 0.334 ± 0.018 (Brout+2022) |
| the same, flat wCDM | H₀ = 73.4 ± 1.0, Ωm = 0.30 ± 0.07, w = −0.91 ± 0.15 | w = −0.90 ± 0.14 (Brout+2022, SN only) |
| JLA, 740 SNe, published blocks | α = 0.141 ± 0.006, β = 3.10 ± 0.08, Ωm = 0.294 ± 0.034 | α = 0.141 ± 0.006, β = 3.101 ± 0.075, Ωm = 0.295 ± 0.034 (Betoule+2014) |
| demo B (simulated, truth α 0.148, β 3.112, Ωm 0.3) | α = 0.134 ± 0.008, β = 3.07 ± 0.10, Ωm = 0.327 ± 0.025 | within 2σ of the truth |
| **Blind test, level A:** 140 simulated raw light curves, 30 with Cepheid distances; truth H₀ 73, α 0.165, β 2.90, none a default of the tool (`demo/E_H0_from_raw_lightcurves.csv`) | H₀ = 73.7 ± 1.1, α = 0.164 ± 0.011, β = 3.15 ± 0.15 | within 2σ of the truth |
| 160 simulated raw light curves (level A, truth H₀ 70) with the SH0ES M prior | H₀ = 70.3 ± 1.2, α = 0.134 ± 0.009, β = 3.05 ± 0.11 | within 2σ of the truth |

In 12 simulated surveys the mean fitted values were α = 0.149, β = 3.08 and Ωm = 0.294 (truth 0.148, 3.112, 0.3),
so the fit is unbiased. In 75 simulated surveys with calibrators and a true H₀ of 73, the mean fitted H₀ was 73.08 and
the pulls had mean 0.06 and width 1.03 (ideal 0 and 1), so the errors of H₀ have the right size.

### 15.5 Using the exported files in your own fit

The exported files are sufficient on their own; no `sncov` code is needed. A minimal Ωm fit with the distance
matrix:

```python
import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.optimize import minimize_scalar

table = pd.read_csv("results/hubble_table.csv")
values = np.loadtxt("results/covariance_total.cov")
n = int(values[0])
C_inv = np.linalg.inv(values[1:].reshape(n, n))

z, z_hel, mu = table["z"].values, table["zhel"].values, table["mu"].values
ones = np.ones(n)

def chi2(om):
    comoving = FlatLambdaCDM(H0=70, Om0=om).comoving_distance(z).value      # Mpc
    r = mu - (5 * np.log10((1 + z_hel) * comoving) + 25)
    return r @ C_inv @ r - (ones @ C_inv @ r) ** 2 / (ones @ C_inv @ ones)   # best offset removed

best = minimize_scalar(chi2, bounds=(0.05, 0.8), method="bounded")
h = 0.01
curvature = (chi2(best.x + h) - 2 * chi2(best.x) + chi2(best.x - h)) / h**2
print(f"Om = {best.x:.3f} +- {np.sqrt(2 / curvature):.3f}")
```

With `covariance_mB_x1_c.npz` the same can be done with α and β free: load the blocks `v0 … vab` and the columns
`mb`, `x1`, `c`, `mu_offset`, and for each trial compute μ = mb − M + α·x1 − β·c + mu_offset and C from the formula
of section 15.1.

## 16. Verification

### 16.1 Automated tests

`pytest` runs **92 tests**: every formula against an independent calculation, every reader, validation and repair,
reproducibility from `config_used.yaml`, the command line and the web application. All pass in this release.

### 16.2 Published data

| Data set | Level | Result | Published / reference |
|---|---|---|---|
| Union3 (2087 SNe, 517 systematics) | B | matrix identical to an independent NumPy calculation (all 4,355,569 entries); χ²/dof 1.036, Ωm 0.349 ± 0.030 | UNITY: Ωm 0.356 |
| JLA (740 SNe, published C_η) | B | identical to JLA's recipe up to rounding (5 × 10⁻¹⁵ mag²); χ²/dof 0.925, Ωm 0.295 ± 0.033 | 0.295 ± 0.034 |
| Pantheon+ with its published matrix | C | same 1590 supernovae selected; χ²/dof 0.883, Ωm 0.332 ± 0.018 | 0.334 ± 0.018 |
| Pantheon+ from SALT parameters | B | 1590 kept, 111 removed (exactly the z < 0.01 rows); with the survey's error model, median σ ratio 0.985 and off-diagonal correlation 0.995 against the published matrix | — |
| CfA3 raw light curves (186) | A | 129 pass the cuts; valid; χ²/dof 0.974 with Ωm held at 0.3 | — |
| Pantheon+SH0ES parameter fit | C | H₀ = 73.53 ± 1.0, Ωm = 0.332 ± 0.018 (section 15.4) | H₀ = 73.6 ± 1.1, Ωm = 0.334 ± 0.018 |
| JLA parameter fit | B | α = 0.141, β = 3.10, Ωm = 0.294 ± 0.034 | α = 0.141, β = 3.101, Ωm = 0.295 ± 0.034 |

What these comparisons establish: where a survey's systematics are supplied (Union3, JLA, Pantheon+), the tool
propagates them exactly. With the tool's **generic default systematics** instead, Pantheon+ error sizes are close
(median ratio 1.05) but the off-diagonal structure is not (correlation 0.11): realistic systematics must come from
the survey.

### 16.3 Simulations

In 100 simulated surveys with true Ωm = 0.300 the mean recovered value was 0.304, with pulls of width 1.10
(1.00 is ideal). Without the systematic part the width was 1.90, showing that the off-diagonal terms matter.

### 16.4 Reproducing the checks

| Command | Checks | Needs |
|---|---|---|
| `pytest` | 92 automated tests | internet for the first light-curve test |
| `python tools/verify_matrix.py` | Union3 matrix against an independent calculation | nothing else |
| `python tools/compare_with_pantheon.py` | Pantheon+ comparison | Pantheon+ files (`tools/prepare_public_datasets.py`) |
| `python tools/validate_all.py` | end-to-end checks of every feature | the public datasets |

The last full report is [validation/validation_report.html](../validation/validation_report.html).

## 17. Performance

Measured on the development computer (Windows 11, laptop CPU):

| Case | Time |
|---|---|
| 400 supernovae, level B or C | under 1 s for the matrix; 4–7 s including figures and report |
| Pantheon+, 1590 supernovae | 5 s |
| Union3, 2087 supernovae, σ_int fitted for 25 samples | 22 s for the matrix; about 100 s with the parameter fit (α, β free) |
| parameter fit, 400 supernovae with α, β free | about 4 s |
| parameter fit, Pantheon+SH0ES (1657, level C) | about 2 s |
| 186 raw light curves (CfA3) | about 1.5 min, dominated by light-curve fitting |

Memory and time grow with N²–N³ for the matrix algebra; light-curve fitting grows linearly with the number of
light curves. With α and β free, the parameter fit rebuilds and factorises the N × N matrix a few hundred times;
`fit.enabled: false` (or `--no-fit`) skips it when only the matrix is wanted.

## 18. Limitations

- Type Ia supernovae only; no classification.
- Systematic uncertainties must be supplied for publication work; the defaults are generic starting values.
- H₀ needs calibrator supernovae with independent distances, or a prior on M; supernovae alone measure only
  M + 5 log₁₀ H₀. The distances of the calibrator hosts are inputs, not measured by the tool.
- The parameter errors come from the curvature of χ² (Gaussian approximation), not from a full MCMC posterior.
- Selection bias is not simulated; a supplied bias correction is used.
- Outliers are not removed beyond the quality cuts.
- "Any format" means the formats of section 8.2; unknown column names and filters must be mapped.

## 19. Troubleshooting

| Symptom | Remedy |
|---|---|
| "could not recognise the columns" | `sncov inspect FILE`, then map the columns |
| "cannot map band … to an sncosmo bandpass" | add the filter to `lightcurve.band_map`, e.g. `{g: desg}` |
| Light curves fail for lack of a redshift | supply a metadata table (`--meta` or the metadata box) |
| "Light-curve fitting needs sncosmo + iminuit" | `pip install -e ".[lightcurves]"` |
| Many supernovae removed | read `removed_by_cuts.csv`; relax the cuts for samples that are already selected |
| "ignored …: size does not match" | a supplied matrix must have one row per table row, in the same order |
| χ²/dof far from 1 | check the column mapping and magnitude system, then try `sigma_int: fit` |
| A systematic is missing from the result | its input column is absent; the error-budget table gives the reason |
| The app does not open | browse to <http://localhost:8501>; if the port is busy, `sncov app --port 8502` |

## 20. Code structure and extension

```
src/sncov/
  readers.py       every file format                schema.py      column names, data levels
  lightcurve.py    SALT fits of raw light curves     quality.py     cuts, duplicates
  standardize.py   Tripp distances, light-curve errors
  covariance.py    statistical part, C = C_stat + C_sys
  systematics.py   systematic part                   scatter.py     per-sample σ_int fit
  validation.py    checks and repair                 merge.py       merging with a published sample
  cosmo.py         distances and the consistency check
  etacov.py        the matrix before α, β (six blocks)  paramfit.py  fit of H₀, Ωm, w, α, β, M
  pipeline.py      runs the stages in order          config.py      settings
  export.py        output files                      report.py, plots.py   HTML report
  viewer.py        10 × 10 matrix window             timing.py      stage timing
  simulate.py      simulated data                    app.py, cli.py web app and command line
tests/        automated tests            tools/       verification and data preparation
examples/     public-dataset configurations and download links
demo/         demonstration files        external/    Pantheon+ and Union3 reference files
validation/   last full verification     docs/        documentation and its sources
```

- **New column name:** add it to `ALIASES` in `schema.py`.
- **New systematic type:** add a case to `evaluate()` in `systematics.py` that returns Δμ for a 1σ shift.
- **New file format:** add a reader in `readers.py` that returns a table.
- In every case add a test under `tests/` and run `pytest`.

The PDF documents are rebuilt with `python docs/build/build_docs.py` (requires `pip install -e ".[docs,lightcurves]"` and the Windows fonts Calibri, Consolas and Segoe UI).

## 21. Glossary

| Term | Meaning |
|---|---|
| Type Ia supernova | thermonuclear explosion of a white dwarf with a nearly standard peak brightness |
| Redshift z | stretching of light by cosmic expansion; larger z means farther away |
| Light curve | brightness against time in each filter |
| MJD | Modified Julian Date, a continuous day count used for observation times |
| SALT2 / SALT3 | standard empirical models of Type Ia light curves |
| m_B, x1, c | peak magnitude, stretch and colour from a SALT fit |
| α, β, M | stretch and colour coefficients, and absolute magnitude, of the Tripp relation |
| Distance modulus μ | distance expressed in magnitudes |
| σ, σ² | error (standard deviation) and its square (variance) |
| Covariance | shared variance of two quantities |
| Correlation ρ | covariance divided by both errors; between −1 and +1 |
| σ_int | intrinsic scatter: brightness differences not removed by the corrections |
| Statistical error | random, independent for each supernova |
| Systematic error | a common cause shared by many supernovae |
| Eigenvalue | variance of the matrix along one independent direction; all must be positive |
| Positive definite | every combination of distances has positive variance |
| Cholesky factorisation | C = L Lᵀ, the "square root" of a matrix |
| Condition number | λ_max / λ_min, numerical stability of inversion |
| χ², dof | goodness-of-fit sum and degrees of freedom; χ²/dof ≈ 1 for honest errors |
| Ωm | matter density parameter of the universe |

## 22. References

Tripp 1998 · Higham 1988 · Jönsson et al. 2010 · Conley et al. 2011 (SNLS3) · Betoule et al. 2014 (JLA) ·
Kenworthy et al. 2021 (SALT3) · Brout et al. 2022, Scolnic et al. 2022 (Pantheon+) · Rubin et al. 2023 (Union3) ·
DES Collaboration 2024 (DES-SN5YR).
