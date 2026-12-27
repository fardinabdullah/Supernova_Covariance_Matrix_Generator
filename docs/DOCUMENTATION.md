# sncov — Supernova Distance Covariance Toolkit

**Reference documentation · version 1.1.0 · December 2026**

`sncov` turns Type Ia supernova data, in any common format and at any processing level, into a table of distance
moduli and the **N × N covariance matrix** of those distances (statistical + systematic). Every matrix is
mathematically validated, checked for realistic error sizes, and written together with everything needed to
reproduce it. The standardisation coefficients **α, β**, which turn light-curve parameters into distances, are fitted
with the matrix of the light-curve parameters (section 15). The result is ready for any cosmology fit.

| Document | Purpose |
|---|---|
| **This document** ([PDF](sncov_documentation.pdf)) | what the tool does, how to use it, how it works |
| [sncov_presentation.pdf](sncov_presentation.pdf) | slides for a talk: every method, followed down to single cells of the matrix; [with speaker notes](sncov_presentation_notes.pdf) |
| [sncov_cell_by_cell.pdf](sncov_cell_by_cell.pdf) | **every method**: how the value of a cell comes about, each calculation written out |
| [sncov_step_by_step.pdf](sncov_step_by_step.pdf) | the main route only: one supernova from its raw light curve to one cell |
| [sncov_visual_guide.pdf](sncov_visual_guide.pdf) | an illustrated explanation for readers without a physics background |
| [METHOD.md](METHOD.md) | the complete mathematics, with references |
| [REQUIREMENTS.md](REQUIREMENTS.md), [DESIGN.md](DESIGN.md) | what the software must do and the tests that prove it; how it is built |
| [VERIFICATION.md](VERIFICATION.md) | how the results were checked, what was found, known limits |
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
15. [The fit of α and β](#15-the-fit-of-α-and-β)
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
    (+ optional matrices)          C = C_stat + C_sys · validate · check       α, β (levels A, B)
                                   [A, B] fit α, β with the matrix             error budget, report,
                                                                               provenance
```

### 1.2 Scope

| In scope | Out of scope |
|---|---|
| Distances and their full covariance for SNe Ia | Classifying transients or rejecting non-Ia objects |
| Statistical and systematic error propagation | Deriving a survey's calibration uncertainties from raw images |
| Validation, repair and a goodness-of-fit check of the matrix | Full Bayesian inference (MCMC posteriors, combination with CMB or BAO) |
| Fitting α and β with the matrix | Measuring cosmological parameters (H₀, Ωm, w): the matrix is the input for that |
| Merging a new sample with a published one | Simulating selection bias (a supplied bias correction is used) |

Two fits use the matrix. The **fit of α and β** (section 15) is part of the calculation: the distances and their
matrix need both numbers. The **consistency check** (section 12) only tests whether the error sizes are right.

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
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
.\.venv\Scripts\Activate.ps1
```

The last line makes the command `sncov` known; repeat it in every new terminal. If Windows does not allow it, write
`.\.venv\Scripts\sncov` instead of `sncov`. On Linux and macOS use `.venv/bin/python` and `source .venv/bin/activate`.

| Install target | Adds |
|---|---|
| `pip install -e .` | core only: text, FITS, JSON and NumPy files; no light-curve fitting, no web app |
| `.[lightcurves]` | SALT light-curve fitting (sncosmo, iminuit) |
| `.[app]` | the web application (Streamlit, Plotly) |
| `.[excel]`, `.[hdf5]`, `.[parquet]` | these file formats |
| `.[dev]` | pytest and ruff, for the tests and the code check |
| `.[docs]` | the packages that rebuild the documents (section 20) |
| `.[all]` | everything above |

`requirements-lock.txt` lists the exact versions of all packages the tests were run with. To repeat that environment:
`pip install -r requirements-lock.txt`, then `pip install --no-deps -e .`

The first light-curve fit downloads the SALT model and filter curves from the sncosmo data server; they are cached
afterwards, so later fits work offline.

## 4. Quick start

The `demo/` folder contains one small file per data level. Each command below was run for this release; the
result columns show what to expect.

```powershell
sncov build demo\A_raw_lightcurves.csv -o results_A
sncov build demo\B_salt_parameters.FITRES -c demo\survey_config.yaml -o results_B
sncov build demo\C_distances_no_header.txt -o results_C
sncov build demo\E_survey_lightcurves.csv -o results_E
```

| Input | Level | Supernovae | Validation | χ²/dof | Ωm | Time |
|---|---|---|---|---|---|---|
| `A_raw_lightcurves.csv` | A (8 light curves) | 8 of 8 | passed | 4.3/7 = 0.61 | held at 0.3 (too few SNe) | 45 s |
| `A_raw_lightcurves_SNANA.zip` | A (SNANA `.DAT` in a zip) | 8 of 8 | passed | 4.3/7 = 0.61 | held at 0.3 (too few SNe) | 44 s |
| `B_salt_parameters.FITRES` + config | B | 401 of 405 | passed | 360.3/399 = 0.90 | 0.328 ± 0.025 | 27 s |
| `C_distances_no_header.txt` | C (no header line) | 400 of 400 | passed | 417.5/398 = 1.05 | 0.309 ± 0.022 | 29 s |
| `E_survey_lightcurves.csv` | A (a survey of 110 light curves) | 110 of 110 | passed | 86.4/108 = 0.80 | 0.314 ± 0.059 | 137 s |

Times include figures and the HTML report. They were measured on a computer that was busy with other programs; on a free one it takes
about half as long or less.

To start the web application instead:

```powershell
sncov app
```

It opens at <http://localhost:8501>. On Windows, double-clicking `Start_SN_Covariance_App.bat` does the same.

## 5. The web application

The application runs locally; uploaded data never leaves the computer. It follows the analysis step by step, from
a survey's own light curves to the covariance matrix of the distances:

| Tab | Shows |
|---|---|
| **1 · Light curves** | upload and build |
| **2 · m_B, x1, c** | every light curve with its SALT fit, and the fitted parameters |
| **3 · Matrix 1** | the **light-curve parameter covariance matrix** C_η: the errors of m_B, x1 and c |
| **4 · Distances** | α and β found using Matrix 1, one distance worked out in numbers, the Hubble diagram |
| **5 · Matrix 2** | the **distance modulus covariance matrix** C_μ: the errors of μ |
| **Checks**, **Downloads**, **Help** | is the matrix correct; all files; method and accepted formats |

Data that start later in the chain (published SALT parameters or distances) can be used too: the steps that are
not needed are then marked as such.

### 5.1 Settings (side panel)

Closed at the start; the **»** arrow at the top left opens it. The defaults are fine for a first run.

| Group | Controls | Notes |
|---|---|---|
| Load a YAML config | file upload | fills every control below; *Download this config (YAML)* saves the current values |
| Absolute magnitude and scatter | M; **Fit σ_int per sample** or a fixed σ_int; γ host-mass step and its location | σ_int per survey from a config file is shown under the field |
| Statistical error model | σ_v peculiar velocity, lensing coefficient, propagate redshift errors, *distance tables: μ errors are already total*, *use the survey's own error model (COVSCALE, COVADD)*, correlate duplicate SNe | |
| Quality cuts | apply SALT cuts, \|x1\| max, colour range, z min | all cuts are in the config (section 13) |
| Systematics | one checkbox and size per systematic | a systematic whose data are missing is skipped and reported |
| Fit of α and β | on/off, lowest redshift used to find them | section 15 |
| Light-curve fitting | SALT model, single-letter band system, band map, Milky Way dust | raw light curves only |

### 5.2 Step 1 · Light curves

| Element | Purpose |
|---|---|
| Five step cards | the whole analysis; after a build each is marked *done ✓* or *not needed* |
| **Raw light curves** | drop any number of files, or a zip |
| **Supernova information** (optional) | a table of name, z, MWEBV, host mass for light curves whose files lack them |
| **No raw light curves? Start from a later step** | upload light-curve parameters (starts at step 3) or distances (starts at step 4), with a covariance matrix if there is one; *An uploaded N×N matrix is…* `auto` (total for distances, systematic for parameters), `total`, `systematic` or `ignore` |
| **Combine with a published sample** | a published table plus its matrix (e.g. Pantheon+), to append the new supernovae to it |
| **Your files** | one line per file: format, what it contains and the number of rows or light curves; expand it to see and correct the column mapping |
| **Method** | SALT or direct (section 5.7); with SALT, also how to get α and β (section 5.6) |
| **Build options** | the model of the consistency check (`LCDM`, `wCDM` or `none`), and an extra N × N CSV with names |
| **Build covariance matrix** | runs all steps; a progress bar, then a green message with the measured time |

What a file contains is recognised from its columns, so a file in the "wrong" upload box still works.

### 5.3 Steps 2 to 5 and Checks

| Tab | Content |
|---|---|
| **2 · m_B, x1, c** | choose a supernova: its parameters with errors, χ²/dof of the fit, and the light curve (points) with the fitted SALT curves (lines); table of all fits; failed fits; supernovae removed by the quality cuts |
| **3 · Matrix 1** | correlations of m_B, x1 and c (30 supernovae drawn, spread over redshift); each supernova's own 3 × 3 matrix, from its light curve alone and with all error sources, with downloads: one matrix (CSV), all in one table (CSV) or all as separate files (zip) |
| **4 · Distances** | α and β with errors and whether they were fitted; μ = m_B − M + α·x1 − β·c worked out for any supernova; Hubble diagram; table of all distances in matrix order |
| **5 · Matrix 2** | heatmap of the total, statistical, systematic or any single component, as covariance or correlation, sorted by redshift (very large matrices are thinned for display only); *Read the numbers*, a movable window of up to 10 × 10 real values with *Jump to supernova* and CSV export; error budget (blue statistical, orange systematic) and the systematics with *applied* / *skipped*; the merged matrix after a merge |
| **Checks** | validation of the matrix (section 11), number of supernovae, median σμ (0.46 × this value ≈ fractional distance error), condition number (section 11.3), starting point, measured build time; the consistency check (section 12); automatic decisions; fitted scatter per sample; duplicates; time per stage; run log and provenance |

### 5.4 Downloads

*Download everything (zip)* or any single file (section 14). Each button shows the file size. For large samples
the figures, HTML report and zip are finished in the background; until then the button reads *Preparing the zip
of everything…* and *Refresh downloads* updates the page. The individual matrix files are available at once.

The application keeps its copies of the uploads and results only as long as the page is open: they are deleted after the
page has been closed or loaded again, and when the application stops. So download what you need.

### 5.5 Help

The steps, a summary of the method and the table of accepted formats and column names.

### 5.6 A new telescope, and the two ways to get α and β

**Filter curves.** SALT must know which part of the spectrum each filter sees. The curves of the large surveys are
built in; for any other telescope open **Your telescope's filter curves** on the first page (command line:
`--filters`). Give one file per filter with two columns, wavelength and transmission, named like the band in the
light curves (`g.dat`), or one table with the columns filter, wavelength and transmission. Å, nm and µm are
recognised, and so are percentages. The curve must be the total photon response: filter, detector and optics, plus
the atmosphere when the fluxes are not corrected for it. Its height does not matter, its shape does. An uploaded curve
is used before a built-in filter of the same name, and the app lists the bands that have no curve of their own.
The fluxes need a zero point in a magnitude system sncosmo knows (AB by default).
Try it with `demo/F_new_telescope_lightcurves.csv` and `demo/F_filter_curves.csv`.

**α and β.** The first page offers both methods:

| Choice | When | What happens |
|---|---|---|
| **Fit them from these supernovae** | 20 or more supernovae | α, β are found with Matrix 1 (section 15) |
| **Use published values** | a small first sample | the values entered are used as they are, everywhere |

Published values have errors too. Enter them in the fields *error of α* and *error of β* (command line: `--alpha-beta-err`,
settings: `standardization.alpha_err`, `beta_err`). They move all distances together and enter Matrix 2 as a shared error.
Fitted values need no such entry; section 15.4 explains why.

### 5.7 Two methods from light curves to distances: SALT and direct

The first page offers both under **Method** (command line: `--method salt` or `--method direct`):

| | **SALT** (default) | **Direct** (MLCS2k2) |
|---|---|---|
| The fit gives | m_B, x1, c | the distance modulus μ itself, with the light-curve shape Δ and the host dust A_V |
| α, β | needed: fitted or published | not used |
| Matrix 1 (C_η) | yes | does not exist: there is no m_B, x1, c |
| Matrix 2 (C_μ) | from Matrix 1 with α, β | from the errors of the direct distances plus the same shared errors |
| Useful range | all redshifts of its filters | nearby, z below about 0.15 |

Both need Matrix 2: it holds the errors of the distances, whichever way the distances were found.

**How the direct fit works.** The MLCS2k2 model (Jha, Riess & Kirshner 2007, from sncosmo; downloaded once, 95 MB) is
compared with the light curve on a grid of peak time, Δ and A_V; μ is solved exactly at every grid point. The points
are summed with the weights exp(−χ²/2) and the dust prior exp(−A_V/0.33), A_V ≥ 0, which gives the mean and the
3 × 3 covariance of μ, Δ, A_V. There is no MCMC and no randomness. Host dust has R_V = 1.9, the value this version of the
model was trained with. The model's own error, 0.05 mag near peak and 0.10 mag early, late and at the blue and red ends, was
measured on the CfA3 light curves. The Milky Way dust systematic is found by refitting each light curve.

**Compare the two.** Build once with each method on the same files: **4 · Distances** then shows
the difference for every supernova.

| Test | Result |
|---|---|
| 64 light curves simulated with MLCS2k2 itself, z 0.02 to 0.45 | mean error of μ 0.001 to 0.017 mag: unbiased |
| DES-SN5YR LOWZ, 148 real supernovae in both methods | they differ by 0.055 mag (robust) or 0.071 mag (standard deviation); scatter around the expected distances: direct 0.18, SALT 0.17 mag |

**Limits.** Beyond z ≈ 0.15 the two methods drift apart by 0.1 to 0.2 mag, so the direct method is for nearby supernovae;
the tool adds a note when there are farther ones. Direct distances have their own zero point: they cannot be mixed or merged
with other tables.

## 6. Command line

| Command | Purpose |
|---|---|
| `sncov inspect FILE` | show how a file is read (format, level, column mapping) without building |
| `sncov build FILE ... -o DIR` | build the matrix and write every output |
| `sncov validate MATRIX` | run the checks of section 11 on any matrix file |
| `sncov view MATRIX [--table T] [--size 10]` | print up to 10 × 10 values |
| `sncov config -o my_config.yaml` | write a fully commented settings file (never over an existing one) |
| `sncov simulate -o DIR` | write simulated example data |
| `sncov app [--port 8502] [--host 0.0.0.0]` | start the web application. Only this computer can open it; with `--host 0.0.0.0` every computer in the network can |

Options of `sncov build`:

| Option | Meaning |
|---|---|
| `-c FILE` | settings file |
| `--map field=column` | column mapping, repeatable (e.g. `--map z=zCMB`) |
| `--meta FILE` | names, redshifts, dust and host masses for raw light curves |
| `--base TABLE MATRIX` | merge with a published sample |
| `--supplied-matrix auto\|total\|systematic\|ignore` | how to use a matrix loaded with the data |
| `--formats cov,cov_parts,npz,fits,csv` | which matrix files to write |
| `--no-cuts` | keep every supernova with valid values |
| `--wcdm` | use flat wCDM (w free) in the consistency check |
| `--no-fit` | do not fit α and β: use the values from the settings |
| `--alpha-beta A B` | use published α and β instead of fitting them, e.g. `0.141 3.101` (JLA) |
| `--alpha-beta-err EA EB` | the errors of the published values, e.g. `0.006 0.075` (JLA) |
| `--method salt\|direct` | how raw light curves become distances (section 5.7) |
| `--filters FILE …` | your telescope's filter curves (section 5.6) |
| `--keep-alpha-beta` | build the distances and matrix with α, β from the settings instead of the fitted ones |
| `--no-cosmo`, `--no-report`, `--no-figures` | skip these stages |

The folder given with `-o` holds the results of one run. Results of an earlier run in it are deleted first; other files stay.
The folder is checked before the calculation starts, and a run that would replace its own input file is refused.

| Exit code | Meaning |
|---|---|
| 0 | a valid matrix was written |
| 1 | a matrix was written, but it did not pass the checks of section 11 |
| 2 | wrong input or settings: nothing was calculated; the message `ERROR: …` says what to change |

`sncov --debug build …` shows the full Python error, and `sncov --version` the version.

## 7. Python API

```python
import sncov

result = sncov.run(["demo/B_salt_parameters.FITRES"])

C = result.covariance.cov  # N x N matrix in mag^2
table = result.covariance.table  # supernovae, same order as C
print(result.covariance.validation.summary())  # validation result
print(result.covariance.error_budget())  # size of each component
print(result.cosmology.summary())  # consistency check
print(result.ab_fit.summary())  # fitted alpha, beta with errors (levels A, B)
C_ab = result.eta_cov.cov(0.14, 3.1)  # the matrix for any other alpha, beta (levels A, B)
result.export("results")  # every output file
```

With custom settings:

```python
from sncov import Config, run

config = Config.from_yaml("demo/survey_config.yaml")  # or Config()
config.standardization.sigma_int = "fit"
config.cuts.z_min = 0.01
result = run(["demo/B_salt_parameters.FITRES"], config)
```

`result.covariance.stat_components` and `result.covariance.systematics` give every individual component. The calls work in notebooks and
in plain scripts; light curves are fitted in several processes at the same time (`config.lightcurve.n_jobs`).

## 8. Input data

### 8.1 Required columns per level

| Level | Required | Useful optional columns |
|---|---|---|
| A | time, band, flux + error + zero point (or mag + error); redshift and MWEBV per supernova (file header, column or information table); details in section 8.5 | RA, Dec, host mass, survey |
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
| any other size | ignored, with a note |

A table that carries both SALT parameters and distances, uploaded with a matching N × N total matrix (Pantheon+),
is processed at level C so that the published errors are used as they are.

### 8.4 Redshifts, names and repeated files

| Case | What happens |
|---|---|
| Only heliocentric redshifts, with sky positions (RA, Dec) | converted to the CMB frame with the motion of the Sun (369.82 km/s, Planck 2018) |
| Only heliocentric redshifts, no positions | used as they are, with a warning: nearby distances can be off by up to 0.13 mag at z = 0.02 |
| Blank names | called `unnamed_row1`, …; two blank names are never taken for one supernova |
| The same file given twice, also under another name | used once |
| The same supernova from two surveys | both rows are kept and linked (section 10.4) |

### 8.5 Light curves of your own survey

One row per measurement, for example as CSV:

```
name,z,mwebv,ra,dec,mjd,filter,flux,fluxerr,zp,zpsys
SN01,0.0461,0.031,188.73625,-1.03417,59987.447,g,4307.05,290.34,27.5,ab
SN01,0.0461,0.031,188.73625,-1.03417,59990.585,g,7521.43,316.40,27.5,ab
```

| Column | Rule |
|---|---|
| date | a number of days, MJD or JD (columns `mjd`, `jd`, `hjd`, `bjd`, `time`); a date written as text is refused |
| brightness | flux and its error, or calibrated magnitude (`mag`) and its error (`magerr`). Negative (instrumental) magnitudes are refused: add the zero point of the exposure first |
| `zp` | needed with fluxes: magnitude = zp − 2.5 log₁₀(flux). Fluxes in microjansky have 23.9, in nanomaggies 22.5. Without it 27.5 is used, the scale of SNANA's `FLUXCAL`, and a note says so |
| `mwebv` | E(B−V) of the dust in the Milky Way in this direction, from a dust map. Without it the supernova is fitted as if there were no dust, and a note says so. An unknown dust of 0.1 mag shifts the distance by about 0.1 mag. Write 0 only if there is none |
| `z` | in the CMB frame; or `zHEL` with RA and Dec. If it is not known yet, leave it blank or write 0, and give it in the information table |
| RA, Dec | degrees, or 12:34:56.7 and −01:02:03 |
| not detected | best is the measured flux with its error, also when it is negative: the fit uses it. Otherwise leave the brightness blank, or write `>21.3` or 99: such rows are left out and counted |

`sncov inspect FILE` shows how a file is understood, with all notes.

### 8.6 Missing values

Catalogues write −1, −9, −99, −999, 0 or 99 where they have no value. A number that cannot be real is such a mark, and so is exactly −1
or −9 (but x1 can be −1, and for a sky position both numbers must be the same mark). It is read as a blank cell, and a note gives the
column and the number of cells. The limits are wide, so that no real value is lost:

| Quantity | Read as blank outside |
|---|---|
| redshift, and its error | −0.1 to 20 (also exactly 0), −0.5 to 5 |
| error of the peculiar velocity | 0 to 5000 km/s; also exactly 999 |
| m_B, μ | 3 to 50, 10 to 60 |
| x0, and its error | 0 to 90 |
| x1, c | −90 to 90, −5 to 5 |
| errors of m_B, x1, c | 0 to 9, 0 to 90, 0 to 9 |
| covariances of m_B (or x0), x1, c | −5 to 5 |
| host mass (log₁₀ of solar masses), MWEBV | 1 to 20, −0.5 to 50 |
| bias correction, and its error | −5 to 5, 0 to 5 |
| fit probability | 0 to 1 |
| RA, Dec | −180 to 360, −90 to 90; also when both are exactly 0, −1 or −9 |
| COVSCALE, COVADD | 0 to 90, 0 to 9 |
| magnitude of a measurement | 0 to 50; also exactly 0 |
| zero point of a flux | −60 to 60 |

The errors of distances have no limit: surveys such as DES give doubtful supernovae an error of 10 mag and more on purpose.

| Blank cell | What happens |
|---|---|
| redshift, m_B, x1, c or μ, or the error of one of the last four | the supernova is removed and listed; a blank error is never read as zero |
| covariance of m_B, x1, c; error of the redshift or of the bias correction | taken as zero, with a note |
| bias correction, host mass | this supernova gets no such correction, with a note |
| MWEBV | light curves are fitted without dust, and the error of the dust maps is zero for this supernova, with a note |
| RA, Dec | no conversion of a heliocentric redshift (with a note), no match by position |
| velocity error | the value of the settings is used |

## 9. Processing pipeline

`sncov.pipeline.run` executes nine steps; each is timed and written to the log.

| # | Step | Levels | What happens |
|---|---|---|---|
| 1 | Read | all | each file is opened, its format and columns recognised, and its level decided |
| 2 | Fit the light curves | A | SALT gives m_B, x1, c with their 3 × 3 covariance; the direct method gives μ. Failed fits are listed with the reason |
| 3 | One table | all | columns get standard names; m_B and its covariances are derived from x0 if needed |
| 4 | Quality cuts | all | defaults: \|x1\| < 3, −0.3 < c < 0.3, σ_x1 < 1.5, σ_peak < 2 days, fit probability > 0.001, z ≥ z_min; rows without a valid error are always removed |
| 5 | Supplied matrices | all | applied by size (section 8.3) |
| 6 | Matrix 1 | A, B | the covariance of (m_B, x1, c), independent of α and β (section 15.1) |
| 7 | α, β, distances, Matrix 2 | all | α and β are fitted with Matrix 1 (levels A, B); then μ and C_μ are built with them and validated |
| 8 | Merge | optional | block matrix with a published sample |
| 9 | Consistency check | all | χ² of the Hubble diagram (section 12) |

After that the files of section 14 are written.

**σ_int fitted as well.** With `sigma_int: fit`, the scatter depends on α, β and the other way round. Steps 6 and 7 are then
repeated until no σ_int changes by more than 0.002 mag (at most 6 times, usually 2 or 3).

Flow per level:

```
Level A   light curves → SALT fit → m_B, x1, c → continue as level B
Level B   m_B, x1, c → cuts → covariance of (m_B, x1, c)
          → fit α, β → μ and C_μ → validate → export
Level C   μ as given → cuts → C_stat + C_sys
          → validate → export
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

dμ/dz is computed exactly for the fiducial cosmology; at low redshift it tends to 2.17 / z. At level C the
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

Further types: `parameter` (α, β, M, γ, position of the mass step), `column` (your own shifts), `matrix` (an external N × N
matrix), `eta_derivatives` (derivatives of m_B, x1, c for each supernova, as published by Union3) and `alpha_beta_blocks`
(the six matrices of JLA). Systematics whose input columns are missing are skipped and reported.

The errors of **published** α and β (`alpha_err`, `beta_err`) are shared errors too: Δμ = x1 · σ_α and Δμ = −c · σ_β.

### 10.4 One supernova observed twice

Two rows describe the same explosion when they have the same name, or lie within 1″ of each other with Δz ≤ 0.001. `SN 2016coj`,
`AT2016coj` and `2016coj` are one name. The rows count as two supernovae, with a note, when something contradicts it: peak dates more than
10 days apart (a galaxy can have two supernovae; the DES sample has five such pairs), or the same name with redshifts more than 0.02
apart (two surveys may number their supernovae 1, 2, 3).

Two rows of one explosion share its intrinsic scatter, its lensing and its velocity, so the cell between them gets

> C_ab = σ_int,a · σ_int,b + σ_lens,a · σ_lens,b + σ_v,a · σ_v,b

Two limits keep this physical. When the quoted redshift errors already contain the velocity, the shared part is the smaller
of the two. For distance tables the shared part is at most 90 % of the quoted variance.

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

- **Models:** flat ΛCDM (parameter Ωm) or flat wCDM (Ωm, w); H₀ = 70 km/s/Mpc is a fixed reference value; the free offset dM
  is the common zero point of all distances, so this choice does not matter.
- **Minimisation:** trust-region Newton method with exact derivatives, starting at Ωm = 0.3, Ωm limited to 0.01–0.99
  ([minimise.py](../src/sncov/minimise.py)). About five trials are enough.
- **Uncertainty:** from the second derivatives of χ², equivalent to the range where χ² rises by 1.
- **Fixed Ωm:** with fewer than 20 supernovae, a maximum redshift below 0.3 or direct distances, Ωm is held at 0.3 and only dM is
  fitted. The same happens when the best Ωm lies at a limit, which means that these supernovae cannot tell it. The app and the
  report say so. χ²/dof remains a valid test of the error sizes.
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
| `standardization.alpha_err`, `beta_err` | 0 | errors of published α, β, shared by all supernovae; not used when α, β are fitted |
| `standardization.sigma_int` | 0.10 | a number, `{default: …, SURVEY: …}`, or `fit` |
| `standardization.sigma_int_bounds` | [0, 0.3] | range allowed when σ_int is fitted |
| `standardization.gamma`, `mass_step` | 0, 10 | host-mass step size and location |
| `uncertainties.sigma_vpec_kms` | 250 | peculiar-velocity dispersion |
| `uncertainties.lensing_coeff` | 0.055 | lensing σ / z |
| `uncertainties.zerr_includes_vpec` | auto | whether quoted redshift errors already contain velocities |
| `uncertainties.level_c_err_is_total` | true | level-C errors are complete |
| `uncertainties.use_survey_error_model` | false | use COVSCALE / COVADD columns (Pantheon+, DES) |
| `uncertainties.floor` | 0 | extra error of every distance, added in quadrature |
| `cuts.*` | section 9 | quality cuts |
| `duplicates.enabled`, `match_radius_arcsec`, `max_dz`, `max_dz_same_name`, `max_dt_days` | true, 1, 0.001, 0.02, 10 | link repeated supernovae (section 10.4) |
| `lightcurve.model`, `band_map`, `band_prefix` | salt3, {}, sdss | light-curve fitting |
| `lightcurve.zpsys`, `band_zpsys` | ab, {} | magnitude system of the fluxes, for all bands or per band |
| `lightcurve.snana_mag_offset` | 0.27 | puts m_B on the scale of Pantheon+ and DES; 0 keeps the scale of sncosmo and JLA |
| `lightcurve.n_jobs` | 0 | parallel fits: 0 = all cores but one, 1 = one after the other |
| `lightcurve.method` | salt | `salt` or `direct` (section 5.7) |
| `lightcurve.direct_host_rv`, `direct_av_scale`, `direct_model_err`, `direct_z_max`, `direct_wave_range` | 1.9, 0.33, 0.05, 0.15, [3400, 9000] | direct method: host dust law and prior, model error, redshift beyond which a note is given, usable bands |
| `cuts.av_max`, `cuts.delta_max` | 1.5, 0.7 | direct method: strong dust and fast faders are removed |
| `lightcurve.filters` | {} | your telescope's own filter curves, `{name: file}` relative to the settings file, or the curves themselves |
| `prefer_level` | auto | force `B` or `C` for tables carrying both |
| `columns` | {} | column mapping, e.g. `{z: my_redshift}` |
| `systematics` | the five of section 10.3 | list of systematics |
| `fiducial.H0`, `Om0` | 70, 0.3 | cosmology for dμ/dz and the fixed-Ωm check |
| `fit.enabled` | true | the fit of α and β (section 15) |
| `fit.fit_alpha_beta` | auto | fit α and β when m_B, x1, c are available (levels A, B) |
| `fit.use_fitted_alpha_beta` | true | build the exported distances and matrix with the fitted α, β; false keeps `standardization.alpha`, `beta` (use this to reproduce a published matrix) |
| `fit.z_min`, `fit.min_sn` | 0.01, 20 | supernovae below `z_min` are not used to find α and β but stay in the matrix; with fewer than `min_sn`, the α and β of the settings are used |

Every setting is checked before a run starts. A misspelt name, a negative error or reversed limits stop the run with a
message that lists all of them and the allowed values.

Example:

```yaml
standardization:
  sigma_int: {default: 0.10, LOWZ: 0.12}
systematics:
  - {name: calibration, type: calibration, sigma: 0.01, surveys: {DES: 0.005, LOWZ: 0.015}}
  - {name: redshift_shift, type: redshift, sigma: 4.0e-5}
  - {name: mw_extinction, type: mwebv, fraction: 0.05, R_B: 4.1}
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
| `lightcurve_fits.csv` | fitted parameters (level A): m_B, x1, c with SALT; μ, Δ, A_V and their covariances with the direct method |
| `lightcurve_failures.csv` | light curves that could not be fitted, with the reason (level A) |
| `merged_covariance.cov`, `merged_table.csv` | merged sample (after a merge) |
| `validation.json` | every check of section 11, and repair details |
| `report.html`, `figures/` | self-contained report with all figures |
| `alpha_beta_fit.json` | fitted α and β with errors and correlation, χ², and the two by-products M and Ωm (levels A, B) |
| `covariance_mB_x1_c.npz` | the matrix **before** α and β are chosen: the six blocks v0, va, vb, v0a, v0b, vab and the table of m_B, x1, c (levels A, B; section 15.1) |
| `covariance_per_supernova.csv` | one row per supernova with the six numbers of its own (m_B, x1, c) matrix: `lc_…` from its light curve alone, `all_…` with every error source (levels A, B) |
| `config_used.yaml` | every setting of the run; rerunning with it reproduces the matrix exactly |
| `provenance.json` | SHA-256 of every input, software versions, time, host and run log |

`--formats` adds `covariance_stat.cov` and `covariance_sys.cov` (`cov_parts`) and `covariance_total.csv` (`csv`).

## 15. The fit of α and β

α and β turn m_B, x1 and c into a distance, so the distances and their covariance matrix need them. The tool finds them
from the uploaded supernovae ([paramfit.py](../src/sncov/paramfit.py)), or uses published values if you choose that.

### 15.1 The matrix before α and β

The matrix of section 10 is the covariance of the distance errors. But each distance depends on α and β:

> μ = m_B − M + α·x1 − β·c + δ_host − δ_bias

So the matrix of the measured m_B, x1 and c comes first (Matrix 1 in the app; the approach of JLA, Betoule et al. 2014).
It does not depend on α and β. For any α, β the distance matrix follows from it:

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

Levels A and B have m_B, x1 and c, so α and β are fitted. At level C (finished distances) and with the direct method they
are not needed.

### 15.2 Method

> χ² = rᵀ C_μ(α, β)⁻¹ r,   r = m_B − M + α·x1 − β·c + δ − μ_model(z)

- α and β are the values with the smallest χ², found with a trust-region Newton method ([minimise.py](../src/sncov/minimise.py)). For
  every trial the matrix C_μ(α, β) is rebuilt from the blocks and factorised (Cholesky). The derivatives of χ² are exact, so
  about five trials are enough.
- **Two by-products.** The common zero point M and, when the redshifts reach 0.3, Ωm in μ_model are left free too, so that a wrong
  value cannot pull α and β away. They are written to `alpha_beta_fit.json` but are not results. The expansion rate does
  not matter: it only moves all distances together (tested).
- **Few distant supernovae** cannot tell Ωm. It then runs to a limit; the fit is repeated with Ωm held at 0.3, and the log says so.
- **Errors:** from the second derivatives of χ² at the minimum, with all correlations.
- **Not used in this fit:** supernovae below `fit.z_min` (0.01), because their own motion hides the distance. They stay in the matrix.
- **Small samples:** with fewer than `fit.min_sn` (20) supernovae, the α and β of the settings are used.
- **Convention:** as in JLA, the term ln det C(α, β) is not added to χ².

### 15.3 Results

| Data | Fitted by sncov | Published or true value |
|---|---|---|
| JLA, 740 SNe, published blocks | α = 0.141 ± 0.006, β = 3.10 ± 0.08 | α = 0.141 ± 0.006, β = 3.101 ± 0.075 (Betoule+2014) |
| demo B (simulated SALT parameters) | α = 0.134 ± 0.008, β = 3.07 ± 0.10 | α 0.148, β 3.112 |
| **Blind test, level A:** 110 simulated raw light curves (`demo/E_survey_lightcurves.csv`) | α = 0.167 ± 0.012, β = 3.25 ± 0.17 | α 0.165, β 2.90 (not the defaults); β is 2.1σ high |

In 60 simulated surveys of 200 supernovae (true α 0.165, β 2.90) the mean fitted values were α = 0.1641 and β = 2.895, and the
pulls had means −0.11 and −0.06 and widths 0.88 and 1.02 (ideal 0 and 1). So the fit is unbiased and its errors have the right size.

### 15.4 The errors of α and β

Do they belong in Matrix 2? It depends on where α and β come from.

| α, β | In Matrix 2 | Why |
|---|---|---|
| fitted to the same supernovae | no extra term | their errors come from the measurement errors that are already in the matrix; adding them again would count them twice |
| published | a shared error for all supernovae (`alpha_err`, `beta_err`) | the errors are new information, and a wrong value moves all distances together |

This was tested with 150 simulated surveys in which α and β were fitted each time. The squares of the true distance errors are
0.981 ± 0.010 of what Matrix 2 says (1 is ideal). With an extra term they would be 0.963.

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
    comoving = FlatLambdaCDM(H0=70, Om0=om).comoving_distance(z).value  # Mpc
    r = mu - (5 * np.log10((1 + z_hel) * comoving) + 25)
    return r @ C_inv @ r - (ones @ C_inv @ r) ** 2 / (ones @ C_inv @ ones)  # best offset removed


best = minimize_scalar(chi2, bounds=(0.05, 0.8), method="bounded")
h = 0.01
curvature = (chi2(best.x + h) - 2 * chi2(best.x) + chi2(best.x - h)) / h**2
print(f"Om = {best.x:.3f} +- {np.sqrt(2 / curvature):.3f}")
```

With `covariance_mB_x1_c.npz` the same can be done with α and β free: load the blocks `v0 … vab` and the columns
`mb`, `x1`, `c`, `mu_offset`, and for each trial compute μ = mb − M + α·x1 − β·c + mu_offset and C from the formula
of section 15.1.

## 16. Verification

The complete account, with every number, the known limits and the commands to repeat it, is in
[VERIFICATION.md](VERIFICATION.md). In short:

| Question | How it was checked | Result |
|---|---|---|
| Is every formula programmed correctly? | automated tests, each formula against an independent calculation | [test report](../validation/TEST_REPORT.md) |
| Does the whole chain work? | comparisons with published results, simulations and separate calculations | [test report](../validation/TEST_REPORT.md) |
| Is the matrix of a real survey right? | separate calculation from the published errors of Union3 (4,355,569 cells) and JLA (740 × 740) | no difference; ≤ 5 × 10⁻¹⁵ mag² |
| Are the errors the right size? | 100,000 simulated surveys with known truth | measured / claimed variance 0.9995 |
| Are α and β right? | JLA with its published blocks | 0.141 ± 0.006 and 3.10 ± 0.08; published 0.141 ± 0.006 and 3.101 ± 0.075 |
| Does it agree with a published matrix? | Pantheon+ from SALT parameters, with the survey's error model | error sizes 0.985 of the published ones, links correlated 0.995 |
| Do the light-curve fits work? | 40 simulated light curves | offsets m_B 0.000, x1 +0.004, c +0.001 |
| Does the direct method work? | simulated and 111 real light curves | unbiased for z < 0.15 |

What these comparisons establish: where a survey's systematics are supplied (Union3, JLA, Pantheon+), the tool
propagates them exactly. With the tool's **generic default systematics** instead, Pantheon+ error sizes are close
(median ratio 1.05) but the off-diagonal structure is not (correlation 0.11): realistic systematics must come from
the survey.

| Command | Checks | Needs |
|---|---|---|
| `python tools/run_all_tests.py` | code style and all automated tests; writes `TEST_REPORT.md` | internet for the first light-curve test |
| `python tools/validate_all.py` | the comparisons; writes `validation_report.html` | the public datasets; checks without data are marked *skipped* |
| `python tools/verify_matrix.py` | Union3 matrix against an independent calculation | nothing else |
| `python tools/compare_with_pantheon.py` | Pantheon+ comparison | Pantheon+ files ([how to get them](../examples/public_datasets/README.md)) |

The results of the last complete run are in [TEST_REPORT.md](../validation/TEST_REPORT.md) and
[validation_report.html](../validation/validation_report.html).

## 17. Performance

Measured on the development computer (Windows 11, laptop CPU):

| Case | Time |
|---|---|
| 400 supernovae, level B or C | about 1 s; 4 to 7 s including files, figures and report |
| JLA, 740 supernovae | about 1 s |
| Pantheon+, 1590 supernovae | 6 s from the SALT parameters; 22 s with the published matrix, mostly to read its 33 MB text file |
| Union3, 2087 supernovae | 27 s: 18 s for the scatter of 25 samples, 2 s for α and β |
| 186 raw light curves (CfA3) | about 1.5 min, dominated by light-curve fitting |

The time of the matrix algebra grows with N³ and its memory with N² (about 0.9 GB for 2087 supernovae); light-curve fitting grows
linearly with the number of light curves. The fit of α and β builds and factorises the N × N matrix about five times (section 15.2).
A computer that is busy with other programs needs two to three times as long.

## 18. Limitations

- Type Ia supernovae only; no classification.
- Systematic uncertainties must be supplied for publication work; the defaults are generic starting values. A new telescope
  must measure its own calibration error: the 0.01 mag of the settings is only a typical value.
- The tool ends at the covariance matrix. It does not measure H₀, Ωm or w; section 15.5 shows how the files are used for that.
- The errors of α and β come from the curvature of χ² (Gaussian approximation).
- The direct method is for nearby supernovae (section 5.7).
- Selection bias is not simulated; a supplied bias correction is used.
- The velocities of neighbouring galaxies count as independent, and so do two supernovae in one galaxy, although they share a part.
- Outliers are not removed beyond the quality cuts.
- "Any format" means the formats of section 8.2; unknown column names and filters must be mapped.

## 19. Troubleshooting

| Symptom | Remedy |
|---|---|
| "sncov is not recognized" (Windows) | activate the environment first (section 3) |
| "could not recognise the columns" | the message names what is missing; if the column has another name, choose it in the app or give it as `--map time=night` |
| "wrong setting(s): …" | the message names each setting and the allowed values (section 13) |
| "only heliocentric redshifts given" | nothing to do if RA and Dec are present; else add them, or a CMB redshift |
| "information table: lists 3 of the 8 light curves" | the names in the table and in the light curves must be the same; capital letters and a leading SN or AT do not matter |
| "… have no Milky Way dust value (MWEBV)" | add a column `mwebv` to the light curves, or upload a table with name and MWEBV (section 8.5) |
| "the fluxes have no zero point" | add a column `zp` (section 8.5) |
| "the magnitudes are not calibrated" | add the zero point of each exposure to the magnitudes (section 8.5) |
| "… were read as blank" | nothing to do if these cells mark missing values; otherwise check the unit of the column (section 8.6) |
| "the light curves have no usable date" | give the dates as numbers, MJD or JD |
| "… count as different supernovae" | nothing to do if they are; otherwise check their names, redshifts and peak dates (section 10.4) |
| "left out, it holds exactly the same data as …" | the same file was given twice; it is used once |
| "α and β could not be fitted" | too few supernovae or an invalid Matrix 1: use published values with their errors |
| "cannot map band … to an sncosmo bandpass" | add the filter to `lightcurve.band_map`, e.g. `{g: desg}`, or load its curve (section 5.6) |
| Light curves fail for lack of a redshift | add an information table (`--meta`, or its upload box in the app) |
| "Light-curve fitting needs sncosmo + iminuit" | `pip install -e ".[lightcurves]"` |
| Many supernovae removed | read `removed_by_cuts.csv`; relax the cuts for samples that are already selected |
| "ignored …: size does not match" | a supplied matrix must have one row per table row, in the same order |
| χ²/dof far from 1 | check the column mapping and magnitude system, then try `sigma_int: fit` |
| A systematic is missing from the result | its input column is absent; the error-budget table gives the reason |
| "cannot replace …: it is open in another program" | close the file; Excel, for example, locks the files it shows |
| The app does not open | browse to <http://localhost:8501>; if the port is busy, `sncov app --port 8502` |

## 20. Code structure and extension

```
src/sncov/
  readers.py       every file format                schema.py      column names, data levels
  lightcurve.py    SALT fits of raw light curves     quality.py     cuts, duplicates
  direct.py        direct distances (MLCS2k2)        filters.py     a telescope's own filter curves
  standardize.py   Tripp distances, light-curve errors
  covariance.py    statistical part, C = C_stat + C_sys
  systematics.py   systematic part                   scatter.py     per-sample σ_int fit
  validation.py    checks and repair                 merge.py       merging with a published sample
  cosmo.py         distances and the consistency check
  etacov.py        the matrix before α, β (six blocks)  paramfit.py  fit of α and β
  pipeline.py      runs the stages in order          config.py      settings
  export.py        output files                      report.py, plots.py   HTML report
  viewer.py        10 × 10 matrix window             timing.py      stage timing
  simulate.py      simulated data                    cli.py         command line
  webapp.py        pages of the web application      app.py         starts it
  workfolder.py    its temporary folders, deleted with the session
tests/        automated tests            tools/       tests, verification and data preparation
examples/     public-dataset settings    external/    Union3 reference files
demo/         demonstration files        docs/        documents; docs/build/ their sources
validation/   results of the last complete run
```

[DESIGN.md](DESIGN.md) describes the data flow, the layers and the conventions.

- **New column name:** add it to `ALIASES` in `schema.py`.
- **New systematic type:** add a case to `evaluate()` in `systematics.py` that returns Δμ for a 1σ shift.
- **New file format:** add a reader in `readers.py` that returns a table.
- In every case add a test under `tests/`, a line in [REQUIREMENTS.md](REQUIREMENTS.md), and run `python tools/run_all_tests.py`.

All PDF documents, the flow chart and the slides are rebuilt with `python docs/build/build_docs.py`. It needs
`pip install -e ".[docs,lightcurves]"`, the Windows fonts Calibri, Consolas and Segoe UI, and Microsoft Edge or Google Chrome for the slides.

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

The full list is at the end of [METHOD.md](METHOD.md). Most important here: Betoule et al. 2014 (JLA, the two matrices),
Tripp 1998 (distances), Kenworthy et al. 2021 (SALT3), Jha, Riess & Kirshner 2007 (MLCS2k2), Brout et al. 2022 and Scolnic
et al. 2022 (Pantheon+), Rubin et al. 2023 (Union3), Higham 1988 (repair of a matrix).
