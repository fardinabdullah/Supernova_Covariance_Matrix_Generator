# sncov: project documentation

**Supernova Distance Covariance Toolkit, version 1.0.0**

This document explains what the project does, how to use it, how it works and how it was checked.
The full mathematics is in [METHOD.md](METHOD.md).

1. [What the project does](#1-what-the-project-does)
2. [Background: what a covariance matrix is](#2-background-what-a-covariance-matrix-is)
3. [Installation](#3-installation)
4. [Using the web app](#4-using-the-web-app)
5. [Using the command line](#5-using-the-command-line)
6. [Using Python](#6-using-python)
7. [Input data](#7-input-data)
8. [How the matrix is calculated](#8-how-the-matrix-is-calculated)
9. [Settings](#9-settings)
10. [Output files](#10-output-files)
11. [Using the matrix for cosmology](#11-using-the-matrix-for-cosmology)
12. [How the tool was checked](#12-how-the-tool-was-checked)
13. [Limits](#13-limits)
14. [Common problems](#14-common-problems)
15. [Code structure](#15-code-structure)
16. [Glossary](#16-glossary)

---

## 1. What the project does

`sncov` reads Type Ia supernova data and builds the **covariance matrix of their distances**. Cosmologists need
this matrix, together with the distances, to measure quantities such as the matter density Ωm.

```
supernova data                     sncov                            results
--------------     -----------------------------------------     ---------------------
light curves       1. read the file, recognise the columns       covariance matrix (N x N)
SALT parameters -> 2. fit the light curves, if the data is raw -> distances
distances          3. apply quality cuts                         error budget
                   4. calculate distances and errors             report with figures
                   5. build and check the matrix
```

- **Input:** raw light curves, SALT2/SALT3 parameters or finished distances, in the file formats listed in
  [section 7](#7-input-data).
- **Output:** for N supernovae, an N × N matrix in mag², plus the table of distances in the same order.
- **Three ways to use it:** a web app, a command line and a Python library. All three run the same code.

The tool does **not** set out to measure cosmology. It includes a small cosmology fit, but only to check that the
matrix is reasonable.

## 2. Background: what a covariance matrix is

A Type Ia supernova has a nearly known true brightness, so its apparent brightness gives its distance. The distance
is written as a **distance modulus** μ, in magnitudes. Every measured μ has an error, and some errors are **shared**.
For example, if a telescope's calibration is wrong by 0.01 mag, all its supernovae are wrong by the same amount.

The covariance matrix **C** holds both kinds of information:

- **Diagonal entry** C_ii: the squared error of supernova i. Its error is σ_i = √C_ii.
- **Off-diagonal entry** C_ij: how much supernovae i and j share their errors. Zero means nothing is shared.

**Small example.** Two supernovae from the same telescope, both at redshift 0.3, with only four error sources:

| Error source | Size (mag) | Squared (mag²) | Shared? |
|---|---|---|---|
| Light-curve measurement | 0.12 | 0.014400 | no |
| Intrinsic scatter | 0.10 | 0.010000 | no |
| Gravitational lensing, 0.055 × 0.3 | 0.0165 | 0.000272 | no |
| Telescope calibration | 0.01 | 0.000100 | **yes** |

Each diagonal entry is the sum of all four, 0.024772 mag², so each error is √0.024772 = 0.157 mag. The off-diagonal
entry is only the shared part:

```
C = | 0.024772   0.000100 |
    | 0.000100   0.024772 |
```

The shared part looks tiny, but it doesn't average out. With 1000 supernovae the random errors shrink to about
0.157/√1000 = 0.005 mag, while the calibration error stays at 0.01 mag. Leaving out the off-diagonal entries would
make the cosmology errors much too small.

## 3. Installation

You need Python 3.10 or newer. In PowerShell, inside the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

On Linux or macOS, activate with `source .venv/bin/activate` instead.

| Install option | Adds |
|---|---|
| `pip install -e .` | the core only: text, FITS, JSON and NumPy files, no light-curve fitting, no web app |
| `[lightcurves]` | light-curve fitting (sncosmo, iminuit) |
| `[app]` | the web app (Streamlit, Plotly) |
| `[excel]`, `[hdf5]`, `[parquet]` | these file formats |
| `[dev]` | pytest, for the automated tests |
| `[all]` | everything above |

The first light-curve fit downloads the SALT model and the filter curves, so it needs the internet. After that they
are stored on the computer.

## 4. Using the web app

Start it with `sncov app`, or on Windows by double-clicking `Start_SN_Covariance_App.bat`. It opens at
<http://localhost:8501>. It runs on your own computer, and the data you load stays there.

1. **Load settings (optional).** In the sidebar, use **Load a YAML config**, or change the values by hand.
2. **Load data.** In the tab **1 · Data**, drop one or more files into **Supernova data**.
3. **Check what was recognised.** **Detected inputs** shows the format, the data level and how each column was
   understood. If a column is wrong or missing, choose the right one from the lists.
4. **Build.** Click **Build covariance matrix**. The green message says how long it took.
5. **Look at the results** in the tab **2 · Results**:
   - **Validation** says whether the matrix is mathematically valid.
   - **Covariance matrix** and **Matrix values** show the matrix as an image and as numbers, up to 10 × 10 at a time.
   - **Hubble diagram** shows distance against redshift.
   - **Error budget** shows how much each error source contributes.
   - **Consistency check** shows whether the error sizes fit the data.
6. **Save** everything as one zip file from the tab **3 · Downloads**, or single files. Each button shows the
   file's size. For large samples the zip is prepared in the background for up to a minute; the button
   says **Preparing the zip of everything…** until then (click **Refresh downloads**).

To add your supernovae to a published sample such as Pantheon+, open **Merge with a published sample** in the first
tab and load its table and its matrix.

[demo/DEMO_GUIDE.md](../demo/DEMO_GUIDE.md) goes through the app click by click with example files.

## 5. Using the command line

| Command | What it does |
|---|---|
| `sncov inspect FILE` | shows how a file is understood, without building anything |
| `sncov build FILE ... -o FOLDER` | builds the matrix and writes all results |
| `sncov validate MATRIX` | checks any covariance matrix file |
| `sncov view MATRIX` | prints up to 10 × 10 values of a matrix |
| `sncov config -o my_config.yaml` | writes a settings file with comments |
| `sncov simulate -o FOLDER` | writes example data |
| `sncov app` | starts the web app |

A first try with simulated data:

```powershell
sncov simulate -o demo_data
sncov inspect demo_data/demo_salt_params.csv
sncov build demo_data/demo_salt_params.csv -o results
sncov view results/covariance_total.cov --table results/hubble_table.csv --size 4
```

The build keeps 402 of the 405 simulated supernovae and reports `[PASSED]`.

Useful options of `sncov build`:

| Option | Meaning |
|---|---|
| `-c my_config.yaml` | use a settings file |
| `--map z=my_redshift` | say which column is which (can be repeated) |
| `--meta targets.csv` | redshifts and other information for raw light curves |
| `--base TABLE MATRIX` | merge with a published sample |
| `--supplied-matrix total`, `systematic` or `ignore` | how to use a matrix loaded with the data |
| `--formats cov,cov_parts,npz,fits,csv` | which matrix files to write |
| `--no-cuts` | keep all supernovae that have valid values |
| `--no-cosmo`, `--no-report`, `--no-figures` | skip these parts |

`sncov build` returns exit code 0 only if a valid matrix was built, so scripts can test for that. Any other code means
that the matrix is invalid or could not be built.

## 6. Using Python

```python
import sncov

result = sncov.run(["demo_data/demo_salt_params.csv"])

C = result.covariance.cov                        # the N x N matrix, in mag^2
table = result.covariance.table                  # the supernovae, in the same order
print(result.covariance.validation.summary())    # is the matrix valid?
print(result.covariance.error_budget())          # size of each error source

result.export("results")                         # write all files
```

With your own settings:

```python
from sncov import Config, run

config = Config()                                # or Config.from_yaml("my_config.yaml")
config.standardization.sigma_int = 0.12
config.cuts.z_min = 0.01
result = run(["demo_data/demo_salt_params.csv"], config)
```

## 7. Input data

### Three kinds of data

The tool recognises the kind of data ("level") from the columns.

| Level | What it is | Columns needed |
|---|---|---|
| **A** | raw light curves | time, filter, flux (or magnitude) and its error; a redshift for each supernova |
| **B** | SALT parameters | z; m_B (or x0), x1 and c; their errors |
| **C** | distances | z; μ (or a corrected m_B); its error |

Level B lets the tool calculate the most: it works out the distances and all the error terms. At level C the quoted
errors are normally complete already, so the tool keeps them and adds the systematic errors.

Optional columns that improve the result: survey, covariances between m_B, x1 and c, sky position, redshift error,
host-galaxy mass, Milky Way dust (MWEBV) and bias correction.

### File formats

| Type | Formats |
|---|---|
| Text | CSV, TSV, space-separated, with or without a header line |
| Astronomy | FITS tables, SNANA (`.DAT`, FITRES, HEAD + PHOT FITS pairs), ECSV, VOTable, IPAC `.tbl`, JLA `lcparams` |
| General | Excel, HDF5, Parquet, JSON |
| Matrices | Pantheon `.cov`, square text, `.npy`, `.npz`, FITS image |
| Packed | `.gz` files and `.zip` archives with many files |

Keep the original names of SNANA `HEAD` and `PHOT` files, because the tool finds the second file from the name of
the first.

### Column names

Surveys use different names for the same thing. The tool knows the usual ones: `zHD`, `zCMB` and `z` are all
accepted as the redshift, for example. The full list is in [schema.py](../src/sncov/schema.py). Other names can be
mapped in the app, with `--map`, or in the settings file. If needed columns are missing, the tool stops with a
message and does not guess.

### Public data to try

[examples/public_datasets](../examples/public_datasets/README.md) has download links, settings files and expected
results for Pantheon+, Union2.1, DES-SN5YR, JLA and Union3.

## 8. How the matrix is calculated

The matrix is the sum of a statistical and a systematic part:

> **C = C_stat + C_sys**

Every formula, with its derivation, is in [METHOD.md](METHOD.md). In short:

**Step 1: light-curve fit (level A only).** The SALT3 (or SALT2) model is fitted to each light curve. This gives the
peak brightness m_B, the stretch x1, the colour c and their errors.

**Step 2: quality cuts.** Supernovae with unusual or poorly measured values are removed. The default limits are
|x1| < 3, |c| < 0.3, x1 error < 1.5, peak-time error < 2 days and fit probability > 0.001. Each removed supernova is
listed with the reason. Supernovae without a valid measurement error (blank, zero or negative) are always removed,
even with `--no-cuts`, unless a supplied matrix already holds the errors.

**Step 3: distance.** The Tripp relation corrects the brightness for stretch and colour:

> μ = m_B − M + α·x1 − β·c + host-mass correction − bias correction

**Step 4: statistical part.** These are added on the diagonal:

| Term | Formula | Reason |
|---|---|---|
| Light curve | aᵀ Σ a, with a = (1, α, −β) | measurement error of m_B, x1 and c (Σ is their 3 × 3 covariance) |
| Intrinsic scatter | σ_int² | supernovae are not perfectly equal |
| Lensing | (0.055 z)² | matter along the way bends the light |
| Peculiar velocity | (dμ/dz · (1+z) σ_v / c_light)² | galaxies move by themselves, 250 km/s by default |
| Redshift error | (dμ/dz · σ_z)² | measurement error of the redshift |
| Bias-correction error | σ_bias² | only if the data has it |

If two surveys observed the same supernova, the terms that both share are also added off the diagonal.

**Step 5: systematic part.** For each systematic error k, the tool moves the source of the error by 1σ and records
how much every distance changes. That list of changes is Δμ_k, and then:

> C_sys = Σ_k Δμ_k Δμ_kᵀ

This is where most of the off-diagonal entries come from. By default the tool includes calibration (0.01 mag per
survey), a redshift shift, Milky Way dust, the bias correction and the host-mass step. A term whose column is missing
is skipped, and the report says so.

**Step 6: check.** The tool tests that the matrix is finite, symmetric, has a positive diagonal and is positive
definite (so that it can be inverted). If rounding in the input makes it slightly invalid, it is replaced by the
nearest valid matrix, and the report shows how large the change was.

## 9. Settings

`sncov config -o my_config.yaml` writes all settings with comments. Leave out any setting to keep its default. The
most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `standardization.alpha`, `beta` | 0.148, 3.112 | stretch and colour coefficients (Pantheon+ values) |
| `standardization.M` | −19.253 | absolute magnitude |
| `standardization.sigma_int` | 0.10 | intrinsic scatter: one number, one per survey, or `fit` |
| `uncertainties.sigma_vpec_kms` | 250 | galaxy velocities in km/s |
| `uncertainties.lensing_coeff` | 0.055 | lensing error divided by z |
| `uncertainties.use_survey_error_model` | false | use the COVSCALE and COVADD columns of Pantheon+ or DES tables |
| `cuts.*` | see step 2 above | quality cuts |
| `lightcurve.model` | salt3 | model for raw light curves |
| `lightcurve.band_map` | empty | which filter is which, e.g. `{g: desg, r: desr}` |
| `prefer_level` | auto | `B` or `C`, for tables that have both SALT parameters and distances |
| `columns` | empty | column mapping, e.g. `{z: my_redshift}` |
| `systematics` | the five above | list of systematic errors |

Types of systematic error that can be listed:

| `type` | Meaning |
|---|---|
| `calibration` | brightness offset, for each survey |
| `redshift` | the same redshift shift for all supernovae |
| `mwebv` | scale error of the Milky Way dust map |
| `biascor` | scale error of the bias correction |
| `parameter` | error of α, β, M or the host-mass step |
| `column` | your own shift for each supernova, from a column |
| `matrix` | your own N × N matrix |
| `eta_derivatives` | shifts of (m_B, x1, c) for each supernova, as published by Union3 |

Example:

```yaml
standardization:
  sigma_int: {default: 0.10, LOWZ: 0.12}
systematics:
  - {name: calibration, type: calibration, sigma: 0.01, surveys: {DES: 0.005, LOWZ: 0.015}}
  - {name: beta_error, type: parameter, parameter: beta, sigma: 0.05}
```

A `systematics` list in your file **replaces** the default list, so include every term you want.

## 10. Output files

| File | Content |
|---|---|
| `covariance_total.cov` | the matrix as text: first N, then the N × N values (Pantheon+ format) |
| `covariance.npz` | NumPy file with the total, statistical and systematic matrices and every component |
| `covariance.fits` | the same as FITS, with the supernova table |
| `hubble_table.csv` | name, redshift, distance and errors of each supernova, **in the same order as the matrix** |
| `error_budget.csv` | size of each error source |
| `removed_by_cuts.csv` | removed supernovae and the reason |
| `lightcurve_fits.csv` | fitted parameters (raw light curves only) |
| `merged_covariance.cov`, `merged_table.csv` | the merged sample (only when merging) |
| `validation.json` | results of the matrix checks |
| `report.html`, `figures/` | report that opens in any browser, and its figures |
| `config_used.yaml` | all settings of the run |
| `provenance.json` | checksums of the input files, software versions, time and log |

With `--formats` you can also write `covariance_stat.cov` and `covariance_sys.cov` (`cov_parts`) and
`covariance_total.csv` (`csv`).

To repeat a run, use the same data with `-c config_used.yaml`.

## 11. Using the matrix for cosmology

The distances μ and the matrix C go into

> χ² = rᵀ C⁻¹ r, with r = μ − μ_model − offset

The best cosmology is the one with the smallest χ². The offset is a free number, because supernovae alone cannot
separate their absolute brightness from the Hubble constant. This complete example uses only the exported files and
no `sncov` code:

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

For the simulated data of section 5 this prints `Om = 0.293 +- 0.025`. The true value in the simulation is 0.3.

The app and the command line run a similar fit, called the **consistency check**. The number to look at is χ²/dof:

- **close to 1:** the error sizes fit the scatter of the data;
- **much larger than 1:** the errors are too small, or the data has outliers;
- **much smaller than 1:** the errors are too large.

## 12. How the tool was checked

**Against published data.** The same supernovae were put into the tool, and the matrices were compared:

| Data | Compared with | Result |
|---|---|---|
| Union3, 2087 supernovae | the equation calculated separately in NumPy | all 4,355,569 entries identical |
| JLA, 740 supernovae | JLA's published recipe and files | identical up to rounding (5 × 10⁻¹⁵ mag²) |
| Pantheon+, 1590 supernovae | the published matrix | median error size 0.985 of the published one; correlation of the off-diagonal entries 0.995 |

What these comparisons show, and what they don't:

- The systematic errors were **supplied** from each survey's published files. The Pantheon+ comparison also used that
  survey's COVSCALE and COVADD columns. So the comparisons test the calculation, not whether the tool can work out a
  survey's systematic errors by itself.
- With the tool's **general default errors**, the Pantheon+ error sizes are still close (median ratio 1.05), but the
  off-diagonal entries are not (correlation 0.11).

**Effect on cosmology.** With the same Pantheon+ distances and the same separate fit, our matrix gives
Ωm = 0.335 ± 0.018 and the published matrix gives 0.331 ± 0.018.

**Against a known truth.** In 100 simulated surveys with a true Ωm of 0.300, the average result was 0.304. The errors
were about 10% too small (pull width 1.10, where 1.00 is perfect). Without the systematic part they were far too small
(1.90).

**Repeat the checks:**

| Command | What it does | Needs |
|---|---|---|
| `pytest` | 77 automated tests | internet for the light-curve tests, the first time |
| `python tools/verify_matrix.py` | the Union3 comparison | nothing else |
| `python tools/compare_with_pantheon.py` | the Pantheon+ comparison | Pantheon+ files, see `tools/prepare_public_datasets.py` |
| `python tools/validate_all.py` | 75 checks of every feature | the public datasets |

The last results are in [validation/validation_report.html](../validation/validation_report.html) (download it and
open it in a browser). All 75 checks passed.

## 13. Limits

- **Only Type Ia supernovae.** The tool does not classify supernovae or remove other types.
- **Systematic errors must come from the survey.** The defaults are general values and a starting point. For a
  publication, enter the survey's own calibration errors and other systematics.
- **α, β and M are not fitted.** They are settings. Use the values of your own analysis.
- **Selection bias is not calculated.** A bias correction is used if the data contains one.
- **Outliers are not removed automatically**, apart from the quality cuts.
- **"Any format" means the formats in section 7.** An unknown column name has to be mapped by hand, and an unknown
  filter has to be named in `lightcurve.band_map`.
- **Size.** Time and memory grow quickly with N. 2087 supernovae took about 27 seconds on the development computer.
  Raw light curves take longer, because each one is fitted: 342 took about 6½ minutes in one run.

## 14. Common problems

| Problem | What to do |
|---|---|
| "could not recognise the columns" | Run `sncov inspect FILE` to see what is missing, then map the columns |
| "cannot map band … to an sncosmo bandpass" | Add the filter to `lightcurve.band_map`, e.g. `{g: desg}` |
| Light curves fail because there is no redshift | Add a table with `name` and `z` using `--meta`, or the metadata box in the app |
| "Light-curve fitting needs sncosmo + iminuit" | `pip install -e ".[lightcurves]"` |
| Many supernovae are removed | Read `removed_by_cuts.csv`. For published samples that were already selected, relax the cuts as in [pantheon_salt.yaml](../examples/public_datasets/pantheon_salt.yaml) |
| "ignored …: size does not match" | The matrix must have one row for each row of the table, in the same order |
| χ²/dof is far from 1 | Check the columns and the filters' magnitude system, then try `sigma_int: fit` |
| A systematic error is missing from the result | Its column is not in the data. The report gives the reason |
| The app does not open | Go to <http://localhost:8501> yourself. If the port is in use, run `sncov app --port 8502` |

## 15. Code structure

```
src/sncov/
  readers.py       reads every file format
  schema.py        column names and data levels
  lightcurve.py    SALT fits of raw light curves
  quality.py       quality cuts, repeated supernovae
  standardize.py   distances (Tripp relation) and light-curve errors
  covariance.py    statistical part, and the sum C = C_stat + C_sys
  systematics.py   systematic part
  scatter.py       fit of the intrinsic scatter
  validation.py    matrix checks and repair
  merge.py         merging with a published sample
  cosmo.py         theory distances and the consistency check
  pipeline.py      runs all the steps in order
  config.py        settings (template: data/default_config.yaml)
  export.py        output files
  report.py        HTML report          plots.py   its figures
  viewer.py        10 x 10 matrix window
  timing.py        time measurement
  simulate.py      simulated supernovae
  app.py           web app              cli.py     command line
tests/             automated tests
tools/             checks against published data, and data preparation
examples/          example data, example results, public datasets
demo/              files and script for a demonstration
external/          Pantheon+ and Union3 files used by the checks
validation/        results of the last full check
docs/              this document and METHOD.md
```

**To add a column name**, add it to `ALIASES` in `schema.py`. **To add a systematic error type**, add a case to
`evaluate()` in `systematics.py`: it only has to return the distance shifts Δμ for a 1σ change. **To add a file
format**, add a reader in `readers.py` that returns a table. In each case add a test in `tests/` and run `pytest`.

## 16. Glossary

| Term | Meaning |
|---|---|
| Type Ia supernova | exploding white dwarf star with a nearly constant peak brightness |
| Redshift, z | how much the expansion of the universe has stretched the light |
| Light curve | brightness of a supernova over time |
| SALT2, SALT3 | standard models that describe Type Ia light curves |
| m_B, x1, c | peak brightness, stretch (duration) and colour from the SALT fit |
| α, β | strength of the stretch and colour corrections |
| M | absolute magnitude, the standard true brightness |
| Distance modulus, μ | distance written in magnitudes |
| σ_int | intrinsic scatter: brightness differences that the corrections don't explain |
| Statistical error | random error, mostly separate for each supernova |
| Systematic error | error with a common cause, shared by many supernovae |
| Positive definite | property that a matrix needs so that it can be used as a covariance and inverted |
| χ²/dof | how well the errors match the scatter; about 1 is good |
| Ωm | matter density: the share of matter in the universe |

## References

Tripp 1998 · Conley et al. 2011 (SNLS3) · Betoule et al. 2014 (JLA) · Kenworthy et al. 2021 (SALT3) ·
Brout et al. 2022 and Scolnic et al. 2022 (Pantheon+) · Rubin et al. 2023 (Union3) · DES Collaboration 2024
(DES-SN5YR) · Jönsson et al. 2010 (lensing) · Higham 1988 (nearest valid matrix)
