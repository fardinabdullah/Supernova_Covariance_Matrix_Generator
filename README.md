# sncov — Supernova Distance Covariance Toolkit

`sncov` turns observations of Type Ia supernovae into **distances and the covariance matrix of these distances**
(statistical + systematic errors). It starts from raw light curves, from published light-curve parameters or from finished
distances, and reads the file formats used in the field.

```
light curves ──► m_B, x1, c ──► Matrix 1 ──► α, β ──► distances ──► Matrix 2      SALT (standard)
light curves ──► distances ──────────────────────────────────────► Matrix 2      direct method (MLCS2k2, nearby)
```

- **Matrix 1** is the covariance of the light-curve parameters (m_B, x1, c). It is needed to fit α and β.
- **Matrix 2** is the covariance of the distances, N × N, in mag². It is the result.

The tool ends at Matrix 2. It does not measure the Hubble constant or other properties of the universe; the exported files are the input
for such an analysis.

| Interface | For | Start with |
|---|---|---|
| **Web app** | uploading data and looking at every step | `sncov app` |
| **Command line** | pipelines and batch jobs | `sncov build data.csv -o results` |
| **Python** | notebooks and own programs | `sncov.run(["data.csv"])` |

<p align="center">
  <img src="docs/build/img/step5.png" width="520" alt="Step 5 of the web app: the errors that 401 supernovae share">
  <br><i>Step 5 of the web app: the errors that 401 supernovae of four simulated surveys share. Red: strongly linked.</i>
</p>

## Installation

Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
.\.venv\Scripts\Activate.ps1
```

The last line makes the command `sncov` known; repeat it in every new terminal. If Windows does not allow it, write `.\.venv\Scripts\sncov`
instead of `sncov`. On Linux and macOS use `.venv/bin/python` and `source .venv/bin/activate`.

On Windows, `Start_SN_Covariance_App.bat` opens the web app with a double click. `requirements-lock.txt` holds the exact versions the
tests were run with. The first light-curve fit downloads the model files (SALT3, about 1 minute); afterwards no internet is needed.

## Quick start

```powershell
sncov inspect demo\E_survey_lightcurves.csv                  # how is the file understood?
sncov build demo\E_survey_lightcurves.csv -o results         # 110 raw light curves -> both matrices
sncov view results\covariance_total.cov --size 5             # print a part of Matrix 2
sncov app                                                    # the same in the browser
```

```python
import sncov

result = sncov.run(["demo/E_survey_lightcurves.csv"])
C = result.covariance.cov  # Matrix 2, N x N, mag^2
print(result.covariance.validation.summary())
print(result.alpha_beta)  # the values used, and where they come from
result.export("results")  # matrices, tables, report.html
```

A new telescope brings its own filter curves: `--filters g.dat r.dat i.dat` (wavelength and transmission), or the upload box in the app.

## Input

The content is recognised by itself.

| Level | Content | Formats |
|---|---|---|
| **A** light curves | time, filter, flux or magnitude, error | text, CSV, SNANA `.DAT`, SNANA FITS (`HEAD` + `PHOT`), FITS tables, `.zip` |
| **B** light-curve parameters | z, m_B or x0, x1, c, errors, covariances | text, CSV, SNANA FITRES, JLA, FITS, ECSV, VOTable, IPAC, HDF5, Parquet, Excel, JSON |
| **C** distances | z, μ, σ_μ | as B, also without a header line |
| matrices | N × N, or 3N × 3N for (m_B, x1, c) | Pantheon `.cov`, text, `.npy`, `.npz`, FITS |

What the light curves of an own telescope must contain (date, filter, brightness with zero point, redshift, Milky Way dust), and how missing
values are treated: [Documentation, section 8.5](docs/DOCUMENTATION.md#85-light-curves-of-your-own-survey).

## Output

| File | Content |
|---|---|
| `covariance_total.cov`, `covariance.npz`, `covariance.fits` | Matrix 2: total, statistical, systematic and every component |
| `covariance_mB_x1_c.npz` | Matrix 1 |
| `hubble_table.csv` | z, μ and its errors for each supernova, in the order of the matrix |
| `alpha_beta_fit.json`, `lightcurve_fits.csv`, `removed_by_cuts.csv` | the steps before |
| `report.html`, `error_budget.csv`, `validation.json` | figures, size of every error source, checks of the matrix |
| `config_used.yaml`, `provenance.json` | everything needed to repeat the run: settings, SHA-256 of each input file, versions |

## What the matrix contains

| Own errors (diagonal) | Shared errors (all cells) |
|---|---|
| light-curve fit, intrinsic scatter, lensing, own motion of the galaxy, redshift | calibration of each survey, redshift offset, dust map of the Milky Way |
| | optional: selection effects, published α and β, M, host-mass step, own columns, derivatives or matrices |

One supernova observed twice is linked by the errors both observations share. New supernovae can be added to a published sample such as
Pantheon+. The default sizes of the systematic errors are typical values: **a survey must enter its own**, above all its calibration error.

## Documents

| Document | Content |
|---|---|
| [Presentation](docs/sncov_presentation.pdf) | slides: every method, followed down to single cells of the matrix ([with speaker notes](docs/sncov_presentation_notes.pdf)) |
| [Cell by cell](docs/sncov_cell_by_cell.pdf) | how the value of a cell comes about, for every method, each calculation written out ([map of the methods](docs/sncov_method_map.png)) |
| [Step by step](docs/sncov_step_by_step.pdf) | one supernova from its light curve to its cell ([flow chart](docs/sncov_flow_chart.png)) |
| [Visual guide](docs/sncov_visual_guide.pdf) | illustrated explanation without physics background |
| [Documentation](docs/DOCUMENTATION.md) ([PDF](docs/sncov_documentation.pdf)) | installation, app, command line, Python, settings, limits, common problems |
| [Method](docs/METHOD.md) | every formula, its source and its place in the code |
| [Requirements](docs/REQUIREMENTS.md), [Design](docs/DESIGN.md) | what the software must do and which test proves it; how it is built |
| [Verification](docs/VERIFICATION.md), [test report](validation/TEST_REPORT.md) | how it was checked, results, known limits |
| [Demo guide](demo/DEMO_GUIDE.md) | a demonstration, click by click |
| [Public datasets](examples/public_datasets/README.md), [Union3](external/union3/README.md) | real data for testing, with the expected results |
| [Changelog](CHANGELOG.md), [Contributing](CONTRIBUTING.md) | changes of each version; rules for changes |

## Verification in short

- Every requirement has an automated test, and every formula is compared with an independent calculation.
- From the published errors of real surveys the tool gives the same matrix as a separate calculation: Union3 (2087 × 2087) without any
  difference, JLA with the recipe of its team (740 × 740) to 5 × 10⁻¹⁵ mag².
- In 100,000 simulated surveys the errors that really occur are those of Matrix 2 (variance ratio 0.9995).
- With the error model and systematics of Pantheon+, the errors agree with the published 1590 × 1590 matrix to 1.5 % in size.

```powershell
python tools/run_all_tests.py           # code check and all tests, writes validation/TEST_REPORT.md
python tools/run_all_tests.py --full    # also the comparisons with published data and simulations
```

Details and limits: [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Folders

```
src/sncov/     the software                      docs/        documents, docs/build/ their sources
tests/         automated tests                   demo/        demonstration files and guide
tools/         tests, validation, conversion     examples/    settings and links for public datasets
validation/    results of the last complete run  external/    Union3 reference data
```

The modules of `src/sncov/` and the flow of the data are described in [docs/DESIGN.md](docs/DESIGN.md).

## Licence and citation

BSD-3-Clause, see [LICENSE](LICENSE); how to cite: [CITATION.cff](CITATION.cff). Please also cite the methods used, above all Betoule et al. 2014
(covariance matrix), Kenworthy et al. 2021 (SALT3), Jha et al. 2007 (MLCS2k2) and Barbary et al. (sncosmo). The full list is in
[docs/METHOD.md](docs/METHOD.md#16-references). Data in `external/` and in the public datasets belong to their authors.
