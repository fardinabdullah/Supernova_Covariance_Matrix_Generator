# Design

How the software is built, for people who maintain or review it. The formulas are in [METHOD.md](METHOD.md).

## 1. Purpose and limits

`sncov` turns observations of Type Ia supernovae into distances and the covariance matrix of these distances. The matrix
is the product. The tool ends there: it does not measure the Hubble constant or any other property of the universe.

## 2. Data flow

One function, `pipeline.run()`, does everything. The web application, the command line and Python all call it, so they
cannot give different results.

| Step | Function | In | Out |
|---|---|---|---|
| 1 Read | `_read` → `readers.load` | files | tables, light curves, matrices; SHA-256 of each file |
| 2 Fit the light curves | `_fit_light_curves` → `lightcurve.py` or `direct.py` | level A | level B (m_B, x1, c) or level C (μ) |
| 3 One table | `_one_table` | all tables | one table, one level |
| 4 Quality cuts | `quality.apply_cuts` | table | kept and removed supernovae |
| 5 Supplied matrices | `_assign_matrices` | matrices | total, systematic, or 3N × 3N |
| 6 Matrix 1 | `_build_matrices` → `etacov.py` | level B | six N × N blocks of the (m_B, x1, c) covariance |
| 7 α, β, distances, Matrix 2 | `_build_matrices` → `paramfit.py`, `covariance.py` | Matrix 1 | μ and C = C_stat + C_sys |
| 8 Merge (optional) | `_merge_with` → `merge.py` | published sample | one larger matrix |
| 9 Consistency check (optional) | `_consistency_check` → `cosmo.py` | μ, C | χ²/dof |

With σ_int to be fitted as well, steps 6 and 7 repeat until σ_int, α and β no longer change (at most 6 times).

```
A  light curves ──► SALT fit ──► m_B, x1, c ─┐
B  SALT parameters ──────────────────────────┴─► Matrix 1 ──► α, β ──► μ, Matrix 2 ─┐
A  light curves ──► direct fit (MLCS2k2) ──► μ ─┐                                    ├─► checks ──► files
C  distances ───────────────────────────────────┴──────────────────► μ, Matrix 2 ───┘
```

## 3. Modules

| Layer | Modules | May use |
|---|---|---|
| Interfaces | `webapp.py` (started by `app.py`, its folders from `workfolder.py`), `cli.py` | everything below |
| Control | `pipeline.py`, `timing.py` | everything below |
| Output | `export.py`, `report.py`, `plots.py`, `viewer.py` | results only |
| Calculation | `lightcurve.py`, `direct.py`, `standardize.py`, `covariance.py`, `systematics.py`, `etacov.py`, `paramfit.py`, `scatter.py`, `merge.py`, `validation.py` | the basis |
| Basis | `config.py`, `schema.py`, `readers.py`, `filters.py`, `cosmo.py`, `minimise.py`, `quality.py` | NumPy, SciPy, pandas, Astropy |

`sncosmo`, `iminuit`, Streamlit and the file-format libraries are optional and are imported only where they are needed.

## 4. Conventions

| Subject | Rule |
|---|---|
| Units | magnitudes and mag²; velocities km/s; time in days (MJD); wavelength in Å |
| Order | every matrix has the order of the rows of `hubble_table.csv`; nothing is sorted behind the user's back |
| Column names | all input names are translated once, in `schema.py`; the rest of the code knows only the standard names |
| Missing values | marks such as −9 or 99 become blank cells (NaN) at the same place; the rest of the code never sees a mark |
| Redshift | `z` is in the CMB frame, `zhel` in the heliocentric frame (light-curve fits, observed wavelengths) |
| Matrix parts | each error source is a matrix of its own with a name; the total is their sum |
| Reference distance scale | H₀ = 70 km/s/Mpc, Ωm = 0.3, only for dμ/dz and the check; the result does not depend on H₀ |
| Randomness | only `simulate.py` uses random numbers, always with a fixed seed; fits are deterministic |
| Results folder | holds the results of one run: older ones are deleted first, files that sncov did not write stay |
| Temporary files | each session of the web application has one folder, deleted when the session ends; the folders of a program that was closed by force are deleted at the next start |
| Parallel fits | light curves are fitted in worker processes. A worker loads only sncov, never the start file of the program, so plain scripts work on every system |

## 5. Errors and warnings

- **Stop:** unusable input, wrong settings or a matrix that cannot be built raise an exception with a message that says what
  to change. The command line prints `ERROR: …` and returns 2 for wrong input, 1 for an invalid matrix, 0 for success. The app
  shows the message in red.
- **Go on, but say so:** anything decided or left out is shown with the result, in the report and in the log: skipped
  systematics, blank cells, light curves without a dust value, repaired matrices, converted redshifts, α and β taken from the settings.
- **Never silent:** a blank error is never read as zero, and a systematic without its data is never approximated.

## 6. Numerical choices

| Problem | Choice | Accuracy |
|---|---|---|
| Distance integral | cumulative trapezoid rule on a fine grid | < 2 × 10⁻⁵ mag against Astropy |
| dμ/dz | analytic | 10⁻⁵ relative against a numerical derivative |
| χ² = rᵀC⁻¹r | Cholesky factorisation, never the inverse matrix | — |
| Smallest χ² (fit of α, β; consistency check) | trust-region Newton method with exact derivatives; M solved exactly | the same minimum as a general search to 0.001 of the error, from any starting values (tested) |
| Errors of the fits | from the second derivatives of χ² | agrees with repeated simulations |
| Matrix not positive definite | nearest positive-definite matrix (Higham 1988), reported | — |
| Large matrices | float64; the build of Union3 (2087 × 2087) takes about half a minute and 0.9 GB of memory | — |

## 7. Security

- Files are data. Pickles are never loaded; `.npz` files are opened with `allow_pickle=False`.
- Zip archives are checked for unsafe paths before unpacking.
- The web application runs on the user's computer and accepts connections only from it (`sncov app --host` changes this).
  Uploaded data do not leave the computer, and Streamlit's usage statistics are switched off.
- The only network access is the download of the model files by sncosmo at the first light-curve fit.

## 8. How to extend it

| To add | Change | And |
|---|---|---|
| a column name | `ALIASES` in `schema.py` | |
| a file format | a reader in `readers.py` that returns a table | a test in `test_readers.py` |
| a systematic error | a case in `evaluate()` in `systematics.py` that returns Δμ for a shift of 1σ | its key in `SYSTEMATIC_KEYS` in `config.py` |
| a method for distances | a module like `direct.py` that returns `mu`, `mu_err` for each light curve | `lightcurve.method` in `config.py` |

Every change needs a test and a line in [REQUIREMENTS.md](REQUIREMENTS.md). See [CONTRIBUTING.md](../CONTRIBUTING.md).
