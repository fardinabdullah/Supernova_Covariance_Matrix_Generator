# Change log

Versions follow [semantic versioning](https://semver.org). "Changes a result" marks changes that can alter numbers.

## 1.1.0 (December 2026)

A full review of the project: every formula, reader, setting and screen was checked again.

### Added

- **A second method for distances**, MLCS2k2 (`--method direct`): the distance straight from the light curve, without α and β,
  for nearby supernovae. The app can compare both methods.
- **Filter curves of a new telescope** (`--filters`, or the upload box in the app).
- **Matrix 1**, the covariance of m_B, x1 and c, for all supernovae together and for each one, with downloads.
- **Fit of α and β** with Matrix 1. Published values can be used instead, now with their errors
  (`standardization.alpha_err`, `beta_err`, `--alpha-beta-err`).
- Heliocentric redshifts are turned into CMB redshifts when only those are given.
- All settings are checked before a run; wrong ones are named with the allowed values.
- Simulation of 100,000 surveys that measures the covariance of the errors and compares it with Matrix 2.
- Requirements, design and verification documents, this change log, a licence file, automatic tests on GitHub, a test report.
- *sncov cell by cell*: every method, calculated by hand from the first number to the finished cell, and slides for a talk, with speaker notes.
- One command builds all documents again (`docs/build/build_docs.py`), another takes the pictures of the app (`docs/build/screenshots.py`).

### Changed

- **The tool ends at the covariance matrix.** It no longer fits the Hubble constant, Ωm or w as results. A fit of the
  Hubble diagram remains only as a test of the matrix (χ²/dof).
- *Changes a result:* distances and Matrix 2 are built with the **fitted** α, β. `fit.use_fitted_alpha_beta: false` keeps the
  values of the settings.
- *Changes a result:* with `sigma_int: fit`, the scatter and α, β are fitted in turn until they agree. Before, the scatter
  was fitted once, with the starting values of α and β.
- A merge with a published sample keeps the α, β of the settings, so that both samples use the same ones.
- The fit of α, β and the consistency check use exact derivatives of χ² (`minimise.py`). They need about 5 instead of 330 matrices: the
  fit for Union3 takes 1.5 s instead of 133 s and gives the same result to 0.00003 of the error.
- The app follows the five steps of the analysis.
- In the app, the parallel light-curve workers no longer load the web interface: they start faster and need less memory.
- The visual guide replaces the beginner's guide of version 1.0.0. The study guide of that version is in `docs/archive/` and is no longer updated.

### Fixed

- *Changes a result:* in small samples with z just above 0.3, Ωm could run to its limit while α and β were fitted, which shifted them, and the
  consistency check could print Ωm = 0.0000 ± 0.0000. Ωm is now held at 0.3 in this case, and the app, the report and the log say so.
- *Changes a result:* two measurements of one supernova could share more velocity error than their redshift errors contain,
  and more error than a distance table quotes. The shared part is now limited.
- *Changes a result:* when SALT parameters and distances were given together, the parameters lost their intrinsic scatter,
  lensing and velocity errors on the way to distances.
- Other computers in the network could open the web app, and `sncov app` left Streamlit's usage statistics switched on. Now only the own
  computer can open it (`--host` changes this), and nothing is reported.
- The comparison of the SALT and the direct distances in the app also counted supernovae beyond z = 0.15, where the direct method is not
  valid. Now the common shift and the scatter come from the valid range.
- On Windows and macOS, a Python script that gave light curves to sncov failed unless it had `if __name__ == "__main__":`, because
  every parallel worker ran the script again. Plain scripts, like the example in the README, now work.
- The web app never deleted its copies of the uploads and results: every session left up to 870 MB on the disk. They are now deleted
  when the page is closed and when the app stops, or, if it was closed by force, at the next start.
- A second run into the same results folder left files of the first run there, such as its `alpha_beta_fit.json`. The folder now holds
  the results of the last run only; files that sncov did not write stay.
- On the command line, an unusable results folder was noticed only after the whole calculation. It is now checked first, and a run
  never replaces its own input file. `sncov config -o FILE` no longer writes over an existing settings file.
- *Changes a result:* marks for missing values (−1, −9, −99, −999, 99 …) were used as numbers, without a message: in light curves (99 for
  "not detected"), in the headers of SNANA files and in tables. They are now read as blank cells, and a note says which ones.
- Magnitudes that are not calibrated (negative ones, without the zero point of the exposure) are refused with the reason.
- A redshift of exactly 0 in a light-curve file means "not known yet": the one in the information table is used.
- In Python, one file may be given without a list: `sncov.run("data.csv")`. Before, the message was "file not found: d".
- In Python, a misspelt name in `result.export("results", formats=[...])` was ignored. Now it is an error, as on the command line.
- *Changes a result:* `FLUXCAL` fluxes in a table were combined with the zero point of the exposure (`ZPT`). They now always use 27.5.
- *Changes a result:* two supernovae in one galaxy, or two that got the same number from two surveys, were taken for one. The peak date and the
  redshift now tell them apart (`duplicates.max_dt_days`, `max_dz_same_name`). `SN 2016coj`, `AT2016coj` and `2016coj` count as one name.
- Light curves without a value for the Milky Way dust were fitted as if there were no dust, and fluxes without a zero point as if it were 27.5,
  without a word. Now the app, `sncov inspect` and the report say so. They also say how many rows of the photometry are left out.
- Positions written in hours and minutes (12:34:56.7) are now read; before, they were ignored.
- The information table is matched with the light curves by name without regard to capitals or a leading `SN` or `AT`, and the report says
  when it does not list all of them; before, a different spelling left the redshift and the dust value out without a message.
- The usual date columns of telescope pipelines (`HJD`, `BJD`, `MJD-OBS`) are recognised. When a light-curve file is not recognised, the
  message names the column that is missing.
- A merge finds supernovae that the published sample already has also by position, not only by name.
- When no light curve could be fitted, the message did not give the reason.
- Supernovae with a blank name were treated as one and the same supernova.
- The same file given twice was used twice. Two uploads with the same name replaced each other.
- In simulated samples, the second measurement of a supernova was not independent of the first (`demo/B_salt_parameters.FITRES`
  was made again; five rows changed).
- The Hubble diagram in the app left out supernovae of small surveys when there were more than eight surveys.
- Names with letters outside ASCII stopped the FITS export.
- Wrong input on the command line gave a Python traceback; now it gives a message and exit code 2.
- When α and β cannot be fitted, the notes of the matrix now say so, not only the log.

## 1.0.0 (December 2026)

First complete version: readers for all common formats, SALT light-curve fits, statistical and systematic covariance,
validation and repair, merging with published samples, web application, command line and Python interface. Compared with
Pantheon+, JLA and Union3.
