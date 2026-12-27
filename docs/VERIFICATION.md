# Verification and validation

How sncov was checked, what was found, and what the checks do not show. **Verification** asks whether the software calculates its formulas correctly.
**Validation** asks whether the results describe real supernovae.

The numbers below are from the last complete run. The files are written by the test programs themselves:
[TEST_REPORT.md](../validation/TEST_REPORT.md), [validation_report.html](../validation/validation_report.html), [results.csv](../validation/results.csv).

## 1. Summary

| Question | Answer | Section |
|---|---|---|
| Is every formula programmed correctly? | yes, each one agrees with an independent calculation | 2 |
| Is the matrix of a real survey right? | yes: a separate calculation from the published errors gives the same cells (Union3, JLA), and the published matrix of Pantheon+ agrees to 1.5 % in size | 3 |
| Are the errors in Matrix 2 those that really occur? | yes: 100,000 simulated surveys give a variance ratio of 0.9995 | 4 |
| Are α and β right, and their errors? | yes: JLA is reproduced, and 150 + 60 simulated surveys show no bias | 5 |
| Do the light-curve fits work, also for a new telescope? | yes, on simulated light curves with known truth and on real ones | 6 |
| Does the direct method work? | yes for z < 0.15; it drifts against SALT farther out | 7 |
| Can the default systematic errors be used for a publication? | **no**: a survey must supply its own | 9 |

## 2. Every formula against an independent calculation

The expected value is always calculated outside sncov: with NumPy, SciPy or Astropy written into the test, or by hand.

| What | Agreement |
|---|---|
| distance μ(z) against Astropy | better than 2 × 10⁻⁵ mag |
| dμ/dz against a numerical derivative | 10⁻⁵ relative |
| light-curve term, scatter, lensing, velocity, redshift error (405 supernovae) | 7 × 10⁻⁷ relative or better |
| each of the 12 kinds of systematic error, every cell of 405 × 405 | 3 × 10⁻¹¹ mag² or better |
| Matrix 1 gives Matrix 2 back for the α, β used | 10⁻¹⁵ relative, checked in every run |
| derivatives of χ² in the fit of α and β against numerical ones | 0.002 of their size |
| smallest χ² against a general search with a separately written χ² | 0.001 of the error, from any starting values |
| one supernova seen by two telescopes | 4 × 10⁻¹⁰ mag² |
| heliocentric → CMB redshift, against Pantheon+ (1701 supernovae) | median 3 × 10⁻⁶ in z |
| the same supernovae in 15 table formats, and 5 matrix formats | 4 × 10⁻¹⁵ and 5 × 10⁻¹³ mag² |
| app, command line and Python for the same data | no difference |
| run repeated with the saved settings | bit for bit the same |

In addition, the numbers of single cells were calculated **by hand** for every method. [sncov_cell_by_cell.pdf](sncov_cell_by_cell.pdf) shows
these calculations. When the document is built, every printed number is compared with the one from sncov, and a difference stops the build.

## 3. Real surveys

| Sample | What was given to the tool | Compared with | Result |
|---|---|---|---|
| **Union3**, 2087 supernovae | m_B, x1, c with errors and the effects of 517 systematic errors, all published | a separate calculation in NumPy | all 4,355,569 cells equal |
| **JLA**, 740 supernovae | parameters and the six published matrices | the recipe of the JLA team, in NumPy | 740 × 740 cells equal to 5 × 10⁻¹⁵ mag² |
| **Pantheon+**, 1590 supernovae | parameters, the survey's error columns and its eight systematic matrices | the **published matrix** | size of the errors 0.985 of the published ones (68 % between 0.973 and 0.997); off-diagonal cells correlate with 0.995 |

Union3 publishes no matrix for its single supernovae, only one for 22 redshift bins. The first line therefore proves the calculation, not the errors that went into it.

**Test of the exported files.** A separate program read them and fitted Ωm. It must agree with the papers, because the same supernovae and errors were used:

| Sample | Ωm from the exported files | Published |
|---|---|---|
| JLA | 0.295 ± 0.033 | 0.295 ± 0.034 |
| Union3 | 0.349 ± 0.030 | 0.356 ± 0.027 |
| Pantheon+, matrix built by sncov | 0.335 ± 0.018 | 0.334 ± 0.018 |

With the published matrix of Pantheon+ the same program gives 0.331 ± 0.018, so our matrix and the published one lead to the same result.

## 4. Does Matrix 2 describe the errors that really occur?

This is the most direct test. 100,000 surveys of 80 supernovae were simulated. Every error source was drawn from its own distribution, in code that does not use sncov.
The scatter of the distances around the truth **is** then the real covariance, and it can be compared with Matrix 2.

| Test | Result | Ideal |
|---|---|---|
| variance measured / variance in Matrix 2 | 0.9995, single supernovae 0.990–1.008 | 1 |
| shared errors: width of the pulls | 1.01 | 1 |
| the same without the calibration term | 99 times too large | must be noticed |

The test notices mistakes. It fails clearly when a term is left out or an input is slightly wrong: no dust term, no redshift offset, scatter 0.09 instead of 0.10 mag, lensing 0.040 instead
of 0.055, velocity 225 instead of 250 km/s, β 2.9 instead of 3.112.

## 5. α and β

| Test | Result | Truth |
|---|---|---|
| JLA with its published matrices | α 0.1413 ± 0.0064, β 3.103 ± 0.081 | published 0.141 ± 0.006, 3.101 ± 0.075 |
| 60 simulated surveys of 200 supernovae | mean α 0.1641, β 2.895 | 0.165, 2.90 |
| 150 simulated surveys of 120 supernovae | mean α 0.1475 ± 0.0012, β 3.126 ± 0.012; pull widths 1.05 and 1.08 | 0.148, 3.112; 1 |
| blind test from 110 raw light curves (demo file E) | α 0.167 ± 0.012, β 3.25 ± 0.17 | 0.165, 2.90 |

- In the blind test β is 2.1 of its errors above the truth. Such a deviation is expected in about 1 of 28 fits; the 210 repeated surveys show that there is no bias.
- **Do the errors of fitted α and β belong in Matrix 2?** No. With fitted values the squares of the true distance errors are 0.981 ± 0.010 of Matrix 2. With an extra term they would be 0.963,
  so the term would count the same errors twice. For published α, β the term is added.

## 6. Light curves (SALT3) and a new telescope

| Test | Result |
|---|---|
| 40 simulated supernovae, fitted back | mean offsets m_B 0.000, x1 +0.004, c +0.001; pull widths 0.51, 0.80, 0.42 |
| CSV and SNANA files of the same light curves | the same m_B to 0.0001 |
| real CfA3 light curves | 129 supernovae, valid matrix; 81 in common with Pantheon+: median difference m_B −0.037, colour +0.014 mag |
| invented filters, read from curve files | 12 supernovae: mean errors m_B 0.002, x1 0.020, colour 0.003 |
| the same with the filter curves of another telescope | colour wrong by 0.085 mag: a survey must use its own curves |

Pull widths below 1 mean cautious errors: they contain the error of the SALT3 model, which the simulated light curves do not have. The differences to Pantheon+ are expected, because Pantheon+ used
SALT2 and its own recalibration.

## 7. Direct method (MLCS2k2)

| Test | Result |
|---|---|
| 60 simulated supernovae | mean error of μ +0.0035 mag; pull widths μ 0.92, Δ 1.02, A_V 1.20 |
| grid sum against 218,075 points calculated one by one | μ 37.9305 ± 0.0257 both ways |
| Matrix 2, every cell of 60 × 60 | 1.4 × 10⁻⁹ mag² |
| real CfA3 light curves | 111 supernovae, valid matrix; 67 in common with Pantheon+ scatter by 0.084 mag (robust) or 0.131 mag (standard deviation) |

Against Pantheon+ the direct distances drift by −0.073 mag per factor 10 in redshift. The method is therefore offered for nearby supernovae only, and the tool warns beyond z = 0.15.

## 8. Faults found by these checks

Version 1.1.0 was reviewed from the first to the last step. Faults that affected results or could mislead:

| Fault | Effect | Now |
|---|---|---|
| few supernovae with z just above 0.3: Ωm ran to its limit in the fit of α, β, and nothing was said | 7 of 60 simulated samples of 22 supernovae; β shifted by up to 0.7 of its error in the ones we compared | Ωm is held at 0.3 and the report says so |
| consistency check in the same case | printed Ωm = 0.0000 ± 0.0000 | the same |
| the fit of α and β built and factorised the full matrix about 330 times | Union3 took more than 2 minutes, on a busy computer much longer | exact derivatives, 5 matrices, 1.5 s, the same result |
| heliocentric redshifts were used as if they were CMB redshifts | up to 0.13 mag at z = 0.02 | converted with the sky position, or reported |
| errors of published α and β could be entered only as an expert setting | easily forgotten | own fields and `--alpha-beta-err` |
| shared velocity of duplicates larger than the redshift error that contains it | correlation too high | limited |
| rows with blank names were taken for one supernova | wrong links | each gets its own name |
| marks for missing values (−9, −999, 99) were used as numbers | light curves with 99 for "not detected": m_B wrong by up to 0.11 mag, colour by up to 0.1; an unknown dust value of −9: m_B wrong by more than 30 mag; unknown positions of −999 in the DES table: up to 105 supernovae linked as one | read as blank cells, with a note |
| the same for −1 as error of the redshift, and for impossible zero points (−99, 99) of single measurements | error of that distance 87 mag instead of 0.15; m_B wrong by 0.3 mag, or the fit failed without a useful reason | read as blank cells; a test makes sure that every column has its limits, or a reason why it needs none |
| magnitudes without their zero point (negative ones) were used as they are | the supernova got an impossible m_B | the file is refused with the reason |
| a light curve without a dust value was fitted as if there were no dust, and nothing was said | 0.1 mag of dust shifts the distance by about 0.1 mag | the app, `sncov inspect` and the report say so |
| an information table that writes a name differently (`SN 2027abc` for `2027abc`) was not used for it | redshift and dust value stayed unknown, and nothing was said | capitals and the prefix do not matter; the report says how many light curves the table lists |
| dates in columns such as `HJD` were not recognised | the file was refused, and the message did not name the missing column | recognised; the message names what is missing |
| `FLUXCAL` was combined with the zero point of the exposure (`ZPT`) | m_B wrong by 3 mag | its own zero point, 27.5 |
| two supernovae in one galaxy were taken for one | five pairs in the DES table | told apart by the date of the peak |
| two surveys that use the same numbers as names | wrong links | told apart by redshift and date |
| misspelt or negative settings were accepted | a wrong matrix without a message | the run stops and lists them |
| demo file A was 0.27 mag too bright | distances of the demo shifted | made again on the right scale |
| a Python script without `if __name__ == "__main__":` that fitted light curves on Windows or macOS | every fit failed, no matrix | plain scripts work, like the example in the README |
| the web application never deleted its copies of uploads and results | up to 870 MB on the disk for each session | deleted when the page is closed, after a crash at the next start |
| a second run into the same results folder | four files of the first survey, among them its α and β, stayed among the results of the second | the folder holds the results of the last run only |
| the results folder was checked after the calculation | a mistyped folder cost the whole run | checked before the run starts |

All changes are listed in [CHANGELOG.md](../CHANGELOG.md). Each fault has a test that fails without the correction.

## 9. Known limits

1. **Systematic errors must come from the survey.** The default values are typical, not measured. With them the errors of Pantheon+ have about the right size (ratio 1.05), but the links between
   supernovae do not match the published ones (correlation 0.11).
2. **Selection effects are not calculated.** They are applied when the table provides a correction.
3. **Outliers** and supernovae of other types are removed only by the quality cuts.
4. **The simulations use the tool's own model of a supernova** (SALT3, MLCS2k2). They test the calculation, not the model.
5. **The direct method** is for z < 0.15.
6. **Velocities** of neighbouring galaxies count as independent, and so do two supernovae in one galaxy, although they share a part.
7. In 100 simulated surveys with strong telescope errors the true Ωm lay within 1σ in 62 % of the cases (ideal 68 %), and the pulls had a width of 1.08. The error bars derived from the matrix are therefore
   right to about 10 %. Without the systematic part the width would be 1.89.
8. **The complete set of tests runs only on Windows 11 with Python 3.14.** GitHub repeats the tests that need no downloaded model files under Linux
   with Python 3.12 after every push (`.github/workflows/tests.yml`). On 27 December 2026 these were 267 of the 279, and all passed. The start
   file (`.bat`) and the fonts of the PDF documents exist only on Windows.

## 10. How far can the results be trusted?

The table uses the factors of [NASA-STD-7009B](https://standards.nasa.gov/sites/default/files/standards/NASA/B/1/NASA-STD-7009B-Final-3-5-2024.pdf), *Standard for Models and Simulations* (2024),
Appendix E. It is our own assessment. sncov is not a NASA product and has not been assessed by NASA.

| Factor | State |
|---|---|
| **The software** | |
| Data pedigree | published models (SALT3, MLCS2k2) and constants, each with its source in [METHOD.md](METHOD.md); test data from public releases |
| Verification | every requirement has an automated test, listed in [REQUIREMENTS.md](REQUIREMENTS.md) |
| Validation | three published surveys, and simulations with known truth |
| Technical review | only by its developers. **An independent review by an expert in the field is recommended before a publication** |
| Process and product management | versions, change log, requirements, automatic tests |
| **Each use** | |
| Use assessment | the limits are listed in section 9, and the tool warns when one is crossed. **Not yet used for a publication** |
| Input pedigree | every input file is recorded with its SHA-256; the quality of the data is the responsibility of the survey |
| Uncertainty characterization | the result *is* the uncertainty; its size is tested in section 4 |
| Results robustness | independent of starting values and file format; the effect of every option on a cell is shown in [sncov_cell_by_cell.pdf](sncov_cell_by_cell.pdf) |
| Technical review | to be done for each analysis |
| Process and product management | every run saves its settings, versions and log, and can be repeated bit for bit |

## 11. Repeat it

```powershell
python tools/run_all_tests.py           # code style and all automated tests
python tools/validate_all.py            # comparisons of sections 3 to 7
python tools/run_all_tests.py --full    # both
```

The comparisons with JLA, CfA3 and Pantheon+ need their public files; [examples/public_datasets](../examples/public_datasets/README.md) has the links. Without them these checks are marked *skipped*.
