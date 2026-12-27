# Test report

Written by `python tools/run_all_tests.py`. Do not edit by hand.

| | |
|---|---|
| Date | 27 December 2026, 14:20 |
| Version | sncov 1.1.0 |
| Computer | Windows 11, Python 3.14.10, 4 cores |
| Libraries | numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, astropy 8.0.3, sncosmo 2.13.2, iminuit 2.33.0 |
| Automated tests | **279 passed, 0 failed, 0 skipped** in 147 s |
| Code check (`ruff check`, `ruff format --check`) | passed |
| Comparison with independent and published results ([validation_report.html](validation_report.html)) | 87 passed, 0 failed, 0 skipped (made on 27 December 2026, 14:20 with sncov 1.1.0) |

## Tests by file

| File | What it tests | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| `tests/test_app.py` | web application, driven like a user would | 12 | 0 | 0 | 130 s |
| `tests/test_binary_tables.py` | Excel, HDF5, Parquet, FITS and other table formats | 5 | 0 | 0 | 6 s |
| `tests/test_demo_files.py` | the demo files can be made again | 2 | 0 | 0 | 1 s |
| `tests/test_direct.py` | direct distances (MLCS2k2) | 6 | 0 | 0 | 59 s |
| `tests/test_filters.py` | a telescope's own filter curves; published α, β | 19 | 0 | 0 | 58 s |
| `tests/test_lightcurve_settings.py` | light-curve settings, parallel fits | 6 | 0 | 0 | 50 s |
| `tests/test_math.py` | every formula against an independent calculation | 11 | 0 | 0 | 0 s |
| `tests/test_matrix_terms.py` | shared errors, duplicates, errors of α and β | 9 | 0 | 0 | 3 s |
| `tests/test_minimise.py` | the search for the smallest χ² | 9 | 0 | 0 | 2 s |
| `tests/test_missing_values.py` | marks such as −9 and 99, zero points, dust, positions | 80 | 0 | 0 | 8 s |
| `tests/test_monte_carlo.py` | 100,000 simulated surveys against Matrix 2 | 9 | 0 | 0 | 11 s |
| `tests/test_paramfit.py` | Matrix 1 and the fit of α and β | 13 | 0 | 0 | 4 s |
| `tests/test_pipeline.py` | the whole calculation, export, command line | 13 | 0 | 0 | 23 s |
| `tests/test_quality.py` | quality cuts, which rows are one supernova | 8 | 0 | 0 | 1 s |
| `tests/test_readers.py` | file formats and column names | 19 | 0 | 0 | 1 s |
| `tests/test_real_world.py` | published Pantheon+ and Union3 data | 12 | 0 | 0 | 16 s |
| `tests/test_requirements.py` | every requirement has a test, every test a requirement | 2 | 0 | 0 | 0 s |
| `tests/test_robustness.py` | wrong input, wrong settings, redshift frames | 32 | 0 | 0 | 14 s |
| `tests/test_timing_and_scatter.py` | timing, σ_int fit, survey error model | 5 | 0 | 0 | 7 s |
| `tests/test_viewer.py` | 10 × 10 matrix window | 5 | 0 | 0 | 0 s |
| `tests/test_workfolder.py` | the app deletes its copies of uploads and results | 2 | 0 | 0 | 16 s |

Which test covers which requirement: [docs/REQUIREMENTS.md](../docs/REQUIREMENTS.md).
