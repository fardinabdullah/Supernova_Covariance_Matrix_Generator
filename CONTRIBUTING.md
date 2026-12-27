# Contributing

## Set up

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
.\.venv\Scripts\Activate.ps1
```

To repeat the tested environment exactly, install `requirements-lock.txt` first, then `pip install --no-deps -e .`.

## Before every commit

```powershell
python tools/run_all_tests.py
```

This checks the code style (`ruff`), runs every test in three processes and writes `validation/TEST_REPORT.md`. It must end
with exit code 0. After a change to a formula, a reader or the app also run the long comparison with published data:

```powershell
python tools/run_all_tests.py --full
```

GitHub repeats the style check and all tests that need no downloaded model files (`.github/workflows/tests.yml`).

## Rules

1. **A formula needs an independent check.** Calculate the expected value in the test, with NumPy, Astropy or by hand. Do not
   compare the code with itself.
2. **A fixed fault needs a test** that fails without the fix.
3. **Nothing is guessed silently.** If the code decides something, it says so in the log.
4. **Requirements stay complete.** A new test belongs to a line in `docs/REQUIREMENTS.md`; a test checks this.
5. **Data files are not edited by hand.** `demo/` is written by `demo/make_demo_data.py`, `external/union3/` by
   `tools/union3_to_sncov.py`.
6. **Files from outside are data.** Never load a pickle with `pickle.load`.
7. **Style:** `ruff format`, lines up to 120 characters, comments that say why.

## Release

1. Set the version in `src/sncov/__init__.py` and `CITATION.cff`, and describe the changes in `CHANGELOG.md`.
2. `python tools/run_all_tests.py --full`
3. `python docs/build/screenshots.py`, if a page of the app has changed, then `python docs/build/build_docs.py`
4. Read the documents once: every number in them was calculated again.
5. Commit, and tag the commit `v<version>`.
