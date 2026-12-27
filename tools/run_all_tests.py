"""Run every automated test and write validation/TEST_REPORT.md.

    python tools/run_all_tests.py            code check + all tests (4 to 7 minutes)
    python tools/run_all_tests.py --full     the same + tools/validate_all.py (15 to 35 minutes in total)

The test files run in three processes at the same time.  Exit code 0 means that everything passed.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "validation" / "TEST_REPORT.md"
PROCESSES = 3
#: seconds per test file, measured; only used to give the three processes the same amount of work
SECONDS = {
    "app": 180,
    "real_world": 100,
    "pipeline": 75,
    "filters": 65,
    "direct": 55,
    "lightcurve_settings": 50,
    "paramfit": 30,
    "robustness": 35,
    "quality": 15,
    "missing_values": 15,
    "workfolder": 12,
}
WHAT = {
    "app": "web application, driven like a user would",
    "binary_tables": "Excel, HDF5, Parquet, FITS and other table formats",
    "demo_files": "the demo files can be made again",
    "direct": "direct distances (MLCS2k2)",
    "filters": "a telescope's own filter curves; published α, β",
    "lightcurve_settings": "light-curve settings, parallel fits",
    "math": "every formula against an independent calculation",
    "matrix_terms": "shared errors, duplicates, errors of α and β",
    "minimise": "the search for the smallest χ²",
    "missing_values": "marks such as −9 and 99, zero points, dust, positions",
    "monte_carlo": "100,000 simulated surveys against Matrix 2",
    "paramfit": "Matrix 1 and the fit of α and β",
    "pipeline": "the whole calculation, export, command line",
    "quality": "quality cuts, which rows are one supernova",
    "readers": "file formats and column names",
    "real_world": "published Pantheon+ and Union3 data",
    "requirements": "every requirement has a test, every test a requirement",
    "robustness": "wrong input, wrong settings, redshift frames",
    "timing_and_scatter": "timing, σ_int fit, survey error model",
    "viewer": "10 × 10 matrix window",
    "workfolder": "the app deletes its copies of uploads and results",
}


def parts() -> list[list[Path]]:
    """The test files, shared out so that each process has about the same work."""
    files = sorted((ROOT / "tests").glob("test_*.py"), key=lambda f: -SECONDS.get(f.stem.removeprefix("test_"), 5))
    groups, load = [[] for _ in range(PROCESSES)], [0] * PROCESSES
    for f in files:
        k = load.index(min(load))
        groups[k].append(f)
        load[k] += SECONDS.get(f.stem.removeprefix("test_"), 5)
    return groups


def run_tests(folder: Path) -> tuple[list[dict], bool]:
    jobs = []
    env = {"OPENBLAS_NUM_THREADS": "1", **os.environ}  # one thread each: three processes already fill the computer
    for k, files in enumerate(parts()):
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={folder / f'{k}.xml'}"]
        log = open(folder / f"{k}.txt", "w", encoding="utf-8")
        jobs.append(
            (
                k,
                log,
                subprocess.Popen([*cmd, *map(str, files)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT),
            )
        )
    results, ok = [], True
    for k, log, job in jobs:
        ok &= job.wait() == 0
        log.close()
        text = (folder / f"{k}.txt").read_text(encoding="utf-8", errors="replace")
        print(f"process {k + 1}: {text.strip().splitlines()[-1]}", flush=True)
        if job.returncode:
            print(text)
        for case in ET.parse(folder / f"{k}.xml").getroot().iter("testcase"):
            kinds = {child.tag for child in case}
            status = "failed" if kinds & {"failure", "error"} else "skipped" if "skipped" in kinds else "passed"
            file = case.get("classname").split(".")[-1].removeprefix("test_")
            results.append({"file": file, "name": case.get("name"), "status": status, "s": float(case.get("time"))})
    return results, ok


def command(*args: str) -> tuple[bool, str]:
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def validation() -> str:
    """One line about the last run of tools/validate_all.py."""
    html = ROOT / "validation" / "validation_report.html"
    if not html.exists():
        return "not run yet"
    text = html.read_text(encoding="utf-8")
    counts = re.search(r"(\d+ passed, \d+ failed, \d+ skipped)", text)
    made = re.search(r"Made on ([^<]*?) with sncov ([^,<]*)", text)
    return f"{counts.group(1)} (made on {made.group(1)} with sncov {made.group(2)})"


def write_report(results: list[dict], style: bool, seconds: float) -> None:
    total = Counter(r["status"] for r in results)
    rows = []
    for file in sorted({r["file"] for r in results}):
        mine = [r for r in results if r["file"] == file]
        n = Counter(r["status"] for r in mine)
        rows.append(
            f"| `tests/test_{file}.py` | {WHAT.get(file, '')} | {n['passed']} | {n['failed']} | {n['skipped']} "
            f"| {sum(r['s'] for r in mine):.0f} s |"
        )
    libraries = ", ".join(f"{p} {version(p)}" for p in ("numpy", "scipy", "pandas", "astropy", "sncosmo", "iminuit"))
    lines = [
        "# Test report",
        "",
        "Written by `python tools/run_all_tests.py`. Do not edit by hand.",
        "",
        "| | |",
        "|---|---|",
        f"| Date | {time.strftime('%d %B %Y, %H:%M')} |",
        f"| Version | sncov {version('sncov')} |",
        f"| Computer | {platform.system()} {platform.release()}, Python {platform.python_version()}, {os.cpu_count()} cores |",
        f"| Libraries | {libraries} |",
        f"| Automated tests | **{total['passed']} passed, {total['failed']} failed, {total['skipped']} skipped** in {seconds:.0f} s |",
        f"| Code check (`ruff check`, `ruff format --check`) | {'passed' if style else '**failed**'} |",
        f"| Comparison with independent and published results ([validation_report.html](validation_report.html)) | {validation()} |",
        "",
        "## Tests by file",
        "",
        "| File | What it tests | Passed | Failed | Skipped | Time |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    wrong = [r for r in results if r["status"] != "passed"]
    if wrong:
        lines += ["## Failed or skipped", ""]
        lines += [f"- {r['status']}: `tests/test_{r['file']}.py::{r['name']}`" for r in wrong] + [""]
    lines += ["Which test covers which requirement: [docs/REQUIREMENTS.md](../docs/REQUIREMENTS.md).", ""]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    t0 = time.perf_counter()
    good, text = command("-m", "ruff", "check", ".")
    good2, text2 = command("-m", "ruff", "format", "--check", ".")
    style = good and good2
    print("code check:", "passed" if style else f"FAILED\n{text}\n{text2}", flush=True)
    with tempfile.TemporaryDirectory(prefix="sncov_tests_") as folder:
        results, ok = run_tests(Path(folder))
    seconds = time.perf_counter() - t0
    if "--full" in sys.argv:
        ok &= subprocess.call([sys.executable, str(ROOT / "tools" / "validate_all.py")], cwd=ROOT) == 0
    write_report(results, style, seconds)
    total = Counter(r["status"] for r in results)
    print(f"{total['passed']} passed, {total['failed']} failed, {total['skipped']} skipped\nReport: {REPORT}")
    return 0 if ok and style else 1


if __name__ == "__main__":
    sys.exit(main())
