"""docs/REQUIREMENTS.md and the tests agree: no requirement without a test, no test without a requirement."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\| ([A-Z]+[0-9]?-\d+) \| (.+?) \| (.+?) \| (.+?) \|$", re.M)


def _requirements():
    rows = ROW.findall((ROOT / "docs" / "REQUIREMENTS.md").read_text(encoding="utf-8"))
    return {
        ident: (
            code,
            {
                (file, name)
                for file, names in re.findall(r"(\w+): (test_\w+(?:, test_\w+)*)", tests)
                for name in names.split(", ")
            },
        )
        for ident, _, code, tests in rows
    }


def _written_tests():
    return {
        (f.stem.removeprefix("test_"), name)
        for f in (ROOT / "tests").glob("test_*.py")
        for name in re.findall(r"^def (test_\w+)", f.read_text(encoding="utf-8"), re.M)
    }


def test_every_requirement_has_code_and_tests():
    req, written = _requirements(), _written_tests()
    assert len(req) > 30
    for ident, (code, tests) in req.items():
        assert tests and tests <= written, (ident, sorted(tests - written))
        for file in re.findall(r"`(\w+\.py)`", code):
            assert list(ROOT.glob(f"src/sncov/{file}")) + list(ROOT.glob(f"[dt]e*/{file}")), (ident, file)


def test_every_test_belongs_to_a_requirement():
    named = set().union(*(tests for _, tests in _requirements().values()))
    assert not sorted(_written_tests() - named)
