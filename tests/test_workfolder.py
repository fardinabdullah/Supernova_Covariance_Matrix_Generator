"""Folders of the web application: deleted with the session, and after a crash at the next start."""

import gc
import os
import subprocess
import sys
from pathlib import Path

from sncov import workfolder

PROGRAM = """
import sys
from pathlib import Path
from sncov.workfolder import new_folder
session = new_folder()
Path(session.name, "upload.csv").write_text("data")
print(session.name, flush=True)
sys.stdin.read()  # until the test closes the input
"""


def _start(temp: Path):
    """A program with one session; returns it and its folder. ``temp`` is its folder for temporary files."""
    env = {**os.environ, "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp)}
    p = subprocess.Popen(
        [sys.executable, "-c", PROGRAM], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    )
    return p, Path(p.stdout.readline().strip()).parent


def test_a_folder_is_deleted_with_its_session():
    one, two = workfolder.new_folder(), workfolder.new_folder()
    a, b = Path(one.name), Path(two.name)
    (a / "result.cov").write_text("1")
    (b / "result.cov").write_text("2")
    del one
    gc.collect()
    assert not a.exists() and (b / "result.cov").read_text() == "2"


def test_what_a_killed_program_left_is_deleted_at_the_next_start(tmp_path):
    (tmp_path / "sncov_app_notes").mkdir()  # not made by sncov
    killed, left = _start(tmp_path)
    running, used = _start(tmp_path)
    killed.kill()
    killed.communicate()
    assert (left / "in_use").exists()  # nobody could clean up
    for folder in (left, used):
        os.utime(folder, (1, 1))  # not a folder made at this moment
    new, folder = _start(tmp_path)
    assert not left.exists()
    assert next(used.glob("*/upload.csv")).read_text() == "data"  # still running: untouched
    for program in (running, new):  # an ordinary end
        program.communicate("")
        assert program.returncode == 0
    assert [p.name for p in tmp_path.iterdir()] == ["sncov_app_notes"]
