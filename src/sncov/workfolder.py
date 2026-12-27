"""Folders for the uploads and results of the web application, which are deleted when they are no longer needed.

Every session (one browser tab) has a folder of its own. It is deleted when the session ends and when the application is
stopped. A program that is closed by force, for example by closing its window, cannot delete anything any more: what it
left behind is deleted at the next start. A locked file in the folder shows that its program is still running.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

PREFIX = "sncov_app_"
_start = threading.Lock()
_program = None  # folder of this program; the folders of its sessions are inside


def _lock(file) -> bool:
    """Lock an open file. False: another program holds the lock. The system releases it when that program ends."""
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def delete_abandoned(where: Path) -> None:
    """Delete the folders of programs that no longer run."""
    for folder in where.glob(PREFIX + "*"):
        try:
            if time.time() - folder.stat().st_mtime < 60:  # perhaps made at this moment and not locked yet
                continue
            with open(folder / "in_use", "r+b") as file:
                if not _lock(file):
                    continue
        except OSError:  # not ours, or already being deleted
            continue
        shutil.rmtree(folder, ignore_errors=True)


def new_folder() -> tempfile.TemporaryDirectory:
    """A new folder; its path is ``.name``. It exists as long as the returned object is kept."""
    global _program
    with _start:
        if _program is None:
            delete_abandoned(Path(tempfile.gettempdir()))
            folder = tempfile.TemporaryDirectory(prefix=PREFIX, ignore_cleanup_errors=True)
            file = open(Path(folder.name, "in_use"), "wb")
            _lock(file)
            atexit.register(file.close)  # an open file could not be deleted
            _program = folder
    return tempfile.TemporaryDirectory(dir=_program.name, ignore_cleanup_errors=True)
