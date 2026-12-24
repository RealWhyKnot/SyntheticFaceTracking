from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

WINDOWS_LOCK_ERRORS = {5, 32, 33}
REPLACE_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16)


def replace_output(temporary: str, path: Path) -> None:
    for delay in REPLACE_DELAYS:
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in WINDOWS_LOCK_ERRORS:
                raise
            time.sleep(delay)
    os.replace(temporary, path)


@contextmanager
def atomic_output(path: Path) -> Generator[BinaryIO, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            yield stream
        replace_output(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
