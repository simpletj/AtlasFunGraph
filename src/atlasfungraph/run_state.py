"""Bind resumable runs to their inputs and hold an exclusive output-directory lock."""

import os
from contextlib import contextmanager
from pathlib import Path

from .io import read_json, write_json

SCHEMA = "atlasfungraph.run_state.v1"


@contextmanager
def run_directory(path, identity, *, resume):
    path = Path(path).absolute()
    header = path / "progress.json"
    if resume:
        if not path.is_dir() or path.is_symlink() or not header.is_file():
            raise ValueError(f"No AtlasFunGraph run to resume at {path}")
    else:
        path.mkdir(parents=True)
    with (path / ".run.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using run directory {path}") from exc
        expected = {"schema": SCHEMA, "identity": identity}
        if resume:
            if not header.is_file() or read_json(header) != expected:
                raise ValueError(f"Resume requires a matching configuration and inputs: {path}")
        else:
            write_json(header, expected)
        yield path
