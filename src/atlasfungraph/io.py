"""Portable outputs and transactional publication of a completed scene."""

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with atomic_file(path) as stream:
        stream.write(encoded.encode("utf-8"))


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_npz(path, arrays):
    with atomic_file(path) as stream:
        np.savez_compressed(stream, **arrays)


@contextmanager
def output_directory(path):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output directory already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        yield temporary
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output directory already exists: {path}")
        temporary.rename(path)
    finally:
        if temporary.is_dir():
            shutil.rmtree(temporary)


def write_result(path, result, provenance):
    write_json(path / "graph.json", result.graph)
    write_json(path / "atlas.json", result.atlas)
    write_json(path / "audit.json", result.audit)
    write_npz(path / "points.npz", result.points)
    write_json(path / "run.json", provenance)
