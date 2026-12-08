"""Portable input for aligned, posed RGB-D sequences."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from ..config import number, positive_int


@dataclass(frozen=True)
class Frame:
    key: str
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: np.ndarray
    camera_to_world: np.ndarray

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("Frame keys must be nonempty strings")
        if (
            self.rgb.dtype != np.uint8
            or self.rgb.ndim != 3
            or self.rgb.shape[2] != 3
            or not all(self.rgb.shape[:2])
        ):
            raise ValueError(f"{self.key}: expected a nonempty uint8 RGB image")
        if self.depth_m.shape != self.rgb.shape[:2]:
            raise ValueError(f"{self.key}: depth must be aligned with RGB")
        k = self.intrinsics
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise ValueError(f"{self.key}: invalid intrinsic matrix")
        pose = self.camera_to_world
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)
        ):
            raise ValueError(f"{self.key}: invalid rigid camera-to-world pose")


class Sequence(Protocol):
    def __len__(self) -> int: ...
    def rgb(self, index: int) -> np.ndarray: ...
    def __getitem__(self, index: int) -> Frame: ...


def file_stamp(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


class ManifestSequence:
    def __init__(self, path, *, start=0, stop=None, stride=1):
        self.path = Path(path).resolve()
        descriptor = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(descriptor, dict) or descriptor.get("schema") != "atlasfungraph.rgbd.v1":
            raise ValueError("Expected an atlasfungraph.rgbd.v1 manifest")
        self.depth_unit = number(descriptor.get("depth_unit_m", 1), "depth_unit_m", minimum=1e-12)
        self.shared_intrinsics = descriptor.get("intrinsics")
        frames = descriptor.get("frames")
        if not isinstance(frames, list) or any(not isinstance(item, dict) for item in frames):
            raise ValueError("Manifest frames must be an array of objects")
        if any(not isinstance(item.get("key"), str) or not item["key"].strip() for item in frames):
            raise ValueError("Manifest frame keys must be nonempty strings")
        keys = {item["key"] for item in frames}
        if len(keys) != len(frames):
            raise ValueError("Manifest frame keys must be unique")
        positive_int(stride, "stride")
        positive_int(start, "start", minimum=0)
        if stop is not None:
            positive_int(stop, "stop", minimum=start + 1)
        self.records = frames[start:stop:stride]
        if not self.records:
            raise ValueError("Selected RGB-D sequence is empty")

    def __len__(self):
        return len(self.records)

    def fingerprint(self):
        files = [
            [file_stamp(self._path(row[field])) for field in ("rgb", "depth")]
            for row in self.records
        ]
        return fingerprint([self.depth_unit, self.shared_intrinsics, self.records, files])

    def _path(self, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Frame image paths must be nonempty strings")
        return self.path.parent / value

    def rgb(self, index):
        return read_rgb(self._path(self.records[index]["rgb"]))

    def __getitem__(self, index):
        row = self.records[index]
        path = self._path(row["depth"])
        if path.suffix.lower() == ".npy":
            depth = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as image:
                depth = np.asarray(image)
        return Frame(
            row["key"],
            self.rgb(index),
            depth.astype(np.float32) * self.depth_unit,
            np.asarray(row.get("intrinsics", self.shared_intrinsics), dtype=float),
            np.asarray(row["camera_to_world"], dtype=float),
        )
