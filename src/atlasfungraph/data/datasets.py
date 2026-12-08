"""Sensor-only adapters for the three benchmark dataset layouts."""

import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from ..config import number, positive_int
from .frames import Frame, file_stamp, fingerprint, read_rgb


def natural_key(path):
    return [
        int(token) if token.isdigit() else token.casefold()
        for token in re.split(r"(\d+)", path.name)
    ]


def intrinsic(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def depth_png(path, shape, scale):
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected single-channel depth: {path}")
    if array.shape != shape:
        array = np.asarray(Image.fromarray(array).resize(shape[::-1], Image.Resampling.NEAREST))
    return array.astype(np.float32) * scale


def camera_pose(rotation, translation):
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = -rotation.T @ translation
    return pose


class SensorSequence:
    def __init__(self, entries, *, start, stop, stride, depth_unit_m, axis="Up"):
        positive_int(start, "start", minimum=0)
        if stop is not None:
            positive_int(stop, "stop", minimum=start + 1)
        positive_int(stride, "stride")
        self.entries = entries[start:stop:stride]
        if not self.entries:
            raise ValueError("Selected dataset sequence contains no posed RGB-D frames")
        self.depth_scale = number(depth_unit_m, "depth_unit_m", minimum=1e-12)
        self.axis = axis

    def __len__(self):
        return len(self.entries)

    def fingerprint(self):
        def serialize(value):
            if isinstance(value, Path):
                return file_stamp(value)
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, tuple):
                return [serialize(item) for item in value]
            return value

        return fingerprint([self.axis, self.depth_scale, [serialize(row) for row in self.entries]])

    def rgb(self, index):
        image = read_rgb(self.entries[index][0])
        return np.ascontiguousarray(np.rot90(image, -1)) if self.axis == "Left" else image

    def __getitem__(self, index):
        path, depth_path, calibration, pose = self.entries[index]
        if isinstance(calibration, Path):
            width, height, fx, fy, cx, cy = np.loadtxt(calibration, dtype=float).reshape(6)
            calibration = (intrinsic(fx, fy, cx, cy), (width, height))
        k, reference_size = calibration
        rgb = self.rgb(index)
        rotated = self.axis == "Left"
        shape = rgb.shape[:2][::-1] if rotated else rgb.shape[:2]
        depth = depth_png(depth_path, shape, self.depth_scale)
        if isinstance(pose, Path):
            pose = np.load(pose, allow_pickle=False)
        k = k.copy()
        if reference_size is not None:
            width, height = reference_size
            if min(width, height) <= 0:
                raise ValueError(f"Invalid calibration resolution for {path}")
            k[0] *= shape[1] / width
            k[1] *= shape[0] / height
        if rotated:
            depth = np.ascontiguousarray(np.rot90(depth, -1))
            k = intrinsic(k[1, 1], k[0, 0], shape[0] - 1 - k[1, 2], k[0, 2])
            pose = pose.copy()
            pose[:3, :3] = pose[:3, :3] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        return Frame(path.stem, rgb, depth, k, pose)


def funthor(directory):
    path = directory / "dataset"
    intrinsics = np.load(path / "intrinsics.npy", allow_pickle=False).astype(float)
    return [
        (
            image,
            path / "depth" / (image.stem + ".png"),
            (intrinsics, None),
            path / "pose" / (image.stem + ".npy"),
        )
        for image in sorted((path / "color").glob("*.png"), key=natural_key)
    ]


def colmap_cameras(path):
    cameras = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        camera, model, width, height, *params = line.split()
        params = list(map(float, params))
        if model.startswith("SIMPLE_") or model in {"RADIAL", "RADIAL_FISHEYE"}:
            fx, cx, cy = params[:3]
            fy = fx
        elif model in {
            "PINHOLE",
            "OPENCV",
            "OPENCV_FISHEYE",
            "FULL_OPENCV",
            "FOV",
            "THIN_PRISM_FISHEYE",
        }:
            fx, fy, cx, cy = params[:4]
        else:
            raise ValueError(f"Unsupported COLMAP camera model {model}")
        cameras[camera] = (intrinsic(fx, fy, cx, cy), (int(width), int(height)))
    return cameras


def fungraph3d(directory, pose_scale):
    cameras = colmap_cameras(directory / "cameras.txt")
    registered = {}
    with (directory / "images.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            _, qw, qx, qy, qz, tx, ty, tz, camera, filename = line.strip().split(maxsplit=9)
            next(stream, None)  # COLMAP's second line contains the per-image 2D points.
            rotation = Rotation.from_quat(list(map(float, (qx, qy, qz, qw)))).as_matrix()
            translation = np.array([tx, ty, tz], dtype=float) * pose_scale
            stem = Path(filename).stem
            if stem in registered:
                raise ValueError(f"Duplicate COLMAP image stem {stem}")
            registered[stem] = (cameras[camera], camera_pose(rotation, translation))
    entries = []
    for image in sorted((directory / "rgb").iterdir(), key=natural_key):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"} or image.stem not in registered:
            continue
        depth = directory / "depth" / (image.stem + ".png")
        if depth.is_file():
            calibration, pose = registered[image.stem]
            entries.append((image, depth, calibration, pose))
    return entries


def scenefun_axis(root, relative):
    if len(relative.parts) < 2:
        raise ValueError("SceneFun3D sequence must end with scene_id/video_id")
    scene, video = relative.parts[-2:]
    for path in (root / relative.parts[0] / "metadata.csv", root / "metadata.csv"):
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.reader(stream):
                    if len(row) >= 3 and (row[0].strip(), row[1].strip()) == (video, scene):
                        axis = row[2].strip()
                        if axis in {"Up", "Left"}:
                            return axis
                        raise ValueError(f"Unsupported SceneFun3D camera axis {axis}")
    raise ValueError(f"Missing SceneFun3D camera axis for {relative}")


def scenefun3d(directory, max_gap):
    lines = np.loadtxt(directory / "lowres_wide.traj", ndmin=2)
    if not len(lines) or lines.shape[1] != 7 or not np.isfinite(lines).all():
        raise ValueError(
            "SceneFun3D trajectory must contain timestamp, Rodrigues vector, translation"
        )
    line_index = np.argsort(lines[:, 0], kind="stable")
    lines = lines[line_index]
    times, unique = np.unique(np.round(lines[:, 0], 3), return_index=True)
    lines = lines[unique]
    rotations = Rotation.from_rotvec(lines[:, 1:4]).as_matrix()
    poses = np.stack([camera_pose(r, v) for r, v in zip(rotations, lines[:, 4:])])
    interpolate = Slerp(times, Rotation.from_matrix(poses[:, :3, :3])) if len(times) > 1 else None
    entries = []
    for image in sorted((directory / "wide").glob("*.png"), key=natural_key):
        timestamp = float(image.stem.rsplit("_", 1)[-1])
        index = int(np.searchsorted(times, timestamp))
        if index < len(times) and abs(timestamp - times[index]) < 1e-9:
            pose = poses[index]
        elif (
            interpolate is not None
            and 0 < index < len(times)
            and max(timestamp - times[index - 1], times[index] - timestamp) <= max_gap
        ):
            ratio = (timestamp - times[index - 1]) / (times[index] - times[index - 1])
            pose = np.eye(4)
            pose[:3, :3] = interpolate(timestamp).as_matrix()
            pose[:3, 3] = (1 - ratio) * poses[index - 1, :3, 3] + ratio * poses[index, :3, 3]
        else:
            continue
        depth = directory / "highres_depth" / (image.stem + ".png")
        calibration = directory / "wide_intrinsics" / (image.stem + ".pincam")
        if depth.is_file() and calibration.is_file():
            entries.append((image, depth, calibration, pose))
    return entries


def open_dataset(
    name,
    root,
    sequence,
    *,
    start=0,
    stop=None,
    stride=1,
    depth_unit_m=0.001,
    pose_scale=1.0,
    max_pose_gap_s=0.2,
):
    root, relative = Path(root), Path(sequence)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("dataset sequence must be relative to its dataset root")
    directory = root / relative
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    axis = "Up"
    if name == "funthor":
        entries = funthor(directory)
    elif name == "fungraph3d":
        entries = fungraph3d(directory, number(pose_scale, "pose_scale", minimum=1e-9))
    elif name == "scenefun3d":
        axis = scenefun_axis(root, relative)
        entries = scenefun3d(directory, number(max_pose_gap_s, "max_pose_gap_s", minimum=1e-9))
    else:
        raise ValueError(f"Unsupported dataset {name!r}")
    return SensorSequence(
        entries, start=start, stop=stop, stride=stride, depth_unit_m=depth_unit_m, axis=axis
    )


def open_dataset_path(directory, **options):
    directory = directory.resolve()
    layouts = {
        "funthor": directory / "dataset/intrinsics.npy",
        "fungraph3d": directory / "cameras.txt",
        "scenefun3d": directory / "lowres_wide.traj",
    }
    matches = [name for name, marker in layouts.items() if marker.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one FunThor, FunGraph3D or SceneFun3D scene at {directory}")
    name = matches[0]
    root = directory.parent
    if name == "scenefun3d" and len(directory.parents) >= 2:
        # The adapter checks metadata in both the split directory and the dataset root.
        root = directory.parents[:3][-1]
    return open_dataset(name, root, directory.relative_to(root), **options)
