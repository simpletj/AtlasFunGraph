"""Persist front-end detections, masks and the evidence consumed during fusion."""

from dataclasses import asdict

import numpy as np
from PIL import Image

from ..io import output_directory, read_json, write_json, write_npz
from .detection import Detection, Support, mask_box
from .visualization import render_detections


def frame_path(output, index):
    return output / "frontend2d" / "frames" / f"{index:06d}"


def write_preview(output, indices, preview):
    folder = output / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for index, rgb in zip(indices, preview):
        filename = f"{index:06d}.jpg"
        image = Image.fromarray(rgb)
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        image.save(folder / filename, format="JPEG", quality=85)
        images.append({"index": int(index), "image": filename})
    write_json(folder / "selection.json", {"frames": images})


def save_detections(path, frame, tags, update, detections, support, *, part_fragments=True):
    height, width = frame.rgb.shape[:2]
    masks = np.empty((len(detections), (height * width + 7) // 8), dtype=np.uint8)
    records = []
    for index, item in enumerate(detections):
        masks[index] = np.packbits(item.mask, axis=None)
        records.append(
            {
                "category": item.category,
                "kind": item.kind,
                "score": item.score,
                "bbox_xyxy": mask_box(item.mask),
                "host_hints": sorted(item.host_hints),
            }
        )
    with output_directory(path) as stage:
        write_json(
            stage / "detections.json",
            {
                "frame_key": frame.key,
                "shape": [height, width],
                "tags": tags,
                "atlas_update": update,
                "part_fragment_dedup": part_fragments,
                "detections": records,
            },
        )
        write_json(stage / "local_evidence.json", [asdict(item) for item in support])
        write_npz(stage / "masks.npz", {"packed_masks": masks})
        render_detections(frame.rgb, detections).save(stage / "detections.png")


def load_detections(path, record, frame):
    height, width = record["shape"]
    if frame.key != record["frame_key"] or frame.rgb.shape[:2] != (height, width):
        raise ValueError(f"Saved detections do not match input frame {frame.key!r}")
    with np.load(path / "masks.npz", allow_pickle=False) as archive:
        masks = archive["packed_masks"]
    rows = record["detections"]
    if masks.dtype != np.uint8 or masks.shape != (len(rows), (height * width + 7) // 8):
        raise ValueError(f"Invalid saved masks for {frame.key!r}")
    detections = [
        Detection(
            row["category"],
            row["kind"],
            row["score"],
            np.unpackbits(mask, count=height * width).view(bool).reshape(height, width),
            frozenset(row["host_hints"]),
        )
        for row, mask in zip(rows, masks)
    ]
    support = [Support(**row) for row in read_json(path / "local_evidence.json")]
    return detections, support
