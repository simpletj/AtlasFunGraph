"""Prepare frame observations and replay committed 2D work during recovery."""

import logging

import numpy as np

from ..io import read_json, write_json
from ..semantic_atlas.artifacts import AtlasArtifacts
from ..semantic_atlas.atlas import Atlas, AtlasUpdater
from .artifacts import frame_path, load_detections, save_detections, write_preview
from .detection import detect, local_support

logger = logging.getLogger(__name__)


def initialize(sequence, semantics, settings, output):
    atlas = Atlas.empty()
    count = len(sequence)
    indices = np.linspace(0, count - 1, min(count, settings.preview_count), dtype=int)
    checkpoint = output / "frontend2d/atlas_initial.json" if output is not None else None
    previous = output / "atlas/initial.json" if output is not None else None
    if checkpoint is not None and checkpoint.is_file():
        saved = read_json(checkpoint)
    elif previous is not None and previous.is_file():
        saved = {"delta": read_json(previous), "metadata": None}
    else:
        logger.info("Initializing Semantic Atlas from %d preview frames", len(indices))
        preview = [sequence.rgb(int(index)) for index in indices]
        if output is not None:
            write_preview(output, indices, preview)
        delta = semantics.initialize(preview)
        saved = {"delta": delta, "metadata": getattr(semantics, "atlas_initial_event", None)}

    initial = atlas.merge(saved["delta"], stage="initial")
    artifacts = None
    if checkpoint is not None:
        if not checkpoint.is_file():
            write_json(checkpoint, saved)
        artifacts = AtlasArtifacts(
            output, saved["delta"], initial,
            grounding_frames=[f"{index:06d}" for index in indices],
            metadata=saved["metadata"],
        )
    return AtlasUpdater(initial, settings), artifacts


def frame_observations(
    sequence, perception, semantics, updater, settings, output, fused_keys, atlas_artifacts
):
    """Replay atlas deltas for committed frames, yielding only observations still to fuse."""
    first_frame = frame_path(output, 0) / "detections.json" if output is not None else None
    part_fragments = True
    if first_frame is not None and first_frame.is_file():
        # Older partial runs already committed measurements with IoU-only deduplication.
        part_fragments = read_json(first_frame).get("part_fragment_dedup", False)
    for index in range(len(sequence)):
        path = frame_path(output, index) if output is not None else None
        journal = path / "detections.json" if path is not None else None
        previous = updater.atlas
        if journal is not None and journal.is_file():
            record = read_json(journal)
            saved = record["atlas_update"]

            def replay(_atlas, tags):
                if saved is None or saved["tags"] != tags:
                    raise ValueError(f"Inconsistent Semantic Atlas update in {journal}")
                return saved["delta"]

            before = len(updater.updates)
            atlas = updater.observe(index + 1, record["tags"], replay)
            if (saved is not None) != (len(updater.updates) > before):
                raise ValueError(f"Missing or unexpected Semantic Atlas update in {journal}")
            if saved is not None:
                atlas_artifacts.update(index, saved, previous, atlas)
            if index < len(fused_keys):
                if record["frame_key"] != fused_keys[index]:
                    raise ValueError(f"Mapping checkpoint does not match {journal}")
                continue
            frame = sequence[index]
            detections, support = load_detections(path, record, frame)
        else:
            if index < len(fused_keys) or (path is not None and path.exists()):
                raise ValueError(f"Incomplete 2D artifacts at frame {index}")
            frame = sequence[index]
            tags = list(perception.tag(frame.rgb))
            update = None

            def extend(atlas, eligible):
                nonlocal update
                if output is not None:
                    restore = getattr(semantics, "resume_updates", None)
                    if restore is not None:
                        restore(len(updater.updates))
                delta = semantics.extend(atlas, eligible)
                update = {
                    "frame_key": frame.key,
                    "frame": index + 1,
                    "tags": eligible,
                    "delta": delta,
                    "response": getattr(semantics, "atlas_update_response", None),
                }
                return delta

            atlas = updater.observe(index + 1, tags, extend)
            detections = detect(
                frame.rgb, tags, atlas, perception.segment, settings, part_fragments=part_fragments
            )
            support = local_support(detections, atlas, settings.mask_dilation_px)
            if path is not None:
                save_detections(
                    path, frame, tags, update, detections, support, part_fragments=part_fragments
                )
                if update is not None:
                    atlas_artifacts.update(index, update, previous, atlas)
        yield index, frame, detections, support, atlas
