"""One pipeline from posed RGB-D frames to a functional 3D scene graph."""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import Settings
from .data.frames import Sequence
from .detection2d.frontend import frame_observations, initialize
from .fusion3d.checkpoint import load_checkpoint, save_checkpoint
from .fusion3d.mapping import Map
from .io import read_json, write_json
from .relations.evidence import Evidence
from .relations.local import local_graph
from .relations.remote import remote_graph
from .semantic_atlas.atlas import parse_remote

logger = logging.getLogger(__name__)
GRAPH_SCHEMA = "atlasfungraph.graph.v1"


class Perception(Protocol):
    def tag(self, rgb): ...
    def segment(self, rgb, queries): ...
    def describe(self, rgb, detections): ...


class Semantics(Protocol):
    def initialize(self, preview): ...
    def extend(self, atlas, tags): ...
    def remote(self, atlas, context): ...


@dataclass
class Result:
    graph: dict
    atlas: dict
    audit: dict
    points: dict[str, np.ndarray]


def node_record(node):
    return {
        "id": node.id,
        "category": node.category,
        "kind": node.kind,
        "centroid_m": node.centroid.tolist(),
        "bbox_m": node.box.tolist(),
        "support_frames": node.frames,
        "category_votes": dict(node.votes),
        "point_count": len(node.points),
    }


def build(
    sequence: Sequence,
    perception: Perception,
    semantics: Semantics,
    settings: Settings | None = None,
    *,
    output: Path | None = None,
) -> Result:
    """Build the local graph first and give remote reasoning a fixed snapshot."""
    settings = settings or Settings()
    count = len(sequence)
    if not count:
        raise ValueError("Cannot build a graph from an empty sequence")
    mapping = Map(settings)
    evidence = Evidence()
    output = Path(output) if output is not None else None
    checkpoint = output / "mapping3d/checkpoints/latest.npz" if output is not None else None
    assignments = load_checkpoint(checkpoint, mapping, evidence) if checkpoint is not None else {}
    fused_keys = tuple(assignments)
    if len(fused_keys) > count:
        raise ValueError("Mapping checkpoint extends beyond the selected frame range")
    if fused_keys:
        logger.info("Restored mapping after frame %d of %d", len(fused_keys), count)
    updater, atlas_artifacts = initialize(sequence, semantics, settings, output)
    observations = frame_observations(
        sequence, perception, semantics, updater, settings, output, fused_keys, atlas_artifacts
    )
    for index, frame, detections, support, atlas in observations:
        if frame.key in assignments:
            raise ValueError(f"Duplicate frame key {frame.key!r}")
        pairs = mapping.update(frame, detections, perception.describe)
        evidence.observe(frame.key, detections, atlas, support, pairs)
        association = {"detections": len(detections), "detection_to_node": pairs}
        assignments[frame.key] = association
        if output is not None:
            write_json(
                output / "mapping3d" / "associations" / f"{index:06d}.json",
                {"frame_key": frame.key, **association},
            )
            if (index + 1) % settings.checkpoint_interval == 0 or index + 1 == count:
                save_checkpoint(checkpoint, mapping, evidence, assignments)
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == count:
            logger.info(
                "Fused frame %d/%d (%s), %d tracks", index + 1, count, frame.key, len(mapping.nodes)
            )
    atlas = updater.atlas
    if atlas_artifacts is not None:
        atlas_artifacts.finish(atlas)
    nodes = mapping.mature
    local, ownership = local_graph(nodes, evidence, atlas, settings)
    selected_local = [edge.export() for edge in local if edge.selected]
    records = [node_record(node) for node in nodes.values()]
    context = {"nodes": records, "local": selected_local, "ownership": ownership}
    local_candidates = [edge.export() for edge in local]
    if output is not None:
        write_json(output / "mapping3d/nodes.json", records)
        write_json(
            output / "local/graph.json",
            {"nodes": records, "edges": selected_local, "ownership": ownership},
        )
        write_json(output / "local/candidates.json", local_candidates)
    templates = []
    if len(nodes) >= 2 and settings.max_remote_templates and settings.max_remote_candidates:
        logger.info(
            "Proposing remote relations from %d nodes and %d local edges",
            len(nodes),
            len(selected_local),
        )
        template_path = output / "remote/templates.json" if output is not None else None
        from_disk = template_path is not None and template_path.is_file()
        payload = read_json(template_path) if from_disk else semantics.remote(atlas, context)
        templates = parse_remote(payload, atlas)
        if template_path is not None and not from_disk:
            write_json(template_path, payload)
    remote, scale = remote_graph(nodes, local, ownership, templates, settings)
    selected_remote = [edge.export() for edge in remote if edge.selected]
    remote_candidates = [edge.export() for edge in remote]
    if output is not None:
        write_json(output / "remote/graph.json", {"nodes": records, "edges": selected_remote})
        write_json(output / "remote/candidates.json", remote_candidates)
    graph = {
        "schema": GRAPH_SCHEMA,
        "scene_type": atlas.scene_type,
        "frames": list(assignments),
        "nodes": records,
        "ownership": ownership,
        "edges": selected_local + selected_remote,
    }
    audit = {
        "settings": asdict(settings),
        "frames": assignments,
        "atlas_updates": updater.updates,
        "unconfirmed_nodes": [node.id for node in mapping.nodes if node.id not in nodes],
        "remote_distance_scale_m": scale,
        "local_candidates": local_candidates,
        "remote_candidates": remote_candidates,
    }
    return Result(graph, asdict(atlas), audit, {key: node.points for key, node in nodes.items()})
