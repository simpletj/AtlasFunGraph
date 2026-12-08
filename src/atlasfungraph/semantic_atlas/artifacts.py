"""Publish the V4v object–unit Atlas alongside the internal replay state."""

import json

from ..data.frames import fingerprint
from ..io import atomic_file, write_json
from .atlas_prompts import ou_objects

ATLAS_SCHEMA = "v4v.ou_atlas.v2"
ATLAS_VERSION = "global_v2_ou_prior"


class AtlasArtifacts:
    def __init__(self, output, initial, atlas, *, grounding_frames, metadata=None):
        self.path = output / "atlas"
        self.updates = []
        metadata = metadata or {}
        self.header = {
            "schema": ATLAS_SCHEMA,
            "identity": metadata.get("identity", fingerprint([initial, grounding_frames])),
            "scene_type": atlas.scene_type,
            "scene_types_observed": metadata.get("scene_types_observed", []),
            "scene_description": metadata.get("scene_description", ""),
            "grounding_frames": grounding_frames,
            "rejected": [],
            "atlas_version": ATLAS_VERSION,
            "remote_relation_candidates": [],
        }
        snapshot = self.snapshot(atlas)
        write_json(self.path / "initial.json", snapshot)
        write_json(
            self.path / "initial_event.json",
            {
                "identity": self.header["identity"],
                "scene_type": atlas.scene_type,
                "prompt_chars": metadata.get("prompt_chars"),
                "response": metadata.get("response") or {
                    key: snapshot[key] for key in ("scene_type", "atlas_version", "objects")
                },
            },
        )

    def snapshot(self, atlas):
        return {**self.header, "version": len(self.updates) + 1, "objects": ou_objects(atlas)}

    def update(self, index, record, previous, atlas):
        before = {row["object"]: row["direct_interactive_units"] for row in ou_objects(previous)}
        objects = ou_objects(atlas)
        new_objects = [row["object"] for row in objects if row["object"] not in before]
        response = record.get("response")
        if response is None:
            changed = []
            for row in objects:
                name = row["object"]
                units = row["direct_interactive_units"]
                if name not in before:
                    changed.append(row)
                elif added := [unit for unit in units if unit not in before[name]]:
                    changed.append({**row, "direct_interactive_units": added})
            response = {"objects": changed}
        summary = {
            "frame_index": index,
            "frame_key": record["frame_key"],
            "new_labels": record["tags"],
            "status": "applied",
            "atlas_version_before": len(self.updates) + 1,
            "atlas_version_after": len(self.updates) + 2,
        }
        event = {
            **summary,
            "identity": fingerprint([self.header["identity"], index, record["tags"], response]),
            "response": response,
            "stats": {
                "added_objects": new_objects,
                "objects": len(objects),
                "units": len(
                    {unit["unit"] for row in objects for unit in row["direct_interactive_units"]}
                ),
                "rejected": [],
            },
        }
        write_json(self.path / "updates" / f"{index:06d}.json", event)
        self.updates.append(summary)
        self.write_update_log()

    def write_update_log(self):
        with atomic_file(self.path / "updates.jsonl") as stream:
            for event in self.updates:
                line = json.dumps(event, ensure_ascii=False, allow_nan=False)
                stream.write((line + "\n").encode("utf-8"))

    def finish(self, atlas):
        self.write_update_log()
        write_json(self.path / "final.json", self.snapshot(atlas))
