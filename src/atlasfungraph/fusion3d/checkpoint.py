"""Versioned map and evidence checkpoints without pickle."""

import json
from collections import Counter
from zipfile import BadZipFile

import numpy as np

from ..io import write_npz
from .mapping import Node

SCHEMA = "atlasfungraph.mapping.v1"


def save_checkpoint(path, mapping, evidence, assignments):
    arrays = {}
    nodes = []
    for node in mapping.nodes:
        nodes.append(
            {"id": node.id, "kind": node.kind, "votes": dict(node.votes), "frames": node.frames}
        )
        for name in ("points", "box", "semantic_sum", "appearance"):
            arrays[f"{node.id}_{name}"] = getattr(node, name)
    state = {
        "schema": SCHEMA,
        "nodes": nodes,
        "assignments": assignments,
        "ownership": [[part, host, scores] for (part, host), scores in evidence.ownership.items()],
        "local": [
            [part, host, key, scores] for (part, host, key), scores in evidence.local.items()
        ],
    }
    encoded = json.dumps(state, ensure_ascii=False, allow_nan=False).encode("utf-8")
    arrays["metadata"] = np.frombuffer(encoded, dtype=np.uint8)
    write_npz(path, arrays)


def load_checkpoint(path, mapping, evidence):
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            state = json.loads(archive["metadata"].tobytes())
            if state["schema"] != SCHEMA:
                raise ValueError("Unsupported checkpoint version")
            for row in state["nodes"]:
                identifier = row["id"]
                mapping.nodes.append(
                    Node(
                        identifier,
                        row["kind"],
                        archive[f"{identifier}_points"],
                        archive[f"{identifier}_box"],
                        archive[f"{identifier}_semantic_sum"],
                        archive[f"{identifier}_appearance"],
                        Counter(row["votes"]),
                        row["frames"],
                    )
                )
        for part, host, values in state["ownership"]:
            evidence.ownership[part, host] = values
        for part, host, key, values in state["local"]:
            evidence.local[part, host, tuple(key)] = values
        assignments = state["assignments"]
        for item in assignments.values():
            item["detection_to_node"] = {
                int(key): node for key, node in item["detection_to_node"].items()
            }
        return assignments
    except (OSError, BadZipFile, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not restore mapping checkpoint {path}: {exc}") from exc
