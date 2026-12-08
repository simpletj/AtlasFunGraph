"""Render the original O–U prompts and adapt their JSON to the Semantic Atlas."""

import json
import re
from collections import defaultdict
from importlib.resources import files

from .atlas import DEFAULT_SEMANTIC_PRIOR, label, rows, strings

PREVIEW_BATCH_SIZE = 4
MAX_OBJECTS = 40
MAX_UNITS = 4
MAX_SCENE_ADDITIONS = 20


def render(name, **values):
    template = files(__package__).joinpath("prompts").joinpath(name).read_text(encoding="utf-8")
    # The original Atlas templates contain unescaped JSON braces.
    return re.sub(r"\{([a-z_]+)\}", lambda match: str(values[match[1]]), template)


def preview_prompt(keys):
    return render("preview.txt", frame_keys_json=json.dumps(keys, ensure_ascii=False))


def preview_inventory(response, keys):
    by_key = {}
    for frame in rows(response["frames"], "preview frames"):
        key = frame["frame_key"]
        if key not in keys or key in by_key:
            raise ValueError("Preview frame keys must match the supplied images")
        inventory = {"frame_key": key}
        for field, limit in (("objects", 64), ("components", 24)):
            entries = {}
            for item in rows(frame[field], f"preview {field}")[:limit]:
                name = label(item["name"])
                entry = {"name": name, "description": str(item.get("description", ""))[:600]}
                if field == "components":
                    parent = item.get("parent_name")
                    entry["parent_name"] = label(parent) if parent else None
                entries.setdefault(name, entry)
            inventory[field] = list(entries.values())
        by_key[key] = inventory
    if not set(keys) <= by_key.keys():
        raise ValueError("Preview response omitted a supplied image")
    description = response.get("scene_description", "")
    if not isinstance(description, str):
        raise ValueError("scene_description must be a string")
    return {
        "frames": [by_key[key] for key in keys],
        "scene_types": [label(name) for name in strings(response["scene_types"], "scene_types")],
        "scene_description": description[:1200],
    }


def initial_prompt(observations):
    scene = next(iter(observations["scene_types"]), "unknown")
    body = render("atlas_local.txt", scene_type=scene, max_objects=MAX_OBJECTS, max_units=MAX_UNITS)
    grounding = render(
        "atlas_grounding.txt",
        num_frames=len(observations["frames"]),
        max_scene_additions=MAX_SCENE_ADDITIONS,
        observations_json=json.dumps(observations, ensure_ascii=False),
    )
    return body + "\n\n" + grounding, scene


def ou_objects(atlas):
    origins = {"visual": "detected", "rampp_update": "label_supported"}
    parts = {row.name: row for row in atlas.categories if row.kind == "part"}
    by_host = defaultdict(list)
    for template in atlas.local:
        by_host[template.target].append(
            {
                "unit": template.source,
                "unit_source": origins.get(parts[template.source].origin, "prior_inferred"),
                "ou_relation": template.predicate,
            }
        )
    return [
        {
            "object": category.name,
            "object_source": origins.get(category.origin, "scene_inferred"),
            "roles": ["O"],
            "direct_interactive_units": by_host[category.name],
        }
        for category in atlas.categories
        if category.kind == "object"
    ]


def update_prompt(atlas, tags):
    return render(
        "atlas_update.txt",
        scene_type=atlas.scene_type,
        atlas_json=json.dumps(
            {"scene_type": atlas.scene_type, "objects": ou_objects(atlas)}, ensure_ascii=False
        ),
        new_labels_json=json.dumps(tags, ensure_ascii=False),
        max_objects=MAX_OBJECTS,
        max_units=MAX_UNITS,
    )


def atlas_delta(response, atlas, *, initial_scene=None, tags=()):
    """Translate nested O–U entries into additive category, ownership and relation rows."""
    delta = {"objects": [], "parts": [], "ownership": [], "local": []}
    if initial_scene is not None:
        delta["scene_type"] = label(response.get("scene_type", initial_scene))
    existing = {category.name for category in atlas.categories if category.kind == "object"}
    pairs = {(link.part, link.host) for link in atlas.ownership}
    eligible = {label(tag) for tag in tags}
    observed_parts = {}

    def origin(source, name):
        if initial_scene is not None and source == "detected":
            return "visual"
        if initial_scene is None and source == "label_supported" and name in eligible:
            return "rampp_update"
        return "llm_hypothesis"

    for entry in rows(response["objects"], "O–U objects")[:MAX_OBJECTS]:
        raw_host = label(entry["object"])
        host = atlas.resolve(raw_host, "object") or raw_host
        object_source = entry["object_source"]
        units = rows(entry["direct_interactive_units"], "direct_interactive_units")
        if host not in existing:
            if initial_scene is None and object_source != "scene_inferred" and host not in eligible:
                continue
            delta["objects"].append({"name": host, "origin": origin(object_source, host)})
            existing.add(host)
        for unit in units[:MAX_UNITS]:
            raw_part = label(unit["unit"])
            part = atlas.resolve(raw_part, "part") or raw_part
            if part == host or (part, host) in pairs:
                continue
            pairs.add((part, host))
            provenance = origin(unit["unit_source"], part)
            if part not in observed_parts or provenance != "llm_hypothesis":
                observed_parts[part] = provenance
            delta["ownership"].append({"part": part, "host": host, "origin": "llm_hypothesis"})
            delta["local"].append(
                {
                    "part": part,
                    "host": host,
                    "predicate": label(unit["ou_relation"]),
                    "semantic": DEFAULT_SEMANTIC_PRIOR,
                    "origin": "llm_hypothesis",
                }
            )
    delta["parts"] = [{"name": name, "origin": value} for name, value in observed_parts.items()]
    return delta
