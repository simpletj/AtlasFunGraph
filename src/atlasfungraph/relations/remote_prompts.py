"""Render the original remote prompt and bind its labels to typed graph categories."""

import json
from collections import defaultdict
from importlib.resources import files
from itertools import product

from ..config import REMOTE_MODES
from ..semantic_atlas.atlas import DEFAULT_SEMANTIC_PRIOR, label, rows


def remote_inventory(context):
    nodes = {row["id"]: row for row in context["nodes"]}
    by_label = defaultdict(list)
    roles = defaultdict(set)
    functions = defaultdict(list)
    interfaces = defaultdict(list)
    owners = {link["part"]: link["host"] for link in context["ownership"]}
    for node in nodes.values():
        by_label[node["category"]].append(node)
        roles[node["category"]].add(node["kind"])
    for row in context["local"]:
        functions[row["source"]].append(
            {"target": row["target"], "relation": row["predicate"], "confidence": row["score"]}
        )
        interfaces[row["target"]].append({"source": row["source"], "relation": row["predicate"]})

    def summaries(group, adjacency, endpoint):
        counts = defaultdict(set)
        for node in group:
            for edge in adjacency[node["id"]]:
                other = nodes[edge[endpoint]]["category"]
                counts[other, edge["relation"]].add(node["id"])
        ranked = sorted(counts.items(), key=lambda item: (-len(item[1]), item[0]))
        return [
            {"other_label": other, "relation": relation, "supporting_instances": len(support)}
            for (other, relation), support in ranked[:6]
        ]

    inventory = []
    for category, group in sorted(by_label.items()):
        ranked = sorted(group, key=lambda node: (-len(node["support_frames"]), node["id"]))
        examples = []
        for node in ranked[:3]:
            key = node["id"]
            host = owners.get(key)
            examples.append(
                {
                    "id": key,
                    "centroid": node["centroid_m"],
                    "parent": host,
                    "parent_label": nodes[host]["category"] if host is not None else None,
                    "local_functions": functions[key][:2],
                    "local_interfaces": interfaces[key][:2],
                }
            )
        inventory.append(
            {
                "label": category,
                "instances": len(group),
                "roles": [
                    role
                    for kind, role in (("object", "O"), ("part", "U"))
                    if kind in roles[category]
                ],
                "max_support_frames": len(ranked[0]["support_frames"]),
                "local_function_summary": summaries(group, functions, "target"),
                "interface_function_summary": summaries(group, interfaces, "source"),
                "local_instances": examples,
            }
        )
    return inventory, roles


def remote_prompt(inventory, max_templates):
    template = (
        files("atlasfungraph.semantic_atlas")
        .joinpath("prompts")
        .joinpath("remote_global.txt")
        .read_text(encoding="utf-8")
    )
    return template.format(
        max_templates=max_templates,
        inventory_json=json.dumps(inventory, ensure_ascii=False),
        covered_json="[]",
    )


def remote_proposals(response, atlas, roles):
    local = {
        (template.source, template.target, predicate)
        for template in atlas.local
        for predicate in (template.predicate, *template.aliases)
    }
    result = []
    for row in rows(response["remote_relation_candidates"], "remote_relation_candidates"):
        source, target = label(row["from_object"]), label(row["to_object"])
        predicate = label(row["relation"])
        mode = row["interaction_mode"]
        scope = row.get("target_scope", "unknown")
        if (
            mode not in REMOTE_MODES
            or scope not in ("single", "multiple", "unknown")
            or len(predicate.split()) > 12
        ):
            raise ValueError("Invalid remote relation mode, scope, or predicate")
        source_kinds = sorted(roles.get(source, ()))
        target_kinds = sorted(roles.get(target, ()))
        for source_kind, target_kind in product(source_kinds, target_kinds):
            if (source_kind, target_kind) == ("part", "object") and (
                source,
                target,
                predicate,
            ) in local:
                continue
            result.append(
                {
                    "source": source,
                    "source_kind": source_kind,
                    "target": target,
                    "target_kind": target_kind,
                    "predicate": predicate,
                    "semantic": DEFAULT_SEMANTIC_PRIOR,
                    "mode": mode,
                    "target_scope": scope,
                }
            )
    return {"remote": result}
