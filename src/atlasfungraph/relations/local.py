"""Local part-to-host relations and instance ownership from Sec. III-D1."""

from collections import defaultdict
from math import hypot

import numpy as np
from scipy.spatial import cKDTree

from .evidence import rank_support
from .selection import Edge, greedy


def distance_to_surface(points, tree):
    """Robust directed nearest-neighbor distance over the nearest fifth of the part."""
    distances = tree.query(points, k=1)[0]
    fraction = max(1, int(np.ceil(len(distances) * 0.20)))
    return float(np.partition(distances, fraction - 1)[:fraction].mean())


def local_graph(nodes, evidence, atlas, settings):
    trees = {}
    distances = {}

    def distance(part, host):
        key = part, host
        if key not in distances:
            if host not in trees:
                trees[host] = cKDTree(nodes[host].points)
            distances[key] = distance_to_surface(nodes[part].points, trees[host])
        return distances[key]

    final_templates = {
        (template.source, predicate, template.target): template
        for template in atlas.local
        for predicate in (template.predicate, *template.aliases)
    }
    grouped = defaultdict(dict)
    for (part, host, key), frames in evidence.local.items():
        template = final_templates[key[:3]]
        values = grouped[part, host, template.key]
        for frame, score in frames.items():
            values[frame] = max(score, values.get(frame, 0.0))
    templates_by_key = {template.key: template for template in atlas.local}
    edges = []
    for (part, host, key), by_frame in grouped.items():
        if part not in nodes or host not in nodes:
            continue
        template = templates_by_key[key]
        gap = distance(part, host)
        geometric = (0.08 / hypot(0.08, gap)) ** 2
        multiview = rank_support(by_frame)
        score = 0.25 * template.semantic + 0.25 * geometric + 0.50 * multiview
        edges.append(Edge(part, host, template, gap, geometric, score, by_frame))
    edges = greedy(edges, settings)

    ownership = {}
    for (part, host), by_frame in evidence.ownership.items():
        if part in nodes and host in nodes:
            support = rank_support(by_frame)
            gap = distance(part, host)
            best = ownership.get(part)
            candidate = {
                "part": part,
                "host": host,
                "multiview": support,
                "distance_m": gap,
                "support_by_frame": by_frame,
            }
            if best is None or (-support, gap, host) < (
                -best["multiview"],
                best["distance_m"],
                best["host"],
            ):
                ownership[part] = candidate
    return edges, [ownership[part] for part in sorted(ownership)]
