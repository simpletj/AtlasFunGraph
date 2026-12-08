"""Budgeted cross-instance remote inference from Sec. III-D2."""

from collections import defaultdict
from math import exp

import numpy as np

from .selection import Edge, greedy


def scene_scale(centroids):
    return (
        max(float(np.linalg.norm(np.ptp(list(centroids.values()), axis=0))), 0.25)
        if centroids
        else 0.25
    )


def remote_graph(nodes, local, ownership, templates, settings):
    by_category = defaultdict(list)
    for node in nodes.values():
        by_category[node.kind, node.category].append(node.id)
    host = {node.id: node.id for node in nodes.values() if node.kind == "object"}
    host.update({link["part"]: link["host"] for link in ownership})
    forbidden = {frozenset((edge.source, edge.target)) for edge in local if edge.selected}
    centroids = {node.id: node.centroid for node in nodes.values()}
    scale = scene_scale(centroids)

    def compatible(source, target):
        return (
            source != target
            and frozenset((source, target)) not in forbidden
            and (source not in host or host[source] != host.get(target))
        )

    proposals = []
    for source_kind, target_kind, template in sorted(
        templates, key=lambda row: (-row[2].semantic, row[2].key, row[0], row[1])
    ):
        limit = settings.remote_targets[template.mode]
        if not limit or len(proposals) >= settings.max_remote_templates:
            continue
        if template.target_scope == "single":
            limit = min(limit, 1 if template.mode == "fixed_connection" else 2)
        sources = by_category[source_kind, template.source]
        targets = by_category[target_kind, template.target]
        edges = []
        for source in sources:
            nearby = sorted(
                (float(np.linalg.norm(centroids[source] - centroids[target])), target)
                for target in targets
                if compatible(source, target)
            )
            for distance, target in nearby[:limit]:
                geometric = exp(-distance / scale)
                score = 0.40 * template.semantic + 0.60 * geometric
                edges.append(Edge(source, target, template, distance, geometric, score))
        if edges:
            proposals.append(iter(sorted(edges, key=lambda edge: edge.order)))
    # Give each template its highest-scoring opportunity before another round.
    candidates = []
    while proposals and len(candidates) < settings.max_remote_candidates:
        remaining = []
        for proposal in proposals:
            edge = next(proposal, None)
            if edge is not None:
                candidates.append(edge)
                remaining.append(proposal)
            if len(candidates) == settings.max_remote_candidates:
                break
        proposals = remaining
    return greedy(candidates, settings), scale
