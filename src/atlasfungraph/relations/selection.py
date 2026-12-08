"""Candidate edge records and endpoint-capacity selection."""

from collections import Counter
from dataclasses import dataclass, field

from ..semantic_atlas.atlas import Template
from .evidence import rank_support


@dataclass
class Edge:
    source: str
    target: str
    template: Template
    distance_m: float
    geometry: float
    score: float
    by_frame: dict[str, float] = field(default_factory=dict)
    selected: bool = False
    blocked_by: tuple[str, ...] = ()

    @property
    def order(self):
        return (-self.score, self.source, self.target, self.template.key)

    def export(self):
        row = {
            "source": self.source,
            "target": self.target,
            "predicate": self.template.predicate,
            "predicate_aliases": self.template.aliases,
            "kind": "local" if self.template.mode == "local" else "remote",
            "mode": self.template.mode,
            "score": self.score,
            "semantic": self.template.semantic,
            "geometry": self.geometry,
            "distance_m": self.distance_m,
            "selected": self.selected,
            "blocked_by": self.blocked_by,
        }
        if self.by_frame:
            row.update(multiview=rank_support(self.by_frame), support_by_frame=self.by_frame)
        if self.template.target_scope is not None:
            row["target_scope"] = self.template.target_scope
        return row


def greedy(edges, settings):
    counts = Counter()
    for edge in sorted(edges, key=lambda item: item.order):
        template = edge.template
        caps = {}
        defaults = (
            (1, None)
            if template.mode == "local"
            else ((1, 1) if template.mode == "fixed_connection" else (None, None))
        )
        for end, default in zip(("source", "target"), defaults):
            if template.mode == "local" and end == "target":
                continue
            capacity = getattr(template, f"{end}_capacity")
            confidence = getattr(template, f"{end}_capacity_confidence")
            limit = (
                capacity
                if capacity is not None and confidence >= settings.capacity_confidence
                else default
            )
            if limit is not None:
                endpoint = getattr(edge, end)
                caps[template.key, end, endpoint] = limit
        edge.blocked_by = tuple(
            bucket[1] for bucket, limit in caps.items() if counts[bucket] >= limit
        )
        edge.selected = not edge.blocked_by
        if edge.selected:
            counts.update(caps.keys())
    return sorted(edges, key=lambda item: item.order)
