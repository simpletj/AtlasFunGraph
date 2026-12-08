"""Semantic Atlas from Sec. III-A, including aliases, provenance and updates."""

import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable

from ..config import REMOTE_MODES, number, positive_int

DEFAULT_SEMANTIC_PRIOR = 0.75


def label(value):
    if not isinstance(value, str):
        raise ValueError("A category or predicate must be a string")
    value = " ".join(re.sub(r"[_-]", " ", value.casefold()).split())
    if not value:
        raise ValueError("A category or predicate must be nonempty")
    return value


def rows(value, name):
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{name} must be an array of objects")
    return value


def strings(value, name):
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be an array of strings")
    return value


@dataclass(frozen=True)
class Category:
    name: str
    kind: str
    aliases: tuple[str, ...]
    origin: str


@dataclass(frozen=True)
class Ownership:
    part: str
    host: str
    origin: str


@dataclass(frozen=True)
class Template:
    source: str
    predicate: str
    target: str
    semantic: float
    origin: str
    aliases: tuple[str, ...] = ()
    mode: str = "local"
    source_capacity: int | None = None
    target_capacity: int | None = None
    source_capacity_confidence: float = 0.0
    target_capacity_confidence: float = 0.0
    source_kind: str = "part"
    target_kind: str = "object"
    target_scope: str | None = None

    @classmethod
    def parse(
        cls, row, *, source, target, origin, mode="local", source_kind="part", target_kind="object"
    ):
        predicate = label(row["predicate"])
        aliases = tuple(
            sorted(
                {label(item) for item in strings(row.get("aliases", []), "aliases")} - {predicate}
            )
        )
        capacities = {}
        for end in ("source", "target"):
            key = f"{end}_capacity"
            value = row.get(key)
            capacities[key] = None if value is None else positive_int(value, key)
            confidence = f"{key}_confidence"
            capacities[confidence] = number(row.get(confidence, 0), confidence, maximum=1)
        scope = row.get("target_scope")
        if scope not in (None, "single", "multiple", "unknown"):
            raise ValueError(f"Invalid target_scope {scope!r}")
        return cls(
            source,
            predicate,
            target,
            number(row["semantic"], "semantic", maximum=1),
            origin,
            aliases,
            mode,
            **capacities,
            source_kind=source_kind,
            target_kind=target_kind,
            target_scope=scope,
        )

    @property
    def key(self):
        return (
            self.source,
            self.predicate,
            self.target,
            self.mode,
            self.source_kind,
            self.target_kind,
        )


def consolidate(templates: Iterable[Template]) -> tuple[Template, ...]:
    """Connect explicit predicate synonyms transitively within each category pair."""
    groups = []
    for item in templates:
        names = {item.predicate, *item.aliases}
        matching = [
            group
            for group in groups
            if (group[0].source, group[0].target, group[0].mode)
            == (item.source, item.target, item.mode)
            and any(names.intersection({row.predicate, *row.aliases}) for row in group)
        ]
        combined = [row for group in matching for row in group] + [item]
        if matching:
            index = groups.index(matching[0])
            groups = [group for group in groups if group not in matching]
            groups.insert(index, combined)
        else:
            groups.append(combined)
    result = []
    for group in groups:
        primary = group[0]
        synonyms = {name for row in group for name in (row.predicate, *row.aliases)}
        result.append(replace(primary, aliases=tuple(sorted(synonyms - {primary.predicate}))))
    return tuple(result)


@dataclass(frozen=True)
class Atlas:
    scene_type: str
    categories: tuple[Category, ...]
    ownership: tuple[Ownership, ...]
    local: tuple[Template, ...]

    @classmethod
    def empty(cls):
        return cls("unknown", (), (), ())

    @property
    def aliases(self):
        return {
            (category.kind, alias): category.name
            for category in self.categories
            for alias in (category.name, *category.aliases)
        }

    def resolve(self, value, kind):
        return self.aliases.get((kind, label(value)))

    @staticmethod
    def origin(entry, stage):
        origin = entry.get("origin", "llm_hypothesis" if stage == "initial" else "rampp_update")
        allowed = (
            {"visual", "llm_hypothesis"}
            if stage == "initial"
            else {"rampp_update", "llm_hypothesis"}
        )
        if origin not in allowed:
            raise ValueError(f"Invalid {stage} atlas provenance {origin!r}")
        return origin

    def merge(self, delta, *, stage):
        if not isinstance(delta, dict):
            raise ValueError("Atlas response must be a JSON object")
        unknown = set(delta) - {"scene_type", "objects", "parts", "ownership", "local"}
        if unknown:
            raise ValueError(f"Unknown atlas fields: {', '.join(sorted(unknown))}")
        if stage == "initial" and not {"objects", "parts", "ownership", "local"} <= delta.keys():
            raise ValueError("Initial atlas must define objects, parts, ownership and local")
        aliases = self.aliases
        categories = {(item.kind, item.name): item for item in self.categories}
        for kind in ("object", "part"):
            for entry in rows(delta.get(f"{kind}s", []), f"{kind}s"):
                name = label(entry["name"])
                names = {name, *(label(x) for x in strings(entry.get("aliases", []), "aliases"))}
                owner = {aliases[kind, x] for x in names if (kind, x) in aliases}
                if len(owner) > 1:
                    raise ValueError(f"Conflicting {kind} aliases for {name!r}")
                canonical = next(iter(owner), name)
                old = categories.get((kind, canonical))
                previous = set(old.aliases) if old else set()
                origin = self.origin(entry, stage)
                categories[kind, canonical] = Category(
                    canonical,
                    kind,
                    tuple(sorted((names | previous) - {canonical})),
                    old.origin if old else origin,
                )
                aliases.update({(kind, x): canonical for x in names})

        def pair(entry):
            source = aliases.get(("part", label(entry["part"])))
            target = aliases.get(("object", label(entry["host"])))
            if source is None or target is None:
                raise ValueError(f"Atlas link has undeclared category: {entry}")
            return source, target

        links = {(item.part, item.host): item for item in self.ownership}
        for entry in rows(delta.get("ownership", []), "ownership"):
            source, target = pair(entry)
            links.setdefault((source, target), Ownership(source, target, self.origin(entry, stage)))
        local = list(self.local)
        for entry in rows(delta.get("local", []), "local"):
            source, target = pair(entry)
            if (source, target) not in links:
                raise ValueError(f"Local template requires ownership: {source} -> {target}")
            local.append(
                Template.parse(
                    entry, source=source, target=target, origin=self.origin(entry, stage)
                )
            )
        scene_type = (
            label(delta.get("scene_type", "unknown")) if stage == "initial" else self.scene_type
        )
        return Atlas(
            scene_type, tuple(categories.values()), tuple(links.values()), consolidate(local)
        )


class AtlasUpdater:
    """Count distinct frames per tag and merge only validated updates."""

    def __init__(self, atlas, settings):
        self.atlas = atlas
        self.settings = settings
        self.counts = Counter()
        self.requested = {}
        self.last_frame = 0
        self.last_update = 0
        self.updates = []

    def observe(self, frame_number, tags, extend):
        if frame_number <= self.last_frame:
            raise ValueError("Atlas updates require strictly increasing frame numbers")
        self.last_frame = frame_number
        self.counts.update({label(tag) for tag in tags})
        if (
            extend is None
            or len(self.updates) >= self.settings.max_updates
            or frame_number - self.last_update < self.settings.update_interval
        ):
            return self.atlas
        known = {alias for _, alias in self.atlas.aliases}
        eligible = sorted(
            (
                tag
                for tag, count in self.counts.items()
                if count >= 2 and tag not in known and count > self.requested.get(tag, 0)
            ),
            key=lambda tag: (tag in self.requested, -self.counts[tag], tag),
        )
        eligible = eligible[: self.settings.max_update_labels]
        if eligible:
            new_atlas = self.atlas.merge(extend(self.atlas, eligible), stage="update")
            self.requested.update((tag, self.counts[tag]) for tag in eligible)
            self.last_update = frame_number
            self.updates.append(
                {"frame": frame_number, "tags": eligible, "changed": new_atlas != self.atlas}
            )
            self.atlas = new_atlas
        return self.atlas


def parse_remote(payload, atlas):
    if not isinstance(payload, dict) or set(payload) != {"remote"}:
        raise ValueError("Remote response must contain only a remote array")
    templates = []
    for row in rows(payload["remote"], "remote"):
        mode = row["mode"]
        if mode not in REMOTE_MODES:
            raise ValueError(f"Invalid remote relation mode {mode!r}")
        source_kind, target_kind = row["source_kind"], row["target_kind"]
        source = atlas.resolve(row["source"], source_kind)
        target = atlas.resolve(row["target"], target_kind)
        if source is None or target is None:
            raise ValueError(f"Remote template refers to an unknown category: {row}")
        template = Template.parse(
            row,
            source=source,
            target=target,
            origin="llm_hypothesis",
            mode=mode,
            source_kind=source_kind,
            target_kind=target_kind,
        )
        templates.append((source_kind, target_kind, template))
    grouped = {}
    for source_kind, target_kind, template in templates:
        grouped.setdefault((source_kind, target_kind), []).append(template)
    return [
        (source_kind, target_kind, template)
        for (source_kind, target_kind), group in grouped.items()
        for template in consolidate(group)
    ]
