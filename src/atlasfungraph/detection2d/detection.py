"""Hierarchical 2D detection and mask support from Sec. III-B."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, hypot

import numpy as np
from scipy.ndimage import maximum_filter

from ..semantic_atlas.atlas import label


@dataclass(frozen=True)
class Detection:
    category: str
    kind: str
    score: float
    mask: np.ndarray
    host_hints: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Support:
    part: int
    host: int
    score: float


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def padded_box(mask, padding):
    x0, y0, x1, y1 = mask_box(mask)
    dx, dy = ceil((x1 - x0) * padding), ceil((y1 - y0) * padding)
    height, width = mask.shape
    return max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy)


def duplicate_mask(item, winner, box, winner_box, area, winner_area, threshold, *, part_fragments):
    x0, y0, x1, y1 = box
    wx0, wy0, wx1, wy1 = winner_box
    left, top = max(x0, wx0), max(y0, wy0)
    right, bottom = min(x1, wx1), min(y1, wy1)
    if right <= left or bottom <= top:
        return False
    overlap = np.count_nonzero(
        item.mask[top:bottom, left:right] & winner.mask[top:bottom, left:right]
    )
    if overlap / (area + winner_area - overlap) >= threshold:
        return True
    if not part_fragments or item.kind != "part":
        return False

    smaller, larger = sorted((area, winner_area))
    if overlap / smaller < 0.95 or smaller / larger < 0.25:
        return False
    offset = hypot((x0 + x1 - wx0 - wx1) / 2, (y0 + y1 - wy0 - wy1) / 2)
    diagonal = max(hypot(x1 - x0, y1 - y0), hypot(wx1 - wx0, wy1 - wy0))
    return offset <= 0.25 * diagonal


def deduplicate(detections, threshold, *, part_fragments=True):
    """Keep one original mask per instance and retain a compatible ROI host."""
    ranked = sorted(detections, key=lambda row: -row.score)
    boxes = [mask_box(item.mask) for item in ranked]
    areas = [np.count_nonzero(item.mask) for item in ranked]
    kept = []
    groups = defaultdict(list)
    for index, item in enumerate(ranked):
        group = groups[item.kind, item.category]
        for winner_index in group:
            winner = ranked[winner_index]
            if item.host_hints and winner.host_hints and item.host_hints.isdisjoint(winner.host_hints):
                continue
            if duplicate_mask(
                item, winner, boxes[index], boxes[winner_index], areas[index],
                areas[winner_index], threshold, part_fragments=part_fragments,
            ):
                if part_fragments and not winner.host_hints and item.host_hints:
                    ranked[winner_index] = replace(winner, host_hints=item.host_hints)
                break
        else:
            group.append(index)
            kept.append(index)
    return [ranked[index] for index in kept]


def detect(rgb, tags, atlas, segment, settings, *, part_fragments=True):
    """Use full-frame object/part prompts and native-resolution host crops."""
    aliases = atlas.aliases
    observed = {label(tag) for tag in tags}
    queries = {}
    for kind in ("object", "part"):
        categories = [row for row in atlas.categories if row.kind == kind]
        queries[kind] = sorted(
            categories,
            key=lambda row: (not observed.intersection({row.name, *row.aliases}), row.name),
        )
    roi_queries = defaultdict(list)
    for link in atlas.ownership:
        roi_queries[link.host].append(link.part)

    def search(image, prompts, kind, *, roi=None, host=None):
        prompts = list(dict.fromkeys(prompts))
        if not prompts:
            return []
        accepted = []
        for category, score, mask in segment(image, prompts):
            category = aliases.get((kind, label(category)))
            if category not in prompts:
                raise ValueError("Segmenter returned a category outside its query list")
            score = float(score)
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Segmenter returned an invalid score")
            mask = np.asarray(mask)
            if mask.dtype != np.bool_ or mask.shape != image.shape[:2]:
                raise ValueError("Segmenter masks must be boolean and aligned with the query image")
            if score < settings.detection_score or not mask.any():
                continue
            if roi is not None:
                x0, y0, x1, y1 = roi
                full = np.zeros(rgb.shape[:2], dtype=bool)
                full[y0:y1, x0:x1] = mask
                mask = full
            hints = frozenset() if host is None else frozenset({host})
            accepted.append(Detection(category, kind, score, mask, hints))
        return accepted

    objects = deduplicate(
        search(rgb, (item.name for item in queries["object"]), "object"), settings.duplicate_iou
    )
    parts = []
    if settings.global_part_search:
        parts = search(rgb, (item.name for item in queries["part"]), "part")
    if settings.roi_part_search:
        for host, detection in enumerate(objects):
            prompts = roi_queries[detection.category]
            if prompts:
                roi = padded_box(detection.mask, settings.roi_padding)
                x0, y0, x1, y1 = roi
                parts.extend(search(rgb[y0:y1, x0:x1], prompts, "part", roi=roi, host=host))
    return objects + deduplicate(parts, settings.duplicate_iou, part_fragments=part_fragments)


def local_support(detections, atlas, dilation_px):
    """Compute Eq. (5) for co-observed pairs allowed by the atlas."""
    parts_by_host = defaultdict(set)
    for link in atlas.ownership:
        parts_by_host[link.host].add(link.part)
    parts = [(index, item) for index, item in enumerate(detections) if item.kind == "part"]
    records = []
    for host_index, host in enumerate(detections):
        allowed = parts_by_host.get(host.category)
        if host.kind != "object" or not allowed:
            continue
        expanded = maximum_filter(host.mask, size=2 * dilation_px + 1, mode="constant")
        for part_index, part in parts:
            if part.category not in allowed or (
                part.host_hints and host_index not in part.host_hints
            ):
                continue
            area = np.count_nonzero(part.mask)
            overlap = np.count_nonzero(part.mask & expanded)
            if area and overlap:
                score = min(part.score, host.score) * overlap / area
                records.append(Support(part_index, host_index, score))
    return records
