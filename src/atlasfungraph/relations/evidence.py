"""Map frame support to persistent instances and aggregate distinct views."""

from collections import defaultdict
from math import exp, fsum


def rank_support(by_frame):
    values = sorted(by_frame.values(), reverse=True)
    if not values:
        return 0.0
    weights = [exp(-index) for index in range(len(values))]
    return fsum(w * score for w, score in zip(weights, values)) / fsum(weights)


class Evidence:
    def __init__(self):
        self.ownership = defaultdict(dict)
        self.local = defaultdict(dict)

    def observe(self, frame_key, detections, atlas, support, mapping):
        templates = defaultdict(list)
        for template in atlas.local:
            templates[template.source, template.target].append(template.key)
        for item in support:
            part, host = mapping.get(item.part), mapping.get(item.host)
            if part is None or host is None:
                continue
            source, target = item.part, item.host
            part_category, host_category = detections[source].category, detections[target].category
            self.ownership[part, host][frame_key] = item.score
            for key in templates[part_category, host_category]:
                frames = self.local[part, host, key]
                frames[frame_key] = max(item.score, frames.get(frame_key, 0.0))
