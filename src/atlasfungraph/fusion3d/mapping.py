"""Depth lifting and persistent multi-view association from Sec. III-C."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def unit(vector):
    value = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(value)
    if value.ndim != 1 or not np.isfinite(length) or length <= 1e-12:
        raise ValueError("A descriptor must be a finite, nonzero vector")
    return value / length


def voxelize(points, size, limit):
    grid = np.floor(points / size).astype(np.int64)
    _, indices = np.unique(grid, axis=0, return_index=True)
    if len(indices) > limit:
        indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]
    return points[indices]


def bounds(points, minimum_extent):
    lower, upper = np.quantile(points, [0.02, 0.98], axis=0)
    center = (lower + upper) / 2
    half_extent = np.maximum((upper - lower) / 2, minimum_extent / 2)
    return np.stack([center - half_extent, center + half_extent])


def iou3d(first, second):
    overlap = np.maximum(np.minimum(first[1], second[1]) - np.maximum(first[0], second[0]), 0)
    intersection = float(np.prod(overlap))
    union = float(np.prod(first[1] - first[0]) + np.prod(second[1] - second[0])) - intersection
    return intersection / union if union > 0 else 0.0


def lift(frame, mask, settings):
    """Lift valid mask pixels, removing large depth outliers before fusion."""
    y, x = np.nonzero(mask)
    depth = frame.depth_m[y, x].astype(float)
    valid = np.isfinite(depth) & (depth >= settings.depth_min_m) & (depth <= settings.depth_max_m)
    if np.count_nonzero(valid) < settings.min_points:
        return None
    y, x, depth = y[valid], x[valid], depth[valid]
    center = np.median(depth)
    mad = np.median(np.abs(depth - center))
    valid = np.abs(depth - center) <= max(settings.depth_band_m, 3.5 * 1.4826 * mad)
    rays = np.linalg.solve(frame.intrinsics, np.stack([x[valid], y[valid], np.ones(sum(valid))]))
    camera = (rays * depth[valid]).T
    pose = frame.camera_to_world
    points = camera @ pose[:3, :3].T + pose[:3, 3]
    points = voxelize(points, settings.voxel_m, settings.max_points)
    return points if len(points) >= settings.min_points else None


@dataclass
class Observation:
    index: int
    category: str
    kind: str
    score: float
    points: np.ndarray
    box: np.ndarray
    semantic: np.ndarray
    appearance: np.ndarray


@dataclass
class Node:
    id: str
    kind: str
    points: np.ndarray
    box: np.ndarray
    semantic_sum: np.ndarray
    appearance: np.ndarray
    votes: Counter = field(default_factory=Counter)
    frames: list[str] = field(default_factory=list)

    @property
    def category(self):
        return min(self.votes, key=lambda key: (-self.votes[key], key))

    @property
    def semantic(self):
        return unit(self.semantic_sum)

    @property
    def centroid(self):
        return self.points.mean(axis=0)


def association_scores(observations, nodes):
    """Build Eq. (6) scores only for eligible, positive-IoU pairs."""
    scores = np.zeros((len(observations), len(nodes)), dtype=float)
    if not observations or not nodes:
        return scores
    box = np.stack([node.box for node in nodes])
    appearances = np.stack([node.appearance for node in nodes])
    semantics = np.stack([node.semantic for node in nodes])
    volumes = np.prod(box[:, 1] - box[:, 0], axis=1)
    for i, obs in enumerate(observations):
        overlap = np.maximum(
            np.minimum(obs.box[1], box[:, 1]) - np.maximum(obs.box[0], box[:, 0]), 0
        )
        intersection = np.prod(overlap, axis=1)
        valid = (intersection > 0) & np.array([item.kind == obs.kind for item in nodes])
        if valid.any():
            union = np.prod(obs.box[1] - obs.box[0]) + volumes[valid] - intersection[valid]
            iou = intersection[valid] / union
            scores[i, valid] = (
                0.5 * iou
                + 0.25 * np.clip(semantics[valid] @ obs.semantic, -1, 1)
                + 0.25 * np.clip(appearances[valid] @ obs.appearance, -1, 1)
            )
    scores[scores < 0.45] = 0
    return scores


def assignment(scores):
    """Zero-reward dummy columns allow observations to remain unmatched."""
    n_obs, n_nodes = scores.shape
    if not n_obs or not n_nodes:
        return {}
    matrix = np.pad(scores, ((0, 0), (0, n_obs)))
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if j < n_nodes and scores[i, j] > 0}


class Map:
    def __init__(self, settings):
        self.settings = settings
        self.nodes = []

    def update(self, frame, detections, describe):
        lifted = [
            (i, item, lift(frame, item.mask, self.settings)) for i, item in enumerate(detections)
        ]
        lifted = [(i, item, points) for i, item, points in lifted if points is not None]
        if not lifted:
            return {}
        semantic, appearance = describe(frame.rgb, [item for _, item, _ in lifted])
        if len(semantic) != len(lifted) or len(appearance) != len(lifted):
            raise ValueError("Descriptor count must match the lifted detections")
        observations = [
            Observation(
                i,
                item.category,
                item.kind,
                item.score,
                points,
                bounds(points, self.settings.min_box_extent_m),
                unit(text),
                unit(image),
            )
            for (i, item, points), text, image in zip(lifted, semantic, appearance)
        ]
        matches = assignment(association_scores(observations, self.nodes))
        mapping = {}
        for index, obs in enumerate(observations):
            match = matches.get(index)
            if match is None:
                node = Node(
                    f"n{len(self.nodes):06d}",
                    obs.kind,
                    obs.points,
                    obs.box,
                    obs.score * obs.semantic,
                    obs.appearance,
                )
                self.nodes.append(node)
            else:
                node = self.nodes[match]
                alpha = self.settings.appearance_alpha
                appearance = unit((1 - alpha) * node.appearance + alpha * obs.appearance)
                semantic = node.semantic_sum + obs.score * obs.semantic
                unit(semantic)
                points = voxelize(
                    np.concatenate([node.points, obs.points]),
                    self.settings.voxel_m,
                    self.settings.max_points,
                )
                node.points, node.box = points, bounds(points, self.settings.min_box_extent_m)
                node.appearance, node.semantic_sum = appearance, semantic
            node.votes[obs.category] += obs.score
            node.frames.append(frame.key)
            mapping[obs.index] = node.id
        return mapping

    @property
    def mature(self):
        return {
            node.id: node
            for node in self.nodes
            if len(node.frames) >= self.settings.min_node_frames
        }
