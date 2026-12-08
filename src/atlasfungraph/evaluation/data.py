"""Read AtlasFunGraph predictions and the native benchmark annotations."""

import pickle
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from ..io import read_json
from ..pipeline import GRAPH_SCHEMA

DATASETS = ("scenefun3d", "fungraph3d", "funthor")
# The object/part label split used by the existing OpenFunGraph-format evaluator.
REAL_PARTS = {
    "button / knob",
    "power strip",
    "light switch",
    "foucet / handle",
    "button",
    "handle",
    "knob",
    "knob / button",
    "foucet / knob / handle",
    "switch panel / electric outlet",
    "remote",
    "electric outlet / power strip",
    "handle / foucet",
    "switch panel",
    "electric outlet",
}


@dataclass(frozen=True)
class Node:
    id: str
    category: str
    kind: str
    box: np.ndarray

    def __post_init__(self):
        if (
            self.box.shape != (2, 3)
            or not np.isfinite(self.box).all()
            or (self.box[1] < self.box[0]).any()
        ):
            raise ValueError(f"Invalid 3D bounds for node {self.id!r}")
        if self.kind not in ("object", "part") or not self.category.strip():
            raise ValueError(f"Invalid kind or category for node {self.id!r}")


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    predicate: str


@dataclass(frozen=True)
class Graph:
    nodes: list[Node]
    edges: list[Relation]

    def __post_init__(self):
        ids = {node.id for node in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("Graph node IDs must be unique")
        if any(
            edge.source not in ids or edge.target not in ids or not edge.predicate.strip()
            for edge in self.edges
        ):
            raise ValueError("Every graph edge must have valid endpoints and a predicate")


def point_bounds(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or not len(points) or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected a nonempty finite point cloud with three coordinates per point")
    return np.stack([points.min(axis=0), points.max(axis=0)])


def read_prediction(path, min_score=0.0):
    path = Path(path)
    data = read_json(path)
    if data.get("schema") != GRAPH_SCHEMA:
        raise ValueError(f"Expected an {GRAPH_SCHEMA} prediction: {path}")
    points_path = path.with_name("points.npz")
    if points_path.is_file():
        with np.load(points_path, allow_pickle=False) as points:
            boxes = {row["id"]: point_bounds(points[row["id"]]) for row in data["nodes"]}
        geometry = "points.npz"
    else:
        boxes = {row["id"]: np.asarray(row["bbox_m"], dtype=float) for row in data["nodes"]}
        geometry = "bbox_m"
    nodes = [
        Node(str(row["id"]), row["category"], row["kind"], boxes[row["id"]])
        for row in data["nodes"]
    ]
    edges = [
        Relation(str(row["source"]), str(row["target"]), row["predicate"])
        for row in data["edges"]
        if row["score"] >= min_score
    ]
    return Graph(nodes, edges), geometry


def funthor_label(name):
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def reference_terms(path):
    names = read_json(path)
    if not isinstance(names, list) or any(
        not isinstance(name, str) or not name.strip() for name in names
    ):
        raise ValueError(f"Expected a reference vocabulary in {path}")
    return names


class Benchmark:
    def __init__(self, dataset, root, *, include_triplets):
        self.dataset = dataset
        self.root = Path(root)
        self.include_triplets = include_triplets
        if dataset == "funthor":
            self.labels = [
                funthor_label(name)
                for name in reference_terms(self.root / "dataset_unique_labels.json")
            ]
            self.part_labels = {
                funthor_label(name)
                for name in reference_terms(self.root / "dataset_functional_labels.json")
            }
            self.predicates = (
                reference_terms(self.root / "dataset_unique_relations.json")
                if include_triplets
                else []
            )
        else:
            prefix = {"scenefun3d": "SceneFun3D", "fungraph3d": "FunGraph3D"}[dataset]
            self.labels = reference_terms(self.root / "all_labels.json")
            self.predicates = (
                reference_terms(self.root / "all_edges.json") if include_triplets else []
            )
            self.part_labels = REAL_PARTS
            self.annotations = read_json(self.root / f"{prefix}.annotations.json")
            self.relations = (
                read_json(self.root / f"{prefix}.relations.json") if include_triplets else []
            )

    def load_scene(self, sequence):
        path = PurePosixPath(sequence)
        sizes = {"scenefun3d": 3, "fungraph3d": 2, "funthor": 1}
        if path.is_absolute() or ".." in path.parts or len(path.parts) != sizes[self.dataset]:
            raise ValueError(f"Unexpected {self.dataset} sequence path: {sequence!r}")
        if self.dataset == "funthor":
            nodes, relations = self._funthor(path)
        else:
            nodes, relations = self._real(path)
        if not nodes:
            raise ValueError(f"No annotated nodes for {sequence!r}")
        ids = {node.id for node in nodes}
        return Graph(
            nodes, [edge for edge in relations if edge.source in ids and edge.target in ids]
        )

    def _funthor(self, path):
        directory = self.root / path
        # This is the benchmark's visibility-filtered geometry, including truncated point clouds.
        with (directory / "visible/node_list.pkl").open("rb") as stream:
            visible = pickle.load(stream)
        nodes = []
        for row in visible:
            if row["label"] != "Undefined":
                label = funthor_label(row["label"])
                kind = "part" if label in self.part_labels else "object"
                nodes.append(Node(str(row["node_id"]), label, kind, point_bounds(row["pcd"])))
        relations = (
            read_json(directory / "functional_relations.json") if self.include_triplets else []
        )
        return nodes, [
            Relation(str(row["first_node_id"]), str(row["second_node_id"]), row["relation"])
            for row in relations
        ]

    def _real(self, path):
        from plyfile import PlyData

        transform = None
        if self.dataset == "scenefun3d":
            split, scene, video = path.parts
            cloud = self.root / split / scene / f"{scene}_laser_scan.ply"
            transform = np.load(
                self.root / path / f"{video}_refined_transform.npy", allow_pickle=False
            )
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
            ):
                raise ValueError(f"Invalid SceneFun3D alignment for {path}")
        else:
            scene = path.parts[0]
            cloud = self.root / scene / f"{scene}.ply"
        vertices = PlyData.read(str(cloud))["vertex"]
        points = np.column_stack([vertices[name] for name in ("x", "y", "z")])
        nodes = []
        for row in self.annotations:
            if str(row["scene_id"]) != scene:
                continue
            indices = np.asarray(row["indices"])
            if (
                indices.ndim != 1
                or indices.dtype.kind not in "iu"
                or not len(indices)
                or indices.min() < 0
                or indices.max() >= len(points)
            ):
                raise ValueError(f"Invalid point indices for {row['annot_id']!r}")
            node_points = points[indices]
            if transform is not None:
                node_points = node_points @ transform[:3, :3].T + transform[:3, 3]
            label = row["label"]
            kind = "part" if label in self.part_labels else "object"
            nodes.append(Node(str(row["annot_id"]), label, kind, point_bounds(node_points)))
        relations = [
            Relation(
                str(row["first_node_annot_id"]),
                str(row["second_node_annot_id"]),
                row["description"],
            )
            for row in self.relations
            if str(row["scene_id"]) == scene
        ]
        return nodes, relations
