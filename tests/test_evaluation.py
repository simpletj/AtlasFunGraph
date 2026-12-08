import json
import pickle

import numpy as np

from atlasfungraph.cli import main
from atlasfungraph.evaluation import cli as evaluation
from atlasfungraph.pipeline import GRAPH_SCHEMA


def test_evaluate_counts_directed_triplets_and_excludes_touching_boxes(tmp_path, monkeypatch):
    dataset = tmp_path / "funthor"
    scene = dataset / "FloorPlan1_physics"
    (scene / "visible").mkdir(parents=True)
    labels = ["Handle", "Cabinet", "Sink"]
    predicate = "pull to open"
    for name, data in (
        ("dataset_unique_labels.json", labels),
        ("dataset_functional_labels.json", [labels[0]]),
        ("dataset_unique_relations.json", [predicate]),
    ):
        (dataset / name).write_text(json.dumps(data))
    boxes = [np.array([[x, 0, 0], [x + 1, 1, 1]]) for x in (0, 2, 4)]
    (scene / "visible/node_list.pkl").write_bytes(
        pickle.dumps(
            [
                {"node_id": i, "label": label, "pcd": box}
                for i, (label, box) in enumerate(zip(labels, boxes))
            ]
        )
    )
    (scene / "functional_relations.json").write_text(
        json.dumps(
            [
                {"first_node_id": a, "second_node_id": b, "relation": predicate}
                for a, b in ((0, 1), (1, 0), (0, 2))
            ]
        )
    )
    prediction = tmp_path / "graph.json"
    predictions = {
        "schema": GRAPH_SCHEMA,
        "nodes": [
            {
                "id": str(i),
                "kind": "part" if i == 0 else "object",
                "category": label.lower(),
                "bbox_m": box.tolist(),
            }
            for i, (label, box) in enumerate(zip(labels, boxes))
        ],
        "edges": [{"source": "0", "target": "1", "predicate": predicate, "score": 0.9}],
    }
    prediction.write_text(json.dumps(predictions))
    np.savez(tmp_path / "points.npz", **{"0": boxes[0], "1": boxes[1], "2": boxes[2] + [1, 0, 0]})

    def identity_rank(self, queries, k):
        return {name: (name,) for name in queries}

    monkeypatch.setattr(evaluation.TextRetrieval, "rank", identity_rank)
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "evaluate",
                "--dataset",
                "funthor",
                "--dataset-root",
                str(dataset),
                "--prediction",
                f"FloorPlan1_physics={prediction}",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_bytes())
    assert report["scenes"]["FloorPlan1_physics"]["prediction_geometry"] == "points.npz"
    assert report["overall"]["nodes"]["R@3"]["overall"]["matched"] == 2
    assert report["overall"]["nodes"]["R@3"]["part"]["matched"] == 1
    triplets = report["overall"]["triplets"]["R@5"]
    assert triplets["node_association"] == {"matched": 2, "total": 3, "rate": 2 / 3}
    assert triplets["edge_prediction"] == {"matched": 1, "total": 2, "rate": 0.5}
    assert triplets["overall"] == {"matched": 1, "total": 3, "rate": 1 / 3}
