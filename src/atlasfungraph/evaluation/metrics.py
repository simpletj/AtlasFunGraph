"""Positive 3D IoU and text retrieval metrics for the paper's evaluation tables."""

import numpy as np


def iou_matrix(truth, predicted):
    if not truth or not predicted:
        return np.zeros((len(truth), len(predicted)))
    gt_bounds = np.stack([node.box for node in truth])
    pred_bounds = np.stack([node.box for node in predicted])
    low = np.maximum(gt_bounds[:, None, 0], pred_bounds[None, :, 0])
    high = np.minimum(gt_bounds[:, None, 1], pred_bounds[None, :, 1])
    intersection = np.maximum(high - low, 0).prod(axis=2)
    gt_volume = (gt_bounds[:, 1] - gt_bounds[:, 0]).prod(axis=1)
    pred_volume = (pred_bounds[:, 1] - pred_bounds[:, 0]).prod(axis=1)
    union = gt_volume[:, None] + pred_volume[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def rate(matched, total):
    return {"matched": matched, "total": total, "rate": matched / total if total else 0.0}


def evaluate_scene(truth, predicted, categories, predicates, *, node_topk, triplet_topk, min_iou):
    overlaps = iou_matrix(truth.nodes, predicted.nodes)
    candidates = []
    for gt, row in zip(truth.nodes, overlaps):
        candidates.append(
            [
                (pred.id, categories[pred.category])
                for pred, iou in zip(predicted.nodes, row)
                if iou > min_iou
            ]
        )

    scores = {"nodes": {}, "triplets": {}}
    for k in sorted(set(node_topk) | set(triplet_topk)):
        matches = {
            node.id: {prediction for prediction, labels in options if node.category in labels[:k]}
            for node, options in zip(truth.nodes, candidates)
        }
        if k in node_topk:
            groups = {
                kind: [row.id for row in truth.nodes if row.kind == kind]
                for kind in ("object", "part")
            }
            groups["overall"] = list(matches)
            scores["nodes"][f"R@{k}"] = {
                kind: rate(sum(bool(matches[node_id]) for node_id in ids), len(ids))
                for kind, ids in groups.items()
            }
        if k in triplet_topk:
            associated = correct = 0
            for edge in truth.edges:
                sources, targets = matches[edge.source], matches[edge.target]
                if sources and targets:
                    associated += 1
                    correct += any(
                        row.source in sources
                        and row.target in targets
                        and edge.predicate in predicates[row.predicate][:k]
                        for row in predicted.edges
                    )
            scores["triplets"][f"R@{k}"] = {
                "node_association": rate(associated, len(truth.edges)),
                "edge_prediction": rate(correct, associated),
                "overall": rate(correct, len(truth.edges)),
            }
    return scores


def aggregate_scores(scores):
    return {
        section: {
            top_k: {
                measure: rate(
                    sum(scene[section][top_k][measure]["matched"] for scene in scores),
                    sum(scene[section][top_k][measure]["total"] for scene in scores),
                )
                for measure in results
            }
            for top_k, results in values.items()
        }
        for section, values in scores[0].items()
    }
