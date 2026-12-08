"""Command-line arguments and reports for AtlasFunGraph evaluation."""

from hashlib import sha256
from pathlib import Path

from ..config import number, positive_int
from ..io import write_json
from .data import DATASETS, Benchmark, read_prediction
from .metrics import aggregate_scores, evaluate_scene
from .text import TextRetrieval


def add_arguments(parser):
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        metavar="SEQUENCE=GRAPH_JSON",
        help="A scene sequence and its graph.json. Repeat to aggregate multiple scenes.",
    )
    parser.add_argument("--output", type=Path, required=True, help="A new JSON report path")
    parser.add_argument("--task", choices=("nodes", "triplets", "all"), default="all")
    parser.add_argument("--node-topk", type=int, nargs="+", default=(3, 10))
    parser.add_argument("--triplet-topk", type=int, nargs="+", default=(5, 10))
    parser.add_argument("--iou-threshold", type=float, default=0.0)
    parser.add_argument("--edge-threshold", type=float, default=0.0)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--bert-model", default="google-bert/bert-base-uncased")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--use-dataset-embeddings",
        action="store_true",
        help="Use the dataset's frozen vocabulary embeddings with matching text checkpoints",
    )


def prediction_paths(values):
    paths = {}
    for value in values:
        sequence, separator, path = value.partition("=")
        if not separator or not sequence or not path or sequence in paths:
            raise ValueError("Provide each prediction once as SEQUENCE=GRAPH_JSON")
        paths[sequence] = Path(path).expanduser()
    return paths


def run(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Evaluation output already exists: {args.output}")
    paths = prediction_paths(args.prediction)
    node_topk = sorted(set(args.node_topk)) if args.task != "triplets" else []
    triplet_topk = sorted(set(args.triplet_topk)) if args.task != "nodes" else []
    for k in node_topk + triplet_topk:
        positive_int(k, "top-k")
    batch_size = positive_int(args.batch_size, "batch_size")
    min_iou = number(args.iou_threshold, "iou_threshold", maximum=1)
    min_score = number(args.edge_threshold, "edge_threshold", maximum=1)
    benchmark = Benchmark(args.dataset, args.dataset_root, include_triplets=bool(triplet_topk))

    def retrieval(kind, model, terms, filename):
        frozen = args.dataset_root / filename if args.use_dataset_embeddings else None
        if frozen is not None and not frozen.is_file():
            raise FileNotFoundError(f"Dataset vocabulary embeddings not found: {frozen}")
        return TextRetrieval(
            kind,
            model,
            terms,
            device=args.device,
            batch_size=batch_size,
            local_files_only=args.local_files_only,
            frozen=frozen,
        )

    clip = retrieval("clip", args.clip_model, benchmark.labels, "all_labels_clip_embeddings.npy")
    bert = (
        retrieval("bert", args.bert_model, benchmark.predicates, "all_edges_bert_embeddings.npy")
        if triplet_topk
        else None
    )
    max_category_k = max(node_topk + triplet_topk)
    scenes = {}
    for sequence, path in paths.items():
        expected = benchmark.load_scene(sequence)
        predicted, geometry = read_prediction(path, min_score)
        categories = clip.rank((node.category for node in predicted.nodes), max_category_k)
        predicates = (
            bert.rank((edge.predicate for edge in predicted.edges), max(triplet_topk))
            if bert is not None
            else {}
        )
        scores = evaluate_scene(
            expected,
            predicted,
            categories,
            predicates,
            node_topk=node_topk,
            triplet_topk=triplet_topk,
            min_iou=min_iou,
        )
        scenes[sequence] = {
            "prediction": str(path),
            "graph_sha256": sha256(path.read_bytes()).hexdigest(),
            "prediction_geometry": geometry,
            "missing_reference_categories": sorted(
                {node.category for node in expected.nodes} - set(benchmark.labels)
            ),
            "missing_reference_predicates": sorted(
                {edge.predicate for edge in expected.edges} - set(benchmark.predicates)
            ),
            **scores,
        }
    combined = aggregate_scores(
        [{key: row[key] for key in ("nodes", "triplets")} for row in scenes.values()]
    )
    report = {
        "dataset": args.dataset,
        "dataset_root": str(args.dataset_root),
        "iou_threshold": min_iou,
        "edge_threshold": min_score,
        "clip_model": args.clip_model,
        "bert_model": args.bert_model if bert is not None else None,
        "vocabulary_embeddings": "dataset" if args.use_dataset_embeddings else "encoded",
        "aggregation": "pooled_ground_truth_counts",
        "overall": combined,
        "scenes": scenes,
    }
    write_json(args.output, report)
    for section, table in combined.items():
        for k, measurements in table.items():
            summary = ", ".join(f"{key} {value['rate']:.1%}" for key, value in measurements.items())
            print(f"{section} {k}  {summary}")
    print(f"Report written to {args.output}")
    return 0
