"""Command-line entry points for AtlasFunGraph."""

import argparse
import logging
import sys
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from zipfile import BadZipFile

import yaml

from . import __version__
from .config import Settings
from .data.frames import ManifestSequence, file_stamp, fingerprint
from .evaluation import cli as evaluation
from .io import output_directory, read_json, write_result
from .pipeline import build
from .run_state import run_directory
from .semantic_atlas.atlas import rows

DEFAULT_CONFIG = Path("examples/config.yaml")


def section(parent, key):
    value = parent[key]
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value.copy()


def relative_to(folder, config, keys):
    for key in keys:
        if config.get(key) is not None:
            config[key] = str(folder / config[key])
    return config


def load_sequence(data, config_dir, input_path):
    from .data.datasets import open_dataset, open_dataset_path

    if input_path is None:
        data = relative_to(config_dir, data, ("manifest", "root"))
        if "manifest" in data:
            return ManifestSequence(data.pop("manifest"), **data)
        if not data:
            raise ValueError("Supply --input or configure the YAML data section")
        return open_dataset(**data)

    if input_path.is_file():
        selection = {key: data[key] for key in ("start", "stop", "stride") if key in data}
        return ManifestSequence(input_path, **selection)
    if input_path.is_dir():
        options = {
            key: value
            for key, value in data.items()
            if key not in {"manifest", "name", "root", "sequence"}
        }
        return open_dataset_path(input_path, **options)
    raise FileNotFoundError(f"Expected an RGB-D manifest or scene directory at {input_path}")


class FileSemantics:
    """Use manually prepared or recorded atlas deltas and remote templates."""

    def __init__(self, *, atlas, remote, updates=None):
        self.initial = read_json(atlas)
        self.proposals = read_json(remote)
        self.saved_updates = rows(read_json(updates), "semantic updates") if updates else []
        self.updates = iter(self.saved_updates)

    def initialize(self, preview):
        self.updates = iter(self.saved_updates)
        return self.initial

    def resume_updates(self, count):
        self.updates = iter(self.saved_updates[count:])

    def extend(self, atlas, tags):
        return next(self.updates, {})

    def remote(self, atlas, context):
        return self.proposals


def load_run(path, cache_only, *, input_path=None):
    from .models import Models
    from .semantic_atlas.provider import Chat, Provider

    path = Path(path).resolve()
    raw = path.read_bytes()
    cfg = yaml.safe_load(raw)
    keys = {"data", "models", "settings", "provider", "semantic_files"}
    if not isinstance(cfg, dict) or set(cfg) - keys:
        raise ValueError(f"Run configuration accepts only {', '.join(sorted(keys))}")
    settings = Settings(**section(cfg, "settings")) if "settings" in cfg else Settings()
    data = section(cfg, "data") if "data" in cfg else {}
    sequence = load_sequence(data, path.parent, input_path)

    if ("provider" in cfg) == ("semantic_files" in cfg):
        raise ValueError("Configure exactly one semantic source: provider or semantic_files")
    if "semantic_files" in cfg:
        semantics = FileSemantics(
            **relative_to(
                path.parent, section(cfg, "semantic_files"), ("atlas", "remote", "updates")
            )
        )
        semantic_source = "files"
        semantic_inputs = [semantics.initial, semantics.saved_updates, semantics.proposals]
    else:
        provider = section(cfg, "provider")
        if set(provider) - {"vlm", "llm", "cache_dir"}:
            raise ValueError("provider accepts only vlm, llm and cache_dir")
        cache = path.parent / provider.get("cache_dir", ".cache/semantics")
        clients = [
            Chat(**section(provider, key), cache_dir=cache, offline=cache_only)
            for key in ("vlm", "llm")
        ]
        semantics = Provider(*clients, max_remote_templates=settings.max_remote_templates)
        semantic_source = "cache" if cache_only else "provider"
        directory = files("atlasfungraph.semantic_atlas").joinpath("prompts")
        semantic_inputs = sorted(
            (item.name, sha256(item.read_bytes()).hexdigest())
            for item in directory.iterdir()
            if item.name.endswith(".txt")
        )
    models = relative_to(
        path.parent, section(cfg, "models"), ("rampp_checkpoint", "dino_repo", "dino_checkpoint")
    )
    for key in ("sam3", "clip", "rampp_tokenizer"):
        if key not in models:
            continue
        ref = models[key]
        candidate = path.parent / ref
        if candidate.is_dir() or ref.startswith(("./", "../", "/")):
            models[key] = str(candidate)
    if cache_only:
        models["local_files_only"] = True
    model_files = []
    for key in (
        "sam3",
        "clip",
        "rampp_tokenizer",
        "rampp_checkpoint",
        "dino_repo",
        "dino_checkpoint",
    ):
        if key not in models:
            continue
        model = Path(models[key])
        if model.is_file():
            model_files.append(file_stamp(model))
        elif model.is_dir():
            model_files.append(str(model.resolve()))
            patterns = ("*.safetensors", "*.json", "*.txt", "hubconf.py")
            model_files.extend(
                file_stamp(item)
                for pattern in patterns
                for item in sorted(model.glob(pattern))
                if item.is_file()
            )
    provenance = {
        "version": __version__,
        "mode": "rgbd",
        "semantic_source": semantic_source,
        "config_sha256": sha256(raw).hexdigest(),
        "inputs_sha256": fingerprint([sequence.fingerprint(), model_files, semantic_inputs]),
        "models": models,
    }
    perception = Models(**models, detection_score=settings.detection_score)
    return sequence, perception, semantics, settings, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(prog="atlasfungraph", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--verbose", action="store_true")
    subcommands = parser.add_subparsers(dest="command", required=True)
    demo = subcommands.add_parser("demo", help="run the synthetic CPU-only example")
    demo.add_argument("--output", type=Path, required=True)
    run = subcommands.add_parser("run", help="build a graph from a posed RGB-D sequence")
    run.add_argument("--input", type=Path, help="RGB-D manifest JSON or dataset scene directory")
    run.add_argument("--output", type=Path, required=True, help="directory for graph and artifacts")
    run.add_argument("--config", type=Path, help=f"run configuration (default: {DEFAULT_CONFIG})")
    run.add_argument(
        "--resume", action="store_true", help="resume a run in the same output directory"
    )
    run.add_argument(
        "--cache-only", action="store_true", help="use saved provider responses and local weights"
    )
    evaluate = subcommands.add_parser(
        "evaluate", help="evaluate node and functional triplet recall"
    )
    evaluation.add_arguments(evaluate)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )
    try:
        if args.command == "evaluate":
            return evaluation.run(args)
        if args.command == "demo":
            from .demo import demo as run_demo

            with output_directory(args.output) as output:
                result = run_demo()
                provenance = {"version": __version__, "mode": "synthetic_demo"}
                write_result(output, result, provenance)
            graph = result.graph
        else:
            config = args.config or DEFAULT_CONFIG
            if args.config is None and not config.is_file():
                raise FileNotFoundError(
                    f"Missing {config}. Run from the AtlasFunGraph repository root or supply --config."
                )
            sequence, models, semantics, settings, provenance = load_run(
                config, args.cache_only, input_path=args.input
            )
            identity = {
                key: provenance[key] for key in ("version", "config_sha256", "inputs_sha256")
            }
            with run_directory(args.output, identity, resume=args.resume) as output:
                if (output / "run.json").is_file():
                    graph = read_json(output / "graph.json")
                else:
                    result = build(sequence, models, semantics, settings, output=output)
                    write_result(output, result, provenance)
                    graph = result.graph
    except KeyboardInterrupt:
        print("atlasfungraph: interrupted", file=sys.stderr)
        return 130
    except (
        OSError,
        BadZipFile,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        if args.verbose:
            logging.exception("AtlasFunGraph run failed")
        else:
            print(f"atlasfungraph: {exc}", file=sys.stderr)
        return 1
    print(
        f"{args.output / 'graph.json'} ({len(graph['nodes'])} nodes, {len(graph['edges'])} edges)"
    )
    return 0
