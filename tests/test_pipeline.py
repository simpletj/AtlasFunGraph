import json
from dataclasses import replace
from math import exp

import numpy as np
import pytest
from PIL import Image, ImageDraw

from atlasfungraph import cli
from atlasfungraph.config import Settings
from atlasfungraph.demo import DemoPerception, DemoSemantics, DemoSequence
from atlasfungraph.detection2d.detection import Detection, deduplicate
from atlasfungraph.io import write_json
from atlasfungraph.pipeline import build
from atlasfungraph.relations.evidence import rank_support
from atlasfungraph.semantic_atlas.atlas import Atlas, AtlasUpdater


def test_pipeline_uses_local_graph_and_can_link_disjoint_views():
    class InspectingSemantics(DemoSemantics):
        def remote(self, atlas, context):
            assert len(context["local"]) == 1
            assert len(context["ownership"]) == 1
            assert context["local"][0]["predicate"] == "pull to open"
            return super().remote(atlas, context)

    result = build(
        DemoSequence(), DemoPerception(), InspectingSemantics(), Settings(update_interval=2)
    )
    nodes = {node["id"]: node for node in result.graph["nodes"]}
    local, remote = result.graph["edges"]
    assert len(nodes) == 4
    assert result.audit["atlas_updates"] == [
        {"frame": 4, "tags": ["light fixture"], "changed": True}
    ]
    assert local["kind"] == "local"
    assert local["multiview"] == pytest.approx(0.85)
    assert local["geometry"] == pytest.approx(1 / (1 + (local["distance_m"] / 0.08) ** 2))
    assert local["score"] == pytest.approx(0.25 * 0.95 + 0.25 * local["geometry"] + 0.50 * 0.85)
    assert remote["kind"] == "remote"
    assert remote["score"] == pytest.approx(
        0.40 * 0.95 + 0.60 * exp(-remote["distance_m"] / result.audit["remote_distance_scale_m"])
    )
    assert set(nodes[remote["source"]]["support_frames"]).isdisjoint(
        nodes[remote["target"]]["support_frames"]
    )


def test_rank_weighting_preserves_single_and_equal_observations():
    assert rank_support({}) == 0
    assert rank_support({"a": 0.2, "b": 0.2}) == pytest.approx(0.2)
    assert rank_support({"a": 0.2, "b": 0.9}) == pytest.approx(
        (0.9 + 0.2 * exp(-1)) / (1 + exp(-1))
    )


def test_aliases_and_distinct_frame_update_budget():
    atlas = Atlas.empty().merge(
        {
            "objects": [{"name": "television", "aliases": ["tv"]}],
            "parts": [],
            "ownership": [],
            "local": [],
        },
        stage="initial",
    )
    updater = AtlasUpdater(atlas, Settings(update_interval=1, max_update_labels=1))
    submitted = []

    def extend(atlas, tags):
        submitted.extend(tags)
        return {}

    updater.observe(1, ["TV", "chair", "chair", "lamp"], extend)
    assert submitted == []
    updater.observe(2, ["TV", "chair", "lamp"], extend)
    updater.observe(3, ["TV", "chair"], extend)
    updater.observe(4, ["TV"], extend)
    assert submitted == ["chair", "lamp", "chair"]


def test_cli_writes_complete_output_and_preserves_existing_directory(tmp_path):
    target = tmp_path / "out"
    assert cli.main(["demo", "--output", str(target)]) == 0
    assert {name.name for name in target.iterdir()} == {
        "graph.json",
        "atlas.json",
        "audit.json",
        "points.npz",
        "run.json",
    }
    original = (target / "graph.json").read_bytes()
    graph = json.loads(original)
    with np.load(target / "points.npz", allow_pickle=False) as points:
        assert set(points) == {node["id"] for node in graph["nodes"]}
    assert cli.main(["demo", "--output", str(target)]) == 1
    assert (target / "graph.json").read_bytes() == original


def test_cli_runs_explicit_manifest_with_default_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("atlasfungraph.models.Models", lambda **options: DemoPerception())
    config = tmp_path / "examples/config.yaml"
    config.parent.mkdir()
    config.write_text(
        "data:\n  manifest: ./missing.json\nmodels: {}\n"
        "semantic_files:\n  atlas: atlas.json\n  updates: updates.json\n  remote: remote.json\n"
        "settings:\n  preview_count: 2\n  update_interval: 2\n"
    )
    semantics = DemoSemantics()
    write_json(config.parent / "atlas.json", semantics.initialize([]))
    write_json(config.parent / "updates.json", [semantics.extend(None, ["light fixture"])])
    write_json(config.parent / "remote.json", semantics.remote(None, None))

    inputs = tmp_path / "scene"
    inputs.mkdir()
    sequence = DemoSequence()
    frames = []
    for index in range(len(sequence)):
        frame = sequence[index]
        rgb, depth = f"{index}.png", f"{index}.npy"
        Image.fromarray(frame.rgb).save(inputs / rgb)
        np.save(inputs / depth, frame.depth_m)
        frames.append(
            {
                "key": frame.key,
                "rgb": rgb,
                "depth": depth,
                "camera_to_world": frame.camera_to_world.tolist(),
            }
        )
    write_json(
        inputs / "manifest.json",
        {
            "schema": "atlasfungraph.rgbd.v1",
            "intrinsics": sequence[0].intrinsics.tolist(),
            "frames": frames,
        },
    )

    command = ["--verbose", "run", "--input", "scene/manifest.json", "--output", "output"]
    assert cli.main(command) == 0
    assert cli.main([*command, "--resume"]) == 0
    graph = json.loads((tmp_path / "output/graph.json").read_bytes())
    assert len(graph["nodes"]) == 4
    assert {edge["kind"] for edge in graph["edges"]} == {"local", "remote"}


def test_part_search_ablation_preserves_object_inventory():
    settings = Settings(update_interval=2)
    sequence = DemoSequence()
    full = build(sequence, DemoPerception(), DemoSemantics(), settings)
    roi_only = build(
        sequence, DemoPerception(), DemoSemantics(), replace(settings, global_part_search=False)
    )
    objects = {node["category"] for node in full.graph["nodes"] if node["kind"] == "object"}
    assert objects == {
        node["category"] for node in roi_only.graph["nodes"] if node["kind"] == "object"
    }
    assert [edge["predicate"] for edge in roi_only.graph["edges"]] == ["pull to open"]


@pytest.mark.parametrize("legacy_frontend", [False, True])
def test_cli_resumes_mapping_and_reuses_committed_detections(tmp_path, monkeypatch, legacy_frontend):
    target = tmp_path / "scene"
    settings = Settings(preview_count=2, update_interval=2, checkpoint_interval=2)

    class Perception(DemoPerception):
        def __init__(self):
            self.tagged = self.described = 0
            self.interrupt = True

        def tag(self, rgb):
            self.tagged += 1
            return super().tag(rgb)

        def describe(self, rgb, detections):
            self.described += 1
            if self.interrupt and self.described == 3:
                raise KeyboardInterrupt
            return super().describe(rgb, detections)

    class Semantics(DemoSemantics):
        def __init__(self):
            self.initialized = self.updated = 0

        def initialize(self, preview):
            self.initialized += 1
            return super().initialize(preview)

        def extend(self, atlas, tags):
            self.updated += 1
            return super().extend(atlas, tags)

    perception, semantics = Perception(), Semantics()

    def load(config, cache_only, *, input_path=None):
        provenance = {"version": "test", "config_sha256": str(config), "inputs_sha256": "fixed"}
        return DemoSequence(), perception, semantics, settings, provenance

    monkeypatch.setattr(cli, "load_run", load)
    command = ["run", "--config", "settings.yaml", "--output", str(target)]
    assert cli.main(command) == 130
    assert not (target / "run.json").exists()
    assert (target / "mapping3d/checkpoints/latest.npz").is_file()
    assert (target / "frontend2d/frames/000003/detections.png").is_file()
    assert perception.tagged == 4
    assert semantics.initialized == semantics.updated == 1
    header = (target / "progress.json").read_bytes()
    if legacy_frontend:
        for journal in (target / "frontend2d/frames").glob("*/detections.json"):
            record = json.loads(journal.read_text())
            del record["part_fragment_dedup"]
            write_json(journal, record)

    changed = [*command, "--config", "changed.yaml", "--resume"]
    assert cli.main(changed) == 1
    assert (target / "progress.json").read_bytes() == header

    perception.interrupt = False
    perception.tagged = perception.described = 0
    assert cli.main([*command, "--resume"]) == 0
    assert perception.tagged == 1
    assert perception.described == 2
    assert semantics.initialized == semantics.updated == 1
    assert (target / "atlas/updates/000003.json").is_file()
    atlas = target / "atlas"
    initial = json.loads((atlas / "initial.json").read_text())
    final = json.loads((atlas / "final.json").read_text())
    assert initial["schema"] == final["schema"] == "v4v.ou_atlas.v2"
    assert initial["version"] == 1 and final["version"] == 2
    assert initial["objects"][0]["direct_interactive_units"][0]["unit"] == "handle"
    assert final["objects"][-1]["object"] == "light fixture"
    events = [json.loads(line) for line in (atlas / "updates.jsonl").read_text().splitlines()]
    assert [(event["frame_key"], event["atlas_version_after"]) for event in events] == [("3", 2)]
    assert json.loads((atlas / "updates/000003.json").read_text())["response"]["objects"][0][
        "object"
    ] == "light fixture"
    assert (target / "remote/templates.json").is_file()
    assert (target / "run.json").is_file()
    last_frame = json.loads((target / "frontend2d/frames/000004/detections.json").read_text())
    assert last_frame["part_fragment_dedup"] == (not legacy_frontend)

    expected = build(DemoSequence(), DemoPerception(), DemoSemantics(), settings)
    graph = json.loads((target / "graph.json").read_bytes())
    assert graph == json.loads(json.dumps(expected.graph))
    with np.load(target / "points.npz", allow_pickle=False) as actual:
        for key, points in expected.points.items():
            np.testing.assert_array_equal(actual[key], points)
    assert cli.main([*command, "--resume"]) == 0
    assert perception.tagged == 1


def test_part_dedup_adopts_roi_host_and_keeps_separate_parts():
    full = np.zeros((24, 24), dtype=bool)
    full[4:14, 4:18] = True
    fragment = np.zeros_like(full)
    fragment[6:12, 7:15] = True
    sliver = np.zeros_like(full)
    sliver[4:14, 4:8] = True
    global_part = Detection("handle", "part", 0.95, full)
    roi_part = Detection("handle", "part", 0.90, fragment, frozenset({0}))
    other_host = Detection("handle", "part", 0.85, fragment, frozenset({1}))
    offset_part = Detection("handle", "part", 0.80, sliver, frozenset({0}))

    parts = [global_part, roi_part, other_host, offset_part]
    winner, other, offset = deduplicate(parts, 0.60)
    assert winner.mask is full and winner.score == global_part.score
    assert winner.host_hints == frozenset({0})
    assert other is other_host and offset is offset_part
    old = deduplicate(parts, 0.60, part_fragments=False)
    assert len(old) == 4 and old[0] is global_part

    objects = [replace(item, kind="object", host_hints=frozenset()) for item in parts[:2]]
    assert len(deduplicate(objects, 0.60)) == 2


def test_frontend_image_separates_object_and_part_panels(tmp_path, monkeypatch):
    def no_relation_line(*args, **kwargs):
        raise AssertionError("2D visualization must not draw relation lines")

    monkeypatch.setattr(ImageDraw.ImageDraw, "line", no_relation_line)
    settings = Settings(preview_count=2, update_interval=2)
    result = build(DemoSequence(), DemoPerception(), DemoSemantics(), settings, output=tmp_path)
    artifacts = tmp_path / "frontend2d/frames/000000"
    with Image.open(artifacts / "detections.png") as image:
        assert image.width >= 2 * 96 and image.height > 64
        pixels = np.asarray(image)[-64:]
        object_panel, part_panel = pixels[:, :96], pixels[:, -96:]
        for panel, color, other in (
            (object_panel, (83, 217, 174), (255, 191, 76)),
            (part_panel, (255, 191, 76), (83, 217, 174)),
        ):
            assert np.any(np.all(panel == color, axis=2))
            assert not np.any(np.all(panel == other, axis=2))
    local_support = json.loads((artifacts / "local_evidence.json").read_bytes())
    assert local_support and result.graph["edges"][0]["kind"] == "local"
