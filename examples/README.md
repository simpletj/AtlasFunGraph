# AtlasFunGraph examples

## Synthetic room

```bash
atlasfungraph demo --output runs/demo
python - <<'PY'
import json
from pathlib import Path

graph = json.loads(Path("runs/demo/graph.json").read_text())
nodes = {node["id"]: node["category"] for node in graph["nodes"]}
for edge in graph["edges"]:
    print(edge["kind"], nodes[edge["source"]], edge["predicate"], nodes[edge["target"]])
PY
```

Expected output

```text
local handle pull to open cabinet
remote switch turn on light fixture
```

The switch and light fixture occur in disjoint RGB-D views. The light fixture category enters the atlas at the second qualifying frame. The fixture graph uses synthetic masks, descriptors and semantic responses.

## Portable RGB-D sequence

[scene.json](scene.json) illustrates the input contract. Replace the example paths and camera parameters with your data and pass the resulting manifest to `--input`. Each frame has a unique key, RGB path, depth path and 4×4 camera-to-world matrix. A per-frame `intrinsics` matrix overrides the shared matrix when present. Depth can be a single-channel PNG or a two-dimensional NumPy `.npy` array. Set `depth_unit_m` to `0.001` for millimetres or `1.0` for metres. Manifest paths are relative to that manifest.

The `data` section accepts zero-based `start`, exclusive `stop`, and positive `stride` to select a frame range. Paths in the run configuration are relative to the configuration file.

## Dataset adapters

Pass a scene directory to `--input` to select its adapter from the dataset layout. To configure the dataset and sequence in YAML, use one of these `data` blocks in `examples/config.yaml`. [Default configuration](config.yaml)

```yaml
data:
  name: funthor
  root: /path/to/funthor-dataset
  sequence: FloorPlan1_physics
  stop: 40
```

```yaml
data:
  name: fungraph3d
  root: /path/to/FunGraph3D
  sequence: 1bathroom/video0
  pose_scale: 1.0
  stride: 2
```

```yaml
data:
  name: scenefun3d
  root: /path/to/SceneFun3D_Graph
  sequence: test/422813/42897549
  max_pose_gap_s: 0.2
  stride: 4
```

- **FunThor** expects `dataset/color`, `dataset/depth`, `dataset/pose`, and `dataset/intrinsics.npy` beneath the sequence directory. Pose matrices are camera-to-world.
- **FunGraph3D** joins `rgb`, `depth`, and registered images by stem. It uses the sequence's COLMAP `cameras.txt` and `images.txt`. RGB and depth should already be aligned and undistorted.
- **SceneFun3D** reads `wide`, `highres_depth`, `wide_intrinsics` and `lowres_wide.traj`, and applies the split's camera-axis metadata. Frames without sufficiently close trajectory samples are excluded.
- All dataset adapters default to `depth_unit_m: 0.001`. The adapters read sensor files without accessing annotations.

## Semantic backends

The example configuration uses `deepseek-flash` and `DEEPSEEK_API_KEY` for both stages. The `vlm` endpoint receives sampled RGB images as JPEG data URLs. The `llm` endpoint receives text and JSON for atlas and relation construction. Configure `reasoning_effort` separately under `provider.vlm.options` and `provider.llm.options`. Both default to `low` in the example. Export `DEEPSEEK_API_KEY` or provision a system credential under that name. [Example configuration](config.yaml) · [API key setup](../README.md#configure-the-semantic-apis)

The SAM 3 and CLIP paths point to local Transformers directories containing safetensors weights. `rampp_tokenizer` can be a local tokenizer directory or a Hugging Face model ID. `--cache-only` uses cached semantic responses and resolves model artifacts locally.

For a reproducible smoke run with real perception models and preselected semantics, replace the entire `provider` section with the following. The example JSON files describe the synthetic room's semantics and can be adapted to your scene.

```yaml
semantic_files:
  atlas: ./semantics/atlas.json
  updates: ./semantics/updates.json
  remote: ./semantics/remote.json
```

Atlas initialization contains `scene_type`, `objects`, `parts`, `ownership` and `local`. An optional updates file contains an array of additive deltas consumed at eligible update events. The remote file contains a `remote` array with typed source and target categories, predicate, semantic score and mechanism. Empty remote proposals are represented as `{"remote":[]}`.

