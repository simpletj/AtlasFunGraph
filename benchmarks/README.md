# Experiments

The paper evaluates 20 SceneFun3D scenes with OpenFunGraph functional annotations, 14 FunGraph3D scenes and 12 FunThor scenes. The [dataset adapters](../examples/README.md#dataset-adapters) load sensor inputs. Use the manuscript's corresponding annotation releases and split lists for evaluation.

## Node and functional triplet recall

`atlasfungraph evaluate` accepts an AtlasFunGraph `graph.json` and the dataset's native annotations. The sequence name in `--prediction` is the same one used for construction.

```bash
atlasfungraph evaluate \
  --dataset fungraph3d --dataset-root /path/to/FunGraph3D \
  --prediction 1bathroom/video0=runs/1bathroom/graph.json \
  --output runs/1bathroom/evaluation.json

atlasfungraph evaluate \
  --dataset funthor --dataset-root /path/to/funthor-dataset \
  --prediction FloorPlan1_physics=runs/FloorPlan1_physics/graph.json \
  --output runs/FloorPlan1_physics/evaluation.json
```

For SceneFun3D, use `--dataset scenefun3d` and a key such as `test/422813/42897549`. The loader applies the video's `*_refined_transform.npy` to the laser scan before building the reference boxes. FunGraph3D uses its scene PLY and UUID-based annotations. FunThor uses the visibility-filtered `visible/node_list.pkl` and `functional_relations.json` from the trusted dataset release.

The evaluator uses positive 3D IoU by default. Prediction boxes come from the adjacent `points.npz` when available and from the `bbox_m` fields otherwise. CLIP cosine retrieval determines category agreement. Node recall is reported for objects, parts and their union. A triplet contributes to node association when both endpoints have matches. It contributes to overall triplet recall when a predicted edge connects those endpoints in the annotated direction and its BERT top-K retrieval contains the reference predicate. Edge prediction is the fraction of associated triplets with a correct edge. The report includes per-scene counts and overall scores pooled by their ground-truth denominators.

The default text encoders are `openai/clip-vit-base-patch16` and `google-bert/bert-base-uncased`. Use `--clip-model` and `--bert-model` for local checkpoint directories, `--device cuda:0` for GPU encoding, and `--local-files-only` for offline runs. `--use-dataset-embeddings` reads the released `all_labels_clip_embeddings.npy` and `all_edges_bert_embeddings.npy` for SceneFun3D or FunGraph3D with matching checkpoints. The scorer otherwise encodes the benchmark vocabularies with the configured models. The JSON report lists annotation labels and predicates absent from those vocabularies.

Repeat `--prediction` for the scene list you want to aggregate. Published tables require the corresponding test split, complete sequence predictions, and matching annotation, vocabulary and checkpoint revisions. Use `--task nodes` or `--task triplets` for a single table, and `--node-topk` or `--triplet-topk` to change its K values.

## Ablations

To compare global-only and ROI-only part detection, keep the same data, checkpoints and semantic inputs. Run the main configuration and two copies with `settings.roi_part_search: false` and `settings.global_part_search: false`, respectively. Evaluate each scene into a fresh output directory with the same metric procedure. The paper's online-only atlas and joint inference conditions use separate historical experimental workflows.

## Downstream functional QA

The [FunThor QA replay](funthor_qa/README.md) contains the frozen inputs and answers behind Table V. It runs locally with no perception checkpoints or API credentials.
