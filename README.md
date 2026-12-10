## Setup

### Install the required libraries

The commands below run from the `AtlasFunGraph` repository root. For GPU runs, install PyTorch and torchvision builds that match your CUDA setup before installing the model dependencies.

```bash
conda create -n atlasfungraph python=3.11
conda activate atlasfungraph
# Install the CUDA-compatible PyTorch and torchvision builds for your system.
pip install -r requirements.txt
```

### Set up the perception models

Run the download commands from the repository root after installing the requirements. They place the files under `examples/models/`, where the default configuration expects them. [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

#### RAM++

Install the patched RAM++ source first, then download its Swin-L checkpoint and BERT tokenizer files. [RAM++ source installation](compat/rampp/README.md) · [RAM++ checkpoint](https://huggingface.co/xinyu1205/recognize-anything-plus-model/blob/main/ram_plus_swin_large_14m.pth) · [BERT tokenizer files](https://huggingface.co/google-bert/bert-base-uncased/tree/main)

```bash
hf download xinyu1205/recognize-anything-plus-model ram_plus_swin_large_14m.pth \
  --local-dir examples/models

hf download google-bert/bert-base-uncased \
  config.json tokenizer_config.json tokenizer.json vocab.txt \
  --local-dir examples/models/bert-base-uncased
```

#### SAM 3

Request access on the Hugging Face model page. Once access is granted, sign in with the same account and download the Transformers weights and processor files. [SAM 3 model page](https://huggingface.co/facebook/sam3)

```bash
hf auth login
hf download facebook/sam3 \
  model.safetensors config.json processor_config.json \
  tokenizer.json tokenizer_config.json special_tokens_map.json merges.txt vocab.json \
  --local-dir examples/models/sam3
```

#### CLIP ViT-B/32

The command uses Hugging Face's Safetensors conversion of the OpenAI checkpoint and includes the tokenizer files. [CLIP Safetensors conversion](https://huggingface.co/openai/clip-vit-base-patch32/discussions/59)

```bash
hf download openai/clip-vit-base-patch32 \
  --revision eaee4c876b93e66f7fac584b529025a96d71ad66 \
  model.safetensors config.json preprocessor_config.json \
  tokenizer.json tokenizer_config.json special_tokens_map.json merges.txt vocab.json \
  --local-dir examples/models/clip-vit-base-patch32
```

#### DINOv2

Download the source and the ViT-S/14 checkpoint with registers (`dinov2_vits14_reg`). [DINOv2 source and checkpoints](https://github.com/facebookresearch/dinov2#pretrained-models)

```bash
mkdir -p examples/models/dinov2
curl -fL https://codeload.github.com/facebookresearch/dinov2/tar.gz/refs/heads/main \
  | tar -xz -C examples/models/dinov2 --strip-components=1

curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth \
  -o examples/models/dinov2_vits14_reg4_pretrain.pth
```

If you save the files elsewhere or use a different device, edit the `models` block in `examples/config.yaml`. YAML paths are relative to that file. [Default configuration](examples/config.yaml)

## Prepare dataset

The dataset adapters read SceneFun3D, FunGraph3D and FunThor. The RGB and depth images must be spatially aligned. The pipeline uses metres for depth and pose translation. [SceneFun3D download](https://huggingface.co/datasets/OpenFunGraph/SceneFun3D_Graph) · [FunGraph3D download](https://huggingface.co/datasets/OpenFunGraph/FunGraph3D)

Pass the path of one sequence to `--input`. For SceneFun3D, use the video directory, for example `/data/SceneFun3D_Graph/test/422813/42897549`. For FunGraph3D, use a video directory such as `/data/FunGraph3D/1bathroom/video0`. For FunThor, use a scene directory such as `/data/FunThor/FloorPlan1_physics`. 

## Run AtlasFunGraph

### Configure the semantic APIs

The example configuration uses DeepSeek's `deepseek-flash` model (DeepSeek-V4.1-Flash-1017) for both stages. 

Set the key in the shell before running AtlasFunGraph. Start the program from that shell so it inherits `DEEPSEEK_API_KEY`.

```bash
export DEEPSEEK_API_KEY="<replace-with-your-deepseek-api-key>"
```


### Functional 3D scene graph construction

```bash
atlasfungraph --verbose run \
  --input /data/SceneFun3D_Graph/test/422813/42897549 \
  --output runs/scene
```

Open `runs/scene/frontend2d/frames/000000/detections.png` to inspect separate Objects and Parts panels. The same frame directory contains `local_evidence.json` with the part–host evidence used for 3D fusion.

Use `--config /path/to/config.yaml` to load a different model and API configuration. When both `--input` and YAML data paths are set, the command uses `--input` and applies the frame selection in the `data` block. To select the scene entirely in YAML, omit `--input`. [YAML dataset options](examples/README.md#dataset-adapters)

To replay a completed run with saved provider responses and local weights, add `--cache-only` and use a fresh output directory. For prepared semantic JSON, use `semantic_files` in place of `provider`. [Semantic backend configuration](examples/README.md#semantic-backends)

### Resume a run

After an interruption, repeat the command with the same input, configuration and output paths and add `--resume`.

```bash
atlasfungraph --verbose run \
  --input /data/SceneFun3D_Graph/test/422813/42897549 \
  --output runs/scene \
  --resume
```


## Evaluation

### Evaluate the graph

Pass a scene's `graph.json` and its dataset root to the evaluator. The `--prediction` key must match the sequence used to build the graph.

```bash
atlasfungraph evaluate \
  --dataset scenefun3d \
  --dataset-root /path/to/SceneFun3D_Graph \
  --prediction test/422813/42897549=runs/scene/graph.json \
  --task all \
  --node-topk 3 10 \
  --triplet-topk 5 10 \
  --output runs/scene/evaluation.json
```

`--node-topk 3 10` reports object, part and overall node recall at R@3 and R@10. `--triplet-topk 5 10` reports node association, edge prediction and overall triplet recall at R@5 and R@10. Use `--task nodes` with `--node-topk` for node evaluation, or `--task triplets` with `--triplet-topk` for functional triplet evaluation. Repeat `--prediction` to aggregate scenes from one dataset. [FunGraph3D and FunThor commands, metric details and encoder settings](benchmarks/README.md#node-and-functional-triplet-recall)

Run the FunThor functional QA scorer to reproduce the manuscript's downstream QA table from the saved responses. [FunThor QA replay](benchmarks/funthor_qa/README.md)

```bash
python benchmarks/funthor_qa/funthor_functional_qa.py score
```

## Citation
```bibtex
@article{tian_atlasfungraph,
  title  = {AtlasFunGraph: Semantic Atlas-Guided Functional 3D Scene Graph Construction},
  author={Jun Tian and Zhichao Liao and Yangqianyun Ou and Yuanhong Zhong},
  journal = {arXiv preprint arXiv:2612.14580},
  year    = {2026}
}
```
