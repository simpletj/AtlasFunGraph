# FunThor functional question answering

This experiment uses the paper's 60 frozen questions and two graph conditions. Both conditions use the same scene nodes, coordinates and ownership links. The full graph also includes the predicted functional edges. There are 20 questions per difficulty level, covering single operations, pairs of operations and staged plans.

From the AtlasFunGraph repository root, install the base package and score the saved model responses.

```bash
python -m pip install -e .
python benchmarks/funthor_qa/funthor_functional_qa.py score
python benchmarks/funthor_qa/funthor_functional_qa.py answer --question L1-01 --arm full
```

| Difficulty | Without functional edges | Full graph |
| --- | ---: | ---: |
| L1 · Single operation | 55.0% (11/20) | 65.0% (13/20) |
| L2 · Two operations | 15.0% (3/20) | 45.0% (9/20) |
| L3 · Staged plan | 10.0% (2/20) | 20.0% (4/20) |
| Overall | 26.7% (16/60) | 43.3% (26/60) |

The [question bank](inputs/question_bank.md), [ground truth](inputs/ground_truth.json), graph pairs and bundled responses are the inputs to the scorer. It checks the graph and request hashes before scoring. Instance matching uses category compatibility and 3D box IoU. Each answer is then evaluated against the operation, ordering and waiting constraints for its question.

Fresh inference on the frozen graphs uses the endpoint and model settings recorded in `manifest.json`. Export `DEEPSEEK_API_KEY` before running inference, or provision a system credential under that name. [Model settings](inputs/manifest.json) · [API key setup](../../README.md#configure-the-semantic-apis)

```bash
python -m pip install -e '.[qa]'
export DEEPSEEK_API_KEY="<replace-with-your-deepseek-api-key>"
python benchmarks/funthor_qa/funthor_functional_qa.py infer --responses-dir runs/qa
python benchmarks/funthor_qa/funthor_functional_qa.py score --responses-dir runs/qa
```
