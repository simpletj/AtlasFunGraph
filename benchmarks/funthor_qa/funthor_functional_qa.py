#!/usr/bin/env python3
"""Run or score the paper's FunThor functional QA experiment.

Use python funthor_functional_qa.py score to reproduce the table offline.
See README.md for the frozen inputs and fresh inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

PACKAGE = Path(__file__).resolve().parent
INPUTS = PACKAGE / "inputs"
GRAPHS = INPUTS / "graphs"
SAVED_RESPONSES = PACKAGE / "responses"
ARMS = ("without_edges", "full")

ALIASES = {
    "handle": {"door handle", "drawer handle", "cabinet handle", "cabinet door handle",
               "oven handle", "oven door handle", "microwave handle", "fridge handle",
               "refrigerator handle", "knob handle", "knob", "cabinet knob", "drawer knob",
               "door knob", "doorknob", "cupboard handle"},
    "stove knob": {"knob", "burner knob", "stove dial", "burner control knob", "dial",
                   "control knob", "gas knob", "stove control knob"},
    "light switch": {"switch", "wall switch", "light switch plate", "wall light switch"},
    "light fixture": {"ceiling light", "pendant light", "ceiling lamp", "light", "lamp",
                      "wall light", "chandelier", "ceiling fixture"},
    "flush lever": {"flush handle", "toilet handle", "toilet flush lever", "flush button",
                    "toilet flush button", "toilet flush handle", "flush control"},
    "faucet": {"tap", "water tap", "sink faucet", "bathtub faucet", "bath faucet",
               "sink tap", "kitchen faucet"},
    "button": {"control button", "power button", "start button", "brew button", "push button",
               "coffee machine button", "toaster button"},
    "keypad": {"microwave keypad", "microwave control panel", "control panel", "key pad"},
    "lever": {"toaster lever"},
    "plunger": {"toilet plunger"},
    "remote control": {"remote", "tv remote", "television remote", "tv remote control"},
    "television": {"tv", "tv screen", "television screen"},
    "stove burner": {"burner", "hob burner", "cooktop burner", "gas burner"},
    "fridge": {"refrigerator"},
    "cabinet": {"cupboard", "kitchen cabinet", "bathroom cabinet", "base cabinet",
                "wall cabinet", "cabinet door"},
    "drawer": {"cabinet drawer", "dresser drawer"},
    "door": {"room door", "interior door"},
    "coffee machine": {"coffee maker", "coffeemaker"},
    "microwave": {"microwave oven"},
    "dresser": {"chest of drawers"},
    "toilet": {"toilet bowl"},
    "bathtub": {"bath tub", "tub"},
    "sink": {"kitchen sink", "bathroom sink", "washbasin", "wash basin"},
    "blinds": {"blind", "window blind", "window blinds"},
    "curtains": {"curtain", "window curtain", "window curtains", "drapes"},
    "house plant": {"plant", "potted plant", "houseplant"},
    "water can": {"watering can"},
    "knife": {"kitchen knife"},
}


def normalize(label):
    label = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", label)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", label.lower()).split())


def instance_map(nodes, gt):
    """Match predictions to category-compatible GT boxes with positive overlap."""
    gt_bounds = np.asarray([v["bounds"] for v in gt], dtype=np.float64)
    gt_centers = np.asarray([v["center"] for v in gt])
    gt_volumes = (gt_bounds[:, 1] - gt_bounds[:, 0]).prod(axis=1)
    box_labels = [normalize(v["label"]) for v in gt]
    allowed = [{label} | ALIASES.get(label, set()) for label in box_labels]
    matches = {}
    for node in nodes:
        identifier = node["id"]
        label = normalize(node["label"])
        low, high = np.asarray(node["bounds"], dtype=np.float64)
        overlap = np.maximum(np.minimum(high, gt_bounds[:, 1]) - np.maximum(low, gt_bounds[:, 0]), 0)
        intersection = overlap.prod(axis=1)
        union = gt_volumes + np.prod(high - low) - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        valid = [i for i, names in enumerate(allowed) if iou[i] > 0.0 and label in names]
        if not valid:
            matches[identifier] = None
            continue
        ranked = sorted(valid, key=lambda i: (-iou[i], np.linalg.norm(gt_centers[i] - node["centroid"])))
        i = ranked[0]
        matches[identifier] = {
            "gt_id": int(gt[i]["node_id"]), "gt_label": gt[i]["label"], "iou": float(iou[i]),
            "alternatives": [int(gt[j]["node_id"]) for j in ranked[1:]],
        }
        if len(ranked) > 1 and abs(iou[i] - iou[ranked[1]]) < 1e-9:
            j = ranked[1]
            distances = [np.linalg.norm(gt_centers[k] - node["centroid"]) for k in (i, j)]
            if np.isclose(*distances, atol=1e-8, rtol=0):
                matches[identifier] = None
    return matches



# Fixed text patterns for the trigger phrases used by this question bank.
# Every pattern for an event must match, and a wait step can satisfy it once.
EVENT_PATTERNS = {
    'water_reaches_marked_level': (r'level|mark|fill', r'mark|line|desired|target|specified|reach'),
    'bowl_returns_to_normal_level': (r'bowl|toilet|water|level|drain', r'drain|normal|return|clear'),
    'coffee_finishes_brewing': (r'coffee|brew', r'finish|complet|done|ready|end'),
    'microwave_timer_ends': (r'microwave|timer|reheat|heating', r'end|finish|beep|complet|done|sound|stop|expire'),
    'flush_finishes': (r'flush', r'finish|complet|done|end|stop'),
    'kettle_reaches_marked_level': (r'kettle|water|level|mark', r'mark|line|desired|target|specified|full|reach'),
    'oven_inspection_finishes': (r'inspect|check|look|examin', r'finish|complet|done|end|over'),
    'container_is_removed_from_fridge': (r'container|food|item', r'remov|taken|out|retriev'),
    'bread_is_loaded_in_toaster': (r'bread|slice', r'load|insert|placed|put|inside|in the toaster'),
    'toast_pops_up': (r'toast', r'pop|ready|finish|done|complet'),
    'handwashing_finishes': (r'hand|wash', r'finish|complet|done|washed|end'),
    'program_ends': (r'program|programme|show|broadcast|watch', r'end|finish|complet|over|done'),
    'episode_ends': (r'episode|show|program|watch', r'end|finish|complet|over|done'),
    'plant_is_clearly_visible': (r'visible|see|visibility|sufficient light|enough light',),
    'watering_finishes': (r'water.*(finish|done|complet)|(?:finish|done|complet).*water|you finish|i finish|you have finished',),
    'tv_picture_appears': (r'picture|image|screen|display', r'appear|visible|show|display|comes on|present|on screen'),
    'viewing_ends': (r'view|watch|program|show', r'end|finish|complet|over|done'),
    'glare_has_passed': (r'glare', r'pass|gone|no longer|subsid|stop|end|cleared|disappear|resolv'),
    'sunrise_after_clothes_are_collected': (r'sunrise|sun rises|sun has risen|daybreak|dawn',),
    'daylight_is_sufficient': (r'daylight|light|bright', r'enough|sufficient|adequate|bright'),
    'guest_arrives': (r'guest|visitor', r'arrive|comes|here|at the door'),
    'leaving_room': (r'\bleav|exit|depart',),
    'rinsing_finishes': (r'rins.*(finish|done|complet)|(?:finish|done|complet).*rins|you finish|i finish|rinsing is over',),
}

# The same operation can be expressed using equivalent controlled action keys
# when the matched physical operator is identical.
WATER_START = frozenset(('start_water','start_filling','fill_with_water'))
ACTION_EQUIVALENTS = (WATER_START, frozenset(('open','open_covering')))


def action_agrees(actual, expected):
    actual = re.sub(r'[\s-]+', '_', actual.strip().lower())
    return actual == expected or any(actual in eq and expected in eq for eq in ACTION_EQUIVALENTS)


ACTIVITY_AS_WAIT = {
    'handwashing_finishes': r'(?:while\s+)?(?:i\s+)?wash(?:ing)?\s+(?:my|your|the)\s+hands',
    'rinsing_finishes': r'(?:while\s+)?(?:i\s+)?rins(?:e|ing)\s+(?:something|the item|it)',
}


def wait_agrees(actual, expected):
    # A standalone wait covering an activity ends when that activity ends.
    activity = ACTIVITY_AS_WAIT.get(expected)
    if activity and re.fullmatch(activity,actual.strip(' .'),re.I):
        return True
    return all(re.search(pattern,actual,re.I) for pattern in EVENT_PATTERNS[expected])


def align(required, response, node_match, ordering):
    if sum('node_id' in s for s in response)!=sum('action' in s for s in required):
        return False, 'operation_count'
    potential = {}
    for step in required:
        identifier=step['step_id']
        if 'action' in step:
            acceptable={x['gt_node_id'] for x in step['valid_operator_instances']}
            potential[identifier]=[
                i for i,s in enumerate(response)
                if 'node_id' in s and node_match.get(s['node_id']) in acceptable
                and action_agrees(s['action'],step['action'])
            ]
            if not potential[identifier]:
                return False,'operator_or_action'
        else:
            potential[identifier]=[
                i for i,s in enumerate(response)
                if 'wait_for' in s and wait_agrees(s['wait_for'],step['wait_for'])
            ]
            if not potential[identifier]:
                return False,'wait_condition'

    def rec(assignment):
        if len(assignment)==len(required):
            return True
        step=required[len(assignment)]
        identifier=step['step_id']
        for i in potential[identifier]:
            if i in assignment.values():
                continue
            if any(b==identifier and a in assignment and assignment[a]>=i for a,b in ordering):
                continue
            if any(a==identifier and b in assignment and assignment[b]<=i for a,b in ordering):
                continue
            if 'same_operator_as_step' in step:
                earlier=response[assignment[step['same_operator_as_step']]]
                if node_match[earlier['node_id']] != node_match[response[i]['node_id']]:
                    continue
            if rec({**assignment,identifier:i}):
                return True
        return False

    return (True,'correct') if rec({}) else (False,'order_or_operator_reuse')


def parse_response(level, response, graph_nodes):
    try:
        content = json.loads(response.get("content") or "")
    except (TypeError, ValueError):
        return None, "invalid_response"
    if not isinstance(content, dict):
        return None, "invalid_response"

    if level == 1:
        node_id = content.get("node_id")
        if set(content) != {"node_id"} or (node_id is not None and not isinstance(node_id, str)):
            return None, "invalid_response"
        if node_id is None:
            return None, "abstained"
        return describe_step({"node_id": node_id}, graph_nodes), None

    if set(content) != {"steps"} or not isinstance(content["steps"], list):
        return None, "invalid_response"
    if not content["steps"]:
        return [], "abstained"
    steps = []
    for step in content["steps"]:
        if not isinstance(step, dict):
            return None, "invalid_response"
        if set(step) == {"node_id", "action"} and all(isinstance(value, str) for value in step.values()):
            steps.append(describe_step(step, graph_nodes))
        elif level == 3 and set(step) == {"wait_for"} and isinstance(step["wait_for"], str):
            steps.append(step)
        else:
            return None, "invalid_response"
    return steps, None


def describe_step(step, graph_nodes):
    node = graph_nodes.get(step["node_id"])
    if node is None:
        return step
    return dict(step, label=node["label"], position_m=node["xyz_m"])


def evaluate(q, gt, response, mapping, graph_nodes):
    answer, error = parse_response(q["level"], response, graph_nodes)
    if error:
        return False, error, answer
    if q["level"] == 1:
        valid_ids = {x["gt_node_id"] for x in gt["required_steps"][0]["valid_operator_instances"]}
        correct = mapping.get(answer["node_id"]) in valid_ids
        return correct, "correct" if correct else "operator_or_action", answer
    correct, reason = align(gt["required_steps"], answer, mapping, gt["order_constraints"])
    return correct, reason, answer


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_inputs():
    questions = read_json(INPUTS / "questions.json")
    manifest = read_json(INPUTS / "manifest.json")
    graphs = {}
    for scene in sorted({q["scene"] for q in questions}):
        for arm in ARMS:
            path = GRAPHS / scene / f"{arm}.json"
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != manifest["graph_sha256"][f"{scene}/{arm}"]:
                raise ValueError(f"Frozen graph hash mismatch: {path}")
            graphs[scene, arm] = json.loads(data)
    for scene in {q["scene"] for q in questions}:
        baseline, full = (graphs[scene, arm] for arm in ARMS)
        if baseline != {**full, "functions": []}:
            raise ValueError(f"Graph pair differs in more than its functional edges: {scene}")
    return questions, manifest, graphs


def build_request(question, graph, manifest):
    prompts = manifest["prompt"]
    level = question["level"]
    system = prompts["base"] + (prompts["single"] if level == 1 else prompts["multi"])
    if level == 3:
        system += prompts["wait"]
    inventory = json.dumps(graph, ensure_ascii=False, separators=(",", ":"))
    user = f'Inventory JSON:\n{inventory}\nQuestion: {question["question"]}'
    payload = {
        **manifest["settings"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload, signature


def validate_response(record, path, question, arm, signature, manifest):
    identity = (record.get("qid"), record.get("arm"), record.get("request_sha256"))
    if identity != (question["qid"], arm, signature):
        raise ValueError(f"Response does not match its frozen input: {path}")
    if record.get("model") != manifest["settings"]["model"] or record.get("finish_reason") != "stop":
        raise ValueError(f"Response is not a completed run of the configured model: {path}")


def infer(questions, manifest, graphs, responses_dir, workers):
    import requests

    from atlasfungraph.credentials import api_endpoint, get_api_key, reject_credential_echo

    try:
        endpoint = api_endpoint(manifest["endpoint"])
        if endpoint.scheme != "https":
            raise ValueError("The QA API endpoint must use HTTPS")
        token = get_api_key("DEEPSEEK_API_KEY")
    except ValueError as error:
        raise SystemExit(str(error)) from None

    def request_answer(question, arm):
        path = responses_dir / arm / f'{question["qid"]}.json'
        graph = graphs[question["scene"], arm]
        payload, signature = build_request(question, graph, manifest)
        if path.exists():
            record = read_json(path)
            validate_response(record, path, question, arm, signature, manifest)
            if "answer_text" not in record:
                record["answer_text"] = render_response(question, record, graph)
                write_json(path, record)
            return

        for attempt in range(1, 4):
            try:
                response = requests.post(
                    manifest["endpoint"], headers={"Authorization": f"Bearer {token}"},
                    json=payload, timeout=110, allow_redirects=False,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                failure = type(exc).__name__
            else:
                if 200 <= response.status_code < 300:
                    packet = response.json()
                    reject_credential_echo(packet, token)
                    choice = packet["choices"][0]
                    failure = choice["finish_reason"]
                    if failure == "stop":
                        record = {
                            "qid": question["qid"], "arm": arm, "request_sha256": signature,
                            "model": packet.get("model"), "finish_reason": failure,
                            "content": choice["message"].get("content"),
                            "usage": packet.get("usage", {}), "attempt": attempt,
                        }
                        validate_response(record, path, question, arm, signature, manifest)
                        record["answer_text"] = render_response(question, record, graph)
                        write_json(path, record)
                        return
                    if failure != "length":
                        raise RuntimeError(f"{path}: provider did not complete the response")
                else:
                    failure = f"HTTP {response.status_code}"
                    if response.status_code not in {408, 429} and response.status_code < 500:
                        raise RuntimeError(f"{path}: {failure}")
            if attempt < 3:
                time.sleep(2 * attempt)
        raise RuntimeError(f"{path}: {failure}")

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(request_answer, q, arm) for q in questions for arm in ARMS]
        for completed, task in enumerate(as_completed(tasks), start=1):
            try:
                task.result()
            except (ValueError, KeyError, RuntimeError) as error:
                failures.append(str(error))
                print(f"Request failed: {error}", flush=True)
            if completed % 10 == 0 or completed == len(tasks):
                print(f"{completed}/{len(tasks)} processed | {len(failures)} failures", flush=True)
    if failures:
        raise SystemExit(1)


ACTION_SENTENCES = {
    "open": "Open it using {operator}.",
    "close": "Close it using {operator}.",
    "turn_on": "Switch it on using {operator}.",
    "turn_off": "Switch it off using {operator}.",
    "open_covering": "Uncover the window using {operator}.",
    "close_covering": "Cover the window using {operator}.",
    "start_brewing": "Start brewing using {operator}.",
    "start_toasting": "Start toasting using {operator}.",
    "set_time_and_start": "Set the heating time and start the appliance using {operator}.",
    "start_water": "Start the water flow using {operator}.",
    "stop_water": "Stop the water flow using {operator}.",
    "fill_with_water": "Fill it with water using {operator}.",
    "start_filling": "Start filling it using {operator}.",
    "slice": "Slice it using {operator}.",
    "flush": "Flush the toilet using {operator}.",
    "water_plant": "Water the plant using {operator}.",
    "unclog": "Clear the blockage using {operator}.",
}


def render_answer(question, answer, status):
    if status == "abstained":
        return "I could not identify the required operator or plan from the scene inventory."
    if status == "invalid_response":
        return "The saved model response could not be read."

    def operator_text(step):
        position = ", ".join(f"{coordinate:.3f}" for coordinate in step["position_m"])
        return f'the {step["label"]} located at position [{position}] m'

    def describe_operation(step):
        if "wait_for" in step:
            condition = step["wait_for"].strip().rstrip(".")
            return f'Wait for the condition "{condition}" to be met.'
        if "label" not in step:
            return "The selected operator could not be located in the scene inventory."
        action = step["action"].strip().lower().replace(" ", "_").replace("-", "_")
        template = ACTION_SENTENCES.get(action, 'Perform the action "{action}" using {operator}.')
        return template.format(action=step["action"], operator=operator_text(step))

    if question["level"] == 1:
        if "label" not in answer:
            return "The selected operator could not be located in the scene inventory."
        goal = question["question"].removeprefix("How can I ").rstrip("?")
        return f"You can {goal} using {operator_text(answer)}."
    return "\n".join(f"{i}. {describe_operation(step)}" for i, step in enumerate(answer, 1))


def render_response(question, response, graph):
    graph_nodes = {node["id"]: node for node in graph["nodes"]}
    answer, status = parse_response(question["level"], response, graph_nodes)
    return render_answer(question, answer, status)


def read_responses(directory, arms):
    """Read bundled response snapshots or a directory of fresh per-question responses."""
    bundled = {
        arm: read_json(directory / f"{arm}.json")
        for arm in arms
        if (directory / f"{arm}.json").is_file()
    }

    def get(arm, qid):
        if arm in bundled:
            return bundled[arm][qid], directory / f"{arm}.json"
        path = directory / arm / f"{qid}.json"
        return read_json(path), path

    return get


def show_answers(questions, manifest, graphs, responses_dir, question_id, arms):
    response_for = read_responses(responses_dir, arms)
    if question_id:
        questions = [question for question in questions if question["qid"] == question_id]
        if not questions:
            raise SystemExit(f"Unknown question ID: {question_id}")
    single = question_id is not None and len(arms) == 1
    blocks = ["# FunThor functional QA answers"]
    for question in questions:
        scene, qid = question["scene"], question["qid"]
        blocks.append(f'## {qid} · {scene}\n\n{question["question"]}')
        for arm in arms:
            graph = graphs[scene, arm]
            response, path = response_for(arm, qid)
            _, signature = build_request(question, graph, manifest)
            validate_response(response, path, question, arm, signature, manifest)
            text = render_response(question, response, graph)
            if single:
                return text + "\n"
            name = "Full graph" if arm == "full" else "Without functional edges"
            blocks.append(f"### {name}\n\n{text}")
    return "\n\n".join(blocks) + "\n"


def score(questions, manifest, graphs, responses_dir, report):
    response_for = read_responses(responses_dir, ARMS)
    truths = {q["qid"]: q for q in read_json(INPUTS / "ground_truth.json")["questions"]}
    geometry = read_json(INPUTS / "geometry.json")
    answers, mappings = [], {}
    counts, hits = Counter(), Counter()

    for question in questions:
        scene, level, qid = question["scene"], question["level"], question["qid"]
        truth = truths[qid]
        if scene not in mappings:
            graph_node_ids = {node["id"] for node in graphs[scene, "full"]["nodes"]}
            scene_geometry = geometry[scene]
            predicted = scene_geometry["predicted"]
            if {node["id"] for node in predicted} != graph_node_ids:
                raise ValueError(f"Geometry and frozen graph node IDs differ in {scene}")
            mappings[scene] = instance_map(predicted, scene_geometry["ground_truth"])
        mapping = {
            node_id: match["gt_id"] if match is not None else None
            for node_id, match in mappings[scene].items()
        }
        mapped_ids = set(mapping.values())
        covered = all(
            any(candidate["gt_node_id"] in mapped_ids for candidate in step["valid_operator_instances"])
            for step in truth["required_steps"] if "action" in step
        )

        for arm in ARMS:
            graph = graphs[scene, arm]
            graph_nodes = {node["id"]: node for node in graph["nodes"]}
            response, response_path = response_for(arm, qid)
            _, signature = build_request(question, graph, manifest)
            validate_response(response, response_path, question, arm, signature, manifest)
            correct, reason, answer = evaluate(question, truth, response, mapping, graph_nodes)
            for group in (f"L{level}", "Overall"):
                counts[group, arm] += 1
                hits[group, arm] += int(correct)
            answers.append({
                **question, "arm": arm, "correct": correct, "reason": reason,
                "operators_covered": covered, "answer": answer,
                "answer_text": render_answer(question, answer, reason),
            })

    metrics = {}
    print(f"{'Level':<8} {'Without functional edges':>25} {'Full graph':>18}")
    for group in ("L1", "L2", "L3", "Overall"):
        metrics[group] = {}
        cells = []
        for arm in ARMS:
            correct, total = hits[group, arm], counts[group, arm]
            metrics[group][arm] = {"correct": correct, "total": total, "accuracy": correct / total}
            cells.append(f"{correct / total:.1%} ({correct}/{total})")
        print(f"{group:<8} {cells[0]:>25} {cells[1]:>18}")
    if report:
        write_json(report, {"metrics": metrics, "answers": answers, "instance_mapping": mappings})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score", help="Score model responses and print the paper table.")
    scoring.add_argument("--responses-dir", type=Path, default=SAVED_RESPONSES)
    scoring.add_argument("--report", type=Path, help="Write structured scores, instance matches, and English answers as JSON.")
    display = commands.add_parser("answer", help="Show grounded English answers from saved responses.")
    display.add_argument("--question", metavar="ID", help="Show only one question, e.g. L1-01.")
    display.add_argument("--arm", choices=ARMS, help="Show only one experimental condition.")
    display.add_argument("--responses-dir", type=Path, default=SAVED_RESPONSES)
    inference = commands.add_parser("infer", help="Run fresh DeepSeek inference on the frozen graph pairs.")
    inference.add_argument("--responses-dir", type=Path, required=True)
    inference.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.command == "score" and args.report and args.report.resolve().is_relative_to(INPUTS):
        parser.error("Choose a report path outside inputs/.")
    if args.command == "infer" and args.responses_dir.resolve().is_relative_to(SAVED_RESPONSES):
        parser.error("Choose a separate output directory for fresh model responses.")
    questions, manifest, graphs = load_inputs()
    if args.command == "score":
        score(questions, manifest, graphs, args.responses_dir, args.report)
    elif args.command == "answer":
        arms = (args.arm,) if args.arm else ARMS
        print(show_answers(questions, manifest, graphs, args.responses_dir, args.question, arms), end="")
    else:
        infer(questions, manifest, graphs, args.responses_dir, args.workers)


if __name__ == "__main__":
    main()
