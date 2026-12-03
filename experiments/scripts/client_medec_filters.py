"""MEDEC filter baselines with one Kalypso query per eligible note and stage."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
CONTEXT_LIMIT = 32768
PILOT_SEED = 42
WORKLOADS = {
    "one": ("any",),
    "two": ("any", "management"),
    "three": ("any", "management_or_diagnosis", "management"),
}
CONDITIONS = {
    "any": "Does this clinical note contain any medical error?",
    "management_or_diagnosis": (
        "Does this clinical note contain an error in clinical management or diagnosis? "
        "For management, consider decisions about care, monitoring or follow-up. "
        "For diagnosis, consider incorrect identification of the patient's condition. "
        "Isolated medication or treatment errors are separate categories."
    ),
    "management": (
        "Does this clinical note contain a management error, such as an incorrect "
        "decision about care, monitoring or follow-up? Diagnosis, treatment, and "
        "pharmacotherapy errors alone do not count as management errors."
    ),
}


def load_sample(path):
    notes, labels = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"Text ID", "Text", "Error Flag", "Error Type"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"CSV must contain {sorted(required)}")
        for row in reader:
            note_id, text = row["Text ID"], row["Text"]
            if not note_id or not note_id.strip() or note_id in notes or not text or not text.strip():
                raise ValueError(f"Missing note data or duplicate Text ID: {note_id!r}")
            flag, category = row["Error Flag"], row["Error Type"]
            if (flag, category) not in {
                ("0", "NA"), ("1", "management"), ("1", "diagnosis"),
                ("1", "causalOrganism"), ("1", "pharmacotherapy"), ("1", "treatment"),
            }:
                raise ValueError(f"Unexpected label for {note_id!r}")
            notes[note_id] = text
            labels[note_id] = category if flag == "1" else None
    return notes, labels


def positives(labels, stage):
    if stage == "any":
        return {note_id for note_id, label in labels.items() if label is not None}
    categories = {"management"} if stage == "management" else {"management", "diagnosis"}
    return {note_id for note_id, label in labels.items() if label in categories}


def gold_flow(ids, labels, stages):
    survivors = set(ids)
    counts = [len(survivors)]
    for stage in stages:
        survivors &= positives(labels, stage)
        counts.append(len(survivors))
    return counts, survivors


def sample_manifest(notes, labels, source):
    gold = {name: gold_flow(notes, labels, stages) for name, stages in WORKLOADS.items()}
    counts = {name: flow[0] for name, flow in gold.items()}
    if counts != {"one": [1000, 572], "two": [1000, 572, 300], "three": [1000, 572, 505, 300]}:
        raise ValueError(f"Unexpected full-sample gold transitions: {counts}")
    if gold["two"][1] != gold["three"][1]:
        raise ValueError("Management workloads have different final gold IDs")
    pilot_ids = sorted(sorted(notes, key=lambda note_id: (
        hashlib.sha256(f"{PILOT_SEED}:{note_id}".encode()).digest(), note_id,
    ))[:200])
    return {
        "csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pilot_seed": PILOT_SEED,
        "pilot_ids": pilot_ids,
        "full_gold_counts": counts,
        "pilot_gold_counts": {
            name: gold_flow(pilot_ids, labels, stages)[0] for name, stages in WORKLOADS.items()
        },
        "gold_management_ids": sorted(gold["two"][1]),
    }


def score(ids, predicted, gold):
    population = set(ids)
    gold = population & gold
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    tn = len(population - (predicted | gold))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(population) if population else None,
        "recall": tp / len(gold) if gold else None,
    }


def note_data(note_id, text):
    # The server's CSV reader uses only the data column and strips its edges.
    # JSON keeps the complete Text value, including any boundary whitespace.
    return json.dumps({"Text ID": note_id, "Text": text}, ensure_ascii=False)


def post(session, endpoint, payload):
    response = session.post(endpoint, json=payload, timeout=120)
    if not response.ok:
        raise RuntimeError(f"{endpoint} returned HTTP {response.status_code}")
    return response.json()


def check_context(session, base, ids, notes, stages, build_prompt, response_tokens):
    excluded = {}
    largest = dict.fromkeys(stages, 0)
    for stage in stages:
        for note_id in ids:
            messages = build_prompt(CONDITIONS[stage], note_data(note_id, notes[note_id]))
            result = post(session, f"{base}/tokenize", {
                "model": MODEL, "messages": messages, "add_generation_prompt": True,
            })
            if result["max_model_len"] != CONTEXT_LIMIT:
                raise ValueError(f"Expected context limit {CONTEXT_LIMIT}, got {result['max_model_len']}")
            tokens = result["count"]
            largest[stage] = max(largest[stage], tokens)
            if tokens + response_tokens > CONTEXT_LIMIT:
                excluded.setdefault(note_id, {})[stage] = tokens
    return {
        "context_limit": CONTEXT_LIMIT, "reserved_response_tokens": response_tokens,
        "largest_prompt_tokens_by_stage": largest, "excluded_ids": excluded,
    }


def run_workload(session, base, directory, notes, labels, ids, stages, fit):
    started = perf_counter()
    survivors = [note_id for note_id in ids if note_id not in fit["excluded_ids"]]
    files = {}
    for index, note_id in enumerate(survivors):
        path = directory / f"{index}.csv"
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["data"])
            writer.writerow([note_data(note_id, notes[note_id])])
        files[note_id] = str(path)

    report = []
    for stage in stages:
        stage_started = perf_counter()
        passed = []
        server_seconds = 0.0
        calls = []
        for note_id in survivors:
            call_started = perf_counter()
            result = post(session, f"{base}/v1/semantic/query", {
                "data_path": files[note_id], "model_name": MODEL, "blocking": False,
                "ops": [{"op": "sem_filter", "args": {"prompt": CONDITIONS[stage]}}],
            })
            rows, count = result["results"], result["num_output_rows"]
            if count != len(rows) or count not in (0, 1) or (rows and rows[0]["idx"] != 0):
                raise ValueError(f"Invalid single-tuple result for {note_id!r}")
            if count:
                passed.append(note_id)
            latency = result["latency_sec"]
            server_seconds += latency
            calls.append({
                "text_id": note_id, "request_id": result["request_id"], "passed": bool(count),
                "client_seconds": perf_counter() - call_started, "server_seconds": latency,
            })
        report.append({
            "stage": stage, "received": len(survivors), "passed": len(passed),
            "seconds": perf_counter() - stage_started, "server_seconds": server_seconds,
            "score_on_received_notes": score(survivors, set(passed), positives(labels, stage)),
            "calls": calls,
        })
        survivors = passed
    elapsed = perf_counter() - started
    eligible = len(files)
    request_count = sum(stage["received"] for stage in report)
    return {
        "selected_notes": len(ids), "eligible_notes": eligible,
        "end_to_end_seconds": elapsed, "notes_per_second": eligible / elapsed,
        "requests_per_second": request_count / elapsed, "request_count": request_count,
        "model_pass_counts": [eligible, *(stage["passed"] for stage in report)],
        "stages": report, "final_pass_ids": survivors,
        "end_to_end_score_all_selected": score(ids, set(survivors), gold_flow(ids, labels, stages)[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--workload", choices=WORKLOADS, default="one")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()

    notes, labels = load_sample(args.data_path)
    manifest = sample_manifest(notes, labels, args.data_path)
    result = {"manifest": manifest, "model_metrics": None}
    if not args.validate_only:
        from inspect import signature

        import requests
        from vllm.kalypso.controller.plan import ops
        from vllm.kalypso.sem_ops.prompt_utils import get_data_prompt, get_prompt

        ids = manifest["pilot_ids"] if args.scope == "pilot" else sorted(notes)
        stages = WORKLOADS[args.workload]
        base = f"http://localhost:{args.port}"
        reserve = signature(ops.SemFilter).parameters["max_tokens"].default

        def build_prompt(condition, data):
            return get_prompt(condition, get_data_prompt(data))

        with requests.Session() as session, TemporaryDirectory(prefix="medec-tuples-") as directory:
            started = perf_counter()
            fit = check_context(session, base, ids, notes, stages, build_prompt, reserve)
            preflight_seconds = perf_counter() - started
            metrics = run_workload(session, base, Path(directory), notes, labels, ids, stages, fit)
        result.update(
            model=MODEL, scope=args.scope, workload=args.workload, context_fit=fit,
            preflight_seconds=preflight_seconds, model_metrics=metrics,
        )
        if args.workload in {"two", "three"}:
            metrics["management_error_recall"] = metrics["end_to_end_score_all_selected"]["recall"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
