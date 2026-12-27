"""Answer changed FactCon requests and rescore all 100 using the official metric."""
import argparse
import json
import os
from pathlib import Path

from openai import OpenAI
from utils.eval_other_utils import post_process

from .adapter import digest, load
from .baseline import aggregate, cached, save
from .compare_repaired import HERE, REVISION, ROOT, SOURCE, compare
from .diagnose import rows
from .preflight import CONFIG


def score(text, gold):
    scores, _ = post_process({"output": text}, gold, {"sub_dataset": SOURCE})
    return bool(scores["substring_exact_match"])


def run(data, live):
    dest = HERE / "repaired_search"
    folder = ROOT / SOURCE / REVISION
    original = ROOT / SOURCE / "mab_a/memory-agent"
    cache = folder / "reader_cache"
    cache.mkdir(exist_ok=True)
    # Reconstruct both sets of requests from the original passages before any API call.
    report, _, traces = compare(data)
    changed = report["changed_request_ids"]
    if (traces != list(rows(dest / "retrieval_traces.jsonl"))
            or changed != json.loads((dest / "metrics.json").read_text())["changed_request_ids"]):
        raise ValueError("Search comparison changed")
    requests = {t["qa_pair_id"]: t["A"]["request_key"] for t in traces}

    client = None
    if live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected the memory-agent profile")
        client = OpenAI(timeout=180, max_retries=2)
    responses = {}
    for n, key in enumerate(changed, 1):
        record = json.loads((folder / "search_a" / (key + ".json")).read_text())
        payload = record["request"]
        if digest(payload) != requests[key]:
            raise ValueError(f"Request changed: {key}")
        result = cached(client, cache, payload)
        if (result["key"] != digest(payload) or result["response_model"] != CONFIG["reader"]
                or not result["text"] or result["finish"] not in ("stop", "length")):
            raise ValueError(f"Invalid Reader response: {key}")
        responses[key] = result
        print(f"Reader {n}/{len(changed)} {key} {result['finish']}", flush=True)

    official = load(data, SOURCE, ["answers"])
    ids = official["metadata"]["qa_pair_ids"]
    predictions = []
    old_predictions = rows(HERE / "full" / SOURCE / "predictions.jsonl")
    for key, gold, old in zip(ids, official["answers"], old_predictions, strict=True):
        if (key != old["qa_pair_id"] or gold != old["gold"]
                or score(old["prediction"], gold) != old["correct"]):
            raise ValueError(f"Original prediction mismatch: {key}")
        if key in responses:
            reply = responses[key]
        else:
            record = json.loads((original / "full" / (key + ".json")).read_text())
            reply = record["result"]
            if reply["key"] != requests[key] or reply["text"] != old["prediction"]:
                raise ValueError(f"Unexpected cached text: {key}")
        predictions.append(dict(qa_pair_id=key, prediction=reply["text"], gold=gold,
                                correct=score(reply["text"], gold), finish=reply["finish"],
                                reused=key not in responses, original_correct=old["correct"],
                                answer_changed=reply["text"] != old["prediction"]))
    correct = sum(p["correct"] for p in predictions)
    metrics = dict(arm="MAB-A", graph=False, source=SOURCE, revision=REVISION,
                   questions=len(ids), correct=correct, substring_exact_match=correct / len(ids),
                   original_correct=sum(p["original_correct"] for p in predictions),
                   reused=len(ids) - len(changed), changed_request_usage=aggregate(list(responses.values())),
                   changed_request_correct=sum(p["correct"] and not p["reused"] for p in predictions),
                   answers_changed=sum(p["answer_changed"] for p in predictions),
                   gained=[p["qa_pair_id"] for p in predictions if p["correct"] and not p["original_correct"]],
                   lost=[p["qa_pair_id"] for p in predictions if not p["correct"] and p["original_correct"]],
                   reader_length_stops=sum(p["finish"] == "length" for p in predictions))
    (dest / "predictions.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False)+"\n" for p in predictions))
    save(dest / "accuracy.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(args.data, args.live)
