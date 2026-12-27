"""Verify the two completed MAB-A runs without making model requests."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from shutil import copyfile

from utils.eval_other_utils import post_process
from .adapter import digest, load
from .audit_fact_sources import audit
from .diagnose import rows
from .preflight import CONFIG, reader
from .paired import fuse

SOURCES = ("ruler_qa2_421K", "factconsolidation_mh_262k")
ROOT = Path(__file__).parent


def usd(usage):
    """Reference dollars at $0.15/$0.60, half price for cached prompt tokens."""
    return ((usage["prompt_tokens"] - .5 * usage["cached_tokens"]) * .15
            + usage["completion_tokens"] * .60) / 1_000_000


def export(data, source):
    folder = Path("out/htm_mab_01") / source / "mab_a/memory-agent"
    full = folder / "full"
    metrics = json.loads((full / "metrics.json").read_text())
    if metrics["graph"] or metrics["arm"] != "MAB-A" or metrics["questions"] != 100:
        raise ValueError("Expected MAB-A, no graph, 100 questions")
    official = load(data, source, ["questions", "answers", "context"])
    ids = official["metadata"]["qa_pair_ids"]
    materials, source_block = {}, {}
    for entry in rows(folder / "build_inputs.jsonl"):
        b = entry["block"]
        materials[b["block_id"]] = "".join(
            official["context"][item["start"]:item["end"]] for item in b["sources"])
        for item in b["sources"]:
            source_block[item["source_id"]] = b["block_id"]
    if "".join(materials.values()) != official["context"]:
        raise ValueError("Source coverage mismatch")
    facts = source.startswith("fact")
    if facts:
        replay = {item["qa_pair_id"]: item for item in rows(data / "audit.jsonl")}
        metrics["source_audit"] = audit(folder)
    cases = []
    latency = []
    matched_routes = {}
    for key, question, gold, pred, trace in zip(
            ids, official["questions"], official["answers"], rows(full / "predictions.jsonl"),
            rows(full / "retrieval_traces.jsonl"), strict=True):
        arm = trace["A"]
        latency.append(arm["retrieval_ms"])
        if (pred["qa_pair_id"] != key or trace["qa_pair_id"] != key or "B" in trace or arm["graph"]
                or arm["seeds"] or arm["candidates"] != fuse(trace["lexical"], trace["dense"])
                or len(set(arm["candidates"])) != 40 or len(arm["selected"]) > CONFIG["reader_k"]
                or not set(arm["selected"]).issubset(arm["candidates"])
                or arm["memory_tokens"] > CONFIG["memory_budget"]):
            raise ValueError(f"Trace mismatch {key}")
        original = "\n\n".join(materials[i] for i in arm["selected"])
        request = reader(source, question, original)
        cache = json.loads((folder / "cache" / (digest(request) + ".json")).read_text())
        scores, _ = post_process({"output": cache["text"]}, gold, {"sub_dataset": source})
        correct = int(scores["substring_exact_match"])
        if (arm["request_key"] != digest(request) or cache["text"] != pred["prediction"]
                or pred["gold"] != gold or pred["correct"] != correct):
            raise ValueError(f"Prediction mismatch {key}")
        item = dict(id=key, answer=pred["prediction"], gold=" | ".join(gold), correct=correct,
                    final_blocks=arm["selected"], memory_tokens=arm["memory_tokens"])
        if facts:
            chain = replay[key]["fact_ids"]
            if replay[key]["status"] == "match":
                for stage, pool in (("union", trace["lexical"] + trace["dense"]),
                                    ("rrf40", arm["candidates"]),
                                    ("rrf5", arm["candidates"][:5]),
                                    ("reranked5", arm["selected"])):
                    hits = [source_block[i] in pool for i in chain]
                    matched_routes.setdefault(stage, Counter()).update(
                        n=1, first=hits[0], last=hits[-1], complete=all(hits),
                        correct_with_complete=int(all(hits)) * correct)
            item.update(replay_status=replay[key]["status"], fact_chain=chain,
                        missing_top40=[i for i in chain if source_block[i] not in arm["candidates"]],
                        missing_top5=[i for i in chain if source_block[i] not in arm["selected"]])
        cases.append(item)
    if len(cases) != 100 or sum(c["correct"] for c in cases) != metrics["correct"]:
        raise ValueError("Question count or score mismatch")
    metrics["retrieval_ms_mean"] = sum(latency) / len(latency)
    if facts:
        metrics["matched_replay_stages"] = matched_routes
        metrics["by_replay_status"] = {}
        for status in ("match", "different", "missing_edge"):
            subset = [c for c in cases if c["replay_status"] == status]
            metrics["by_replay_status"][status] = dict(
                n=len(subset), correct=sum(c["correct"] for c in subset),
                all_available_ids_in_top40=sum(not c["missing_top40"] for c in subset),
                all_available_ids_in_top5=sum(not c["missing_top5"] for c in subset))
    metrics["reference_usd"] = sum(usd(metrics[k]) for k in
                                   ("build_usage", "reader_usage", "rejected_build_usage"))
    metrics["block_counts"] = dict(Counter(len(c["final_blocks"]) for c in cases))
    dest = ROOT / "full" / source
    dest.mkdir(exist_ok=True, parents=True)
    for name in ("predictions.jsonl", "retrieval_traces.jsonl", "audit_ids.json"):
        copyfile(full / name, dest / name)
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (dest / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cases[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    print(source, metrics["correct"], metrics["reference_usd"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    for src in [args.source] if args.source else SOURCES:
        export(args.data, src)
