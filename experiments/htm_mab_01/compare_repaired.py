"""Compare the original and repaired searches. Join fact chains only after retrieval."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .adapter import digest, load
from .diagnose import rows
from .paired import fuse
from .preflight import CONFIG, reader
from .repair_sources import ROOT, REVISION
from .search_repaired import SOURCE

HERE = Path(__file__).parent


def check_trace(key, question, record, materials):
    trace = record["trace"]
    arm = trace["A"]
    candidates, selected = arm["candidates"], arm["selected"]
    if (trace["qa_pair_id"] != key or "B" in trace or arm["graph"] or arm["seeds"]
            or candidates != fuse(trace["lexical"], trace["dense"])
            or len(set(candidates)) != CONFIG["top_k"]
            or len(selected) != len(set(selected)) or len(selected) > CONFIG["reader_k"]
            or not set(selected).issubset(candidates) or arm["memory_tokens"] > CONFIG["memory_budget"]):
        raise ValueError(f"Trace mismatch: {key}")
    context = "\n\n".join(materials[i] for i in selected)
    payload = reader(SOURCE, question, context)
    if digest(payload) != arm["request_key"] or record["request"] != payload:
        raise ValueError(f"Reader payload mismatch: {key}")
    return trace


def compare(data):
    folder = ROOT / SOURCE / "mab_a/memory-agent"
    search = ROOT / SOURCE / REVISION / "search_a"
    official = load(data, SOURCE, ["context", "questions"])
    materials, sources = {}, {}
    for entry in rows(folder / "build_inputs.jsonl"):
        b = entry["block"]
        materials[b["block_id"]] = "".join(official["context"][s["start"]:s["end"]] for s in b["sources"])
        for s in b["sources"]:
            sources[s["source_id"]] = b["block_id"]
    if "".join(materials.values()) != official["context"]:
        raise ValueError("Incomplete source text")
    checks = json.loads((HERE / "source_repair_checks.json").read_text())[SOURCE]
    previous_diff = {item["id"]: item for item in checks["changes"]}
    clues = {c["qa_pair_id"]: c for c in rows(data / "audit.jsonl")}
    traces, records = [], []
    coverage = {name: Counter() for name in ["union", "top40", "top5"]}
    for key, question in zip(official["metadata"]["qa_pair_ids"], official["questions"], strict=True):
        original = json.loads((folder / "full" / (key + ".json")).read_text())
        replay = json.loads((search / (key + ".json")).read_text())
        old, new = [check_trace(key, question, item, materials) for item in (original, replay)]
        traces.append(new)
        a, b = old["A"], new["A"]
        added = sorted(set(b["candidates"]) - set(a["candidates"]))
        removed = sorted(set(a["candidates"]) - set(b["candidates"]))
        if (previous_diff.get(key) != (dict(id=key, added=added, removed=removed)
                                       if a["candidates"] != b["candidates"] else None)):
            raise ValueError("Top-40 mismatch with repair preflight")
        same = original["request"] == replay["request"]
        if same:
            receipt = json.loads((folder / "cache" / (b["request_key"]+".json")).read_text())
            if receipt != original["result"]:
                raise ValueError("Old response not reusable")
        item = dict(id=key, replay_status=clues[key]["status"], added_to_40=added, removed_from_40=removed,
                    old5=a["selected"], new5=b["selected"], reader_reusable=same,
                    old_missing5=None, new_missing5=None)
        if clues[key]["status"] == "match":
            chain = clues[key]["fact_ids"]
            for stage, before, after in [
                    ("union", old["lexical"] + old["dense"], new["lexical"] + new["dense"]),
                    ("top40", a["candidates"], b["candidates"]), ("top5", a["selected"], b["selected"])]:
                miss_old, miss_new = [[i for i in chain if sources[i] not in pool] for pool in [before, after]]
                if stage == "top5":
                    item.update(old_missing5=miss_old, new_missing5=miss_new)
                coverage[stage].update(n=1, complete_before=not miss_old, complete_after=not miss_new,
                                       gained=bool(miss_old) and not miss_new,
                                       lost=bool(miss_new) and not miss_old,
                                       last_before=chain[-1] not in miss_old, last_after=chain[-1] not in miss_new)
        records.append(item)
    if len(traces) != 100 or len({r["id"] for r in records}) != 100:
        raise ValueError("Incomplete comparison")
    latency = [trace["A"]["retrieval_ms"] / 1000 for trace in traces]
    report = dict(source=SOURCE, revision=REVISION, queries=len(traces), graph=False, api_requests=0,
                  top40_set_changed=sum(bool(r["added_to_40"]) for r in records),
                  top5_set_changed=sum(set(r["old5"]) != set(r["new5"]) for r in records),
                  top5_order_or_members_changed=sum(r["old5"] != r["new5"] for r in records),
                  reusable_requests=sum(r["reader_reusable"] for r in records),
                  changed_request_ids=[r["id"] for r in records if not r["reader_reusable"]],
                  match_subset=coverage, retrieval_seconds=dict(mean=float(np.mean(latency)),
                  p50=float(np.percentile(latency, 50)), p95=float(np.percentile(latency, 95))))
    return report, records, traces


def export(data):
    report, records, traces = compare(data)
    dest = HERE / "repaired_search"
    dest.mkdir(exist_ok=True)
    with (dest / "changes.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (dest / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    (dest / "retrieval_traces.jsonl").write_text("".join(json.dumps(r)+"\n" for r in traces))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    export(parser.parse_args().data)
