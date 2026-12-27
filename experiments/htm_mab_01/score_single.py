"""Validate frozen single-hop retrieval, deduplicate Reader requests, then score."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from statistics import mean

from openai import OpenAI

from .baseline import aggregate, cached, save
from .diagnose import rows
from .diagnose_subject import price
from .run_joint import eligible, pack
from .run_single import (CONFIG, DOCUMENT, FACT, HERE, ROOT, TASKS, VERSION, digest, fuse,
                         history_for_single, load, questions, timed)
from .run_time import validate
from .score_subject import accuracy
from .score_time import compare


def verify(t, history, lookup):
    a, d, e = t["A"], t["D"], t["E"]
    if (a["candidates"] != fuse(t["lexical"], t["dense"])
            or d["candidates"] != fuse(t["lexical"], t["dense"], d["graph"])
            or not set(a["selected"]) <= set(a["candidates"])
            or not set(d["selected"]) <= set(d["candidates"])
            or [p["target"] for p in d["paths"]] != d["graph"]):
        raise ValueError("Candidate mismatch")
    paths = eligible(d)
    logits = {p["target"]: p["logit"] for p in e["ranked"]}
    ranked = sorted(paths, key=lambda p: (-logits[p["target"]], -p["score"], p["target"]))
    selected, _ = pack(d, ranked, history, lookup)
    if ([p["target"] for p in ranked] != [p["target"] for p in e["ranked"]]
            or any(e[k] != v for k, v in selected.items())
            or (not d["graph"] and e["selected"] != a["selected"])):
        raise ValueError("Graph selection mismatch")


def recover(data, source, full):
    history, _ = history_for_single(data, source)
    blocks = {b[0]["block_id"]: b[2] for b in history}
    lookup = {i: n for n, i in enumerate(blocks)}
    folder = ROOT / source / VERSION
    graph = json.loads((folder/"graph_summary.json").read_text())
    cases, _ = questions(data, source, full=full)
    records, jobs = [], {}
    for key, q in cases:
        item = json.loads((folder/(key+".json")).read_text())
        t = item["trace"]
        verify(t, history, lookup)
        if (key != item["id"] or item["signature"] != digest([VERSION, CONFIG, graph["graph_sha256"], key, q])
                or timed(blocks, source, q, t) != item["payloads"]):
            raise ValueError("Rebuilt request mismatch")
        for arm, p in item["payloads"].items():
            jobs[p["key"]] = p["request"]
            t[arm]["F12"] = {k: v for k, v in p.items() if k != "request"}
        if graph["edges"] == 0 and t["A"]["F12"] != t["E"]["F12"]:
            raise ValueError("Zero-edge graph changed Reader input")
        records.append(dict(id=key, **t))
    return graph, records, jobs, history


def build_cost(source, rates):
    if source == FACT:
        return dict(reused="factconsolidation_mh_262k/source_repair_v1", extra_requests=0,
                    reference_usd=0)
    folder = ROOT / source / "mab_a/memory-agent"
    replies = [cached(None, folder/"cache", r["request"]) for r in rows(folder/"build_inputs.jsonl")]
    rejected = [json.loads(p.read_text()) for p in (folder/"rejected").glob("*.json")]
    return dict(accepted=aggregate(replies), rejected=aggregate(rejected),
                reference_usd=price(aggregate(replies+rejected), rates))


def report(data, source, full, graph, records, replies, history):
    qa = load(data, source, ["answers"])
    gold = dict(zip(qa["metadata"]["qa_pair_ids"], qa["answers"], strict=True))
    audit = {}
    if source == FACT:
        audit = {r["qa_pair_id"]: r for r in rows(data/"audit.jsonl")
                 if r["qa_pair_id"].startswith(source+"_no")}
    doc_ids = {b[0]["block_id"]: {r["source_id"] for r in b[3]} for b in history}
    results = []
    for t in records:
        key = t["id"]
        r = dict(id=key, gold=gold[key], expanded=bool(t["D"]["graph"]),
                 changed=t["A"]["F12"]["key"] != t["E"]["F12"]["key"])
        if source == FACT:
            entry = audit[key]
            if entry["gold"] != r["gold"] or len(entry["fact_ids"]) != 1:
                raise ValueError("Audit mismatch")
            r.update(status=entry["status"], latest_id=entry["fact_ids"][0], latest=entry["latest"])
        for a in ("A", "E"):
            p = replies[t[a]["F12"]["key"]]
            r[a] = p["text"]
            r["correct_"+a] = accuracy(source, p["text"], r["gold"])
            r["finish_"+a] = p["finish"]
            if source == FACT:
                for stage, ids in [("top40", t["A" if a == "A" else "D"]["candidates"]),
                                   ("top5", t[a]["selected"])]:
                    r[a+"_"+stage] = any(r["latest_id"] in doc_ids[i] for i in ids)
        results.append(r)
    rates = json.loads((HERE/"cost_report.json").read_text())["per_million_usd"]
    usage = aggregate(list(replies.values()))
    stats = dict(source=source, graph=graph, n=len(results), paired=compare(results, "A", "E"),
                 expanded=sum(r["expanded"] for r in results),
                 changed_inputs=sum(r["changed"] for r in results),
                 changed_pool=sum(set(t["A"]["candidates"]) != set(t["D"]["candidates"]) for t in records),
                 with_ranked_path=sum(bool(t["E"]["ranked"]) for t in records),
                 build=build_cost(source, rates), reader_usage=usage, reader_reference_usd=price(usage, rates))
    for a in ("A", "E"):
        tokens = [t[a]["F12"]["memory_tokens"] for t in records]
        stats[a] = dict(memory_mean=mean(tokens), memory_max=max(tokens),
                        usage=aggregate([replies[t[a]["F12"]["key"]] for t in records]),
                        length_stops=[r["id"] for r in results if r["finish_"+a] == "length"])
    if source == FACT:
        matched = [r for r in results if r["status"] == "match"]
        stats["matched"] = compare(matched, "A", "E")
        for k in ("top40", "top5"):
            stats[k] = {a: sum(r[a+"_"+k] for r in matched) for a in ("A", "E")}
            stats[k]["new"] = [r["id"] for r in matched if r["E_"+k] and not r["A_"+k]]
            stats[k]["lost"] = [r["id"] for r in matched if r["A_"+k] and not r["E_"+k]]
    dest = HERE / VERSION / ("full" if full else "smoke") / source
    dest.mkdir(exist_ok=True, parents=True)
    save(dest/"metrics.json", stats)
    with (dest/"paired_results.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    with (dest/"retrieval_traces.jsonl").open("w") as fp:
        for r in records:
            print(json.dumps(r, ensure_ascii=False), file=fp)
    print(stats["paired"], flush=True)


def run(data, source, full, live, workers):
    graph, records, jobs, history = recover(data, source, full)
    print(source, len(records), "questions", len(jobs), "requests", flush=True)
    folder = ROOT / source / VERSION / "reader_cache"
    folder.mkdir(exist_ok=True)
    client = None
    if live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected memory-agent")
        client = OpenAI(timeout=180, max_retries=2)

    def answer(k):
        result = validate(cached(client, folder, jobs[k]), k)
        print(k[:12], result["finish"], flush=True)
        return k, result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        replies = dict(pool.map(answer, jobs))
    report(data, source, full, graph, records, replies, history)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("source", choices=TASKS)
    p.add_argument("--full", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
