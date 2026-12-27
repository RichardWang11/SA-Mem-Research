"""Offline 2x2 comparison on native and chronological presentation for A and E."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .baseline import aggregate, save
from .diagnose_subject import price
from .run_control import (CONTROL, DOC, E_VERSION, HERE, ROOT, SOURCE, prepare, rows,
                          stored, time_results)
from .score_subject import accuracy
from .score_time import compare

ARMS = ("A", "E", "A_F12", "E_F12")


def groups_for(records, source):
    audited = "reviewed" if source == DOC else "match"
    groups = dict(all=records, distinct=[r for r in records if not r["shared"]],
                  audited=[r for r in records if r["status"] == audited],
                  new_complete=[r for r in records if r["E_complete"] and not r["A_complete"]])
    if source == SOURCE:
        for status in ("different", "missing_edge"):
            groups[status] = [r for r in records if r["status"] == status]
    return groups


def score(data, source, full):
    archive = HERE / E_VERSION / "full" / source
    preds = {r["qa_pair_id"]: r for r in rows(archive / "predictions.jsonl")}
    audit = {r["id"]: r for r in rows(archive / "evidence.jsonl")}
    with (time_results(source) / "paired_results.csv").open() as fp:
        timed = {r["id"]: r for r in csv.DictReader(fp)}
    records, inputs, extra = [], [], []
    receipts = {"A": [], "E": []}
    for m, payload, e in prepare(data, source, full):
        key = m["id"]
        if m["shared"]:
            a = e
        else:
            a = stored(ROOT / source / CONTROL, payload)
            extra.append(a)
        for label, reply in (("A", a), ("E", e)):
            receipts[label].append(reply)
            m[label].update(prompt_tokens=reply["usage"]["prompt_tokens"], finish=reply["finish"])
        inputs.append(m)
        p, ev = preds[key], audit[key]
        record = dict(id=key, status=ev["status"], shared=m["shared"], gold=p["gold"],
                      A_complete=ev.get("A", {}).get("complete"), E_complete=ev.get("E", {}).get("complete"),
                      A=p["A"], E=p["E"], A_F12=a["text"], E_F12=e["text"])
        for arm in ARMS:
            record["correct_"+arm] = accuracy(source, record[arm], p["gold"])
        if (any(p["correct_"+x] != record["correct_"+x] for x in ("A", "E"))
                or timed[key]["F12"] != e["text"]
                or timed[key]["correct_F12"] != str(record["correct_E_F12"])):
            raise ValueError("Changed control response or gold")
        records.append(record)
    groups = groups_for(records, source)
    sizes = [100, 33, 14, 2] if source == DOC else [100, 93, 64, 14, 25, 11]
    if full and list(map(len, groups.values())) != sizes:
        raise ValueError("Unexpected paired sample")
    stats = {}
    for name, group in groups.items():
        counts = {arm: sum(r["correct_"+arm] for r in group) for arm in ARMS}
        stats[name] = dict(n=len(group), **counts)
        if group:
            stats[name]["paired"] = compare(group, "A_F12", "E_F12")
    pairs = {a+"_to_"+b: compare(records, a, b) for a, b in
             [("A", "E"), ("A", "A_F12"), ("E", "E_F12"), ("A_F12", "E_F12")]}
    usage = {}
    for arm, results in receipts.items():
        tokens = [m[arm]["memory_tokens"] for m in inputs]
        usage[arm] = dict(usage=aggregate(results), memory_mean=mean(tokens), memory_max=max(tokens),
                          truncated=[m["id"] for m in inputs if m[arm]["finish"] == "length"])
    rates = json.loads((HERE / "cost_report.json").read_text())["per_million_usd"]
    summary = dict(source=source, groups=stats, pairs=pairs, timed=usage,
                   extra_usage=aggregate(extra), extra_reference_usd=price(aggregate(extra), rates))
    dest = HERE / CONTROL / ("full" if full else "smoke") / source
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "metrics.json", summary)
    with (dest / "paired_results.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with (dest / "requests.jsonl").open("w") as fp:
        for m in inputs:
            print(json.dumps(m), file=fp)
    print(source, stats["all"], summary["extra_reference_usd"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    for task in (DOC, SOURCE):
        score(args.data, task, args.full)
