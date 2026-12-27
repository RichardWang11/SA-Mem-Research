"""Post-hoc support and conflict review on frozen single-hop results only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from utils.audit_factconsolidation import load_mquake, unique

from .baseline import save
from .diagnose import rows
from .run_single import DOCUMENT, FACT, HERE, TASKS, VERSION, history_for_single, load, questions
from .score_subject import accuracy, latency

# Manually inspected original document numbers. See single_hop_v1/audit.md.
SUPPORT = {0: [568, 1192], 29: [213], 33: [624], 34: [946], 52: [83], 54: [1169],
           57: [460, 927], 62: [955], 69: [451], 72: [258], 73: [1022], 76: [966],
           83: [1193], 91: [455], 95: [881]}


def versions(data):
    _, table = load_mquake(data/"mquake/datasets")
    context = load(data, FACT, ["context"])["context"]
    lookup, history = {}, defaultdict(list)
    for line in context.splitlines()[1:]:
        n, sentence = line.split(". ", 1)
        subject, relation, value = unique(table, sentence)
        lookup[int(n)] = subject, relation
        history[subject, relation].append((int(n), value))
    return {n: history[k] for n, k in lookup.items()}


def diagnose(data, source):
    folder = HERE / VERSION / "full" / source
    history, _ = history_for_single(data, source)
    ids = {b[0]["block_id"]: {r["source_id"] for r in b[3]} for b in history}
    _, review = questions(data, source, full=True)
    if source == DOCUMENT and {int(s.split("_no")[-1]) for s in review} != set(SUPPORT):
        raise ValueError("Changed audit")
    fact_versions = versions(data) if source == FACT else {}
    traces = list(rows(folder/"retrieval_traces.jsonl"))
    with (folder/"paired_results.csv").open() as fp:
        predictions = list(csv.DictReader(fp))
    results = []
    for pred, t in zip(predictions, traces, strict=True):
        key = pred["id"]
        if key != t["id"]:
            raise ValueError("Question order mismatch")
        if source == DOCUMENT:
            if key not in review:
                continue
            required = SUPPORT[int(key.split("_no")[-1])]
            old = {}
        else:
            n = int(pred["latest_id"])
            values = fact_versions[n]
            if max(values) != (n, pred["latest"]):
                raise ValueError("Inconsistent replay")
            required = [n]
            old = {i: v for i, v in values if i < n and v != pred["latest"]}
        r = dict(id=key, status=pred.get("status", "reviewed"), required=required, audit=key in review)
        for a in ("A", "E"):
            pool = t["D" if a == "E" else "A"]["candidates"]
            selected = t[a]["selected"]
            found = set().union(*(ids[i] for i in selected))
            present = sorted(found.intersection(old))
            r[a] = dict(top40=any(ids[i].intersection(required) for i in pool),
                        top5=bool(found.intersection(required)), old=present,
                        old_hit=any(accuracy(source, pred[a], [old[i]]) for i in present),
                        correct=pred["correct_"+a] == "True")
            if source == FACT and any(r[a][k] != (pred[a+"_"+k] == "True") for k in ("top40", "top5")):
                raise ValueError("Coverage mismatch")
        results.append(r)
    matched = [r for r in results if r["status"] != "different"]
    summary = dict(n=len(matched), audited=len([r for r in matched if r["audit"]]),
                   paired_seconds=latency([t["paired_seconds"] for t in traces]))
    for a in ("A", "E"):
        group = [r[a] for r in matched]
        summary[a] = dict(top40=sum(p["top40"] for p in group), top5=sum(p["top5"] for p in group),
                          correct=sum(p["correct"] for p in group),
                          correct_with_top5=sum(p["correct"] and p["top5"] for p in group),
                          conflict=sum(p["top5"] and bool(p["old"]) for p in group),
                          conflict_old_hit=sum(p["top5"] and p["old_hit"] for p in group),
                          older_present=sum(bool(p["old"]) for p in group),
                          older_hit=sum(p["old_hit"] for p in group))
    summary["by_coverage"] = {}
    for a, e in [(False, False), (False, True), (True, False), (True, True)]:
        group = [r for r in matched if r["A"]["top5"] == a and r["E"]["top5"] == e]
        summary["by_coverage"][f"{int(a)}_to_{int(e)}"] = dict(
            n=len(group), A=sum(r["A"]["correct"] for r in group), E=sum(r["E"]["correct"] for r in group))
    save(folder/"audit.json", dict(summary=summary, rows=results))
    print(source, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("source", choices=TASKS)
    args = p.parse_args()
    diagnose(args.data, args.source)
