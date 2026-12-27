"""Offline pairing and conflict diagnostics after the time experiment."""
import argparse
from ast import literal_eval
import csv
import json
from pathlib import Path
from statistics import mean

from .baseline import aggregate, cached, save
from .diagnose_subject import paired, price
from .run_time import (ARMS, DOC, E_VERSION, HERE, ROOT, SOURCE, VERSION, prepare, previous,
                       rows, validate)
from .score_subject import accuracy


def compare(records, a, b):
    data = paired([(r["correct_"+a], r["correct_"+b]) for r in records], b)
    data[a] = data.pop("A")
    for label, outcome in (("wins", True), ("losses", False)):
        data[label+"_ids"] = [r["id"] for r in records if r["correct_"+b] == outcome
                              and r["correct_"+a] != outcome]
    data["changed_answers"] = sum(r[a] != r[b] for r in records)
    return data


def summarize(group):
    return dict(n=len(group), **{a: dict(correct=sum(r["correct_"+a] for r in group),
                                        old_hit=sum(r["old_"+a] for r in group)) for a in ARMS})


def score(data, full, source=SOURCE):
    archive = HERE / E_VERSION / "full" / source
    folder = ROOT / source / VERSION
    dest = HERE / VERSION / (source if source == DOC else "") / ("full" if full else "smoke")
    dest.mkdir(parents=True, exist_ok=True)
    inputs, new, controls = {}, {}, {}
    replies = {a: [] for a in ARMS}
    for q, arm, payload, info in prepare(data, full, source):
        k = info["key"]
        if arm == "E":
            controls[k] = previous(k, source)
        if k in controls:
            result = controls[k]
        else:
            if json.loads((folder / "requests" / (k+".json")).read_text()) != payload:
                raise ValueError("Changed request")
            result = cached(None, folder / "reader_cache", payload)
            new[k] = result
        replies[arm].append(validate(result, k))
        inputs.setdefault(q, {})[arm] = dict(info, finish=result["finish"],
                                             prompt_tokens=result["usage"]["prompt_tokens"])
    conflict = {}
    if source == SOURCE:
        with (archive / "conflicts.csv").open() as fp:
            conflict = {r["id"]: literal_eval(r["old_last_values"]) for r in csv.DictReader(fp)
                        if r["arm"] == "E"}
    pred = {p["qa_pair_id"]: p for p in rows(archive / "predictions.jsonl")}
    evidence = {r["id"]: r for r in rows(archive / "evidence.jsonl")}
    results = []
    for i, q in enumerate(inputs):
        e, audit = pred[q], evidence[q]
        old = conflict.get(q, [])
        if (audit["status"] == "match") != (q in conflict):
            raise ValueError("Mismatched diagnostic set")
        if source == DOC:
            record = dict(id=q, status=audit["status"], gold=e["gold"],
                          complete=audit["E"]["complete"] if audit["status"] == "reviewed" else None,
                          gained_by_E=e["correct_E"] and not e["correct_D"])
        else:
            record = dict(id=q, status=audit["status"], complete=q in conflict and audit["E"]["complete"],
                          old_last_values=old, gold=e["gold"])
        for arm in ARMS:
            answer = replies[arm][i]["text"]
            record[arm] = answer
            record["correct_"+arm] = accuracy(source, answer, e["gold"])
            if source == SOURCE:
                record["old_"+arm] = any(accuracy(source, answer, [v]) for v in old)
        if e["E"] != record["E"] or record["correct_E"] != e["correct_E"]:
            raise ValueError("E baseline mismatch")
        results.append(record)
    if source == DOC:
        groups = dict(all=results, reviewed=[r for r in results if r["status"] == "reviewed"],
                      complete=[r for r in results if r["complete"]],
                      gained_by_E=[r for r in results if r["gained_by_E"]])
        if full and [len(g) for g in groups.values()] != [100, 14, 6, 4]:
            raise ValueError("Unexpected MH-Doc subgroup sizes")
        stats = {k: dict(n=len(g), **{a: sum(r["correct_"+a] for r in g) for a in ARMS})
                 for k, g in groups.items()}
    else:
        matched = [r for r in results if r["status"] == "match"]
        complete = [r for r in matched if r["complete"]]
        last = [r for r in complete if r["old_last_values"]]
        errors = [r for r in last if not r["correct_E"] and r["old_E"]]
        groups = dict(all=results, match=matched, complete=complete, last_conflict=last, old_errors=errors,
                      different=[r for r in results if r["status"] == "different"],
                      missing_edge=[r for r in results if r["status"] == "missing_edge"])
        if full and [len(g) for g in groups.values()] != [100, 64, 17, 12, 6, 25, 11]:
            raise ValueError("Unexpected E subgroup sizes")
        stats = {k: summarize(g) for k, g in groups.items()}
    metrics = dict(source=source, groups=stats,
                   pairs={a+"_to_"+b: compare(results, a, b) for a, b in
                          [("E", "F2"), ("E", "F12"), ("E", "F1"), ("F1", "F12"), ("F2", "F12")]})
    metrics["same_order"] = sum(x["E"]["blocks"] == x["F1"]["blocks"] for x in inputs.values())
    metrics["arms"] = {}
    for a in ARMS:
        tokens = [r[a]["memory_tokens"] for r in inputs.values()]
        metrics["arms"][a] = dict(memory_mean=mean(tokens), memory_max=max(tokens),
                                  truncated=[q for q, x in inputs.items() if x[a]["finish"] == "length"],
                                  usage=aggregate(replies[a]))
    rates = json.loads((HERE / "cost_report.json").read_text())["per_million_usd"]
    metrics["extra_usage"] = aggregate(list(new.values()))
    metrics["extra_reference_usd"] = price(metrics["extra_usage"], rates)
    save(dest / "metrics.json", metrics)
    with (dest / "paired_results.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    with (dest / "requests.jsonl").open("w") as fp:
        for q, trace in inputs.items():
            print(json.dumps(dict(id=q, **trace)), file=fp)
    print(metrics["groups"])
    print(metrics["extra_usage"], metrics["extra_reference_usd"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", choices=[SOURCE, DOC], default=SOURCE)
    parser.add_argument("--full", action="store_true")
    score(**vars(parser.parse_args()))
