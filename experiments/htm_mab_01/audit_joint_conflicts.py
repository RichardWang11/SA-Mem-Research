"""Post-hoc FactCon audit. No retrieval, API access or changes to QA scores."""
import argparse
from collections import Counter
from itertools import combinations
import csv
import json
from pathlib import Path

from utils.audit_factconsolidation import load_mquake, unique

from .adapter import load
from .run_joint import ANCHORS, CONFIG, HERE, VERSION, eligible, history_for, htm, rows, save
from .score_subject import accuracy

SOURCE = "factconsolidation_mh_262k"


def feasible(row, trace, positions, texts):
    """Diagnostic only. No selection or prompts from this function enter QA."""
    old = trace["D"]["selected"]
    anchors = old[:ANCHORS]
    pool = set(old[ANCHORS:]) | {p["target"] for p in eligible(trace["D"])}
    required = {positions[g[0]] for g in row["groups"]}
    if any(len(g) != 1 for g in row["groups"]):
        raise ValueError("Expected one source per FactCon hop")
    stale = {positions[x] for x in row["stale"]}
    conflicts = sorted(stale.intersection(trace["E"]["selected"]))
    result = dict(id=row["id"], required=sorted(required), anchors=anchors,
                  conflicting_blocks=conflicts, fixed_conflict=bool(stale.intersection(anchors)),
                  inseparable=bool(stale & required), complete_possible=False, clean_possible=False)
    for pair in combinations(sorted(pool), CONFIG["reader_k"] - ANCHORS):
        ordered = list(dict.fromkeys([i for i in old if i in anchors or i in pair] + list(pair)))
        if not required.issubset(ordered):
            continue
        if len(htm.replay.ENCODING.encode_ordinary("\n\n".join(texts[i] for i in ordered))) > CONFIG["memory_budget"]:
            continue
        result["complete_possible"] = True
        if not stale.intersection(ordered):
            result["clean_possible"] = True
            break
    if row["E"]["complete"] and not result["complete_possible"]:
        raise ValueError("Feasibility check excludes the actual selection")
    return result


def examine(data):
    folder = HERE / VERSION / "full" / SOURCE
    _, facts = load_mquake(data / "mquake/datasets")
    text = load(data, SOURCE, ["context"])["context"]
    by_id = {}
    for line in text.splitlines()[1:]:
        n, sentence = line.split(". ", 1)
        by_id[int(n)] = unique(facts, sentence)
    history, _ = history_for(data, SOURCE)
    texts = {b["block_id"]: raw for b, _, raw, _, _ in history}
    positions = {ref["source_id"]: b["block_id"] for b, _, _, refs, _ in history for ref in refs}
    cases, limits = [], []
    counts = {arm: Counter() for arm in ["D", "E"]}
    for r, pred, trace in zip(rows(folder / "evidence.jsonl"), rows(folder / "predictions.jsonl"),
                              rows(folder / "retrieval_traces.jsonl"), strict=True):
        if r["id"] != pred["qa_pair_id"] or trace["qa_pair_id"] != r["id"]:
            raise ValueError("Question mismatch")
        if r["status"] != "match":
            continue
        limit = feasible(r, trace, positions, texts)
        limit.update(complete=r["E"]["complete"], correct=r["E"]["correct"])
        limits.append(limit)
        for arm, c in counts.items():
            trace = r[arm]
            latest = [g[0] for g, hit in zip(r["groups"], trace["hits"], strict=True) if hit]
            pairs = [(n, o) for n in latest for o in trace["stale"]
                     if by_id[o][:2] == by_id[n][:2] and o < n and by_id[o][2] != by_id[n][2]]
            last = r["groups"][-1][0]
            old_values = [by_id[o][2] for n, o in pairs if n == last]
            hit_old = any(accuracy(SOURCE, pred[arm], [val]) for val in old_values)
            c.update(n=1, any_conflict=bool(pairs), complete=trace["complete"],
                     complete_with_conflict=trace["complete"] and bool(pairs),
                     complete_with_last_conflict=trace["complete"] and bool(old_values),
                     complete_incorrect=trace["complete"] and not trace["correct"],
                     complete_incorrect_matches_old_last=trace["complete"] and not trace["correct"] and hit_old)
            cases.append(dict(id=r["id"], arm=arm, complete=trace["complete"], correct=trace["correct"],
                              same_relation_pairs=pairs, old_last_values=old_values,
                              predicted=pred[arm], contains_old_last=hit_old))
    if len(cases) != 128:
        raise ValueError("Incomplete replay-match sample")
    conflicts = [r for r in limits if r["complete"] and r["conflicting_blocks"]]
    counts["two_slots"] = dict(complete_possible=sum(r["complete_possible"] for r in limits),
                               clean_possible=sum(r["clean_possible"] for r in limits),
                               complete_with_conflict=len(conflicts),
                               fixed_conflict=sum(r["fixed_conflict"] for r in conflicts),
                               same_block=sum(r["inseparable"] for r in conflicts),
                               removable=sum(r["clean_possible"] for r in conflicts))
    save(folder / "conflicts.json", counts)
    save(folder / "slot_feasibility.json", limits)
    with (folder / "conflicts.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=cases[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    examine(parser.parse_args().data)
