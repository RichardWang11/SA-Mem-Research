"""Compare entity-bridge policies after scoring. Standard library only."""

import argparse
import csv

from ..common import HISTORY, TASKS, load, rows, save
from .random_control import compare
from .verify import RESULTS, summarize

BUDGET = 184


def policies(scores):
    positive = [k for k, score in scores.items() if score > 0]
    order = sorted(positive, key=lambda k: (-scores[k], k))
    rank = {k: i for i, k in enumerate(order, 1)}
    thresholds = {}
    for h in sorted(set(HISTORY.values())):
        train = sorted(
            (s for k, s in scores.items() if HISTORY[k.rsplit("_no", 1)[0]] != h), reverse=True
        )
        n = round(len(train) * BUDGET / 400)
        thresholds[h] = (train[n - 1] + train[n]) / 2
    held = {k for k, s in scores.items() if s > thresholds[HISTORY[k.rsplit("_no", 1)[0]]]}
    return (
        rank,
        thresholds,
        {
            "flat": set(),
            "entity": set(scores),
            "positive": set(positive),
            "budget": set(order[:BUDGET]),
            "held_out": held,
        },
    )


def summary(data, ids):
    def select(t):
        return "entity" if t["id"] in ids else "flat"

    result = summarize(data, select)
    opened = [t for t in data if t["id"] in ids]
    gain = sum(t["entity"]["correct"] - t["flat"]["correct"] for t in data)
    helpful = sum(t["entity"]["correct"] and not t["flat"]["correct"] for t in data)
    harmful = helpful - gain
    result.update(
        calls=len(opened),
        avoided=harmful - result["losses"],
        opportunities=helpful + harmful,
        correct_actions=result["wins"] + harmful - result["losses"],
        retained=(result["wins"] - result["losses"]) / gain if gain else None,
        extra_blocks=sum(
            len(
                (set(t["entity"]["candidates"]) | set(t["lexical"][:20]))
                - set(t["flat"]["candidates"])
            )
            for t in opened
        ),
        path_pairs=sum(len(t["paths"]) for t in opened),
    )
    return result


def evaluate():
    records = list(rows(RESULTS / "paired.jsonl"))
    details = {r["id"]: r for r in rows(RESULTS / "bridge_scores.jsonl")}
    assert len(records) == len(details) == 400
    scores = {r["id"]: r["score"] for r in details.values()}
    for t in records:
        k = t["id"]
        opts = details[k]["options"]
        assert scores[k] == max([0.0] + [v["score"] for v in opts])
        assert all(v["block"] in t["flat"]["selected"] for v in opts)
    rank, thresholds, actions = policies(scores)
    report = {"thresholds": thresholds, "policies": {}}
    valid = [t for t in records if t["entity"]["correct"] is not None]
    for mode, ids in actions.items():
        overall = summary(valid, ids)
        overall["all_calls"] = len(ids)
        tasks = {}
        groups = []
        for src, task in TASKS.items():
            batch = [t for t in valid if t["source"] == src]
            result = summary(batch, ids)
            tasks[task] = result
            groups.append(
                (
                    {
                        "n": len(batch),
                        "benefit": result["opportunities"] - result["losses"] - result["avoided"],
                        "harm": result["losses"] + result["avoided"],
                    },
                    {"win": result["wins"], "loss": result["losses"], "calls": result["calls"]},
                )
            )
        if mode in ("budget", "held_out"):
            overall["random"] = compare(groups)
        report["policies"][mode] = {"overall": overall, "tasks": tasks}
    table = []
    for t in records:
        k = t["id"]
        opt = next(iter(details[k]["options"]), {})
        item = {
            "task": TASKS[t["source"]],
            "id": k,
            "score": scores[k],
            "rank": rank.get(k),
            "anchor": opt.get("event"),
            "bridge": opt.get("name"),
            "role": opt.get("role"),
            "flat_correct": t["flat"]["correct"],
            "entity_correct": t["entity"]["correct"],
        }
        for name in ("positive", "budget", "held_out"):
            active = k in actions[name]
            item[name] = "expand" if active else "direct"
            item[name + "_correct"] = t["entity" if active else "flat"]["correct"]
        table.append(item)
    return report, table


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report, table = evaluate()
    metrics = RESULTS / "conditional.json"
    actions = RESULTS / "actions.csv"
    if args.write:
        save(metrics, report)
        with actions.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    assert report == load(metrics)
    with actions.open(encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == [
            {k: "" if v is None else str(v) for k, v in row.items()} for row in table
        ]
    for mode, stats in report["policies"].items():
        print(mode, stats["overall"])
