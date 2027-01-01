"""Offline paired evaluation. Nothing from this module is used to retrieve answers."""

import argparse
import csv
from math import comb
from statistics import mean

from ..common import HERE, TASKS, load, rows, save
from ..retrieval.ranking import choose, fuse

RESULTS = HERE / "results"


def official(source, text, gold):
    if text is None:
        return None
    from utils.eval_other_utils import post_process

    scores, _ = post_process({"output": text}, gold, {"sub_dataset": source})
    return bool(scores["substring_exact_match"])


def evidence(batch, select, field):
    rates = []
    for t in batch:
        if t["required"]:
            blocks = set(t[select(t)][field])
            rates.append(mean(bool(blocks.intersection(g)) for g in t["required"]))
    return {"n": len(rates), "recall": mean(rates) if rates else None, "complete": rates.count(1)}


def summarize(batch, select):
    valid = [
        t for t in batch if t["flat"]["correct"] is not None and t["entity"]["correct"] is not None
    ]
    correct = sum(t[select(t)]["correct"] for t in valid)
    wins = sum(t[select(t)]["correct"] and not t["flat"]["correct"] for t in valid)
    losses = sum(t["flat"]["correct"] and not t[select(t)]["correct"] for t in valid)
    n = wins + losses
    p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {
        "n": len(valid),
        "correct": correct,
        "wins": wins,
        "losses": losses,
        "mcnemar_p": p,
        "top40": evidence(batch, select, "candidates"),
        "top5": evidence(batch, select, "selected"),
    }


def verify(use_official=False):
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    records = list(rows(RESULTS / "paired.jsonl"))
    assert len(records) == len({t["id"] for t in records}) == 400
    with (RESULTS / "answers.csv").open(encoding="utf-8") as f:
        table = {r["id"]: r for r in csv.DictReader(f)}
    assert len(table) == 400
    for t in records:
        line = table[t["id"]]
        a, b = t["flat"], t["entity"]
        assert line["legacy_correct"] == str(t["legacy_correct"])
        assert a["candidates"] == fuse(t["lexical"], t["dense"])
        assert b["candidates"] == fuse(t["lexical"], t["dense"], t["expanded"])
        assert set(t["seeds"]) <= set(t["lexical"][:20]) and len(set(t["seeds"])) == 3
        assert not set(t["expanded"]).intersection(t["lexical"][:20])
        order, ranked = choose(b["head"], t["paths"])
        assert (
            ranked == t["paths"]
            and sorted(order) == b["selected"]
            and sorted(a["head"]) == a["selected"]
        )
        for p in ranked:
            assert p["seed_block"] in t["seeds"] and p["seed_block"] in b["head"][:3]
            assert p["target_block"] in b["candidates"] and p["target_block"] not in b["head"][:3]
        for arm in ("flat", "entity"):
            x = t[arm]
            assert len(set(x["candidates"])) == 40 and len(set(x["selected"])) == 5
            assert set(x["selected"] + x["head"]) <= set(x["candidates"]) and x["tokens"] <= 4000
            assert (
                (x["correct"] is None) == (x["finish"] == "content_filter") == (x["output"] is None)
            )
            assert line[arm + "_output"] == (x["output"] or "")
            assert line[arm + "_correct"] == ("" if x["correct"] is None else str(x["correct"]))
            if use_official:
                assert x["correct"] == official(t["source"], x["output"], t["gold"])
    report = {}
    for src, title in [*TASKS.items(), (None, "Overall")]:
        batch = [t for t in records if not src or t["source"] == src]
        assert len(batch) == (100 if src else 400)
        report[title] = {
            arm: summarize(batch, lambda t, arm=arm: arm) for arm in ("flat", "entity")
        }
        report[title]["legacy_correct"] = sum(
            t["legacy_correct"] for t in batch if t["entity"]["correct"] is not None
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = verify(args.official)
    file = RESULTS / "metrics.json"
    if args.write:
        save(file, report)
    assert report == load(file)
    for task, v in report.items():
        print(task, v)
