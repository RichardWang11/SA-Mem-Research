"""Recompute the published comparisons without loading histories or calling the reader."""

import argparse
import ast
import csv
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TASKS = {
    "ruler_qa2_421K": True,
    "factconsolidation_mh_262k": True,
    "ruler_qa1_197K": False,
    "factconsolidation_sh_262k": False,
}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def evidence(folder, source, multi):
    """Yield question ID and hit lists in A40, E40, A5, E5 order."""
    eligible = {"reviewed", "match"}
    if not multi:
        for row in json.loads((folder / "audit.json").read_text())["rows"]:
            if row["status"] in eligible:
                yield row["id"], [[row[arm][k]] for k in ("top40", "top5") for arm in "AE"]
        return

    def load(version):
        path = HERE / version / "full" / source / "evidence.jsonl"
        with path.open() as f:
            return {r["id"]: r for r in map(json.loads, f) if r["status"] in eligible}

    # E reranks D's candidates. F12 changes presentation only.
    candidates, final = load("bridge_d_v1"), load("joint_e_v1")
    check(candidates.keys() == final.keys(), source)
    for key, row in final.items():
        prior = candidates[key]
        check(prior["groups"] == row["groups"], key)
        records = [prior["A"]["top40"], prior["D"]["top40"], row["A"], row["E"]]
        for r in records:
            hits = r["hits"]
            check(len(hits) == len(row["groups"]) > 0 and all(type(h) is bool for h in hits), key)
            check(all(hits) == r["complete"] and isclose(mean(hits), r["recall"]), key)
        yield key, [r["hits"] for r in records]


def verify(source, multi, official):
    version = "control_f12_v1" if multi else "single_hop_v1"
    folder = HERE / version / "full" / source
    metrics = json.loads((folder / "metrics.json").read_text())
    a, e = ("A_F12", "E_F12") if multi else ("A", "E")
    pair = metrics["pairs"][a + "_to_" + e] if multi else metrics["paired"]
    with (folder / "paired_results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    check(ids == [f"{source}_no{i}" for i in range(100)], source)
    wins, losses = [], []
    counts = {a: 0, e: 0}
    for row in rows:
        for arm in counts:
            flag = row["correct_" + arm]
            check(flag in ("True", "False"), row["id"])
            if official:
                from utils.eval_other_utils import post_process

                scores, _ = post_process({"output": row[arm]}, ast.literal_eval(row["gold"]),
                                         {"sub_dataset": source})
                check(bool(scores["substring_exact_match"]) == (flag == "True"), row["id"])
            counts[arm] += flag == "True"
        if row["correct_" + a] != row["correct_" + e]:
            (wins if row["correct_" + e] == "True" else losses).append(row["id"])
    n = len(wins) + len(losses)
    p = min(1, 2 * sum(comb(n, i) for i in range(min(len(wins), len(losses)) + 1)) / 2**n)
    counts.update(n=len(rows), wins_ids=wins, losses_ids=losses, wins=len(wins),
                  losses=len(losses), ties=len(rows)-n, delta_pp=counts[e]-counts[a])
    for field, value in counts.items():
        check(pair[field] == value, f"{source} {field}")
    check(isclose(p, pair["mcnemar_p"]), source)
    print(f"{source}: {counts[a]} -> {counts[e]} / 100, W/L {len(wins)}/{len(losses)}, p={p:.5g}")
    sample = list(evidence(folder, source, multi))
    keys = {key for key, _ in sample}
    check(len(keys) == len(sample) > 0 and keys.issubset(ids), source)
    for label, column in zip(("A40", "E40", "A5", "E5"), zip(*(hits for _, hits in sample))):
        recall = mean(map(mean, column))
        print(f"  {label}: recall {recall:.2%}, complete {sum(map(all, column))}/{len(sample)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", action="store_true", help="Rescore answers using MemoryAgentBench")
    args = parser.parse_args()
    for task, multi_hop in TASKS.items():
        verify(task, multi_hop, args.official)
