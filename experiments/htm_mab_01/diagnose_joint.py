"""Post-hoc E audit. Labels are read only after selection and scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .diagnose_subject import coverage, evidence, paired, price
from .run_joint import D_VERSION, HERE, SOURCES, VERSION, eligible, rows, save
from .score_joint import comparison


def compare(sample, left, right):
    outcomes = paired([(r[left]["complete"], r[right]["complete"]) for r in sample], right)
    if left != "A":
        outcomes[left] = outcomes.pop("A")
    gained, lost = [], []
    for r in sample:
        for i, (a, b) in enumerate(zip(r[left]["hits"], r[right]["hits"], strict=True)):
            if a != b:
                (gained if b else lost).append([r["id"], i])
    return dict(complete=outcomes, gained=gained, lost=lost)


def summarize(sample):
    summary = dict(n=len(sample))
    for arm in ["A", "D", "G", "E"]:
        summary[arm] = dict(complete=sum(r[arm]["complete"] for r in sample),
                            mean_recall=sum(r[arm]["recall"] for r in sample)/len(sample),
                            with_stale=sum(bool(r[arm]["stale"]) for r in sample))
    for arm in ("A", "D", "E"):
        complete = [r for r in sample if r[arm]["complete"]]
        summary[arm]["correct_with_complete"] = sum(r[arm]["correct"] for r in complete)
        summary[arm]["correct_total"] = sum(r[arm]["correct"] for r in sample)
    for a, b in [("A", "E"), ("D", "E"), ("D", "G"), ("G", "E")]:
        summary[a+"_to_"+b] = compare(sample, a, b)
    return summary


def report(data, source):
    directory = HERE / VERSION / "full" / source
    previous = HERE / D_VERSION / "full" / source
    audit, lookup, mapping = evidence(data, source)
    review, stats = [], Counter()
    metrics = json.loads((directory / "metrics.json").read_text())
    streams = [rows(path / name) for path, name in [
        (directory, "retrieval_traces.jsonl"), (directory, "predictions.jsonl"),
        (previous, "retrieval_traces.jsonl"), (previous, "evidence.jsonl")]]
    strata, qa = {}, []
    for t, p, d, old in zip(*streams, strict=True):
        key = t["qa_pair_id"]
        if (key != p["qa_pair_id"] or key != old["id"] or any(t[k] != v for k, v in d.items())):
            raise ValueError("Frozen D changed")
        status, groups, stale = lookup.get(key, ("unreviewed", [], []))
        row = dict(id=key, review=key in audit, groups=groups, status=status, stale=stale)
        qa.append((p["correct_D"], p["correct_E"]))
        counts = strata.setdefault(status, Counter())
        counts.update(n=1, A=p["correct_A"], D=p["correct_D"], E=p["correct_E"])
        paths = eligible(t["D"])
        targets = {path["target"] for path in paths}
        new = set(t["E"]["selected"]) - set(t["D"]["selected"])
        if not new <= targets:
            raise ValueError("Unconnected block admitted")
        stats.update(with_competition=len(paths) > 2, paths=len(paths), new_blocks=len(new),
                     same_G_request=t["E"]["selected"] == t["G"]["selected"],
                     direct_win_same_G=t["E"]["selected"] == t["G"]["selected"] and p["correct_E"] and not p["correct_D"],
                     direct_loss_same_G=t["E"]["selected"] == t["G"]["selected"] and p["correct_D"] and not p["correct_E"],
                     changed_with_competition=bool(new) and len(paths) > 2,
                     wins_with_competition=len(paths) > 2 and p["correct_E"] and not p["correct_D"],
                     losses_with_competition=len(paths) > 2 and p["correct_D"] and not p["correct_E"],
                     budget_fallback=t["E"]["fallback"], length_stops=p["finish"] == "length")
        if groups:
            for arm in ("A", "D", "G", "E"):
                row[arm] = coverage(groups, stale, mapping, t[arm]["selected"])
            if row["D"] != old["D"]["top5"] or row["A"] != old["A"]["top5"]:
                raise ValueError("Changed evidence labels")
            for arm in ("A", "D", "E"):
                row[arm]["correct"] = p["correct_"+arm]
            recovered = old["recoverable"]["kept40"]
            row["D_new_clues"] = recovered
            row["eligible_clues"] = [i for i in recovered if targets.intersection(old["required_blocks"][i])]
            for arm in ("D", "G", "E"):
                row[arm]["kept_new"] = [i for i in recovered if row[arm]["hits"][i]]
        review.append(row)
    if len(review) != 100 or metrics["D_to_E"] != comparison(qa, "D"):
        raise ValueError("Unverified results")
    samples = dict(reviewed=[r for r in review if r["groups"] and r["review"]])
    if source.startswith("fact"):
        samples["replay_match"] = [r for r in review if r["status"] == "match"]
    results = {}
    for name, sample in samples.items():
        results[name] = summarize(sample)
        results[name].update(new_in_D_40=sum(len(r["D_new_clues"]) for r in sample),
                             eligible_new=sum(len(r["eligible_clues"]) for r in sample),
                             new_kept={arm: sum(len(r[arm]["kept_new"]) for r in sample)
                                       for arm in ("D", "G", "E")})
    rates = json.loads((HERE / "cost_report.json").read_text())["per_million_usd"]
    timing = json.loads((previous / "cost_report.json").read_text())
    report = dict(counts=stats, official_by_status=strata, samples=results,
                  p95_ratio_vs_A=metrics["estimated_total_ms"]["p95"]/timing["A"]["retrieval_ms"]["p95"],
                  p95_ratio_vs_D=metrics["estimated_total_ms"]["p95"]/timing["D"]["retrieval_ms"]["p95"],
                  reader_usd=price(metrics["reader_usage"], rates))
    save(directory/"comparison.json", report)
    (directory/"evidence.jsonl").write_text("".join(json.dumps(r)+"\n" for r in review))
    print(source, stats, strata)
    for name, sample in results.items():
        print(name, {arm: sample[arm]["complete"] for arm in ["A","D","G","E"]}, sample["new_kept"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    for name in SOURCES:
        report(args.data, name)
