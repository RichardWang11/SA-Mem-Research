"""Post-hoc diagnostics on completed A/C or A/D traces. Never imported by retrieval."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from scipy.stats import binomtest

from .adapter import load
from .baseline import aggregate, save
from .diagnose import rows
from .repair_sources import ROOT, REVISION
from .run_subject import CONFIG, HERE, SOURCES, VERSION
from .score_subject import latency, VERSIONS

DEST = HERE / VERSION / "full"


def paired(pairs, variant="C"):
    """Paired binary outcomes. Bound the difference of the two discordant rates."""
    a, c = zip(*pairs, strict=True)
    n = len(a)
    wins = sum(y and not x for x, y in pairs)
    losses = sum(x and not y for x, y in pairs)
    lo_w, hi_w = binomtest(wins, n).proportion_ci(.975)
    lo_l, hi_l = binomtest(losses, n).proportion_ci(.975)
    return dict(n=n, A=sum(a), **{variant: sum(c)}, wins=wins, losses=losses, ties=n-wins-losses,
                delta_pp=100*(wins-losses)/n,
                paired_95_conservative_pp=[float(100*(lo_w-hi_l)), float(100*(hi_w-lo_l))],
                mcnemar_p=binomtest(wins, wins+losses).pvalue if wins+losses else 1.0)


def fact_evidence(data, source, audit):
    from utils.audit_factconsolidation import load_mquake, unique

    _, lookup = load_mquake(data / "mquake/datasets")
    context = load(data, source, ["context"])["context"]
    versions = defaultdict(list)
    by_id = {}
    for line in context.splitlines()[1:]:
        number, sentence = line.split(". ", 1)
        subject, relation, value = unique(lookup, sentence)
        versions[subject, relation].append((int(number), value))
        by_id[int(number)] = (subject, relation)
    answer = {}
    for r in rows(data / "audit.jsonl"):
        key = r["qa_pair_id"]
        if not key.startswith(source + "_no"):
            continue
        if key in audit and r["status"] != audit[key]:
            raise ValueError(f"Changed replay status: {key}")
        groups, stale = [], []
        if r["status"] == "match":
            for fact in r["fact_ids"]:
                variants = versions[by_id[fact]]
                latest, value = max(variants)
                if latest != fact:
                    raise ValueError("Replay used a superseded fact")
                groups.append([fact])
                stale.extend(i for i, v in variants if i < fact and v != value)
        answer[key] = (r["status"], groups, sorted(set(stale)))
    if len(answer) != 100 or sum(v[0] == "match" for v in answer.values()) != 64:
        raise ValueError("Unexpected FactCon replay sample")
    return answer


def evidence(data, source):
    notes = json.loads((DEST / "audit.json").read_text())[source]
    audit = {f"{source}_no{i}": entry for i, entry in notes.items()}
    if set(audit) != set(json.loads((HERE / "full" / source / "audit_ids.json").read_text())):
        raise ValueError("Review IDs changed")
    if source.startswith("fact"):
        evidence_by_id = fact_evidence(data, source, audit)
    else:
        evidence_by_id = {k: ("reviewed" if groups else "unsupported", groups, [])
                          for k, (groups, _) in audit.items()}
    mapping = {}
    for row in rows(ROOT / source / "mab_a/memory-agent/build_inputs.jsonl"):
        block = row["block"]
        for ref in block["sources"]:
            mapping[ref["source_id"]] = block["block_id"]
    return audit, evidence_by_id, mapping


def coverage(groups, stale, mapping, selected):
    pool = set(selected)
    hits = [any(mapping[i] in pool for i in g) for g in groups]
    return dict(hits=hits, recall=mean(hits), complete=all(hits),
                stale=[i for i in stale if mapping[i] in pool])


def compare_coverage(records, stage, variant="C"):
    pairs = [(r["A"][stage], r[variant][stage]) for r in records]
    result = dict(complete=paired([(x["complete"], y["complete"]) for x, y in pairs], variant))
    for i, name in enumerate(("A", variant)):
        result[name] = dict(mean_recall=mean(p[i]["recall"] for p in pairs),
                            questions_with_stale=sum(bool(p[i]["stale"]) for p in pairs))
    for name, pos in [("new", 1), ("lost", 0)]:
        changes = [sum(y and not x for x, y in zip(p[1-pos]["hits"], p[pos]["hits"], strict=True))
                   for p in pairs]
        result[name] = dict(clues=sum(changes), questions=[r["id"] for r, count in
                            zip(records, changes, strict=True) if count])
    return result


def missed_clues(records):
    # Each entry is one clue group initially absent from A's Top-40. The union
    # over 20 seed choices is an upper bound, not another retrieval arm.
    missed = [(r, i) for r in records for i, hit in enumerate(r["A"]["top40"]["hits"]) if not hit]
    result = dict(missing_in_A=len(missed))
    incomplete = [r for r in records if not r["A"]["top40"]["complete"]]
    result["incomplete_in_A"] = len(incomplete)
    for stage in ("possible", "expanded", "kept40", "kept5"):
        hits = [(r["id"], i) for r, i in missed if i in r["recoverable"][stage]]
        all_missing = [r["id"] for r in incomplete
                       if len(r["recoverable"][stage]) == r["A"]["top40"]["hits"].count(False)]
        result[stage] = dict(clues=len(hits), questions=sorted({key for key, _ in hits}),
                             all_missing_hit=all_missing)
    return result


def audit_traces(data, source, traces, targets, variant="C"):
    audit, lookup, mapping = evidence(data, source)
    records = []
    for t, potential in zip(traces, targets, strict=True):
        key = t["qa_pair_id"]
        if key != potential["id"] or not set(t[variant]["graph"]) <= set(potential[variant]):
            raise ValueError("Inconsistent expansion targets")
        status, groups, stale = lookup.get(key, ("unreviewed", [], []))
        item = dict(id=key, review=key in audit, status=status, groups=groups, stale=stale,
                    required_blocks=[[mapping[i] for i in g] for g in groups])
        if groups:
            for arm in ("A", variant):
                item[arm] = {stage: coverage(groups, stale, mapping, t[arm][field])
                             for stage, field in [("top40", "candidates"), ("top5", "selected")]}
            missing = [i for i, hit in enumerate(item["A"]["top40"]["hits"]) if not hit]
            pools = dict(possible=potential[variant], expanded=t[variant]["graph"],
                         kept40=t[variant]["candidates"], kept5=t[variant]["selected"])
            item["recoverable"] = {stage: [i for i in missing if set(item["required_blocks"][i]) & set(pool)]
                                   for stage, pool in pools.items()}
        records.append(item)
    samples = {"reviewed": [r for r in records if r["review"] and r["groups"]]}
    if source.startswith("fact"):
        samples["replay_match"] = [r for r in records if r["status"] == "match"]
    stats = {name: {stage: compare_coverage(sample, stage, variant) for stage in ("top40", "top5")}
             for name, sample in samples.items()}
    for name, sample in samples.items():
        stats[name]["missing_clue_paths"] = missed_clues(sample)
    return stats, records


def receipt(source, key):
    base = ROOT / source
    for path in ("mab_a/memory-agent/cache", REVISION+"/reader_cache", VERSION+"/reader_cache", VERSIONS["D"]+"/reader_cache"):
        file = base / path / (key + ".json")
        if file.exists():
            record = json.loads(file.read_text())
            if record["key"] != key:
                raise ValueError("Inconsistent cached receipt")
            return record
    raise FileNotFoundError(key)


def price(u, rate):
    return ((u["prompt_tokens"]-u["cached_tokens"]) * rate["input"] +
            u["cached_tokens"] * rate["cached_input"] + u["completion_tokens"] * rate["output"]) / 1e6


def efficiency(source, traces, predictions, variant="C"):
    rate = json.loads((HERE / "cost_report.json").read_text())["per_million_usd"]

    original = json.loads((HERE / "full" / source / "metrics.json").read_text())
    build_cost = sum(price(original[k], rate) for k in ("build_usage", "rejected_build_usage"))
    costs = dict(per_million_usd=rate, common_build_usd=build_cost, api_billed_usd=None,
                 build_missing_usage=original["build_usage"]["missing_usage"])
    for arm in ("A", variant):
        replies = [receipt(source, t[arm]["request_key"]) for t in traces]
        for r, p in zip(replies, predictions, strict=True):
            if r["text"] != p[arm] or r["usage"] is None:
                raise ValueError("Reader data mismatch")
        ms = [t[arm]["retrieval_ms"] for t in traces]
        combined = [x + r["seconds"] * 1000 for x, r in zip(ms, replies, strict=True)]
        reader = aggregate(replies)
        costs[arm] = dict(retrieval_ms=latency(ms), estimated_retrieval_plus_reader_ms=latency(combined),
                          mean_memory_tokens=mean(t[arm]["memory_tokens"] for t in traces),
                          reader_usage=reader, reader_reference_usd=price(reader, rate),
                          amortized_usd_per_query=(build_cost+price(reader, rate))/len(traces))
    costs["p95_ratio"] = costs[variant]["retrieval_ms"]["p95"]/costs["A"]["retrieval_ms"]["p95"]
    costs[variant+"_recall_expand_rrf_without_minilm_ms"] = latency(
        [t[variant]["common_ms"] + t[variant]["expand_rrf_ms"] for t in traces])
    costs[variant+"_mean_blocks_scored"] = mean(len(set(t["lexical"][:CONFIG["prefix"]]+t[variant]["candidates"])) for t in traces)
    return costs


def write_changes(folder, traces, predictions, pre_repair_hits, variant="C"):
    """Separate newly retrieved blocks reaching the Reader from indirect replacements."""
    fields = ["id", "added_to_top5", "new_candidates_kept", "removed_from_top5",
              "removed_at_fusion", "pre_repair_hit", "answer_changed", "correct_A", "correct_"+variant]
    direct = []
    with (folder / "reader_changes.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(fields)
        for t, r in zip(traces, predictions, strict=True):
            if t["A"]["request_key"] == t[variant]["request_key"]:
                continue
            a, c = set(t["A"]["selected"]), set(t[variant]["selected"])
            added = sorted((c - a) & set(t["added"]))
            if added:
                direct.append(t["qa_pair_id"])
            removed = sorted((a - c) & set(t["displaced"]))
            writer.writerow([t["qa_pair_id"], sorted(c - a), added, sorted(a - c), removed,
                             t["qa_pair_id"] in pre_repair_hits, r["A"] != r[variant],
                             int(r["correct_A"]), int(r["correct_"+variant])])
    return direct


def report(data, source, variant="C"):
    folder = HERE / VERSIONS[variant] / "full" / source
    traces = list(rows(folder / "retrieval_traces.jsonl"))
    predictions = list(rows(folder / "predictions.jsonl"))
    metrics = json.loads((folder / "metrics.json").read_text())
    if len(traces) != 100 or len({t["qa_pair_id"] for t in traces}) != 100:
        raise ValueError("Expected 100 distinct questions")
    outcomes = paired([(r["correct_A"], r["correct_"+variant]) for r in predictions], variant)
    if (outcomes["A"], outcomes[variant], outcomes["wins"], outcomes["losses"]) != (
            metrics["correct_A"], metrics["correct_"+variant], metrics["wins"], metrics["losses"]):
        raise ValueError("Scoring mismatch")
    costs = efficiency(source, traces, predictions, variant)
    changed = []
    for t, r in zip(traces, predictions, strict=True):
        if t["qa_pair_id"] != r["qa_pair_id"]:
            raise ValueError("Question order changed")
        if t["A"]["request_key"] != t[variant]["request_key"]:
            changed.append(r["qa_pair_id"])
        elif r["A"] != r[variant]:
            raise ValueError("Reused response changed")
    costs["extra_requests"] = len(changed) - len(metrics["pre_repair_hits"]) - len(metrics.get("subject_c_hits", []))
    costs["extra_usage"] = metrics["incremental_reader_usage"]
    costs["extra_reference_usd"] = price(costs["extra_usage"], costs["per_million_usd"])
    if costs["extra_usage"]["responses"] != costs["extra_requests"]:
        raise ValueError("Reader request count mismatch")
    targets = json.loads((folder / "precheck.json").read_text())
    evidence_stats, cases = audit_traces(data, source, traces, targets, variant)
    direct = write_changes(folder, traces, predictions, metrics["pre_repair_hits"], variant)
    summary = dict(accuracy=outcomes, changed_requests=changed, new_candidate_in_top5=direct,
                   changed_answers=[r["qa_pair_id"] for r in predictions if r["A"] != r[variant]],
                   added_blocks=sum(len(t["added"]) for t in traces),
                   added_kept=sum(len(set(t["added"]) & set(t[variant]["selected"])) for t in traces),
                   changed_top5_sets=sum(set(t["A"]["selected"]) != set(t[variant]["selected"]) for t in traces),
                   evidence=evidence_stats)
    save(folder / "comparison.json", summary)
    save(folder / "cost_report.json", costs)
    (folder / "evidence.jsonl").write_text("".join(json.dumps(r)+"\n" for r in cases))
    print(source, outcomes, "changed requests", changed, "extra USD", costs["extra_reference_usd"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--arm", choices=VERSIONS, default="C")
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    for name in [args.source] if args.source else SOURCES:
        report(args.data, name, args.arm)
