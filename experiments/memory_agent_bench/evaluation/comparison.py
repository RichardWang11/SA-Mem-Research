"""Recompute matched retrieval and routing comparisons from published traces."""

import argparse
import csv
import io

from ..common import TASKS, load, rows
from .conditional import policies
from .verify import RESULTS, evidence

METHODS = ("flat", "legacy", "entity", "budget", "held_out")
ROUTERS = ("question_only", "with_passages", "with_counts")


def collect():
    paired = list(rows(RESULTS / "paired.jsonl"))
    old = {r["id"]: r for r in rows(RESULTS / "legacy_retrieval.jsonl")}
    scores = {r["id"]: r["score"] for r in rows(RESULTS / "bridge_scores.jsonl")}
    with (RESULTS / "routing_audit.csv").open(encoding="utf-8") as f:
        audit = {r["id"]: r for r in csv.DictReader(f)}
    assert len(paired) == len(old) == len(scores) == len(audit) == 400
    assert {r["id"] for r in paired} == old.keys() == scores.keys() == audit.keys()
    _, _, opened = policies(scores)
    for r in paired:
        k = r["id"]
        v = old[k]
        assert len(set(v["candidates"])) == 40 and len(set(v["selected"])) == 5
        assert set(v["selected"]) <= set(v["candidates"])
        r["legacy"] = dict(v, correct=r["legacy_correct"])
        r["entity"]["pairs"] = len(r["paths"])
        for method in ("budget", "held_out"):
            r[method] = r["entity" if k in opened[method] else "flat"]
        r["audit"] = audit[k]
        r["active"] = {method for method, ids in opened.items() if k in ids}
        assert all(
            audit[k][name] in ("direct", "expand", "missing") for name in ("tool_action", *ROUTERS)
        )
    return paired


def versions(paired):
    """Count graph attempts before excluding missing answers. Work and evidence use paired rows."""
    reference = load(RESULTS / "conditional.json")["policies"]
    for src, title in [*TASKS.items(), (None, "Overall")]:
        batch = [r for r in paired if not src or r["source"] == src]
        valid = [r for r in batch if r["entity"]["correct"] is not None]
        base = sum(r["flat"]["correct"] for r in valid)
        full = sum(r["entity"]["correct"] for r in valid)
        for method in METHODS:
            attempts = [r for r in batch if method == "legacy" or method in r["active"]]
            right = sum(r[method]["correct"] for r in valid)
            result = {
                "task": title,
                "method": method,
                "paired": len(valid),
                "correct": right,
                "acc": right / len(valid),
            }
            for cutoff, field in ((5, "selected"), (40, "candidates")):
                ev = evidence(valid, lambda _, mode=method: mode, field)
                result["evidence_n"] = ev["n"]
                result[f"recall{cutoff}"] = float(ev["recall"])
                result[f"complete{cutoff}"] = ev["complete"]
                result[f"coverage{cutoff}"] = ev["complete"] / ev["n"]
                if method != "legacy":
                    known = reference[method]
                    ref = known["tasks"][title] if src else known["overall"]
                    assert ref[f"top{cutoff}"] == ev and ref["correct"] == right
            used = [r for r in attempts if r["entity"]["correct"] is not None]
            extra = sum(
                len(
                    (set(r[method]["candidates"]) | set(r["lexical"][:20]))
                    - set(r["flat"]["candidates"])
                )
                for r in used
            )
            pairs = sum(r[method]["pairs"] for r in used)
            if method != "legacy":
                assert (len(used), extra, pairs) == (
                    ref["calls"],
                    ref["extra_blocks"],
                    ref["path_pairs"],
                )
            result.update(
                questions=len(batch),
                calls=len(attempts),
                paired_calls=len(used),
                extra_blocks=extra,
                pairs=pairs,
                net=right - base,
                retained=(right - base) / (full - base) if full != base else None,
            )
            yield result


def routing(paired):
    """Keep the original gate actions fixed when intersecting the sets of valid decisions."""
    valid = [
        r
        for r in paired
        if r["entity"]["correct"] is not None and r["audit"]["tool_action"] != "missing"
    ]
    common = [r for r in valid if all(r["audit"][s] != "missing" for s in ROUTERS)]
    for cohort, batch in [("tool", valid), ("common", common)]:
        for method in (
            "flat",
            "entity",
            "tool_action",
            "agent",
            *(ROUTERS if cohort == "common" else ()),
            "budget",
            "held_out",
        ):
            calls = right = wins = losses = 0
            for r in batch:
                if method in METHODS:
                    call = method in r["active"]
                else:
                    call = r["audit"]["tool_action" if method == "agent" else method] == "expand"
                answer = r["entity" if call else "flat"]["correct"]
                if method == "agent":
                    assert r["audit"]["agent_correct"] in ("True", "False")
                    answer = r["audit"]["agent_correct"] == "True"
                base = r["flat"]["correct"]
                calls += call
                right += answer
                wins += answer and not base
                losses += base and not answer
            yield {
                "cohort": cohort,
                "method": method,
                "n": len(batch),
                "calls": calls,
                "correct": right,
                "acc": right / len(batch),
                "wins": wins,
                "losses": losses,
                "net": wins - losses,
            }


def render(records):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for record in records:
        writer.writerow({k: f"{v:.2%}" if isinstance(v, float) else v for k, v in record.items()})
    return out.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the two summary CSV files")
    args = parser.parse_args()
    data = collect()
    for file, records in [
        ("versions.csv", list(versions(data))),
        ("routing.csv", list(routing(data))),
    ]:
        path = RESULTS / file
        text = render(records)
        if args.write:
            path.write_text(text, encoding="utf-8")
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Summary differs from {file}")
        print(text)
