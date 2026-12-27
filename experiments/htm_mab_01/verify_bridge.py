"""Cross-check D event paths and compare the fixed A/C/D evidence samples."""
import argparse
from collections import Counter
import json

from .bridge_graph import VERSION
from .diagnose_subject import paired
from .run_subject import CONFIG, HERE, ROOT, SOURCES, VERSION as C_VERSION, digest, rows, save


def verify(source):
    folder = HERE / VERSION / "full" / source
    control = HERE / C_VERSION / "full" / source
    stored = json.loads((ROOT / source / VERSION / "graph.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    if digest(stored) != metrics["graph"]["graph_sha256"]:
        raise ValueError("Graph changed")
    labels = stored["entities"]
    events = stored["event_ids"]
    edges = {key: {events[j] for j, _ in links}
             for key, links in zip(events, stored["edges"], strict=True)}
    positions = {str(ref["source_id"]): r["block"]["block_id"]
                 for r in rows(ROOT / source / "mab_a/memory-agent/build_inputs.jsonl")
                 for ref in r["block"]["sources"]}
    for i, targets in edges.items():
        subject, objects, ref = labels[i]
        if len(targets) > 5 or any(labels[j][0] not in objects or labels[j][0] == subject or
                                   positions[ref] == positions[labels[j][2]] for j in targets):
            raise ValueError(f"Invalid edge at {i}")
    samples, checks = [], Counter()
    changes, recovered = [], []
    strata = {}
    paired_files = [rows(d / (name+".jsonl")) for d in [control, folder]
                    for name in ["retrieval_traces", "predictions", "evidence"]]
    for c, cp, ce, d, dp, de in zip(*paired_files, strict=True):
        key = d["qa_pair_id"]
        if (any(r["qa_pair_id"] != key for r in (c, cp, dp)) or ce["id"] != key or de["id"] != key
                or ce["groups"] != de["groups"] or ce.get("A") != de.get("A")
                or c["A"] != d["A"] or cp["A"] != dp["A"] or cp["gold"] != dp["gold"]
                or c["C"]["seeds"] != d["D"]["seeds"] or c["lexical"] != d["lexical"]
                or c["dense"] != d["dense"]):
            raise ValueError(f"Inconsistent controls at {key}")
        a, arm = d["A"], d["D"]
        if (len(arm["candidates"]) != CONFIG["top_k"] or len(arm["selected"]) > CONFIG["reader_k"]
                or arm["memory_tokens"] > CONFIG["memory_budget"]):
            raise ValueError("Budget mismatch")
        for p in arm["paths"]:
            i, j = p["seed_event"], p["target_event"]
            if (j not in edges[i] or p["seed"] not in arm["seeds"] or
                    p["target"] in d["lexical"][:CONFIG["prefix"]] or
                    (p["subject"], p["bridge"]) != (labels[i][0], labels[j][0]) or
                    p["seed_source"] != labels[i][2] or p["target_source"] != labels[j][2] or
                    positions[p["seed_source"]] != p["seed"] or positions[p["target_source"]] != p["target"]):
                raise ValueError(f"Invalid expansion path at {key}")
        samples.append((cp["correct_C"], dp["correct_D"]))
        status = strata.setdefault(de["status"], Counter())
        status.update(n=1, A=dp["correct_A"], C=cp["correct_C"], D=dp["correct_D"])
        if de["groups"]:
            for i in de["recoverable"]["kept40"]:
                path = next(p for p in arm["paths"] if p["target"] in de["required_blocks"][i])
                hit = int(path["target_source"]) in de["groups"][i]
                follows = hit and i > 0 and int(path["seed_source"]) in de["groups"][i-1]
                recovered.append(dict(id=key, clue=i, block=path["target"],
                                      direct_source=hit, consecutive_sources=follows))
        direct = sorted(set(d["added"]) & set(arm["selected"]))
        removed = sorted(set(d["displaced"]) & set(a["selected"]))
        changed = a["request_key"] != arm["request_key"]
        checks.update(paths=len(arm["paths"]), new_candidate_kept=bool(direct),
                      changed_without_new_candidate=changed and not direct,
                      previous_top5_displaced=bool(removed),
                      changed_vs_C=c["C"]["request_key"] != arm["request_key"])
        if dp["correct_D"] != dp["correct_A"]:
            changes.append(dict(id=key, outcome="win" if dp["correct_D"] else "loss",
                                new_candidate_kept=direct, prior_top5_displaced=removed))
    if len(samples) != 100:
        raise ValueError("Missing comparisons")
    score = paired(samples, "D")
    score["C"] = score.pop("A")
    summary = dict(source=source, paired_C_to_D=score, changes_from_A=changes, counts=checks,
                   official_correct_by_status=strata, recovered_sources=recovered,
                   recovered_source_hits=sum(r["direct_source"] for r in recovered),
                   consecutive_source_hits=sum(r["consecutive_sources"] for r in recovered))
    save(folder / "verification.json", summary)
    print(source, score, checks, "new clues", len(recovered))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    for name in [args.source] if args.source else SOURCES:
        verify(name)
