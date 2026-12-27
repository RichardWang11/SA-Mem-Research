"""Verify repaired blocks, candidate pools and paired sample retrieval offline."""
import argparse
from contextlib import closing
from pathlib import Path
import json

import numpy as np

from .repair_sources import ROOT, SOURCES, CONFIG, checksum, read_repaired, rows, htm
from .paired import CachedEventEncoder, fuse, Paired, rerank
from .repair_sources import ordered, vector_key
from .preflight import questions


def verify(data, source, encoder):
    folder = ROOT / source / "mab_a/memory-agent"
    history, dest = read_repaired(source)
    report = json.loads((dest / "manifest.json").read_text())
    if checksum(folder / "final_boxes_content.jsonl") != report["original_sha256"]:
        raise ValueError("Baseline changed")
    used = set()
    for block, memory, _, refs, session in history:
        mapping = {r["order"]: str(r["source_id"]) for r in refs}
        for event in memory["events"]:
            i, = event["source_ids"]
            if i in used or event["source_dia_ids"] != [mapping[i]] or mapping[i] != str(i - 1):
                raise ValueError("Broken or repeated source mapping")
            used.add(i)
    # No native speaker names in FactCon. Test that the original graph can
    # consume the saved matrix without another event encoding.
    graph = htm.Events([(b, m, "", refs, session) for b, m, _, refs, session in history],
                       CachedEventEncoder(None, dest), graph=True)
    # Verify the identity of surviving events independently of their new positions.
    old = ordered(rows(folder / "final_boxes_content.jsonl"))
    by_id = {e["event_id"]: e for e in old}
    current = ordered([b[1] for b in history])
    positions = {e["event_id"]: i for i, e in enumerate(current)}
    for eid, prior in by_id.items():
        event = current[positions[eid]]
        if prior["description"] != event["description"]:
            raise ValueError("Event ID changed meaning")
    path = folder / vector_key([e["description"] for e in old])
    if path.exists():
        prior = np.load(path, allow_pickle=False)
        if not np.array_equal(prior, graph.vectors[[positions[eid] for eid in by_id]]):
            raise ValueError("Cached event vectors changed")
    cases, _ = questions(data, source, full=source.endswith("262k"))
    old = folder / "full" if len(cases) == 100 else folder
    traces = {t["qa_pair_id"]: t for t in rows(old / "retrieval_traces.jsonl")}
    pool = set(range(len(history)))
    bm25 = htm.BM25(":memory:", [htm.replay.vector_text(t, m) for _, m, t, _, _ in history])
    changes = []
    with closing(bm25.connection):
        for key, question in cases:
            lexical = htm.unique_prefix(CONFIG["top_k"], bm25.rank(question, pool), sorted(pool))
            scores = graph.vectors @ encoder.encode([question])[0]
            dense = graph.dense_blocks(scores, pool, [])[:CONFIG["top_k"]]
            candidates = [history[i][0]["block_id"] for i in fuse(lexical, dense)]
            prior = traces[key]["A"]["candidates"]
            if candidates != prior:
                changes.append(dict(id=key, added=sorted(set(candidates)-set(prior)),
                                    removed=sorted(set(prior)-set(candidates))))
    # End-to-end retrieval for the first question, stopping before the paid Reader.
    key, question = cases[0]
    cross = rerank.LocalReranker(data / "models" / CONFIG["rerank"], "cpu", 8)
    with closing(Paired(history, encoder, cross, graph=True, vector_dir=dest)) as pair:
        trace, req_a, req_b = pair.query(source, question, pool)
    if not any(graph.edges) and req_a != req_b:
        raise ValueError("Empty graph changed Reader request")
    sample = dict(id=key, seeds=trace["B"]["seeds"], graph=trace["B"]["graph"],
                  selected_a=trace["A"]["selected"], selected_b=trace["B"]["selected"],
                  same_request=req_a == req_b,
                  matches_prior=trace["A"]["request_key"] == traces[key]["A"]["request_key"])
    return dict(sample=sample, verified_old_ids=len(by_id), events=len(graph.events), edges=sum(map(len, graph.edges)), queries=len(cases),
                candidate_order_or_members_changed=len(changes),
                membership_changed=sum(bool(r["added"]) for r in changes), changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    model = htm.DenseEncoder(args.data / "models" / CONFIG["dense"], "cpu")
    results = {s: verify(args.data, s, model) for s in SOURCES}
    Path(__file__).with_name("source_repair_checks.json").write_text(json.dumps(results, indent=2)+"\n")
    for s, result in results.items():
        print(s, {k: v for k,v in result.items() if k != "changes"})
