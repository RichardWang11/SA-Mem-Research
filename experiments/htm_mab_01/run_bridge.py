"""D against frozen A. Share C retrieval implementation and verify the same seeds."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from .bridge_graph import connect, VERSION
from .run_subject import (CONFIG, HERE, ROOT, REVISION, SOURCES, VERSION as C_VERSION,
                          Paired, archive, digest, history_for, htm, questions, recall,
                          rerank, rows, save, search)


def run(data, source, enc, cross, full):
    history, folder = history_for(data, source)
    out = ROOT / source / VERSION
    out.mkdir(exist_ok=True)
    with closing(Paired(history, enc, cross, graph=False, vector_dir=folder)) as index:
        pool = set(range(len(history)))
        graph = index.events
        entities = connect(index, source)
        names = {eid: v[0] for eid, v in entities.items()}
        ids = [e[0] for e in graph.events]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate event IDs")
        for i, links in enumerate(graph.edges):
            if len(links) > 5 or any(graph.events[i][1] == graph.events[j][1] or w <= 0
                                     or names[ids[j]] not in entities[ids[i]][1] for j, w in links):
                raise ValueError("Invalid bridge")
        payload = dict(event_ids=ids, entities=entities, edges=graph.edges)
        save(out / "graph.json", payload)
        summary = dict(source=source, version=VERSION, memory=REVISION if source.startswith("fact") else "original",
                       blocks=len(history), events=len(ids), keyed_events=sum(bool(n) for n in names.values()),
                       d_edges=sum(map(len, graph.edges)), events_with_edges=sum(map(bool, graph.edges)),
                       graph_seconds=graph.graph_seconds, graph_bytes=(out / "graph.json").stat().st_size,
                       additional_api_tokens=0, graph_sha256=digest(payload))
        print(summary, flush=True)
        cases, _ = questions(data, source, full=True)
        old = rows(archive(source) / "retrieval_traces.jsonl")
        baseline_c = rows(HERE / C_VERSION / "full" / source / "retrieval_traces.jsonl")
        potential = []
        for n, ((key, q), a_trace, ct) in enumerate(zip(cases, old, baseline_c, strict=True)):
            if key != a_trace["qa_pair_id"] or any(ct[k] != v for k, v in a_trace.items()):
                raise ValueError("Question or A trace mismatch")
            rec = recall(index, q, pool, a_trace)
            prefix = rec[0][:CONFIG["prefix"]]
            possible, _ = graph.expand(rec[2], prefix, pool, prefix)
            potential.append(dict(id=key, D=[index.ids[i] for i in possible]))
            if not full and n not in CONFIG["smoke_indices"]:
                continue
            path = out / (key + ".json")
            signature = digest([VERSION, CONFIG, summary["graph_sha256"], key, q, a_trace])
            if path.exists():
                prev = json.loads(path.read_text())
                if (prev["signature"] == signature and digest(prev["request"]) == prev["trace"]["D"]["request_key"]
                        and prev["trace"]["D"]["seeds"] == ct["C"]["seeds"]):
                    continue
            arm, request = search(index, source, q, pool, rec, names)
            if arm["seeds"] != ct["C"]["seeds"]:
                raise ValueError(f"Changed seed selection {key}")
            for p in arm["paths"]:
                seed, target = entities[p["seed_event"]], entities[p["target_event"]]
                p.update(edge="object_to_subject" if source.startswith("fact") else "mention_to_title",
                         bridge=target[0], seed_source=seed[2], target_source=target[2])
            a = a_trace["A"]
            if not arm["graph"] and (arm["candidates"] != a["candidates"] or arm["request_key"] != a["request_key"]):
                raise ValueError("Empty expansion changed control")
            trace = dict(a_trace, D=arm, added=sorted(set(arm["candidates"]) - set(a["candidates"])),
                         displaced=sorted(set(a["candidates"]) - set(arm["candidates"])))
            save(path, dict(signature=signature, trace=trace, request=request))
            print(key, "graph", arm["graph"], "added", trace["added"],
                  "changed", a["request_key"] != arm["request_key"], flush=True)
        if len(potential) != 100:
            raise ValueError("Expected 100 questions")
        summary.update(precheck_questions=len(potential), d_possible=sum(bool(t["D"]) for t in potential))
        save(out / "precheck.json", dict(summary=summary, all_prefix_targets=potential))
        print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if htm.DENSE_REVISION != CONFIG["dense"] or rerank.REVISION != CONFIG["rerank"]:
        raise ValueError("Model revision mismatch")
    enc = htm.DenseEncoder(args.data / "models" / CONFIG["dense"], "cpu")
    cross = rerank.LocalReranker(args.data / "models" / CONFIG["rerank"], "cpu", 8)
    for src in [args.source] if args.source else SOURCES:
        run(args.data, src, enc, cross, args.full)
