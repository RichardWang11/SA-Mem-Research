"""Offline C vs archived A. No QA data used for graph construction."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from .adapter import digest, load
from .baseline import save
from .diagnose import rows
from .paired import CachedEventEncoder, Paired, fuse, htm, rerank
from .preflight import CONFIG, questions, reader
from .repair_sources import ROOT, REVISION, read_repaired
from .subject_graph import connect

HERE = Path(__file__).parent
SOURCES = ("ruler_qa2_421K", "factconsolidation_mh_262k")
VERSION = "subject_c_v1"


def history_for(data, source):
    if source.startswith("fact"):
        return read_repaired(source)
    base = ROOT / source / "mab_a/memory-agent"
    raw = load(data, source, ["context"])["context"]
    history = []
    for entry, memory in zip(rows(base / "build_inputs.jsonl"),
                             rows(base / "final_boxes_content.jsonl"), strict=True):
        block = entry["block"]
        refs = block["sources"]
        text = raw[refs[0]["start"]:refs[-1]["end"]]
        if block["block_id"] != memory["block_id"] or block["coverage"] != memory["coverage"]:
            raise ValueError("Block mismatch")
        history.append((block, memory, text, refs, SimpleNamespace(session_id=block["coverage"]["session_id"])))
    if "".join(h[2] for h in history) != raw:
        raise ValueError("Lost source material")
    return history, base


def archive(source):
    return HERE / ("repaired_search" if source.startswith("fact") else "full/" + source)


def recall(index, question, pool, old):
    start = perf_counter()
    k = CONFIG["top_k"]
    lexical = htm.unique_prefix(k, index.lexical.rank(question, pool), sorted(pool))
    scores = index.events.vectors @ index.encoder.encode([question])[0]
    dense = index.events.dense_blocks(scores, pool, [])[:k]
    elapsed = (perf_counter() - start) * 1000
    if ([index.ids[i] for i in lexical] != old["lexical"] or [index.ids[i] for i in dense] != old["dense"]
            or [index.ids[i] for i in fuse(lexical, dense)] != old["A"]["candidates"]):
        raise ValueError("Initial ranks disagree with A")
    return lexical, dense, scores, elapsed


def search(index, source, question, pool, recalled, subjects):
    lexical, dense, scores, common_ms = recalled
    prefix = lexical[:CONFIG["prefix"]]
    for i in set(lexical + dense):
        index.window(i)
    start = perf_counter()
    logits = index.cross.score(question, prefix, index.windows)
    seeds = sorted(prefix, key=lambda i: (-logits[i], i))[:CONFIG["seeds"]]
    seed_end = perf_counter()
    graph, paths = index.events.expand(scores, seeds, pool, prefix)
    candidates = fuse(lexical, dense, graph)
    after_graph = perf_counter()
    missing = [i for i in candidates if i not in logits]
    for i in missing:
        index.window(i)
    logits.update(index.cross.score(question, missing, index.windows))
    order = sorted(candidates, key=lambda i: (-logits[i], i))
    selected, context, tokens = htm.replay.pack_context(order, index.history, CONFIG["memory_budget"])
    end = perf_counter()
    request = reader(source, question, context)

    def ids(indices):
        return [index.ids[i] for i in indices]

    evidence = [dict(seed=index.ids[p["seed_block"]], target=index.ids[p["target_block"]],
                     seed_event=p["seed_event"], target_event=p["target_event"],
                     subject=subjects[p["seed_event"]], edge="same_subject_cross_block",
                     score=float(p["score"])) for p in paths]
    graph_ms = (after_graph - seed_end) * 1000
    trace = dict(seeds=ids(seeds), graph=ids(graph), paths=evidence, candidates=ids(candidates),
                 selected=ids(selected), memory_tokens=tokens, request_key=digest(request),
                 common_ms=common_ms, seed_ms=(seed_end-start)*1000, expand_rrf_ms=graph_ms,
                 rerank_pack_ms=(end-after_graph)*1000, retrieval_ms=common_ms+(end-start)*1000)
    return trace, request


def run(data, source, enc, cross, full):
    history, folder = history_for(data, source)
    out = ROOT / source / VERSION
    out.mkdir(exist_ok=True)
    with closing(Paired(history, enc, cross, graph=False, vector_dir=folder)) as index:
        pool = set(range(len(history)))
        g = index.events
        # Explicitly run original speaker/session parser on unmasked text for B.
        original = htm.Events(history, CachedEventEncoder(None, folder), graph=True)
        subjects = connect(index, source)
        by_event = {e[0]: s for e, s in zip(g.events, subjects, strict=True)}
        if len(by_event) != len(g.events):
            raise ValueError("Duplicate event IDs")
        for i, links in enumerate(g.edges):
            if len(links) > 5 or any(not subjects[i] or subjects[i] != subjects[j] or
                                     g.events[i][1] == g.events[j][1] or w <= 0 for j, w in links):
                raise ValueError("Invalid subject edge")
        save(out / "graph.json", dict(event_ids=list(by_event), subjects=subjects, edges=g.edges))
        report = dict(source=source, version=VERSION, memory=REVISION if source.startswith("fact") else "original",
                      blocks=len(history), sessions=len({e[2] for e in g.events}), events=len(g.events),
                      b_edges=sum(map(len, original.edges)), keyed_events=sum(bool(x) for x in subjects),
                      c_edges=sum(map(len, g.edges)), events_with_edges=sum(bool(x) for x in g.edges),
                      graph_seconds=g.graph_seconds, graph_bytes=(out / "graph.json").stat().st_size,
                      additional_api_tokens=0, graph_sha256=digest([subjects, g.edges]))
        print(report, flush=True)
        old_traces = list(rows(archive(source) / "retrieval_traces.jsonl"))
        cases, _ = questions(data, source, full=True)
        potential = []
        selected_ids = range(100) if full else CONFIG["smoke_indices"]
        for n, ((key, q), old) in enumerate(zip(cases, old_traces, strict=True)):
            if key != old["qa_pair_id"]:
                raise ValueError("Question order changed")
            rec = recall(index, q, pool, old)
            prefix = rec[0][:CONFIG["prefix"]]
            b, _ = original.expand(rec[2], prefix, pool, prefix)
            c, _ = g.expand(rec[2], prefix, pool, prefix)
            potential.append(dict(id=key, B=[index.ids[i] for i in b], C=[index.ids[i] for i in c]))
            if n not in selected_ids:
                continue
            path = out / (key + ".json")
            signature = digest([VERSION, CONFIG, report["graph_sha256"], key, q, old])
            if path.exists():
                prev = json.loads(path.read_text())
                if (prev["signature"] == signature and digest(prev["request"]) == prev["trace"]["C"]["request_key"]):
                    continue
            arm, payload = search(index, source, q, pool, rec, by_event)
            a = old["A"]
            if not arm["graph"] and (a["candidates"] != arm["candidates"] or a["request_key"] != arm["request_key"]):
                raise ValueError("Empty expansion changed control")
            trace = dict(old, C=arm, added=sorted(set(arm["candidates"]) - set(a["candidates"])),
                         displaced=sorted(set(a["candidates"]) - set(arm["candidates"])))
            save(path, dict(signature=signature, trace=trace, request=payload))
            print(key, "graph", arm["graph"], "added", trace["added"],
                  "changed", a["request_key"] != arm["request_key"], flush=True)
        report.update(precheck_questions=len(potential), b_possible=sum(bool(t["B"]) for t in potential),
                      c_possible=sum(bool(t["C"]) for t in potential))
        save(out / "precheck.json", dict(summary=report, all_prefix_targets=potential))
        print(report, flush=True)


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
