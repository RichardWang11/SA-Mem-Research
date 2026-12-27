"""Paired single-hop controls with shared frozen block logits and separate F12 packing."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

from .adapter import load
from .bridge_graph import connect, VERSION as BRIDGE
from .paired import Paired, fuse
from .run_joint import (CONFIG, HERE, ROOT, digest, history_for, htm, questions, reader, rerank,
                        save, select, source_texts)
from .run_time import DOC, SOURCE, render

FACT = "factconsolidation_sh_262k"
DOCUMENT = "ruler_qa1_197K"
TASKS = (FACT, DOCUMENT)
VERSION = "single_hop_v1"


def history_for_single(data, source):
    raw = load(data, source, ["context"])["context"]
    h, folder = history_for(data, SOURCE if source == FACT else source)
    if "".join(b[2] for b in h) != raw:
        raise ValueError("Different input history")
    return h, folder


def build_graph(index, source):
    # RULER QA1's last paragraph has no trailing newline. The legacy matcher needs one.
    if source == DOCUMENT:
        from types import SimpleNamespace
        proxy = SimpleNamespace(events=index.events,
                                history=[(b, m, t+"\n", r, s) for b, m, t, r, s in index.history])
        entities = connect(proxy, source)
    else:
        entities = connect(index, source)
    g = index.events
    payload = dict(event_ids=[e[0] for e in g.events], entities=entities, edges=g.edges)
    sha = digest(payload)
    if source == FACT:
        old = json.loads((ROOT / SOURCE / BRIDGE / "precheck.json").read_text())
        if old["summary"]["graph_sha256"] != sha:
            raise ValueError("FactCon graph differs from MH")
    return entities, dict(graph_sha256=sha, blocks=len(index.history), events=len(g.events),
                          edges=sum(map(len, g.edges)), graph_seconds=g.graph_seconds)


def paired(index, q, entities, texts, lookup):
    start = perf_counter()
    pool = set(range(len(index.history)))
    ids = index.ids
    k = CONFIG["top_k"]
    lexical = htm.unique_prefix(k, index.lexical.rank(q, pool), sorted(pool))
    scores = index.events.vectors @ index.encoder.encode([q])[0]
    dense = index.events.dense_blocks(scores, pool, [])[:k]
    base = fuse(lexical, dense)
    prefix = lexical[:CONFIG["prefix"]]
    for i in set(prefix+base):
        index.window(i)
    logits = index.cross.score(q, prefix, index.windows)
    seeds = sorted(prefix, key=lambda i: (-logits[i], i))[:CONFIG["seeds"]]
    graph, paths = index.events.expand(scores, seeds, pool, prefix)
    extended = fuse(lexical, dense, graph)
    missing = [i for i in dict.fromkeys(extended+base) if i not in logits]
    for i in missing:
        index.window(i)
    logits.update(index.cross.score(q, missing, index.windows))

    def labels(indices):
        return [ids[i] for i in indices]

    def pack(candidates):
        order = sorted(candidates, key=lambda i: (-logits[i], i))
        chosen, _, tokens = htm.replay.pack_context(order, index.history, CONFIG["memory_budget"])
        return dict(candidates=labels(candidates), selected=labels(chosen), memory_tokens=tokens)

    evidence = []
    for p in paths:
        left, right = entities[p["seed_event"]], entities[p["target_event"]]
        evidence.append(dict(seed=ids[p["seed_block"]], target=ids[p["target_block"]],
                             seed_event=p["seed_event"], target_event=p["target_event"],
                             score=float(p["score"]), edge="object_to_subject" if index.source == FACT
                             else "mention_to_title", bridge=right[0], seed_source=left[2], target_source=right[2]))
    a = pack(base)
    d = dict(pack(extended), paths=evidence, graph=labels(graph), seeds=labels(seeds))
    e, _, _ = select(d, q, index.history, lookup, texts, index.cross)
    if not graph and (a["candidates"] != d["candidates"] or a["selected"] != e["selected"]):
        raise ValueError("Empty graph changed selection")
    return dict(lexical=labels(lexical), dense=labels(dense), A=a, D=d, E=e,
                paired_seconds=perf_counter()-start)


def timed(blocks, source, q, trace):
    result = {}
    for arm in ("A", "E"):
        text, info = render(blocks, trace[arm]["selected"], "F12", SOURCE if source == FACT else DOC)
        payload = reader(source, q, text)
        result[arm] = dict(info, key=digest(payload), request=payload)
    return result


def run(data, source, shard, shards, full):
    h, folder = history_for_single(data, source)
    out = ROOT / source / VERSION
    out.mkdir(exist_ok=True, parents=True)
    if CONFIG["rerank"] != rerank.REVISION or CONFIG["dense"] != htm.DENSE_REVISION:
        raise ValueError("Model snapshot changed")
    enc = htm.DenseEncoder(data/"models"/CONFIG["dense"], "cpu")
    cross = rerank.LocalReranker(data/"models"/CONFIG["rerank"], "cpu", 8)
    cases, _ = questions(data, source, full=True)
    texts = source_texts(h)
    lookup = {b[0]["block_id"]: i for i, b in enumerate(h)}
    blocks = {b[0]["block_id"]: b[2] for b in h}
    with closing(Paired(h, enc, cross, graph=False, vector_dir=folder)) as index:
        index.source = source
        entities, summary = build_graph(index, source)
        print(source, summary, flush=True)
        if shard == 0:
            save(out/"graph_summary.json", summary)
        for n, (key, q) in enumerate(cases):
            if n % shards != shard or (not full and n not in CONFIG["smoke_indices"]):
                continue
            dest = out/(key+".json")
            sig = digest([VERSION, CONFIG, summary["graph_sha256"], key, q])
            if dest.exists() and json.loads(dest.read_text())["signature"] == sig:
                continue
            trace = paired(index, q, entities, texts, lookup)
            payloads = timed(blocks, source, q, trace)
            save(dest, dict(signature=sig, id=key, trace=trace, payloads=payloads))
            print(key, round(trace["paired_seconds"], 2), len(trace["D"]["graph"]),
                  payloads["A"]["key"] != payloads["E"]["key"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("source", choices=TASKS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))
