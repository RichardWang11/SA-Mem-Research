"""E: rerank frozen D paths, retaining the three highest-ranked D blocks."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from .bridge_graph import VERSION as D_VERSION
from .run_subject import (CONFIG, HERE, ROOT, SOURCES, digest, history_for, htm, questions,
                          reader, rerank, rows, save)

VERSION = "joint_e_v1"
ANCHORS = 3
DOC_LIMIT = 120


def eligible(arm):
    fixed = arm["selected"][:ANCHORS]
    return [p for p in arm["paths"] if p["seed"] in fixed and p["target"] not in fixed
            and p["target"] in arm["candidates"]]


def document_excerpt(text, bridge, tokenizer):
    raw = re.sub(r"^Document \d+:\s*", "", text.strip())
    spans = tokenizer(raw, add_special_tokens=False, return_offsets_mapping=True,
                      verbose=False)["offset_mapping"]
    if len(spans) <= DOC_LIMIT:
        return raw
    start = 0
    if bridge:
        mention = raw.find(bridge)
        if mention < 0:
            mention = raw.find(re.sub(r" \([^()]+\)$", "", bridge))
        if mention >= 0:
            token = next((i for i, (_, end) in enumerate(spans) if end > mention), 0)
            start = max(0, min(token-DOC_LIMIT//2, len(spans)-DOC_LIMIT))
    return raw[spans[start][0]:spans[start+DOC_LIMIT-1][1]]


def pair_text(path, texts, tokenizer):
    left = texts[path["seed"], path["seed_source"]]
    right = texts[path["target"], path["target_source"]]
    if path["edge"] == "mention_to_title":
        left = document_excerpt(left, path["bridge"], tokenizer)
        right = document_excerpt(right, None, tokenizer)
    elif path["edge"] == "object_to_subject":
        left = left.removeprefix("Here is a list of facts:\n")
        right = right.removeprefix("Here is a list of facts:\n")
    else:
        raise ValueError("Unknown D edge")
    return left.strip() + "\n" + right.strip()


def pack(arm, ranked, history, lookup):
    """Select by priority, but only change presentation order for new blocks."""
    old = arm["selected"]
    priority = list(dict.fromkeys(old[:ANCHORS] + [p["target"] for p in ranked] + old))
    selected, _, _ = htm.replay.pack_context([lookup[b] for b in priority], history, CONFIG["memory_budget"])
    chosen = [history[i][0]["block_id"] for i in selected]
    order = [b for b in old if b in chosen] + [b for b in chosen if b not in old]
    selected, context, tokens = htm.replay.pack_context([lookup[b] for b in order], history, CONFIG["memory_budget"])
    fallback = len(selected) != len(old)
    if fallback:
        selected, context, tokens = htm.replay.pack_context([lookup[b] for b in old], history, CONFIG["memory_budget"])
    final = [history[i][0]["block_id"] for i in selected]
    if final[:ANCHORS] != old[:ANCHORS] or len(final) != CONFIG["reader_k"] or not set(final) <= set(arm["candidates"]):
        raise ValueError("Invalid final selection")
    return dict(selected=final, memory_tokens=tokens, fallback=fallback), context


def select(arm, question, history, lookup, texts, model):
    start = perf_counter()
    paths = eligible(arm)
    windows = {p["target"]: [pair_text(p, texts, model.tokenizer)] for p in paths}
    scores = model.score(question, list(windows), windows)
    ranked = sorted(paths, key=lambda p: (-scores[p["target"]], -p["score"], p["target"]))
    scored = perf_counter()
    result, context = pack(arm, ranked, history, lookup)
    stop = perf_counter()
    result.update(extra_ms=(stop-start)*1000, pair_ms=(scored-start)*1000,
                  ranked=[dict(seed=p["seed"], target=p["target"], logit=scores[p["target"]]) for p in ranked])
    control, _ = pack(arm, sorted(paths, key=lambda p: (-p["score"], p["target"])), history, lookup)
    return result, control, context


def source_texts(history):
    texts = {}
    for block, _, text, refs, _ in history:
        base = refs[0]["start"]
        for ref in refs:
            raw = text[ref["start"]-base:ref["end"]-base]
            if len(raw) != ref["end"]-ref["start"]:
                raise ValueError("Source offset mismatch")
            texts[block["block_id"], str(ref["source_id"])] = raw
    return texts


def signature(t, question):
    return digest([VERSION, CONFIG, ANCHORS, DOC_LIMIT, t, question])


def run(data, source, full, model):
    history, _ = history_for(data, source)
    lookup = {b[0]["block_id"]: i for i, b in enumerate(history)}
    texts = source_texts(history)
    folder = ROOT / source / VERSION
    folder.mkdir(exist_ok=True)
    traces = rows(HERE / D_VERSION / "full" / source / "retrieval_traces.jsonl")
    cases, _ = questions(data, source, full=True)
    for i, ((key, q), t) in enumerate(zip(cases, traces, strict=True)):
        if not full and i not in CONFIG["smoke_indices"]:
            continue
        if key != t["qa_pair_id"]:
            raise ValueError("ID mismatch")
        d = t["D"]
        path = folder / (key + ".json")
        sig = signature(t, q)
        if path.exists():
            prev = json.loads(path.read_text())
            if prev["signature"] == sig and digest(prev["request"]) == prev["E"]["request_key"]:
                continue
        e, g, context = select(d, q, history, lookup, texts, model)
        request = reader(source, q, context)
        e["request_key"] = digest(request)
        if not e["ranked"] and e["request_key"] != d["request_key"]:
            raise ValueError("Changed request without paths")
        save(path, dict(signature=sig, E=e, G=g, request=request))
        print(key, len(e["ranked"]), "paths, changed", e["selected"] != d["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if rerank.REVISION != CONFIG["rerank"]:
        raise ValueError("Reranker changed")
    model = rerank.LocalReranker(args.data / "models" / CONFIG["rerank"], "cpu", 8)
    for source in SOURCES:
        run(args.data, source, args.full, model)
