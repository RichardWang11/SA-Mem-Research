"""Offline diagnostics only. Never substitute this lexical control for MAB-A."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

from experiments import evaluate_locomo_htm as htm
from experiments import evaluate_locomo_rerank as rerank
from . import adapter

CONFIG = json.loads(Path(__file__).with_name("frozen_config.yaml").read_text())


def reader(source, question, context):
    from utils.templates import get_template
    prompt = get_template(source, "query", "rag").format(question=question)
    system = get_template(source, "system", "rag")
    return dict(model=CONFIG["reader"], temperature=0,
                max_tokens=10 if source.startswith("fact") else 50,
                messages=[dict(role="system", content=system),
                          dict(role="user", content=context + "\n\n" + prompt)])


def questions(data, source, *, full=False):
    row = adapter.load(data, source, ["questions"])
    ids = row["metadata"]["qa_pair_ids"]
    if len(set(ids)) != 100 or len(row["questions"]) != 100:
        raise ValueError("Unexpected QA count")
    audit = sorted(ids, key=lambda s: hashlib.sha256(("HTM-MAB-01/" + s).encode()).digest())[:15]
    indices = range(len(ids)) if full else CONFIG["smoke_indices"]
    return [(ids[i], row["questions"][i]) for i in indices], audit


def run(data, source, directory, model):
    session, blocks, stats = adapter.materialize(data, source, directory)
    texts = ["".join(m["text"] for m in adapter.m1.block_messages(session, b).values())
             for b in blocks]
    if hashlib.sha256("".join(texts).encode()).hexdigest() != stats["context_sha256"]:
        raise ValueError("Buffer dropped content")
    # pack_context expects the source at tuple offset 2. No M1 events exist here.
    history = [(b, None, text) for b, text in zip(blocks, texts, strict=True)]
    cases, audit = questions(data, source)
    stats.update(audit=audit, sessions=len({b["coverage"]["session_id"] for b in blocks}),
                 native_speakers=0, mode="raw_bm25_minilm_only")
    (directory / "build_summary.json").write_text(json.dumps(stats, indent=2))
    bm25 = htm.BM25(":memory:", texts)
    pool = set(range(len(blocks)))
    windows = {}
    with closing(bm25.connection), (directory / "lexical_diagnostics.jsonl").open("w") as out:
        for key, question in cases:
            lexical = bm25.rank(question, pool)
            candidates = htm.unique_prefix(CONFIG["top_k"], lexical, sorted(pool))
            for i in candidates:
                if i not in windows:
                    windows[i] = rerank.passage_windows(texts[i], model.tokenizer)
            scores = model.score(question, candidates, windows)
            order = sorted(candidates, key=lambda i: (-scores[i], i))
            selected, context, tokens = htm.replay.pack_context(order, history, CONFIG["memory_budget"])
            payload = reader(source, question, context)
            result = dict(qa_pair_id=key, mode=stats["mode"], selected=[i + 1 for i in selected],
                          candidates=[i + 1 for i in candidates], lexical_hits=len(lexical),
                          memory_tokens=tokens, request_key=adapter.digest(payload))
            out.write(json.dumps(result) + "\n")
            out.flush()
            print(key, result["selected"], tokens, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", default=Path("out/htm_mab_01"), type=Path)
    args = parser.parse_args()
    if rerank.REVISION != CONFIG["rerank"] or htm.DENSE_REVISION != CONFIG["dense"]:
        raise ValueError("Model revision mismatch")
    model = rerank.LocalReranker(args.data / "models" / rerank.REVISION, "cpu", 8)
    for source in ("factconsolidation_mh_32k", "ruler_qa2_421K"):
        run(args.data, source, args.out / source, model)
