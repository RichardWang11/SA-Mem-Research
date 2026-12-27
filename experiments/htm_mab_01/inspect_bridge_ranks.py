"""Replay reranking only for queries where D newly retrieved a reviewed clue."""
import argparse
import json
from pathlib import Path

from .bridge_graph import VERSION
from .run_subject import (CONFIG, HERE, ROOT, SOURCES, VERSION as C_VERSION, digest, history_for, htm, questions,
                          reader, rerank, rows)


def replay(data, source, cross):
    directory = HERE / VERSION / "full" / source
    directory.mkdir(exist_ok=True, parents=True)
    evidence = rows(HERE / C_VERSION / "full" / source / "evidence.jsonl")
    history, _ = history_for(data, source)
    ids = [block["block_id"] for block, *_ in history]
    index = {key: pos for pos, key in enumerate(ids)}
    cases, _ = questions(data, source, full=True)
    report = []
    for (key, q), record in zip(cases, evidence, strict=True):
        t = json.loads((ROOT / source / VERSION / (key+".json")).read_text())["trace"]
        if key != t["qa_pair_id"] or key != record["id"]:
            raise ValueError("Reordered cases")
        if not record["groups"]:
            continue
        before = record["A"]["top40"]["hits"]
        after = [bool(set(g) & set(t["D"]["candidates"])) for g in record["required_blocks"]]
        recovered = [g for g, a, b in zip(record["required_blocks"], before, after, strict=True) if b and not a]
        if not recovered:
            continue
        arm = t["D"]
        prefix = [index[i] for i in t["lexical"][:CONFIG["prefix"]]]
        candidates = [index[i] for i in arm["candidates"]]
        windows = {i: rerank.passage_windows(history[i][2], cross.tokenizer) for i in set(prefix + candidates)}
        logits = cross.score(q, prefix, windows)
        seeds = sorted(prefix, key=lambda i: (-logits[i], i))[:CONFIG["seeds"]]
        logits.update(cross.score(q, [i for i in candidates if i not in logits], windows))
        order = sorted(candidates, key=lambda i: (-logits[i], i))
        selected, context, tokens = htm.replay.pack_context(order, history, CONFIG["memory_budget"])
        if ([ids[i] for i in seeds] != arm["seeds"] or [ids[i] for i in selected] != arm["selected"]
                or tokens != arm["memory_tokens"] or digest(reader(source, q, context)) != arm["request_key"]):
            raise ValueError(f"Rank replay changed the experiment: {key}")
        ranking = [ids[i] for i in order]
        for group in recovered:
            block = next(b for b in ranking if b in group)
            report.append(dict(id=key, block=block, rrf_rank=arm["candidates"].index(block)+1,
                               rerank_rank=ranking.index(block)+1, retained=block in arm["selected"],
                               logit=logits[index[block]], fifth_logit=logits[order[4]],
                               path=next(p for p in arm["paths"] if p["target"] == block)))
            print(key, block, ranking.index(block)+1, flush=True)
    (directory / "recovered_ranks.jsonl").write_text("".join(json.dumps(r)+"\n" for r in report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    if rerank.REVISION != CONFIG["rerank"]:
        raise ValueError("Reranker revision mismatch")
    model = rerank.LocalReranker(args.data / "models" / CONFIG["rerank"], "cpu", 8)
    for src in [args.source] if args.source else SOURCES:
        replay(args.data, src, model)
