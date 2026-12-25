"""Compare the two raw-dialogue limits on the frozen development questions."""

from collections import defaultdict
from pathlib import Path
import argparse


from experiments import prepare_lme_buffer_expansion as expansion

boundaries, evidence, fresh, whole = expansion.boundaries, expansion.evidence, expansion.fresh, expansion.whole
LIMITS = (2400, 1600)
OUTPUT = expansion.OUTPUT / "buffer_limit_comparison"


def compare(row, history, model, encoder):
    sessions = {session.session_id: session for session, _ in history}
    refs, texts = [], []
    for sid, session in sessions.items():
        for i, msg in enumerate(session.messages, 1):
            if msg["role"] == "user" and msg["text"].strip():
                refs.append((sid, i))
                texts.append(msg["text"])
    vectors = encoder.encode([row["question"], *texts])
    scores = defaultdict(dict)
    for (sid, i), similarity in zip(refs, vectors[1:] @ vectors[0], strict=True):
        scores[sid][i] = float(similarity)
    results = {}
    for limit in LIMITS:
        bounds = {}
        tokens = []
        for sid, session in sessions.items():
            blocks = expansion.length_blocks(session, 0, dialogue_limit=limit)
            ranges = [(b["coverage"]["start_idx"], b["coverage"]["end_idx"]) for b in blocks]
            bounds[sid] = ranges
            lines = boundaries.numbered_lines(session)
            tokens.extend(boundaries.encode_size("\n".join(lines[a - 1:b])) for a, b in ranges)
        entries = boundaries.make_entries(sessions, bounds)
        bm25, hybrid = boundaries.recall(row, entries, scores)
        complete = evidence.coverage(row, evidence.whole_spans(entries, bm25), sessions)["complete"]
        ordered = whole.rerank(row["question"], entries, hybrid, model)
        _, _, memory_tokens, turns = fresh.pack_context(ordered, entries, memory_budget=None)
        results[str(limit)] = {"block_tokens": tokens, "bm25_complete": complete,
                               "h1_memory_tokens": memory_tokens,
                               "h1_complete": fresh.coverage(row, turns)[0]}
    return {"id": row["id"], "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    questions = {r["id"]: r for r in evidence.read_jsonl(whole.FRAGMENTS / "per_question.jsonl")}
    if not args.merge:
        model = fresh.rerank.LocalReranker(None, "cpu", 16)
        model.torch.set_num_threads(4)
        encoder = fresh.htm.DenseEncoder(None, "cpu")
        for i, (qid, history) in enumerate(evidence.histories(fresh.OUTPUT, args.groups), 1):
            path = output / "questions" / f"{qid}.json"
            if not path.exists():
                evidence.write_json(path, compare(questions[qid], history, model, encoder))
            if i % 10 == 0:
                print(f"Buffer limits {args.groups or 'all'}: {i}", flush=True)
        if args.groups:
            return
    rows = [evidence.read_json(output / "questions" / f"{qid}.json") for qid in questions]
    groups = {}
    for limit in LIMITS:
        values = [r["arms"][str(limit)] for r in rows]
        lengths = [n for row in values for n in row["block_tokens"]]
        groups[str(limit)] = {
            "blocks": len(lengths), "longer_than_1800": sum(n > 1800 for n in lengths),
            "longer_than_limit": sum(n > limit for n in lengths),
            "bm25_complete": sum(r["bm25_complete"] is True for r in values),
            "h1_complete": sum(r["h1_complete"] is True for r in values),
            "h1_memory_tokens": whole.context.distribution([r["h1_memory_tokens"] for r in values]),
        }
    evidence.write_json(output / "summary.json", {"questions": len(rows), "groups": groups,
                        "h1_proxy": "BM25 plus raw user-turn dense vectors, no new M1 events"})


if __name__ == "__main__":
    main()
