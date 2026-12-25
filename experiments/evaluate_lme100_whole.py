"""Replay archived hybrid candidates with contiguous MemBlocks on the LME-S development cohort."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
from time import perf_counter

from experiments import evaluate_lme100_evidence as evidence

fresh, context = evidence.fresh, evidence.context
OUTPUT = fresh.OUTPUT.with_name("lme100_hybrid_whole")
FRAGMENTS = fresh.OUTPUT.with_name("lme100_evidence_budget")
ARMS = ("h1", "h2")
H2_BUDGET, H2_SESSIONS, H2_BLOCKS = 10000, 6, 8


def pack_h2(ordered, entries, *, budget=H2_BUDGET, session_slots=H2_SESSIONS):
    """Admit up to six distinct sessions, then fill remaining slots by rank."""
    parts, ids, seen, used = [], [], set(), set()
    tokens = 0

    def add(i):
        nonlocal tokens
        session, block, _, _ = entries[i]
        passage, sources = fresh.context_passage(session, block, seen)
        if not passage:
            return False
        size = len(evidence.ENCODING.encode_ordinary("\n\n".join([*parts, passage])))
        if budget is not None and size > budget:
            return False
        parts.append(passage)
        ids.append(block["block_id"])
        used.add(i)
        seen.update(sources)
        tokens = size
        return True

    sessions = set()
    for i in ordered if session_slots else ():
        sid = entries[i][0].session_id
        if sid not in sessions and add(i):
            sessions.add(sid)
            if len(sessions) == session_slots:
                break
    for i in ordered:
        if len(ids) == H2_BLOCKS:
            break
        if i not in used:
            add(i)
    return "\n\n".join(parts), ids, tokens, seen


def rerank(question, entries, candidates, model):
    windows = {i: context.candidate_windows(*entries[i][:2], model.tokenizer)[1] for i in candidates}
    scores = model.score(question, candidates, windows)
    return sorted(candidates, key=scores.__getitem__, reverse=True)


def arm_result(row, packed, candidate_ids, candidate_turns, elapsed_ms):
    text, chosen, tokens, turns = packed
    candidate, candidate_recall, _ = fresh.coverage(row, candidate_turns)
    complete, recall, sessions = fresh.coverage(row, turns)
    return {
        "context": text, "context_ids": chosen, "context_turns": sorted(turns), "memory_tokens": tokens,
        "memory_count": len(chosen), "candidate_ids": candidate_ids,
        "candidate_complete": candidate, "candidate_recall": candidate_recall,
        "context_complete": complete, "context_recall": recall, "context_sessions_complete": sessions,
        "replay_ms": elapsed_ms,
    }


def compare(row, history, model):
    entries, indexes = {}, {}
    for session, block in history:
        passages = fresh.history_passages(session, block)
        if passages is not None:
            indexes[block["block_id"]] = len(entries)
            entries[len(entries)] = (session, block, *passages)
    ids = row["hybrid"]["candidate_ids"]
    candidates = [indexes[block_id] for block_id in ids]
    turns = {(s.session, s.turn) for s in evidence.whole_spans(entries, candidates)}
    started = perf_counter()
    ordered = rerank(row["question"], entries, candidates, model)
    rank_ms = (perf_counter() - started) * 1000
    for arm in ARMS:
        started = perf_counter()
        packed = fresh.pack_context(ordered, entries, memory_budget=None) if arm == "h1" else pack_h2(ordered, entries)
        row[arm] = arm_result(row, packed, ids, turns, rank_ms + (perf_counter() - started) * 1000)
        if row[arm]["candidate_complete"] != row["hybrid"]["candidate_complete"]:
            raise ValueError(f"Hybrid coverage changed for {row['id']}")
    return row


def publish(output, rows, settings):
    groups = defaultdict(list, {"all": rows})
    for row in rows:
        groups[row["kind"]].append(row)
    results = {}
    arms = ("b", "hybrid", *ARMS)
    comparisons = (("b", "h1"), ("hybrid", "h1"), ("h1", "h2"), ("b", "h2"))
    counts = ("correct", "candidate_complete", "context_complete", "context_sessions_complete")
    measurements = ("memory_tokens", "memory_count", "prompt_tokens", "output_tokens", "reader_seconds", "replay_ms")
    for group, items in groups.items():
        results[group] = {}
        for arm in arms:
            result = {}
            for name in counts:
                observed = [item[arm][name] for item in items if item[arm].get(name) is not None]
                result[name] = {"count": sum(observed), "denominator": len(observed)}
            for name in measurements:
                result[name] = context.distribution([item[arm][name] for item in items
                                                     if item[arm].get(name) is not None])
            results[group][arm] = result
        results[group]["paired"] = {
            f"{b}-{a}": {name: context.paired(items, a, b, name)
                         for name in ("correct", "context_complete", "prompt_tokens")}
            for a, b in comparisons
        }
    summary = {"questions": len(rows), "settings": settings, "groups": results}
    evidence.write_jsonl(output / "per_question.jsonl", rows)
    evidence.write_json(output / "summary.json", summary)
    return summary


def offline(args):
    archived = evidence.read_jsonl(args.fragments_dir / "per_question.jsonl")
    rows = {r["id"]: r for r in archived}
    if len(rows) != 100 or sum(r["hybrid"]["candidate_complete"] is True for r in rows.values()) != 95:
        raise ValueError("Expected 100 archived hybrid questions with 95 fully covered candidate pools")
    model = fresh.rerank.LocalReranker(args.reranker_model_dir, "cpu", 16)
    model.torch.set_num_threads(4)
    for index, (qid, history) in enumerate(evidence.histories(args.source_dir), 1):
        receipt = args.output_dir / "offline" / f"{qid}.json"
        if not receipt.exists():
            evidence.write_json(receipt, compare(rows[qid], history, model))
        rows[qid] = evidence.read_json(receipt)
        if index % 20 == 0 or index == len(rows):
            print(f"Whole-block replay: {index}/{len(rows)}", flush=True)
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("offline", "qa"))
    parser.add_argument("--arm", choices=ARMS, default="h1")
    parser.add_argument("--source-dir", type=Path, default=fresh.OUTPUT)
    parser.add_argument("--context-dir", type=Path, default=context.OUTPUT)
    parser.add_argument("--reader-dir", type=Path, default=evidence.reader.OUTPUT)
    parser.add_argument("--fragments-dir", type=Path, default=FRAGMENTS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    inputs = (args.source_dir, args.fragments_dir, args.context_dir, args.reader_dir)
    if any(args.output_dir.is_relative_to(path.resolve()) for path in inputs):
        parser.error("Save whole-block results outside the input archives")
    args.previous_dir = args.fragments_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "source": str(args.source_dir.resolve()), "fragments": str(args.fragments_dir.resolve()),
        "reranker": str(args.reranker_model_dir.resolve()) if args.reranker_model_dir else fresh.rerank.REVISION,
        "h1": {"blocks": 5, "budget": None},
        "h2": {"blocks": H2_BLOCKS, "first_pass_sessions": H2_SESSIONS, "budget": H2_BUDGET},
        "reader": str(args.reader_dir.resolve()),
    }
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = args.output_dir / "settings.json"
        if config.exists() and evidence.read_json(config) != settings:
            parser.error("Use a new output directory to change the experiment inputs")
        evidence.write_json(config, settings)
        existing = args.output_dir / "per_question.jsonl"
        if existing.exists():
            rows = evidence.read_jsonl(existing)
        elif args.stage == "offline":
            rows = offline(args)
        else:
            parser.error("Run offline before qa")
        for arm in ARMS:
            evidence.freeze_requests(args.output_dir, rows, arm)
        summary = publish(args.output_dir, rows, settings)
        if args.stage == "qa":
            summary = evidence.run_qa(args, rows, settings, arms=ARMS, publish_results=publish)
        print({arm: summary["groups"]["all"][arm]["correct"] for arm in ARMS}, flush=True)


if __name__ == "__main__":
    main()
