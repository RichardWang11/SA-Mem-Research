"""Compare three LME-S segmentations without running M1 or calling an API."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from datetime import datetime
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import evaluate_lme100_evidence as evidence

fresh = evidence.fresh
context = evidence.context
OUTPUT = fresh.OUTPUT.with_name("lme100_boundaries")
ARMS = ("archived", "length", "semantic")
USER_LIMIT, DIALOGUE_LIMIT = 512, 2400
LARGE_LIMIT = 1800
MIN_ROUNDS, COSINE_THRESHOLD = 2, 0.35
PROMPT = fresh.rebuild.PROMPT_MEMBLOCK_M1


def encode_size(text):
    return len(evidence.ENCODING.encode_ordinary(text))


def numbered_lines(session):
    return [
        json.dumps({"id": i, "role": msg["role"], "text": msg["text"]}, ensure_ascii=False)
        for i, msg in enumerate(session.messages, 1)
    ]


def rounds(session):
    starts = [1]
    for i, msg in enumerate(session.messages[1:], 2):
        if msg["role"] == "user":
            starts.append(i)
    return list(zip(starts, [start - 1 for start in starts[1:]] + [len(session.messages)]))


def length_buffers(session_rounds, user_sizes, dialogue_texts, *, dialogue_limit=DIALOGUE_LIMIT):
    chunks = []
    start, user_total = 0, 0
    for i, u in enumerate(user_sizes):
        if i > start and (user_total + u > USER_LIMIT
                          or encode_size("\n".join(dialogue_texts[start:i + 1])) > dialogue_limit):
            chunks.append(session_rounds[start:i])
            start, user_total = i, 0
        user_total += u
    if start < len(session_rounds):
        chunks.append(session_rounds[start:])
    return chunks


def semantic_cut(chunk, user_vectors):
    if len(chunk) < 2 * MIN_ROUNDS:
        return [(chunk[0][0], chunk[-1][1])]
    scores = []
    for boundary in range(MIN_ROUNDS, len(chunk) - MIN_ROUNDS + 1):
        left = [user_vectors[i] for start, end in chunk[boundary - 2:boundary]
                for i in range(start, end + 1) if i in user_vectors]
        right = [user_vectors[i] for start, end in chunk[boundary:boundary + 2]
                 for i in range(start, end + 1) if i in user_vectors]
        if left and right:
            a, b = np.mean(left, axis=0), np.mean(right, axis=0)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm:
                scores.append((float(np.dot(a, b) / norm), boundary))
    cuts = [0, len(chunk)]
    for similarity, boundary in sorted(scores):
        if similarity < COSINE_THRESHOLD and all(abs(boundary - c) >= MIN_ROUNDS for c in cuts):
            cuts.append(boundary)
    cuts.sort()
    return [(chunk[a][0], chunk[b - 1][1]) for a, b in zip(cuts, cuts[1:])]


def check_partition(session, bounds):
    position = 1
    for start, end in bounds:
        if start != position or end < start:
            raise ValueError(f"Noncontiguous message coverage in {session.user_id}/{session.session_id}")
        position = end + 1
    if position != len(session.messages) + 1:
        raise ValueError(f"Incomplete message coverage in {session.user_id}/{session.session_id}")


def split_history(history, encoder):
    sessions, archived = {}, defaultdict(list)
    for session, block in history:
        sessions[session.session_id] = session
        c = block["coverage"]
        archived[session.session_id].append((c["start_idx"], c["end_idx"]))
    refs, texts = [], []
    for sid, session in sessions.items():
        for i, msg in enumerate(session.messages, 1):
            if msg["role"] == "user" and msg["text"].strip():
                refs.append((sid, i))
                texts.append(msg["text"])
    started = perf_counter()
    vectors = encoder.encode(texts)
    encode_seconds = perf_counter() - started
    by_session = defaultdict(dict)
    for (sid, turn), vector in zip(refs, vectors, strict=True):
        by_session[sid][turn] = vector
    boundaries = {arm: {} for arm in ARMS}
    length_seconds, refinement_seconds = 0.0, 0.0
    lines = {}
    for sid, session in sessions.items():
        started = perf_counter()
        lines[sid] = numbered_lines(session)
        pairs = rounds(session)
        user_sizes = [encode_size(m["text"]) if m["role"] == "user" else 0 for m in session.messages]
        chunks = length_buffers(pairs, [sum(user_sizes[a - 1:b]) for a, b in pairs],
                                ["\n".join(lines[sid][a - 1:b]) for a, b in pairs])
        length_seconds += perf_counter() - started
        started = perf_counter()
        semantic = [bound for chunk in chunks for bound in semantic_cut(chunk, by_session[sid])]
        refinement_seconds += perf_counter() - started
        length = [(chunk[0][0], chunk[-1][1]) for chunk in chunks]
        for arm, bounds in zip(ARMS, (sorted(archived[sid]), length, semantic), strict=True):
            check_partition(session, bounds)
            boundaries[arm][sid] = bounds
    return sessions, boundaries, lines, by_session, {
        "length": length_seconds, "semantic": length_seconds + encode_seconds + refinement_seconds,
        "semantic_encoding": encode_seconds,
    }


def make_entries(sessions, bounds):
    entries = []
    for sid, ranges in bounds.items():
        session = sessions[sid]
        for start, end in ranges:
            block = {
                "block_id": len(entries), "events": [],
                "coverage": {"session_id": sid, "start_idx": start, "end_idx": end},
                "temporal_index": {
                    "sessionstart_time": session.start, "sessionend_time": session.end,
                    "block_event_start_time": "Unknown", "block_event_end_time": "Unknown",
                },
            }
            passages = fresh.history_passages(session, block)
            if passages is not None:
                entries.append((session, block, *passages))
    return entries


def recall(row, entries, user_scores):
    temporal = fresh.replay.TemporalIndex()
    temporal.build_from_blocks([entry[3] for entry in entries])
    directive = fresh.replay.FastParser.try_parse(row["question"], datetime.fromisoformat(row["reference_date"]))
    pool, _, _ = fresh.replay.candidate_pool(set(range(len(entries))), temporal, directive)
    limit = min(fresh.TOP_K, len(pool))
    bm25 = fresh.htm.BM25(":memory:", [item[2] for item in entries])
    with closing(bm25.connection):
        lexical = fresh.htm.unique_prefix(limit, bm25.rank(row["question"], pool), sorted(pool))
    dense_scores = {}
    for i in pool:
        session, block, _, _ = entries[i]
        coverage = block["coverage"]
        scores = user_scores[session.session_id]
        dense_scores[i] = max((scores[n] for n in range(coverage["start_idx"], coverage["end_idx"] + 1)
                               if n in scores), default=-np.inf)
    dense = sorted((i for i in pool if np.isfinite(dense_scores[i])),
                   key=lambda i: (-dense_scores[i], i))[:limit]
    return lexical, fresh.htm.fuse(lexical, dense)[:limit]


def compare(row, history, model, encoder):
    sessions, boundaries, lines, vectors, cpu = split_history(history, encoder)
    query = encoder.encode([row["question"]])[0]
    user_scores = {sid: {turn: float(np.dot(vector, query)) for turn, vector in by_turn.items()}
                   for sid, by_turn in vectors.items()}
    measured, shortlists, union = {}, {}, {}
    for arm, bounds in boundaries.items():
        texts = ["\n".join(lines[sid][start - 1:end])
                 for sid, ranges in bounds.items() for start, end in ranges]
        entries = make_entries(sessions, bounds)
        lexical, hybrid = recall(row, entries, user_scores)
        expanded = evidence.expand(entries, hybrid, row["question"])
        shortlist = evidence.shortlist(row["question"], expanded, budget_only=True)
        shortlists[arm] = (entries, shortlist)
        for unit in shortlist:
            union.setdefault(unit.span, unit)
        measured[arm] = {
            "block_tokens": [encode_size(text) for text in texts],
            "m1_input_text_tokens": sum(encode_size(PROMPT + text) for text in texts),
            "bm25": evidence.coverage(row, evidence.whole_spans(entries, lexical), sessions),
            "hybrid": evidence.coverage(row, evidence.whole_spans(entries, hybrid), sessions),
        }
    ranked = evidence.score(model, row["question"], list(union.values()), with_source=True)
    # Identical source windows share a score across arms. Their parent block IDs stay arm-specific.
    ranked_by_span = {original: (i, scored) for i, (original, scored) in enumerate(ranked)}
    for arm, (entries, shortlist) in shortlists.items():
        order = sorted(shortlist, key=lambda unit: ranked_by_span[unit.span][0])
        order = [replace(unit, span=ranked_by_span[unit.span][1]) for unit in order]
        packed = evidence.pack(row, order, entries, sessions, True, budget_only=True)
        measured[arm]["evidence"] = {k: packed[k] for k in
                                    ("context_complete", "context_sessions_complete", "assistant_span_covered",
                                     "memory_tokens", "memory_count")}
    return {"id": row["id"], "kind": row["kind"], "split_cpu_seconds": cpu,
            "boundaries": boundaries, "arms": measured}


def summarize(rows):
    metrics = {}
    for key, items in {"all": rows, **{kind: [row for row in rows if row["kind"] == kind]
                                       for kind in sorted({r["kind"] for r in rows})}}.items():
        metrics[key] = {}
        for arm in ARMS:
            values = [row["arms"][arm] for row in items]
            sizes = [size for value in values for size in value["block_tokens"]]
            n = len(sizes)
            result = {
                "blocks": n, "tokens_per_block": context.distribution(sizes),
                "large_blocks": {
                    str(limit): {"count": sum(size > limit for size in sizes),
                                 "fraction": sum(size > limit for size in sizes) / n}
                    for limit in (LARGE_LIMIT, DIALOGUE_LIMIT)
                },
                "m1_input_text_tokens": sum(v["m1_input_text_tokens"] for v in values),
                "m1_requests_estimate": n,
                "segmentation_cpu_seconds": (sum(r["split_cpu_seconds"][arm] for r in items)
                                             if arm in ("length", "semantic") else None),
            }
            for label, counts in (
                ("bm25_complete", [v["bm25"]["complete"] for v in values]),
                ("hybrid_complete", [v["hybrid"]["complete"] for v in values]),
                ("evidence_complete", [v["evidence"]["context_complete"] for v in values]),
                ("assistant_span_covered", [v["evidence"]["assistant_span_covered"] for v in values]),
            ):
                result[label] = {"count": sum(x is True for x in counts),
                                 "denominator": sum(x is not None for x in counts)}
            metrics[key][arm] = result
    whole = metrics["all"]
    for arm in ARMS:
        result = whole[arm]
        prior = whole["archived"]
        result["m1_input_text_delta"] = result["m1_input_text_tokens"] - prior["m1_input_text_tokens"]
        result["m1_requests_delta"] = result["blocks"] - prior["blocks"]
    return {
        "questions": len(rows), "groups": metrics, "api_calls": 0,
        "proxy": "Common raw user text, session-time filtering and shared turn embeddings. No M1 events from old boundaries.",
        "settings": {"user_buffer_tokens": USER_LIMIT, "dialogue_buffer_tokens": DIALOGUE_LIMIT,
                     "min_rounds_per_internal_segment": MIN_ROUNDS, "cosine_threshold": COSINE_THRESHOLD,
                     "cosine_window_rounds_per_side": 2},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=fresh.OUTPUT)
    parser.add_argument("--context-dir", type=Path, default=context.OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--dense-model-dir", type=Path)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if any(args.output_dir.is_relative_to(path.resolve()) for path in (args.source_dir, args.context_dir)):
        parser.error("Save boundary comparisons outside the input archives")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r["id"]: r for r in evidence.read_jsonl(args.context_dir / "per_question.jsonl")}
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = fresh.rerank.LocalReranker(args.reranker_model_dir, "cpu", 16)
        model.torch.set_num_threads(4)
        encoder = fresh.htm.DenseEncoder(args.dense_model_dir, "cpu")
        encoder.encode(["Warmup"])
        evidence.score(model, "Warmup?", [evidence.Unit(0, evidence.Span("warmup", 1, 0, 6), "Warmup")])
        rows = []
        for index, (qid, history) in enumerate(evidence.histories(args.source_dir), 1):
            path = args.output_dir / "offline" / f"{qid}.json"
            if path.exists():
                row = evidence.read_json(path)
            else:
                row = compare(by_id[qid], history, model, encoder)
                evidence.write_json(path, row)
            rows.append(row)
            if index % 10 == 0 or index == len(by_id):
                print(f"Boundary comparison: {index}/{len(by_id)}", flush=True)
        if len(rows) != len(by_id):
            raise ValueError("Boundary comparison did not cover the frozen cohort")
        evidence.write_jsonl(args.output_dir / "per_question.jsonl", rows)
        summary = summarize(rows)
        stats = evidence.read_json(args.source_dir / "evaluation" / "summary.json")["construction"]["m1_extraction"]
        totals = summary["groups"]["all"]
        baseline = totals["archived"]
        if baseline["blocks"] != stats["blocks"]:
            raise ValueError("Archived boundaries do not match the observed extraction count")
        # Carry across the observed input accounting residual per block and hold output volume fixed.
        # Predictions are planning estimates. New boundaries may change the number of extracted events.
        overhead = (stats["prompt_tokens"] - baseline["m1_input_text_tokens"]) / baseline["blocks"]
        for result in totals.values():
            input_estimate = round(result["m1_input_text_tokens"] + overhead * result["blocks"])
            result["m1_api_input_tokens_estimate"] = input_estimate
            result["m1_api_total_tokens_estimate_fixed_output"] = input_estimate + stats["completion_tokens"]
        summary["m1_cost_assumption"] = {
            "historical_input_accounting_residual_per_block": overhead,
            "fixed_completion_tokens": stats["completion_tokens"],
        }
        evidence.write_json(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
