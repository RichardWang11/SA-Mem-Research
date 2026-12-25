"""Compare bounded evidence localization and hybrid recall on the frozen LME-S cohort."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
import fcntl
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from experiments import evaluate_lme100_context as context
from experiments import evaluate_lme100_reader as reader

fresh = context.fresh
read_json, read_jsonl = reader.read_json, reader.read_jsonl
write_json, write_jsonl = reader.write_json, reader.write_jsonl
OUTPUT = fresh.OUTPUT.with_name("lme100_evidence")
ARMS = ("units", "hybrid")
BUDGET, MAX_UNITS, MAX_WINDOWS = 4500, 15, 100
WINDOW, OVERLAP, SESSION_SLOTS = 200, 48, 8
ENCODING = fresh.replay.ENCODING

# Manually located in the annotated source turns before retrieval evaluation.
# Each tuple is a set of required spans, except for repeated occurrences of any one span.
ASSISTANT_SPANS = {
    "0e5e2d1a": (r"Music and Medicine involved 38 subjects",),
    "c7cf7dfd": (r"Nostalgia is an online store based in India",),
    "4388e9dd": (r"Andy wears an untidy, stained white shirt",),
    "7e00a6cb": (r"International Budget Hostel: This hostel is situated near the famous Red Light District",),
    "a40e080f": (r"1\. Patagonia", r"2\. Southwest Airlines"),
    "8752c811": (r"27\. Sound effects \(e\.g\., ambient, diegetic, non-diegetic, etc\.\)",),
    "1568498a": (r"28\. Kg3",),
    "65240037": (r"in a 1:10 ratio",),
    "1903aded": (r"7\. Transcriptionist",),
    "eaca4986": (r"(?<=Chorus:\n)[A-G](?: [A-G])+\b",),
    "c8f1aeed": (r"Pennsylvania requires fracking companies to monitor groundwater",),
}


@dataclass(frozen=True)
class Span:
    session: str
    turn: int
    start: int
    end: int


@dataclass(frozen=True)
class Unit:
    block: int
    span: Span
    content: str
    event: str = ""


def windows(text, limit=WINDOW):
    ids = ENCODING.encode_ordinary(text)
    if len(ids) <= limit:
        return [(0, len(text))]
    _, offsets = ENCODING.decode_with_offsets(ids)
    spans = []
    for i in range(0, len(ids), limit - OVERLAP):
        stop = min(i + limit, len(ids))
        start = offsets[i]
        end = offsets[stop] if stop < len(ids) else len(text)
        while len(ENCODING.encode_ordinary(text[start:end])) > limit:
            end -= 1
        if end > start:
            spans.append((start, end))
        if stop == len(ids):
            break
    return spans


def histories(source, groups=None):
    for shard in groups or read_json(source / "manifest.json")["groups"]:
        directory = source / shard
        cohort = read_json(directory / "cohort.json")
        sessions = {(s.user_id, s.session_id): s for s in fresh.rebuild.load_sessions(cohort, fresh.DATASET)}
        blocks = defaultdict(list)
        for block in fresh.rebuild.read_rows(directory / "m1/final_boxes_content.jsonl"):
            user = block["user_id"]
            blocks[user].append((sessions[user, block["coverage"]["session_id"]], block))
        yield from blocks.items()


def dense_inputs(entries):
    texts, owners = [], []
    for i, (session, block, _, _) in enumerate(entries):
        mapped = set()
        start = len(texts)
        for event in block["events"]:
            if event["description"].strip():
                texts.append(event["description"])
                mapped.update(event["source_ids"])
        for turn, msg in fresh.rebuild.block_messages(session, block).items():
            if msg["role"] == "user" and turn not in mapped and msg["text"].strip():
                texts.append(msg["text"])
        owners.extend([i] * (len(texts) - start))
    return texts, np.asarray(owners, dtype=np.int32)


def requested_ordinals(question):
    if not re.search(r"\b(list|item|entry|parameter|step|option|tip|chapter|point)\b", question, re.IGNORECASE):
        return set()
    return {int(m) for m in re.findall(r"\b(\d{1,3})(?:st|nd|rd|th)\b", question.lower())}


def numbered_items(text, question):
    """Return offsets of explicit ordinal requests in a numbered list."""
    requested = requested_ordinals(question)
    if not requested:
        return []
    items = list(re.finditer(r"^[ \t]*(\d{1,3})[.)][ \t]+\S", text, re.MULTILINE))
    labels = {int(m[1]) for m in items}
    return [m.start() for m in items if int(m[1]) in requested
            and (int(m[1]) - 1 in labels or int(m[1]) + 1 in labels)]


def expand(entries, candidates, question=""):
    result = {}
    for i in candidates:
        session, block, _, _ = entries[i]
        msgs = fresh.rebuild.block_messages(session, block)
        last = block["coverage"]["end_idx"]
        if last < len(session.messages) and msgs[last]["role"] == "user":
            following = session.messages[last]
            if following["role"] == "assistant":
                msgs[last + 1] = following
        events = defaultdict(list)
        for event in block["events"]:
            for turn in event["source_ids"]:
                events[turn].append(event["description"])
        for turn, msg in msgs.items():
            text = msg["text"]
            if msg["role"] not in ("user", "assistant") or not text.strip():
                continue
            offsets = windows(text)
            for start in numbered_items(text, question):
                offsets.append((start, start + windows(text[start:])[0][1]))
            for start, end in offsets:
                span = Span(session.session_id, turn, start, end)
                result.setdefault(span, (i, events[turn], text[start:end]))
    return result


def shortlist(question, expanded, *, budget_only=False):
    texts = {i: item[2] for i, item in enumerate(expanded.values(), 1)}
    event_keys = {}
    for i, (_, events, _) in enumerate(expanded.values(), 1):
        for event in events:
            if event not in event_keys:
                key = len(expanded) + len(event_keys) + 1
                event_keys[event] = key
                texts[key] = event
    _, hits = context.query_term_hits(question, texts)
    ranked = []
    for i, (span, (block, events, text)) in enumerate(expanded.items(), 1):
        event = max(events, key=lambda e: len(hits[event_keys[e]]), default="")
        explicit_item = budget_only and has_numbered_item(text, question)
        ranked.append(((explicit_item, len(hits[i])), Unit(block, span, text, event)))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    ranked = [unit for _, unit in ranked]
    representatives = {}
    for unit in ranked:
        representatives.setdefault(unit.span.session, unit)
    anchors = [u for u in ranked if has_numbered_item(u.content, question)][:4] if budget_only else []
    return list(dict.fromkeys([*anchors, *representatives.values(), *ranked]))[:MAX_WINDOWS]


def has_numbered_item(text, question):
    requested = requested_ordinals(question)
    if not requested:
        return False
    items = {int(m) for m in re.findall(r"^[ \t]*(\d{1,3})[.)][ \t]+\S", text, re.MULTILINE)}
    return bool(requested & items)


def score(model, question, units, *, with_source=False):
    if not units:
        return []
    batch = model.tokenizer(
        [question] * len(units), [u.content for u in units], truncation="only_second",
        max_length=fresh.rerank.PAIR_TOKENS, padding=True, return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = batch.pop("offset_mapping").tolist()
    clipped = []
    for i, unit in enumerate(units):
        ends = [end for (_, end), kind in zip(offsets[i], batch.sequence_ids(i)) if kind == 1]
        end = ends[-1] if ends and batch["attention_mask"][i].sum() == fresh.rerank.PAIR_TOKENS else len(unit.content)
        clipped.append(replace(unit, span=replace(unit.span, end=unit.span.start + end),
                               content=unit.content[:end]))
    logits = []
    with model.torch.inference_mode():
        for start in range(0, len(units), model.batch_size):
            chunk = {k: v[start:start + model.batch_size] for k, v in batch.items()}
            logits.extend(model.model(**chunk).logits.flatten().tolist())
    ranked = sorted(zip(logits, units, clipped), key=lambda item: -item[0])
    if with_source:
        return [(original.span, scored.span) for _, original, scored in ranked]
    return [unit for _, _, unit in ranked]


def merge(spans):
    result = []
    for span in sorted(set(spans), key=lambda s: (s.session, s.turn, s.start, s.end)):
        if (result and (result[-1].session, result[-1].turn) == (span.session, span.turn)
                and span.start <= result[-1].end):
            result[-1] = replace(result[-1], end=max(result[-1].end, span.end))
        else:
            result.append(span)
    return result


def coverage(row, spans, sessions):
    whole, touched = set(), set()
    for span in merge(spans):
        text = sessions[span.session].messages[span.turn - 1]["text"]
        key = (span.session, span.turn)
        touched.add(key)
        if not (text[:span.start].strip() or text[span.end:].strip()):
            whole.add(key)
    complete, recall, _ = fresh.coverage(row, whole)
    _, _, sessions_complete = fresh.coverage(row, touched)
    present = {sid for sid, _ in touched} | {f"{sid}:{i}" for sid, i in whole}
    targets = set(row["targets"])
    return {"complete": targets <= present if targets else complete,
            "recall": len(targets & present) / len(targets) if targets else recall,
            "sessions_complete": sessions_complete}


def diagnostic(row, sessions, spans):
    if row["id"] not in ASSISTANT_SPANS:
        return None
    sid, turn = row["targets"][0].rsplit(":", 1)
    turn = int(turn)
    text = sessions[sid].messages[turn - 1]["text"]
    selected = [s for s in merge(spans) if (s.session, s.turn) == (sid, turn)]
    for pattern in ASSISTANT_SPANS[row["id"]]:
        hits = list(re.finditer(pattern, text))
        if not hits:
            raise ValueError(f"Assistant annotation does not match source for {row['id']}")
        if not any(s.start <= hit.start() and s.end >= hit.end() for hit in hits for s in selected):
            return False
    return True


def companions(ranked, sessions, question, paired):
    required = {}
    for unit in ranked:
        span = unit.span
        msgs = sessions[span.session].messages
        role = msgs[span.turn - 1]["role"]
        if role == "assistant" and span.turn > 1 and msgs[span.turn - 2]["role"] == "user":
            turn, limit = span.turn - 1, 80
        elif paired and role == "user" and span.turn < len(msgs) and msgs[span.turn]["role"] == "assistant":
            turn, limit = span.turn + 1, 120
        else:
            continue
        required[(span.session, turn)] = limit
    if not required:
        return {}
    pieces = {}
    for (sid, turn), limit in required.items():
        text = sessions[sid].messages[turn - 1]["text"]
        for start, end in windows(text, limit):
            pieces[len(pieces) + 1] = (Span(sid, turn, start, end), text[start:end])
    _, hits = context.query_term_hits(question, {i: text for i, (_, text) in pieces.items()})
    result = {}
    for i in sorted(pieces, key=lambda i: -len(hits[i])):
        span = pieces[i][0]
        result.setdefault((span.session, span.turn), span)
    return result


def pack(row, ranked, entries, sessions, paired, *, budget_only=False):
    related = companions(ranked, sessions, row["question"], paired)
    representatives = {}
    for unit in ranked:
        representatives.setdefault(unit.span.session, unit)
    anchors = [u for u in ranked if has_numbered_item(u.content, row["question"])][:4] if budget_only else []
    order = dict.fromkeys([*anchors, *list(representatives.values())[:SESSION_SLOTS], *ranked])
    selected, spans = [], []
    rendered, tokens = "", 0

    def render(units, clips):
        sections = defaultdict(list)
        events = defaultdict(dict)
        for unit in units:
            if unit.event:
                events[unit.span.session][unit.event] = None
        for span in merge(clips):
            msg = sessions[span.session].messages[span.turn - 1]
            sections[span.session].append(f"{msg['role']}: {msg['text'][span.start:span.end]}")
        return "\n\n".join(
            "\n".join([f"Session Time: {sessions[sid].start}",
                       *(f"M1 Event: {event}" for event in events[sid]), *sections[sid]])
            for sid in sorted(sections, key=lambda sid: (sessions[sid].start, sid))
        )

    for unit in order:
        span = unit.span
        if any(s.session == span.session and s.turn == span.turn and s.start <= span.start
               and s.end >= span.end for s in merge(spans)):
            continue
        msgs = sessions[span.session].messages
        companion = None
        if msgs[span.turn - 1]["role"] == "assistant" and span.turn > 1 and msgs[span.turn - 2]["role"] == "user":
            companion = related.get((span.session, span.turn - 1))
        elif paired and span.turn < len(msgs) and msgs[span.turn]["role"] == "assistant":
            companion = related.get((span.session, span.turn + 1))
        proposal = spans + [span] + ([companion] if companion else [])
        body = render([*selected, unit], proposal)
        size = len(ENCODING.encode_ordinary(body))
        if size <= BUDGET:
            selected.append(unit)
            spans, rendered, tokens = proposal, body, size
            if not budget_only and len(selected) == MAX_UNITS:
                break
    return {
        "context": rendered, "memory_tokens": tokens, "memory_count": len(selected),
        "source_spans": [vars(s) for s in merge(spans)],
        "units": [{"block_id": entries[u.block][1]["block_id"], **vars(u.span)} for u in selected],
        "assistant_span_covered": diagnostic(row, sessions, spans),
        **{f"context_{k}": v for k, v in coverage(row, spans, sessions).items()},
    }


def whole_spans(entries, selected):
    spans = set()
    for i in selected:
        session, block, _, _ = entries[i]
        for turn, msg in fresh.rebuild.block_messages(session, block).items():
            spans.add(Span(session.session_id, turn, 0, len(msg["text"])))
    return spans


def caches(output, qid, entries, encoder):
    path = output / "index" / f"{qid}.npz"
    started = perf_counter()
    if path.exists():
        with np.load(path) as index:
            return index["vectors"], index["owners"], float(index["build_seconds"]), path.stat().st_size
    texts, owners = dense_inputs(entries)
    vectors = encoder.encode(texts)
    seconds = perf_counter() - started
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, vectors=vectors, owners=owners, build_seconds=seconds)
    temp.replace(path)
    return vectors, owners, seconds, path.stat().st_size


def measure(row, history, model, encoder, output, paired, redo=False, *,
            budget_only=False, previous_index=None, previous_candidates=None):
    started = perf_counter()
    entries = []
    for session, block in sorted(history, key=lambda item: item[1]["block_id"]):
        passages = fresh.history_passages(session, block)
        if passages is not None:
            entries.append((session, block, *passages))
    sessions = {session.session_id: session for session, _ in history}
    temporal = fresh.replay.TemporalIndex()
    temporal.build_from_blocks([item[3] for item in entries])
    index_path = output / "index" / f'{row["id"]}.sqlite'
    bm25 = fresh.htm.BM25(index_path, [item[2] for item in entries])
    lexical_seconds = perf_counter() - started
    cache_root = output
    if previous_index and (previous_index / "index" / f'{row["id"]}.npz').exists():
        cache_root = previous_index
    vectors, owners, dense_seconds, dense_bytes = caches(cache_root, row["id"], entries, encoder)
    reference = datetime.fromisoformat(row["reference_date"])

    def recall(hybrid):
        start = perf_counter()
        directive = fresh.replay.FastParser.try_parse(row["question"], reference)
        pool, _, _ = fresh.replay.candidate_pool(set(range(len(entries))), temporal, directive)
        limit = min(fresh.TOP_K, len(pool))
        lexical = fresh.htm.unique_prefix(limit, bm25.rank(row["question"], pool), sorted(pool))
        selected = lexical
        if hybrid and len(vectors):
            values = vectors @ encoder.encode([row["question"]])[0]
            block_scores = np.full(len(entries), -np.inf)
            np.maximum.at(block_scores, owners, values)
            dense = sorted((i for i in pool if np.isfinite(block_scores[i])),
                           key=lambda i: (-block_scores[i], i))[:limit]
            selected = fresh.htm.fuse(lexical, dense)[:limit]
        return selected, (perf_counter() - start) * 1000

    prior = row["b"]
    with closing(bm25.connection):
        if not redo:
            candidates, recall_ms = recall(False)
            candidate_ids = [entries[i][1]["block_id"] for i in candidates]
            if candidate_ids != row["a"]["candidate_ids"]:
                raise ValueError(f'Archived BM25 candidate mismatch for {row["id"]}')
            started = perf_counter()
            block_windows = {i: context.candidate_windows(*entries[i][:2], model.tokenizer)[1]
                             for i in candidates}
            scores = model.score(row["question"], candidates, block_windows)
            sorted_blocks = sorted(candidates, key=scores.__getitem__, reverse=True)
            packed_b = fresh.pack_context(sorted_blocks, entries, memory_budget=None)
            baseline_ms = recall_ms + (perf_counter() - started) * 1000
            if packed_b[0] != prior["context"]:
                raise ValueError(f'Archived whole-block context mismatch for {row["id"]}')
            row["b"]["retrieval_ms"] = baseline_ms
            _, ids, tokens, turns = fresh.pack_context(sorted_blocks, entries, memory_budget=BUDGET)
            complete, matched, session_complete = fresh.coverage(row, turns)
            row["equal_blocks"] = {"context_ids": ids, "memory_tokens": tokens,
                                   "memory_count": len(ids), "context_complete": complete,
                                   "context_recall": matched, "context_sessions_complete": session_complete}
        for arm in ARMS:
            candidates, recall_ms = recall(arm == "hybrid")
            started = perf_counter()
            candidate_ids = [entries[i][1]["block_id"] for i in candidates]
            if previous_candidates and candidate_ids != previous_candidates[arm]:
                raise ValueError(f"Replay candidate IDs changed for {row['id']}/{arm}")
            expanded = expand(entries, candidates, row["question"] if budget_only else "")
            expanded_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            short = shortlist(row["question"], expanded, budget_only=budget_only)
            shortlist_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            ranked = score(model, row["question"], short)
            rerank_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            packed = pack(row, ranked, entries, sessions, paired, budget_only=budget_only)
            packing_ms = (perf_counter() - started) * 1000
            counts = {"expanded_windows": len(expanded), "minilm_inputs": len(short)}
            duration = {"recall_ms": recall_ms, "expand_ms": expanded_ms, "shortlist_ms": shortlist_ms,
                        "rerank_ms": rerank_ms, "pack_ms": packing_ms}
            values = {"candidate": whole_spans(entries, candidates), "window": [u.span for u in ranked]}
            row[arm] = {
                **packed, **counts, **duration, "retrieval_ms": sum(duration.values()),
                "candidate_ids": candidate_ids,
                "window_assistant_span_covered": diagnostic(row, sessions, values["window"]),
                **{f"{stage}_{k}": v for stage, spans in values.items()
                   for k, v in coverage(row, spans, sessions).items()},
            }
    row["index"] = {"lexical_build_seconds": lexical_seconds, "lexical_bytes": index_path.stat().st_size,
                    "dense_build_seconds": dense_seconds, "dense_bytes": dense_bytes,
                    "dense_vectors": len(vectors)}
    return row


def assistant_guard(rows):
    return {arm: {"covered": sum(row[arm]["assistant_span_covered"] is True for row in rows),
                  "missing_ids": [row["id"] for row in rows
                                  if row[arm]["assistant_span_covered"] is False]} for arm in ARMS}


def funnel(rows, arm):
    vals = [row[arm] for row in rows]
    misses = [v for v in vals if v["context_complete"] is False]
    return {
        "candidate_missing_then_final_missing": sum(v["candidate_complete"] is False for v in misses),
        "candidate_complete_window_missing_then_final_missing": sum(
            v["candidate_complete"] is True and v["window_complete"] is False for v in misses
        ),
        "candidate_and_window_complete_then_final_missing": sum(
            v["candidate_complete"] is True and v["window_complete"] is True for v in misses
        ),
        "window_missing_but_final_complete": sum(
            v["window_complete"] is False and v["context_complete"] is True for v in vals
        ),
    }


def publish(output, rows, settings):
    groups = defaultdict(list, {"all": rows})
    for row in rows:
        groups[row["kind"]].append(row)
    results = {}
    arms = ("b", "equal_blocks", *ARMS)
    counts = ("candidate_complete", "window_complete", "context_complete",
              "context_sessions_complete", "correct")
    measures = ("memory_tokens", "memory_count", "prompt_tokens", "output_tokens", "retrieval_ms",
                "recall_ms", "expand_ms", "shortlist_ms", "rerank_ms", "pack_ms", "expanded_windows",
                "minilm_inputs", "reader_seconds")
    for group, items in groups.items():
        results[group] = {}
        for arm in arms:
            values = [row[arm] for row in items]
            result = {}
            for key in counts:
                observed = [v[key] for v in values if v.get(key) is not None]
                result[key] = {"count": sum(observed), "denominator": len(observed)}
            for key in measures:
                result[key] = context.distribution([v[key] for v in values if v.get(key) is not None])
            result["at_window_cap"] = sum(v.get("minilm_inputs") == MAX_WINDOWS for v in values)
            results[group][arm] = result
        results[group]["paired"] = {
            f"{high}-{low}": {metric: context.paired(items, low, high, metric)
                              for metric in (*counts, "memory_tokens", "prompt_tokens", "retrieval_ms")}
            for low, high in (("equal_blocks", "units"), ("b", "units"), ("b", "hybrid"), ("units", "hybrid"))
        }
    guard = assistant_guard(rows)
    summary = {"settings": settings, "questions": len(rows), "groups": results,
               "funnel": {arm: funnel(rows, arm) for arm in ARMS},
               "assistant_guard": guard, "qa_ready": all(v["covered"] >= 10 for v in guard.values()),
               "index_totals": {key: sum(row["index"][key] for row in rows) for key in rows[0]["index"]}}
    if previous := settings.get("previous_run"):
        prior = read_jsonl(Path(previous) / "per_question.jsonl")
        summary["previous_funnel"] = {arm: funnel(prior, arm) for arm in ARMS}
    write_json(output / "summary.json", summary)
    write_jsonl(output / "per_question.jsonl", rows)
    return summary


def offline(args, settings):
    rows = {row["id"]: row for row in read_jsonl(args.context_dir / "per_question.jsonl")}
    baseline = {row["id"]: row["new_reader"] for row in read_jsonl(args.reader_dir / "per_question.jsonl")}
    if (len(rows) != 100 or set(rows) != set(baseline) or sum(r["correct"] for r in baseline.values()) != 67
            or set(ASSISTANT_SPANS) != {r["id"] for r in rows.values() if r["kind"] == "single-session-assistant"}):
        raise ValueError("Expected the completed B and structured Reader archives on the frozen 100 questions")
    for qid, row in rows.items():
        row["b"].update(baseline[qid], candidate_complete=row["a"]["candidate_complete"])
    model = fresh.rerank.LocalReranker(args.reranker_model_dir, "cpu", 16)
    model.torch.set_num_threads(4)
    model.metadata["cpu_threads"] = 4
    encoder = fresh.htm.DenseEncoder(args.dense_model_dir, "cpu")
    args.output_dir.joinpath("index").mkdir(exist_ok=True)
    # Measure warm queries. Index initialization and model initialization are excluded.
    warm = Unit(0, Span("warmup", 1, 0, 5), "hello")
    score(model, "Hello?", [warm])
    encoder.encode(["Hello"])
    settings["reranker"] = model.metadata
    settings["dense_encoder"] = encoder.version
    previous = ({r["id"]: r for r in read_jsonl(args.previous_dir / "per_question.jsonl")}
                if args.previous_dir else {})
    if args.previous_dir and (
        read_json(args.previous_dir / "settings.json")["source"] != str(args.source_dir)
        or set(previous) != set(rows)
        or read_json(args.previous_dir / "settings.json")["dense_encoder"] != encoder.version
    ):
        raise ValueError("Replay requires the original source, cohort and dense encoder")
    measured = {}
    for paired in ((True,) if args.budget_only else (False, True)):
        run = args.output_dir / ("with_companion" if paired else "initial")
        for count, (qid, history) in enumerate(histories(args.source_dir), 1):
            receipt = run / f"{qid}.json"
            if receipt.exists():
                measured[qid] = read_json(receipt)
            else:
                row = previous[qid] if previous else measured.get(qid, rows[qid])
                candidates = {arm: row[arm]["candidate_ids"] for arm in ARMS} if previous else None
                measured[qid] = measure(
                    row, history, model, encoder, args.output_dir, paired,
                    redo=bool(previous) or (paired and not args.budget_only), budget_only=args.budget_only,
                    previous_index=args.previous_dir, previous_candidates=candidates,
                )
                write_json(receipt, measured[qid])
            if count % 10 == 0 or count == len(rows):
                print(f"Offline {run.name}: {count}/{len(rows)}", flush=True)
        ordered = [measured[qid] for qid in rows]
        if (sum(row["units"]["candidate_complete"] is True for row in ordered) != 86
                or any(row["units"]["candidate_complete"] != row["a"]["candidate_complete"] for row in ordered)):
            raise ValueError("Archived Top-40 did not reproduce the original per-question coverage")
        guard = assistant_guard(ordered)
        settings[run.name] = guard
        if all(v["covered"] >= 10 for v in guard.values()):
            break
    settings["paired_companion"] = paired
    write_json(args.output_dir / "settings.json", settings)
    return ordered


def freeze_requests(output, rows, arm):
    destination = output / arm
    destination.mkdir(exist_ok=True)
    ordered = [
        {**row, "reader_request": reader.reader_request({**row, "b": row[arm]})} for row in rows
    ]
    path = destination / "requests.jsonl"
    requests = [{"id": row["id"], "request": row["reader_request"]} for row in ordered]
    if path.exists() and read_jsonl(path) != requests:
        raise ValueError("QA requests changed. Use a separate output directory for a new experiment.")
    if not path.exists():
        write_jsonl(path, requests)
    return ordered


def run_qa(args, rows, settings, *, arms=ARMS, publish_results=publish, archives=()):
    arm = args.arm
    destination = args.output_dir / arm
    ordered = freeze_requests(args.output_dir, rows, arm)
    directories = (args.source_dir / "evaluation", args.context_dir, args.reader_dir,
                   *(args.output_dir / item for item in arms))
    if args.previous_dir:
        directories += tuple(args.previous_dir / item for item in dict.fromkeys((*ARMS, *arms)))
    directories += tuple(archives)
    judge_cache = context.cached_requests(*directories)
    reader_cache = reader.prior_readers(directories)
    api = reader.API(destination)
    path = destination / "reader.jsonl"

    def answer(job):
        row = job["row"]
        known = reader_cache.get(context.request_key(row["reader_request"]))
        cached = reader.cached_reader_receipt(known) if known is not None else None
        return reader.reader_job(api, row, cached)

    def judge(job):
        result = api.call("chat", "judge", job["job_id"], **job["request"])
        return reader.qa_result(fresh.DATASET, "judge", result.choices[0].message.content, None)

    jobs = [{"job_id": row["id"], "row": row} for row in ordered]
    try:
        if not any(r["ok"] for r in read_jsonl(path)):
            reader.run_jobs(path, jobs[:1], answer, 1, stop_on=(reader.JSONModeRejected,))
        reader.run_jobs(path, jobs, answer, args.workers, stop_on=(reader.JSONModeRejected,))
        reader.restore_readers(destination, ordered)
        judge_jobs = reader.judge_jobs(ordered, judge_cache)
        if judge_jobs:
            reader.run_jobs(destination / "judge.jsonl", judge_jobs, judge, args.workers)
    finally:
        reader.restore_readers(destination, ordered)
        judge_jobs = reader.judge_jobs(ordered, judge_cache)
        reader.restore_judges(destination, judge_jobs)
        for row in ordered:
            receipt = row[reader.ARM]
            if receipt.get("reader_seconds") is None:
                receipt["reader_seconds"] = receipt.get("cached_reader_seconds")
            row[arm].update(receipt)
        results = [{key: value for key, value in row.items() if key not in ("reader_request", reader.ARM)}
                   for row in ordered]
        summary = publish_results(args.output_dir, results, settings)
    result = summary["groups"]["all"][arm]["correct"]
    if result["denominator"] != len(rows):
        raise ValueError(f"QA judgments incomplete for {arm}. Rerun qa to resume.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("offline", "qa"))
    parser.add_argument("--arm", required=True, choices=ARMS,
                        help="QA arm. The offline stage prepares both arms for the shared coverage check.")
    parser.add_argument("--source-dir", type=Path, default=fresh.OUTPUT)
    parser.add_argument("--context-dir", type=Path, default=context.OUTPUT)
    parser.add_argument("--reader-dir", type=Path, default=reader.OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--dense-model-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget-only", action="store_true", help="Use budget-limited packing with numbered-item support")
    parser.add_argument("--previous-dir", type=Path, help="Replay the same candidates and reuse existing dense indexes")
    args = parser.parse_args()
    for key in ("source_dir", "context_dir", "reader_dir", "output_dir"):
        setattr(args, key, getattr(args, key).resolve())
    if args.previous_dir:
        args.previous_dir = args.previous_dir.resolve()
        if args.output_dir.is_relative_to(args.previous_dir):
            parser.error("Save the new replay outside --previous-dir")
    if any(args.output_dir.is_relative_to(p) for p in (args.source_dir, args.context_dir, args.reader_dir)):
        parser.error("Save results outside the input archives")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings_path = args.output_dir / "settings.json"
    settings = {"source": str(args.source_dir), "context_archive": str(args.context_dir),
                "reader_archive": str(args.reader_dir), "budget": BUDGET, "max_units": MAX_UNITS,
                "max_windows": MAX_WINDOWS, "event_time_labels": False}
    if args.budget_only or args.previous_dir:
        settings.update(max_units=None if args.budget_only else MAX_UNITS,
                        numbered_item_support=args.budget_only,
                        previous_run=str(args.previous_dir) if args.previous_dir else None)
    try:
        with (args.output_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if settings_path.exists() and (args.output_dir / "per_question.jsonl").exists():
                previous = read_json(settings_path)
                if any(previous[k] != v for k, v in settings.items()):
                    raise ValueError("Use a new output directory when changing archives or limits")
                settings = previous
                rows = read_jsonl(args.output_dir / "per_question.jsonl")
            elif args.stage == "offline":
                rows = offline(args, settings)
            else:
                raise ValueError("Run offline before qa")
            summary = publish(args.output_dir, rows, settings)
            if summary["qa_ready"]:
                for arm in ARMS:
                    freeze_requests(args.output_dir, rows, arm)
            if args.stage == "qa":
                if not summary["qa_ready"]:
                    raise ValueError(f"Assistant coverage below 10/11. See {args.output_dir / 'summary.json'}")
                summary = run_qa(args, rows, settings)
            print(f"Assistant coverage: {summary['assistant_guard']}. Summary: {args.output_dir / 'summary.json'}")
    except BlockingIOError:
        parser.exit(1, f"Another process is running in {args.output_dir}\n")
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
