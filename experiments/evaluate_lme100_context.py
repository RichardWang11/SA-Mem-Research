"""Ablate the LME-S reader's memory budget, block selection and passage granularity."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import fcntl
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from experiments import evaluate_lme100_fresh as fresh
from experiments.evaluate_transfer_c import qa_request, qa_result
from experiments.halumem_topic_fixed10.runtime import (
    API, is_content_filter, read_json, read_jsonl, run_jobs, write_json, write_jsonl,
)

ARMS = ("a", "b", "c", "d")
PAIRS = (("a", "b"), ("b", "c"), ("c", "d"))
OUTPUT = fresh.OUTPUT.with_name("lme100_context_ablation")
ROUTE = "https://api.relayrouter.ai/v1"
METRICS = ("correct", "context_complete", "context_sessions_complete", "memory_tokens",
           "prompt_tokens", "memory_count", "context_replay_ms")


def candidate_windows(session, block, tokenizer):
    """Track each reranker line's offset within its original user message."""
    messages = [(i, msg["text"]) for i, msg in fresh.rebuild.block_messages(session, block).items()
                if msg["role"] == "user"]
    text = "\n".join(body for _, body in messages)
    starts = []
    pos = 0
    for _, body in messages:
        starts.append(pos)
        pos += len(body) + 1

    source_lines = []
    pos = 0
    for line in text.splitlines(keepends=True):
        owner = bisect_right(starts, pos) - 1
        source_lines.append((messages[owner][0], pos - starts[owner]))
        pos += len(line)
    windows = fresh.rerank.passage_window_lines("Dialogue:\n" + text, tokenizer)
    return text, [window for window, _ in windows], [
        [source_lines[index] for index in lines] for _, lines in windows
    ]


def fragment_passage(session, window, source_lines, start, end, seen):
    """Map the winning tokenized span to original messages and adjacent replies."""
    spans = {}
    offset = len("Dialogue:\n")
    for line, (index, source_start) in zip(window.split("\n")[1:], source_lines, strict=True):
        left, right = max(start, offset), min(end, offset + len(line))
        if left < right:
            first = source_start + left - offset
            last = source_start + right - offset
            spans[index] = (spans.get(index, (first, last))[0], last)
        offset += len(line) + 1

    excerpts = {}
    for index, (first, last) in spans.items():
        text = session.messages[index - 1]["text"]
        content = text[first:last]
        if content.strip():
            excerpts[index] = (content, not (text[:first].strip() or text[last:].strip()))
            if index < len(session.messages) and session.messages[index]["role"] == "assistant":
                excerpts[index + 1] = (session.messages[index]["text"], True)

    lines = []
    sources, complete = set(), set()
    for index, (body, whole) in sorted(excerpts.items()):
        key = (session.session_id, index)
        if key in seen:
            continue
        msg = session.messages[index - 1]
        stamp = msg["time"] if msg["time"] != "Unknown" else session.start
        lines.append(f"{stamp} {msg['role']}: {body}")
        sources.add(key)
        if whole:
            complete.add(key)
    passage = "\n".join([f"Session window: {session.start} -> {session.end}", *lines]) if lines else ""
    return passage, sources, complete


def query_term_hits(question, texts):
    terms = " ".join(fresh.htm.lexical_terms(question))
    hits = {i: set() for i in texts}
    if not terms:
        return set(), hits
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute(f"CREATE VIRTUAL TABLE docs USING fts5(body, tokenize='{fresh.htm.TOKENIZER}')")
        connection.execute("CREATE VIRTUAL TABLE words USING fts5vocab(docs, 'instance')")
        connection.executemany("INSERT INTO docs(rowid, body) VALUES (?, ?)", [(0, terms), *texts.items()])
        query_terms = {term for term, in connection.execute("SELECT term FROM words WHERE doc = 0")}
        for term, i in connection.execute("SELECT DISTINCT term, doc FROM words WHERE doc != 0"):
            if term in query_terms:
                hits[i].add(term)
        return query_terms, hits


def choose_blocks(ordered, entries, question, texts):
    if not ordered:
        return []
    query_terms, hits = query_term_hits(question, texts)
    rank = {i: j for j, i in enumerate(ordered)}
    seen, covered, sessions = set(), set(), set()
    remaining = list(ordered)
    selected = []
    while remaining and len(selected) < fresh.replay.READER_K:
        def priority(i):
            relevance = 1 - rank[i] / max(len(ordered) - 1, 1)
            gain = len(hits[i] - covered) / max(len(query_terms), 1)
            new_session = entries[i][0].session_id not in sessions
            return (0.7 * relevance + 0.2 * gain + 0.1 * new_session, -rank[i])

        i = max(remaining, key=priority) if selected else remaining[0]
        remaining.remove(i)
        session, block = entries[i][:2]
        _, sources = fresh.context_passage(session, block, seen)
        if sources:
            selected.append(i)
            covered.update(hits[i])
            sessions.add(session.session_id)
            seen.update(sources)
    return selected


def pack(ordered, entries, fragments=None):
    passages, ids = [], []
    seen, complete = set(), set()
    for i in ordered:
        session, block = entries[i][:2]
        if fragments is None:
            passage, sources = fresh.context_passage(session, block, seen)
            whole = sources
        else:
            passage, sources, whole = fragment_passage(session, *fragments[i], seen)
        if passage:
            ids.append(block["block_id"])
            passages.append(passage)
            seen.update(sources)
            complete.update(whole)
            if len(ids) == fresh.replay.READER_K:
                break
    context = "\n\n".join(passages)
    return context, ids, len(fresh.replay.ENCODING.encode_ordinary(context)), complete, seen - complete


def arm_result(qa, packed, total_ms):
    context, ids, tokens, turns, partial = packed
    complete, recall, _ = fresh.coverage(qa, turns)
    _, _, sessions = fresh.coverage(qa, turns | partial)
    return dict(context=context, context_ids=ids, memory_tokens=tokens, memory_count=len(ids),
                context_turns=sorted(turns), partial_context_turns=sorted(partial),
                context_complete=complete, context_recall=recall, context_sessions_complete=sessions,
                context_replay_ms=total_ms, prompt_tokens=None, correct=None)


def compare_contexts(row, history, model):
    old = row[fresh.ARM]
    started = perf_counter()
    entries, texts, windows, provenance = {}, {}, {}, {}
    for i, block_id in enumerate(old["candidate_ids"], 1):
        session, block = history[block_id]
        texts[i], windows[i], provenance[i] = candidate_windows(session, block, model.tokenizer)
        entries[i] = (session, block, texts[i], None)
    spans = {}
    scores = model.score(row["question"], entries, windows, spans=spans)
    ordered = sorted(entries, key=scores.__getitem__, reverse=True)
    shared_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    context, ids, tokens, turns = fresh.pack_context(ordered, entries)
    historical_ms = shared_ms + (perf_counter() - started) * 1000
    expected = (old["context"], old["context_ids"], old["memory_tokens"], old["context_turns"])
    if (context, ids, tokens, [list(turn) for turn in sorted(turns)]) != expected:
        raise ValueError(f"Historical A context mismatch for {row['id']}")
    if fresh.coverage(row, turns) != (old["context_complete"], old["context_recall"],
                                      old["context_sessions_complete"]):
        raise ValueError(f"Historical A coverage mismatch for {row['id']}")
    row["a"] = {**row.pop(fresh.ARM), "context_replay_ms": historical_ms, "partial_context_turns": []}

    started = perf_counter()
    packed_b = pack(ordered, entries)
    row["b"] = arm_result(row, packed_b, shared_ms + (perf_counter() - started) * 1000)

    started = perf_counter()
    selected = choose_blocks(ordered, entries, row["question"], texts)
    selection_ms = (perf_counter() - started) * 1000
    row["complementary_block_ids"] = [entries[i][1]["block_id"] for i in selected]

    started = perf_counter()
    packed_c = pack(selected, entries)
    row["c"] = arm_result(row, packed_c, shared_ms + selection_ms + (perf_counter() - started) * 1000)

    started = perf_counter()
    fragments = {}
    for i in selected:
        number, first, last = spans[i]
        fragments[i] = (windows[i][number], provenance[i][number], first, last)
    packed_d = pack(selected, entries, fragments)
    row["d"] = arm_result(row, packed_d, shared_ms + selection_ms + (perf_counter() - started) * 1000)
    return row


def load_histories(source, manifest, rows, *, arm=fresh.ARM, block_ids="candidate_ids"):
    needed = {row["id"]: set(row[arm][block_ids]) for row in rows}
    histories = defaultdict(dict)
    for shard in manifest["groups"]:
        directory = source / shard
        cohort = read_json(directory / "cohort.json")
        sessions = {(s.user_id, s.session_id): s for s in fresh.rebuild.load_sessions(cohort, fresh.DATASET)}
        for block in fresh.rebuild.read_rows(directory / "m1/final_boxes_content.jsonl"):
            user = block["user_id"]
            if block["block_id"] in needed.get(user, ()):
                session = sessions[user, block["coverage"]["session_id"]]
                histories[user][block["block_id"]] = (session, block)
    return histories


def offline(source, output, model_dir):
    manifest = read_json(source / "manifest.json")
    archive = source / "evaluation"
    rows = read_jsonl(archive / "per_question.jsonl")
    expected = {qid for group in manifest["groups"].values() for qid in group}
    if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
        raise ValueError("The historical evaluation must cover the complete cohort")
    historical_settings = read_json(archive / "retrieval_settings.json")["reranker"]
    historical = read_json(archive / "summary.json")
    models = dict.fromkeys(("reader", "judge"), fresh.replay.MODEL)
    if historical["status"] != "complete" or historical["models"] != models:
        raise ValueError("Expected a completed historical evaluation with the same reader and judge")
    a_cache = cached_requests(archive)
    for row in rows:
        for phase in ("reader", "judge"):
            request = qa_request(fresh.DATASET, phase, row, fresh.ARM)
            result = a_cache.get((phase, request_key(request)), {})
            keys = ("answer", "prompt_tokens") if phase == "reader" else ("correct",)
            if any(key not in result or result[key] != row[fresh.ARM][key] for key in keys):
                raise ValueError(f"Historical {phase} request or result mismatch for {row['id']}")
    model = fresh.rerank.LocalReranker(model_dir, historical_settings["device"], historical_settings["batch_size"])
    histories = load_histories(source, manifest, rows)
    for count, row in enumerate(rows, 1):
        compare_contexts(row, histories[row["id"]], model)
        if count % 10 == 0 or count == len(rows):
            print(f"Verified A and packed B/C/D for {count}/{len(rows)} questions", flush=True)
    settings = {"source": str(source), "reranker": model.metadata, "model": fresh.replay.MODEL,
                "api_route": ROUTE, "judge_protocol": "LongMemEval yes/no",
                "candidate_k": manifest["candidate_k"], "reader_k": fresh.replay.READER_K,
                "memory_budget": {"a": fresh.rerank.BUDGET, "b": None, "c": None, "d": None},
                "retrieval_timing": "cached Top-40 to packed context, including MiniLM with source offsets"}
    write_jsonl(output / "contexts.jsonl", rows)
    write_json(output / "settings.json", settings)
    return rows, settings


def request_key(request):
    return json.dumps(request, ensure_ascii=False, sort_keys=True)


def cached_requests(*directories):
    records = {}
    for directory in directories:
        for record in read_jsonl(directory / "api_calls.jsonl"):
            if not record.get("ok") or record["base_url"] != ROUTE:
                continue
            phase = record["phase"]
            if phase not in ("reader", "judge"):
                continue
            choices = record["response"]["choices"]
            if not choices:
                continue
            content = choices[0]["message"]["content"]
            try:
                result = qa_result(fresh.DATASET, phase, content, record["input_tokens"])
            except ValueError:
                continue
            records[phase, request_key(record["request"])] = result
    return records


def plan_requests(rows, phase, cache, arms=ARMS[1:]):
    jobs = {}
    for row in rows:
        for arm in arms:
            item = row[arm]
            if phase == "judge" and "answer" not in item:
                continue
            request = qa_request(fresh.DATASET, phase, row, arm)
            key = request_key(request)
            if (phase, key) in cache:
                item.update(cache[phase, key])
                item[f"{phase}_reused"] = True
                continue
            job = jobs.setdefault(key, {"job_id": f"{row['id']}:{arm}", "request": request, "items": []})
            job["items"].append(item)
    return list(jobs.values())


def run_phase(output, rows, phase, cache, workers, arms=ARMS[1:]):
    path = output / f"{phase}.jsonl"
    api = API(output)
    jobs = plan_requests(rows, phase, cache, arms=arms)

    def call(job):
        request = job["request"]
        try:
            result = api.call("chat", phase, job["job_id"], **request)
        except RuntimeError as error:
            original = error.__cause__
            detail = str(original).lower()
            if is_content_filter(original):
                return {"failure": {"reason": "content_filter"}}
            if (getattr(original, "code", None) == "context_length_exceeded"
                    or (getattr(original, "status_code", None) in (400, 413)
                        and any(marker in detail for marker in
                                ("maximum context length", "context length exceeded", "too many tokens",
                                 "context window", "request entity too large")))):
                return {"failure": {"reason": "context_length_exceeded",
                                    "request_text_tokens": len(fresh.replay.ENCODING.encode_ordinary(
                                        request["messages"][0]["content"]))}}
            raise
        return qa_result(fresh.DATASET, phase, result.choices[0].message.content,
                         result.usage.prompt_tokens if result.usage else None)

    try:
        run_jobs(path, jobs, call, workers)
    finally:
        receipts = {r["job_id"]: r for r in read_jsonl(path)}
        for job in jobs:
            receipt = receipts.get(job["job_id"])
            if not receipt:
                continue
            if not receipt["ok"] or "failure" in receipt:
                failure = receipt.get("failure") or {"reason": receipt["error_type"]}
                for item in job["items"]:
                    item[f"{phase}_failure"] = failure
                continue
            fields = {k: v for k, v in receipt.items() if k not in ("job_id", "ok")}
            for index, item in enumerate(job["items"]):
                item.update(fields)
                item[f"{phase}_reused"] = index > 0


def distribution(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "max": float(max(values))}


def paired(items, low, high, metric):
    values = [(row[low].get(metric), row[high].get(metric)) for row in items]
    delta = np.asarray([float(b) - float(a) for a, b in values if a is not None and b is not None])
    if not len(delta):
        return {"n": 0}
    bootstrap = np.random.default_rng(fresh.SEED).choice(delta, size=(10000, len(delta))).mean(axis=1)
    return {"n": len(delta), "mean_delta": float(delta.mean()),
            "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            "increased": int(sum(delta > 0)), "decreased": int(sum(delta < 0)),
            "unchanged": int(sum(delta == 0))}


def summarize(rows, settings, estimate):
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["kind"], []).append(row)
    results = {}
    for group, items in groups.items():
        arms = {}
        for arm in ARMS:
            values = [row[arm] for row in items]
            result = {metric: distribution([r[metric] for r in values if r.get(metric) is not None])
                      for metric in ("memory_tokens", "prompt_tokens", "memory_count", "context_replay_ms")}
            for metric in ("correct", "context_complete", "context_sessions_complete"):
                observed = [r[metric] for r in values if r.get(metric) is not None]
                result[metric] = {"count": sum(observed), "denominator": len(observed)}
            result["over_4000"] = sum(r["memory_tokens"] > fresh.rerank.BUDGET for r in values)
            result["failed_ids"] = [row["id"] for row in items
                                    if row[arm].get("reader_failure") or row[arm].get("judge_failure")]
            arms[arm] = result
        results[group] = {"questions": len(items), "arms": arms, "paired": {
            f"{high}-{low}": {metric: paired(items, low, high, metric) for metric in METRICS}
            for low, high in PAIRS}}
    total = len(rows) * len(ARMS)
    judged = sum(row[arm]["correct"] is not None for row in rows for arm in ARMS)
    return {**settings, "status": "complete" if judged == total else "qa_pending",
            "judged": judged, "expected": total, "new_calls_estimate": estimate, "groups": results}


def publish(output, rows, settings, estimate):
    write_jsonl(output / "per_question.jsonl", rows)
    summary = summarize(rows, settings, estimate)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("offline", "qa"))
    parser.add_argument("--source-dir", type=Path, default=fresh.OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    if output == source or output.is_relative_to(source):
        parser.error("Choose an output directory outside the historical results")
    output.mkdir(parents=True, exist_ok=True)
    try:
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            contexts, settings_path = output / "contexts.jsonl", output / "settings.json"
            if contexts.exists() and settings_path.exists():
                settings = read_json(settings_path)
                if settings["source"] != str(source):
                    raise ValueError("Use the original --source-dir or choose a new output directory")
                if args.reranker_model_dir and str(args.reranker_model_dir.resolve()) != settings["reranker"]["model"]:
                    raise ValueError("Use the original reranker or choose a new output directory")
                rows = read_jsonl(contexts)
            elif args.stage == "offline":
                rows, settings = offline(source, output, args.reranker_model_dir)
            else:
                raise ValueError("Run the offline stage before qa")
            cache = cached_requests(source / "evaluation", output)
            readers = plan_requests(rows, "reader", cache)
            judges = plan_requests(rows, "judge", cache)
            estimate = {"reader": len(readers), "judge_upper_bound": len(judges) + len(readers)}
            print(json.dumps(estimate), flush=True)
            try:
                if args.stage == "qa":
                    run_phase(output, rows, "reader", cache, args.workers)
                    run_phase(output, rows, "judge", cache, args.workers)
            finally:
                summary = publish(output, rows, settings, estimate)
                print(f"{summary['judged']}/{summary['expected']} judgments. Summary: {output / 'summary.json'}",
                      flush=True)
            if args.stage == "qa" and summary["status"] != "complete":
                raise ValueError("QA is incomplete. See per_question.jsonl and api_calls.jsonl")
    except BlockingIOError:
        parser.exit(1, f"Another process is running in {output}\n")
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
