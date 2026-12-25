"""Build and evaluate a fresh, stratified 100-question LongMemEval-S cohort."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
from pathlib import Path
from random import Random
from statistics import mean, median
import subprocess
import sys
from time import perf_counter, sleep

from numpy import percentile
from openai import APIConnectionError

from experiments import evaluate_locomo_htm as htm
from experiments import evaluate_locomo_rerank as rerank
from experiments import evaluate_m0_m1 as replay
from experiments import rebuild_memblock as rebuild
from experiments.evaluate_lme100 import segment
from experiments.evaluate_transfer_c import run_phase
from experiments.halumem_topic_fixed10.runtime import API, read_json, write_json, write_jsonl

DATASET = "longmemeval"
DATA = replay.ROOT / "data/longmemeval_s_cleaned.json"
OUTPUT = replay.ROUND / "lme100_fresh"
SEED = 20261223
COUNT = 100
SHARDS = tuple(f"shard_{i}" for i in range(4))
ARM = "c_user"
TOP_K = 40


def question_size(sample):
    return sum(map(len, sample["haystack_sessions"]))


def stratified_sample(samples):
    by_kind = defaultdict(list)
    for row in samples:
        sessions = row["haystack_session_ids"]
        if len(set(sessions)) == len(sessions):
            by_kind[row["question_type"]].append(row)
    eligible = sum(map(len, by_kind.values()))
    if eligible < COUNT:
        raise ValueError(f"Expected at least {COUNT} eligible LongMemEval-S histories, found {eligible}")
    quotas = {kind: divmod(COUNT * len(items), eligible) for kind, items in by_kind.items()}
    missing = COUNT - sum(count for count, _ in quotas.values())
    extra = set(sorted(quotas, key=lambda kind: (-quotas[kind][1], kind))[:missing])
    random = Random(SEED)
    chosen = []
    for kind in sorted(by_kind):
        ordered = sorted(by_kind[kind], key=lambda row: row["question_id"])
        chosen.extend(random.sample(ordered, quotas[kind][0] + (kind in extra)))
    return chosen, eligible


def write_cohort(directory, samples):
    raw_slice = directory / "data.json"
    write_json(raw_slice, samples)
    cases = [{"question_id": r["question_id"], "question_type": r["question_type"],
              "sessions": len(r["haystack_sessions"])} for r in samples]
    write_json(directory / "cohort.json", {
        "LongMemEval_S": {"path": str(raw_slice), "cases": cases, "archive": str(directory / "frozen")},
    })


def prepare(output, source):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["raw_dataset"] != str(source):
            raise ValueError("Choose a new output directory to change the input dataset")
        return manifest
    raw = read_json(source)
    chosen, eligible = stratified_sample(raw)
    del raw
    pilot = [min((r for r in chosen if r["question_type"] == kind),
                 key=lambda row: (question_size(row), row["question_id"]))
             for kind in ("single-session-assistant", "temporal-reasoning")]
    pilot_ids = {r["question_id"] for r in pilot}
    remaining = [r for r in chosen if r["question_id"] not in pilot_ids]
    groups = {"pilot": pilot, **{name: remaining[i::len(SHARDS)] for i, name in enumerate(SHARDS)}}
    for name, samples in groups.items():
        write_cohort(output / name, samples)
    manifest = {
        "raw_dataset": str(source), "eligible_histories": eligible,
        "excluded_duplicate_session_ids": True, "seed": SEED, "questions": len(chosen),
        "question_types": dict(sorted(Counter(r["question_type"] for r in chosen).items())),
        "sessions": sum(len(r["haystack_sessions"]) for r in chosen),
        "turns": sum(map(question_size, chosen)),
        "segmentation_requests_upper_bound": sum(max(len(turns) - 2, 0)
                                                 for r in chosen for turns in r["haystack_sessions"]),
        "groups": {k: [r["question_id"] for r in v] for k, v in groups.items()},
        "model": replay.MODEL, "api_route": "relayrouter", "index_role": "user",
        "reader_roles": ["user", "assistant"], "candidate_k": TOP_K, "reader_k": replay.READER_K,
        "memory_budget": rerank.BUDGET,
    }
    write_json(manifest_path, manifest)
    return manifest


def extract_with_retry(api, model, session, block, usage_path):
    delays = (5, 10, 20, 40, 60)
    for attempt in range(len(delays) + 1):
        try:
            return rebuild.extract_block(api.connection("chat"), model, session, block, usage_path)
        except RuntimeError as error:
            if not isinstance(error.__cause__, APIConnectionError):
                raise
            api.reset_connection("chat")
            if attempt == len(delays):
                raise
            delay = delays[attempt]
            print(f"M1 connection interrupted for {session.user_id}/{session.session_id} "
                  f"block {block['block_id']}; reconnecting in {delay}s ({attempt + 1}/6)", flush=True)
            sleep(delay)


def build(directory):
    if not (directory / "frozen/final_boxes_content.jsonl").exists():
        path = directory / "segment_timing.json"
        previous = read_json(path)["wall_seconds"] if path.exists() else 0
        started = perf_counter()
        try:
            segment(directory, fresh=True)
        finally:
            write_json(path, {"wall_seconds": previous + perf_counter() - started})
    args = argparse.Namespace(cohort=directory / "cohort.json", dataset=DATASET,
                              output_dir=directory / "m1", llm_model=rebuild.MODEL,
                              api_route="relayrouter", resume=True, limit_sessions=None)
    api = API(directory)
    try:
        stats = rebuild.rebuild(args, api, extract=extract_with_retry)
    finally:
        api.reset_connection("chat")
    print(f"{directory.name} M1: {stats}", flush=True)


def launch_builds(output, names):
    running = []
    started = perf_counter()
    try:
        for name in names:
            stats_path = output / name / "m1/build_stats.json"
            if stats_path.exists():
                stats = read_json(stats_path)
                if stats["sessions_completed"] == stats["sessions_total"]:
                    continue
            log = output / name / "build.log"
            with log.open("a", encoding="utf-8") as handle:
                process = subprocess.Popen(
                    [sys.executable, "-B", "-m", "experiments.evaluate_lme100_fresh",
                     "build", "--output-dir", str(output), "--group", name],
                    stdout=handle, stderr=subprocess.STDOUT,
                )
            running.append((process, log))
            print(f"{name}: PID {process.pid}, log {log}", flush=True)
        failures = [str(log) for process, log in running if process.wait()]
        if failures:
            raise RuntimeError(f"Build incomplete. Rerun to resume. Logs: {', '.join(failures)}")
    finally:
        for process, _ in running:
            if process.poll() is None:
                process.terminate()
                process.wait()
        if running:
            stage = "pilot" if names == ("pilot",) else "remaining"
            timing = output / f"{stage}_build_timing.json"
            previous = read_json(timing)["wall_seconds"] if timing.exists() else 0
            write_json(timing, {"wall_seconds": previous + perf_counter() - started})


def history_passages(session, block):
    """Return the user text and provenance derived from the raw message roles."""
    messages = rebuild.block_messages(session, block)
    users = {i: msg for i, msg in messages.items() if msg["role"] == "user"}
    if not users:
        return None
    valid_times = []
    for event in block["events"]:
        md = event["time_metadata"]
        if (event.get("time_source_id") in users and set(event["source_ids"]).issubset(users)
                and md.get("startTime") and md.get("endTime")):
            valid_times.append((md["startTime"], md["endTime"]))
    temporal = dict(block["temporal_index"],
                    block_event_start_time=min((a for a, _ in valid_times), default="Unknown"),
                    block_event_end_time=max((b for _, b in valid_times), default="Unknown"))
    text = "\n".join(msg["text"] for msg in users.values())
    return text, {**block, "temporal_index": temporal}


def context_passage(session, block, seen):
    messages = rebuild.block_messages(session, block)
    last = block["coverage"]["end_idx"]
    if (last < len(session.messages) and messages[last]["role"] == "user"
            and session.messages[last]["role"] == "assistant"):
        messages[last + 1] = session.messages[last]
    lines = []
    sources = set()
    for index, msg in messages.items():
        key = (session.session_id, index)
        if key in seen:
            continue
        stamp = msg["time"] if msg["time"] != "Unknown" else session.start
        lines.append(f"{stamp} {msg['role']}: {msg['text']}")
        sources.add(key)
    if not lines:
        return "", sources
    return "\n".join([f"Session window: {session.start} -> {session.end}", *lines]), sources


def pack_context(ordered, entries, *, memory_budget=rerank.BUDGET):
    context = ""
    selected = []
    seen = set()
    tokens = 0
    for index in ordered:
        session, block, _, _ = entries[index]
        passage, sources = context_passage(session, block, seen)
        if not passage:
            continue
        proposed = "\n\n".join(filter(None, (context, passage)))
        size = len(replay.ENCODING.encode_ordinary(proposed))
        if memory_budget is None or size <= memory_budget:
            context, tokens = proposed, size
            selected.append(block["block_id"])
            seen.update(sources)
            if len(selected) == replay.READER_K:
                break
    return context, selected, tokens, seen


def coverage(qa, turns):
    sessions = {sid for sid, _ in turns}
    present = sessions | {f"{sid}:{i}" for sid, i in turns}
    gold = set(qa["targets"])
    return (gold <= present if gold else None,
            len(gold & present) / len(gold) if gold else None,
            set(qa["gold_sessions"]) <= sessions if qa["gold_sessions"] else None)


def retrieve_question(qa, history, index_path, model, *, memory_budget=rerank.BUDGET):
    started = perf_counter()
    entries = []
    for session, block in history:
        passages = history_passages(session, block)
        if passages is not None:
            entries.append((session, block, *passages))
    entries.sort(key=lambda item: item[1]["block_id"])
    index = replay.TemporalIndex()
    index.build_from_blocks([entry[3] for entry in entries])
    bm25_started = perf_counter()
    bm25 = htm.BM25(index_path, [entry[2] for entry in entries])
    bm25_seconds = perf_counter() - bm25_started
    reference = datetime.fromisoformat(rebuild.normalize_time(qa["as_of"])).replace(tzinfo=None)
    try:
        query_started = perf_counter()
        directive = replay.FastParser.try_parse(qa["question"], reference)
        pool, _, _ = replay.candidate_pool(set(range(len(entries))), index, directive)
        ranked = bm25.rank(qa["question"], pool)
        candidates = htm.unique_prefix(min(TOP_K, len(pool)), ranked, sorted(pool))
        windows = {i: rerank.passage_windows("Dialogue:\n" + entries[i][2], model.tokenizer)
                   for i in candidates}
        scores = model.score(qa["question"], candidates, windows)
        ordered = sorted(candidates, key=scores.__getitem__, reverse=True)
        context, selected, tokens, context_turns = pack_context(ordered, entries, memory_budget=memory_budget)
        retrieval_ms = (perf_counter() - query_started) * 1000
    finally:
        bm25.connection.close()
    candidate_turns = {(entries[i][0].session_id, j) for i in candidates
                       for j in rebuild.block_messages(entries[i][0], entries[i][1])}
    result = {
        "context": context, "context_ids": selected, "memory_tokens": tokens,
        "memory_count": len(selected), "candidate_ids": [entries[i][1]["block_id"] for i in candidates],
        "context_turns": sorted(context_turns), "retrieval_ms": retrieval_ms,
        "prompt_tokens": None, "correct": None,
    }
    for stage, sources in (("candidate", candidate_turns), ("context", context_turns)):
        complete, recall, sessions_complete = coverage(qa, sources)
        result.update({f"{stage}_complete": complete, f"{stage}_recall": recall,
                       f"{stage}_sessions_complete": sessions_complete})
    measurement = {"index_bytes": index_path.stat().st_size, "bm25_build_seconds": bm25_seconds,
                   "indexed_blocks": len(entries), "retrieval_with_index_ms": (perf_counter() - started) * 1000}
    return {**qa, "dataset": DATASET, "reference_date": reference.isoformat(), ARM: result,
            "index": measurement}


def retrieve_group(directory, output, model, *, memory_budget=rerank.BUDGET):
    cohort = read_json(directory / "cohort.json")
    questions = list(replay.question_cases(cohort, DATASET, paired_only=False))
    paths = {qa["id"]: output / "retrieval" / f"{qa['id']}.json" for qa in questions}
    pending = {qid for qid, path in paths.items() if not path.exists()}
    if pending:
        histories = defaultdict(list)
        sessions = {(s.user_id, s.session_id): s for s in rebuild.load_sessions(cohort, DATASET)
                    if s.user_id in pending}
        for block in rebuild.read_rows(directory / "m1/final_boxes_content.jsonl"):
            uid = block["user_id"]
            if uid in pending:
                session = sessions[uid, block["coverage"]["session_id"]]
                histories[uid].append((session, block))
        for qa in questions:
            qid = qa["id"]
            if qid in pending:
                index_path = output / "index" / f"{qid}.sqlite"
                write_json(paths[qid], retrieve_question(qa, histories[qid], index_path, model,
                                                         memory_budget=memory_budget))
                print(f"Retrieved {qid} ({qa['kind']})", flush=True)
    return [read_json(path) for path in paths.values()]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"]].append(row[ARM])
    groups["all"] = [r[ARM] for r in rows]
    result = {}
    for kind, items in sorted(groups.items()):
        counts = {}
        for key in ("correct", "candidate_complete", "context_complete",
                    "candidate_sessions_complete", "context_sessions_complete"):
            values = [item[key] for item in items if item[key] is not None]
            counts[key] = {"count": sum(values), "denominator": len(values),
                           "pct": 100 * mean(values) if values else None}
        inputs = [item["prompt_tokens"] for item in items if item["prompt_tokens"] is not None]
        times = [item["retrieval_ms"] for item in items]
        result[kind] = {
            "questions": len(items), **counts,
            "prompt_tokens_mean": mean(inputs) if inputs else None,
            "prompt_tokens_missing": len(items) - len(inputs),
            "memory_tokens_mean": mean(item["memory_tokens"] for item in items),
            "memory_count_mean": mean(item["memory_count"] for item in items),
            "retrieval_ms_p50": median(times), "retrieval_ms_p95": float(percentile(times, 95)),
        }
    return result


def build_summary(output, names):
    token_totals = dict(requests=0, failed=0, usage_missing=0, prompt_tokens=0,
                        completion_tokens=0, api_elapsed_seconds=0, summed_worker_wall_seconds=0)
    splitting = dict(token_totals)
    extraction = dict(token_totals, blocks=0, events=0, content_filtered_blocks=0,
                      sessions_completed=0, memblock_bytes=0)
    for name in names:
        directory = output / name
        timing = read_json(directory / "segment_timing.json")
        splitting["summed_worker_wall_seconds"] += timing["wall_seconds"]
        api_log = directory / "api_calls.jsonl"
        for row in rebuild.read_rows(api_log) if api_log.exists() else ():
            splitting["requests"] += 1
            splitting["failed"] += not row["ok"]
            splitting["usage_missing"] += row.get("input_tokens") is None or row.get("output_tokens") is None
            splitting["prompt_tokens"] += row.get("input_tokens") or 0
            splitting["completion_tokens"] += row.get("output_tokens") or 0
            splitting["api_elapsed_seconds"] += row["seconds"]
        stats = read_json(directory / "m1/build_stats.json")
        for key in extraction:
            source_key = {"requests": "chat_requests", "failed": "chat_failed",
                          "summed_worker_wall_seconds": "wall_seconds",
                          "memblock_bytes": "index_bytes"}.get(key, key)
            extraction[key] += stats[source_key]
    return {"segmentation": splitting, "m1_extraction": extraction}


def evaluation_settings(output, model):
    qa_output = output / "evaluation"
    (qa_output / "index").mkdir(parents=True, exist_ok=True)
    settings_path = qa_output / "retrieval_settings.json"
    settings = {"reranker": model.metadata, "tokenizer": htm.TOKENIZER, "arm": ARM}
    if settings_path.exists() and read_json(settings_path) != settings:
        raise ValueError("Resume with the original reranker settings or use a new output directory")
    write_json(settings_path, settings)
    return settings


def evaluate(output, names, model, settings, suffix):
    qa_output = output / "evaluation"
    rows = [row for name in names for row in retrieve_group(output / name, qa_output, model)]
    try:
        for phase in ("reader", "judge"):
            run_phase(DATASET, qa_output, rows, phase, 4, arms=(ARM,))
    finally:
        write_jsonl(qa_output / f"per_question{suffix}.jsonl", rows)
        groups = summarize(rows)
        summary = {
            **settings, "judge_protocol": "LongMemEval yes/no", "groups": groups,
            "status": "complete" if groups["all"]["correct"]["denominator"] == len(rows) else "qa_pending",
            "models": {"reader": replay.MODEL, "judge": replay.MODEL},
            "bm25_index_bytes": sum(r["index"]["index_bytes"] for r in rows),
            "bm25_index_build_seconds": sum(r["index"]["bm25_build_seconds"] for r in rows),
            "parallel_construction_wall_seconds": {
                stage: read_json(timing)["wall_seconds"]
                for stage in (("pilot",) if suffix else ("pilot", "remaining"))
                if (timing := output / f"{stage}_build_timing.json").exists()
            },
            "construction": build_summary(output, names),
        }
        path = qa_output / f"summary{suffix}.json"
        write_json(path, summary)
        print(f"{len(rows)} questions, {summary['status']}. Summary: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "pilot", "run", "build"))
    parser.add_argument("--dataset-file", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--group", choices=("pilot", *SHARDS), help="Worker group for the build stage")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.stage == "build":
        if not args.group:
            parser.error("build requires --group")
        build(output / args.group)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A run already holds {output / '.lock'}\n")
        try:
            manifest = prepare(output, args.dataset_file.resolve())
            print({k: v for k, v in manifest.items() if k != "groups"}, flush=True)
            if args.stage == "prepare":
                return
            model = rerank.LocalReranker(args.reranker_model_dir, "cpu", 16)
            settings = evaluation_settings(output, model)
            launch_builds(output, ("pilot",))
            evaluate(output, ("pilot",), model, settings, "_pilot")
            if args.stage == "run":
                launch_builds(output, SHARDS)
                evaluate(output, ("pilot", *SHARDS), model, settings, "")
        except (ValueError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
