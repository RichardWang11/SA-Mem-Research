"""Rebuild SA-Mem blocks with a single extraction request per frozen block."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

from openai import BadRequestError, OpenAI

from build_prompts import PROMPT_MEMBLOCK_M1
from memblock_extractor import (
    _coerce_temporal_type, _try_load_dotenv, infer_event_type, to_iso8601_if_possible,
)
from retrieval.query_pasing_byllm import _find_time_match, _parse_date_expr


ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-4o-mini"
ARCHIVES = {
    "locomo": ("locomo-all-user",),
    "halumem": ("halu-2e36c193",),
    "longmemeval": ("longmemeval_s_gpt_merged_b1", "longmemeval_s_gpt_merged_b3"),
}


@dataclass
class Session:
    user_id: str
    session_id: str
    start: str
    end: str
    messages: list[dict]


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def json_line(data):
    return json.dumps(data, ensure_ascii=False) + "\n"


def normalize_time(value):
    result = to_iso8601_if_possible(str(value or "Unknown"))
    try:
        datetime.fromisoformat(result)
    except ValueError:
        return "Unknown"
    return result


def make_session(user_id, session_id, start, end, raw_messages):
    start, end = normalize_time(start), normalize_time(end)
    messages = []
    for row in raw_messages:
        timestamp = normalize_time(row.get("time") or row.get("timestamp"))
        message = {
            "role": row.get("speaker") or row.get("role"),
            "text": str(row.get("text", row.get("content", "")) or ""),
            "time": timestamp,
        }
        if row.get("dia_id"):
            message["dia_id"] = row["dia_id"]
        messages.append(message)
    return Session(str(user_id), session_id, start, end, messages)


def halumem_users(config):
    return config["users"] if "users" in config else (config,)


def archive_names(cohort, dataset):
    if dataset == "halumem" and "users" in cohort["HaluMem"]:
        return tuple(user["archive"] for user in halumem_users(cohort["HaluMem"]))
    if dataset == "longmemeval" and "archive" in cohort["LongMemEval_S"]:
        return (cohort["LongMemEval_S"]["archive"],)
    return ARCHIVES[dataset]


def load_sessions(cohort, dataset):
    if dataset == "locomo":
        config = cohort["LoCoMo"]
        raw = json.loads(Path(config["path"]).read_text(encoding="utf-8"))
        for case in config["conversations"]:
            uid = case["user_id"]
            sample = raw[uid]
            if sample["sample_id"] != case["sample_id"]:
                raise ValueError(f"LoCoMo conversation changed at index {uid}")
            conversation = sample["conversation"]
            keys = sorted((k for k in conversation if re.fullmatch(r"session_\d+", k)),
                          key=lambda k: int(k.removeprefix("session_")))
            for key in keys:
                start = conversation.get(f"{key}_start_time") or conversation.get(f"{key}_date_time")
                yield make_session(uid, key, start, conversation.get(f"{key}_end_time") or start,
                                   conversation[key])
    elif dataset == "halumem":
        config = cohort["HaluMem"]
        specs = halumem_users(config)
        wanted = {spec["uuid"] for spec in specs}
        users = {row["uuid"]: row for row in read_rows(Path(config["path"])) if row["uuid"] in wanted}
        for spec in specs:
            uid = spec["uuid"]
            last_session = max(case["session_index"] for case in spec["cases"])
            for index, session in enumerate(users[uid]["sessions"][:last_session + 1], start=1):
                yield make_session(uid, f"session_{index}", session["start_time"],
                                   session["end_time"], session["dialogue"])
    else:
        config = cohort["LongMemEval_S"]
        raw = json.loads(Path(config["path"]).read_text(encoding="utf-8"))
        samples = {row["question_id"]: row for row in raw}
        for case in config["cases"]:
            uid = case["question_id"]
            sample = samples[uid]
            for sid, timestamp, messages in zip(sample["haystack_session_ids"],
                                                 sample["haystack_dates"],
                                                 sample["haystack_sessions"], strict=True):
                yield make_session(uid, sid, timestamp, timestamp, messages)


def prepare_sessions(cohort, dataset):
    sessions = list(load_sessions(cohort, dataset))
    session_keys = {(session.user_id, session.session_id) for session in sessions}
    user_ids = {session.user_id for session in sessions}
    blocks_by_session = defaultdict(list)
    block_ids = set()
    for archive in archive_names(cohort, dataset):
        path = ROOT / "out" / archive / "final_boxes_content.jsonl"
        for block in read_rows(path):
            uid = str(block["user_id"])
            if uid not in user_ids:
                continue
            if (dataset == "longmemeval" and "archive" not in cohort["LongMemEval_S"]
                    and ((uid == "50635ada") != archive.endswith("_b3"))):
                continue
            coverage = block["coverage"]
            key = (uid, coverage["session_id"])
            bid = (uid, block["block_id"])
            if key not in session_keys or bid in block_ids:
                raise ValueError(f"Unexpected or duplicate frozen block {bid} in {key}")
            block_ids.add(bid)
            blocks_by_session[key].append(block)
    for session in sessions:
        key = (session.user_id, session.session_id)
        blocks = sorted(blocks_by_session[key], key=lambda b: b["coverage"]["start_idx"])
        next_index = 1
        for block in blocks:
            start, end = (block["coverage"][k] for k in ("start_idx", "end_idx"))
            if start != next_index or not start <= end <= len(session.messages):
                raise ValueError(f"Invalid frozen message span {start}–{end} in {key}")
            next_index = end + 1
        if next_index != len(session.messages) + 1:
            raise ValueError(f"Frozen blocks do not cover {key}")
        yield session, blocks


def event_bounds(expression, observation_time):
    if not expression:
        return None, None
    expression = expression.strip().strip(",.;")
    absolute = _parse_date_expr(expression)
    if absolute:
        return absolute[0].isoformat(), absolute[1].isoformat()

    anchor = None if observation_time == "Unknown" else datetime.fromisoformat(observation_time)
    match = _find_time_match(expression, anchor or datetime(2000, 1, 1))
    if (not match or match.span != (0, len(expression)) or match.is_fuzzy
            or match.boundary == "ANCHOR"):
        return None, None
    if match.kind == "ABSOLUTE" and not re.search(r"(?<!\d)\d{4}(?!\d)", expression):
        return None, None
    if match.kind != "ABSOLUTE" and anchor is None:
        return None, None
    if match.start and match.end and match.start > match.end:
        return None, None
    return match.start, match.end


def block_messages(session, block):
    coverage = block["coverage"]
    start, end = coverage["start_idx"], coverage["end_idx"]
    return dict(enumerate(session.messages[start - 1:end], start=start))


def source_index(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        return int(value)
    return None


def format_block(session, block, messages, response):
    topic, keywords, candidates = (response[k] for k in ("topic", "keywords", "events"))
    if (not isinstance(topic, str) or not isinstance(keywords, list)
            or not all(isinstance(word, str) for word in keywords)
            or not isinstance(candidates, list)):
        raise ValueError("Invalid topic, keywords or events in model output")

    block_id = block["block_id"]
    observed = session.end if session.end != "Unknown" else session.start
    events = []
    validation = Counter()
    for candidate in candidates:
        description = candidate.get("description") if isinstance(candidate, dict) else None
        if not isinstance(description, str) or not description.strip():
            validation["discarded_invalid_description"] += 1
            continue
        description = description.strip()
        raw_ids = candidate.get("source_ids")
        source_ids = [source_index(i) for i in (raw_ids if isinstance(raw_ids, list) else [raw_ids])]
        time_source_id = source_index(candidate.get("time_source_id"))
        if source_ids and all(i is not None and 1 <= i <= len(messages) and i not in messages
                              for i in source_ids):
            # The model used 1-based positions within this block.
            first_index = next(iter(messages))
            source_ids = [first_index + i - 1 for i in source_ids]
            if time_source_id is not None and 1 <= time_source_id <= len(messages):
                time_source_id = first_index + time_source_id - 1
            validation["repaired_block_relative_sources"] += 1
        if not source_ids or any(i not in messages for i in source_ids):
            validation["discarded_invalid_sources"] += 1
            continue
        source_ids = sorted(set(source_ids))
        event_type = _coerce_temporal_type(candidate.get("type"))
        if not event_type:
            event_type = infer_event_type(description)
            validation["inferred_event_type"] += 1
        time_metadata = {"observedTime": observed}
        expression = candidate.get("time_expression")
        if isinstance(expression, str) and expression.strip():
            expression = expression.strip()
            if (time_source_id not in source_ids
                    or expression.casefold() not in messages[time_source_id]["text"].casefold()):
                time_source_id = None
            time_metadata["originalExpression"] = expression
        else:
            if expression is not None and not isinstance(expression, str):
                validation["ignored_invalid_time_expression"] += 1
            time_source_id = None
        if time_source_id is not None:
            anchor_time = messages[time_source_id]["time"]
            if anchor_time == "Unknown":
                anchor_time = observed
            start, end = event_bounds(expression, anchor_time)
            if start is not None:
                time_metadata["startTime"] = start
            if end is not None:
                time_metadata["endTime"] = end
            if start or end:
                time_metadata["granularity"] = "day"
        event = {
            "event_id": f"{session.user_id}_{block_id}_e{len(events)}",
            "description": description,
            "event_temporal_type": event_type,
            "time_metadata": time_metadata,
            "source_ids": source_ids,
        }
        dia_ids = [messages[i]["dia_id"] for i in source_ids if "dia_id" in messages[i]]
        if dia_ids:
            event["source_dia_ids"] = dia_ids
        if time_source_id is not None:
            event["time_source_id"] = time_source_id
        events.append(event)

    # The existing block interval tree accepts closed ranges.
    ranges = [(md["startTime"], md["endTime"]) for event in events
              if (md := event["time_metadata"]).get("startTime") and md.get("endTime")]
    content = [f"Session window: {session.start} -> {session.end}"]
    for message in messages.values():
        timestamp = message["time"] if message["time"] != "Unknown" else session.start
        content.append(f"{timestamp} {message['role']}: {message['text']}")
    return {
        "user_id": session.user_id,
        "block_id": block_id,
        "coverage": block["coverage"],
        "temporal_index": {
            "sessionstart_time": session.start,
            "sessionend_time": session.end,
            "block_event_start_time": min((start for start, _ in ranges), default="Unknown"),
            "block_event_end_time": max((end for _, end in ranges), default="Unknown"),
        },
        "features": {
            "content_text": "\n".join(content),
            "topic_kw_text": " ".join([topic.strip(), ", ".join(keywords)]).strip(),
        },
        "events_count": len(events),
        "events": events,
        **({"event_validation": dict(validation)} if validation else {}),
    }


def extract_block(client, model, session, block, usage_path):
    messages = block_messages(session, block)
    dialogue = "\n".join(json_line({"id": index, "role": m["role"], "text": m["text"]}).rstrip()
                         for index, m in messages.items())
    receipt = {
        "stage": "build", "note": f"U{session.user_id}_B{block['block_id']}_M1",
        "session_id": session.session_id, "model": model,
        "in": None, "out": None, "status": "failed",
    }
    started = time.perf_counter()

    def preserve_filtered_block():
        receipt["status"] = "content_filtered"
        rebuilt = format_block(session, block, messages, {"topic": "", "keywords": [], "events": []})
        rebuilt["extraction_status"] = "content_filtered"
        print(f"Content filter on {receipt['note']}; preserved original dialogue", flush=True)
        return rebuilt

    try:
        result = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": PROMPT_MEMBLOCK_M1 + dialogue}],
            response_format={"type": "json_object"}, temperature=0,
        )
        if result.usage is not None:
            receipt.update({"in": result.usage.prompt_tokens, "out": result.usage.completion_tokens})
        receipt["response_model"] = result.model
        choice = result.choices[0]
        if choice.finish_reason == "content_filter":
            return preserve_filtered_block()
        if choice.finish_reason != "stop":
            raise ValueError(f"Incomplete model response ({choice.finish_reason})")
        response = json.loads(choice.message.content)
        rebuilt = format_block(session, block, messages, response)
        if "event_validation" in rebuilt:
            receipt["event_validation"] = rebuilt["event_validation"]
        receipt["status"] = "ok"
        return rebuilt
    except Exception as error:
        receipt["error"] = type(error).__name__
        receipt["status_code"] = getattr(error, "status_code", None)
        if isinstance(error, BadRequestError) and isinstance(error.body, dict):
            detail = error.body.get("error", error.body)
            if isinstance(detail, dict) and detail.get("code") == "content_filter":
                return preserve_filtered_block()
        raise RuntimeError(f"M1 failed on {receipt['note']} in {session.session_id}: {error}") from error
    finally:
        receipt["elapsed_seconds"] = time.perf_counter() - started
        with usage_path.open("a", encoding="utf-8") as stream:
            stream.write(json_line(receipt))


def write_atomic(path, lines):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.writelines(lines)
    temporary.replace(path)


def publish(output, checkpoints, elapsed):
    blocks = [row for checkpoint in checkpoints if checkpoint.exists() for row in read_rows(checkpoint)]
    final_path = output / "final_boxes_content.jsonl"
    write_atomic(final_path, (json_line(block) for block in blocks))
    usage_path = output / "token_stream.jsonl"
    new_usage = list(read_rows(usage_path)) if usage_path.exists() else []
    reused_path = output / "reused_token_stream.jsonl"
    reused = list(read_rows(reused_path)) if reused_path.exists() else []
    usage = reused + new_usage
    stats_path = output / "build_stats.json"
    previous = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    event_validation = Counter()
    for block in blocks:
        event_validation.update(block.get("event_validation", {}))
    summary = {
        "sessions_completed": sum(path.exists() for path in checkpoints),
        "sessions_total": len(checkpoints),
        "blocks": len(blocks),
        "events": sum(block["events_count"] for block in blocks),
        "content_filtered_blocks": sum(block.get("extraction_status") == "content_filtered" for block in blocks),
        "event_validation": dict(event_validation),
        "index_bytes": final_path.stat().st_size,
        "chat_requests": len(usage),
        "chat_failed": sum(row["status"] != "ok" for row in usage),
        "usage_missing": sum(row["in"] is None or row["out"] is None for row in usage),
        "prompt_tokens": sum(row["in"] or 0 for row in usage),
        "completion_tokens": sum(row["out"] or 0 for row in usage),
        "api_elapsed_seconds": sum(row["elapsed_seconds"] for row in usage),
        "wall_seconds": elapsed + previous.get("wall_seconds", 0),
    }
    if reused_path.exists():
        summary.update(new_chat_requests=len(new_usage), reused_chat_requests=len(reused),
                       new_prompt_tokens=sum(row["in"] or 0 for row in new_usage),
                       new_completion_tokens=sum(row["out"] or 0 for row in new_usage))
    write_atomic(stats_path, [json_line(summary)])
    return summary


def seed_checkpoints(source, manifest, checkpoints, output):
    previous = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    keys = ("dataset", "variant", "model", "prompt", "api_route")
    if any(previous.get(key) != manifest.get(key) for key in keys):
        raise ValueError(f"M1 extraction settings differ in {source}")
    saved = defaultdict(list)
    for block in read_rows(source / "final_boxes_content.jsonl"):
        saved[str(block["user_id"]), block["coverage"]["session_id"]].append(block)
    prefixes = set()
    for spec, path in zip(manifest["sessions"], checkpoints, strict=True):
        key = spec["user_id"], spec["session_id"]
        if key not in saved:
            continue
        blocks = sorted(saved[key], key=lambda b: b["coverage"]["start_idx"])
        spans = [{k: b[k] for k in ("block_id", "coverage")} for b in blocks]
        if spans != spec["blocks"]:
            raise ValueError(f"Reusable M1 block coverage differs for {key}")
        if not path.exists():
            write_atomic(path, map(json_line, blocks))
        prefixes.update(f"U{key[0]}_B{block['block_id']}_M1" for block in blocks)
    write_atomic(output / "reused_token_stream.jsonl", (
        json_line(row) for row in read_rows(source / "token_stream.jsonl") if row["note"] in prefixes
    ))


def _lock_output(lock):
    """Nonblocking exclusive lock. Closing the file releases it on both platforms."""
    if os.name == "nt":
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def rebuild(args, client, *, extract=extract_block):
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    prepared = list(prepare_sessions(cohort, args.dataset))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        _lock_output(lock)
        manifest_path = output / "manifest.json"
        manifest = {
            "dataset": args.dataset, "variant": "m1", "model": args.llm_model,
            "cohort": str(args.cohort.resolve()), "archives": list(archive_names(cohort, args.dataset)),
            "prompt": PROMPT_MEMBLOCK_M1,
            "sessions": [
                {
                    "user_id": session.user_id, "session_id": session.session_id,
                    "blocks": [{"block_id": block["block_id"], "coverage": block["coverage"]}
                               for block in blocks],
                }
                for session, blocks in prepared
            ],
        }
        if args.api_route != "openai":
            manifest["api_route"] = args.api_route
        reuse_root = getattr(args, "reuse_root", None)
        if reuse_root:
            source = (reuse_root / f"{args.dataset}_m1").resolve()
            if source == output.resolve():
                raise ValueError("Use a separate output directory for the expanded run")
            manifest["reuse_source"] = str(source)
        if args.dataset == "halumem":
            config = cohort["HaluMem"]
            manifest["last_visible_session_by_qa_index"] = {
                (f"{spec['uuid']}:{case['qa_index']}" if "users" in config else str(case["qa_index"])):
                f"session_{case['session_index'] + 1}"
                for spec in halumem_users(config) for case in spec["cases"]
            }
        if manifest_path.exists():
            if not args.resume or json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Use --resume with the original cohort, model and output directory")
        else:
            if any(path != output / ".lock" for path in output.iterdir()):
                raise ValueError("Use an empty output directory for a new M1 run")
            write_atomic(manifest_path, [json_line(manifest)])
        sessions_dir = output / "sessions"
        sessions_dir.mkdir(exist_ok=True)
        checkpoints = [sessions_dir / f"{i:04d}.jsonl" for i in range(len(prepared))]
        if reuse_root and not (output / "reused_token_stream.jsonl").exists():
            seed_checkpoints(source, manifest, checkpoints, output)
        if getattr(args, "seed_only", False):
            return publish(output, checkpoints, 0)
        completed = 0
        started = time.perf_counter()
        try:
            for (session, blocks), checkpoint in zip(prepared, checkpoints, strict=True):
                if checkpoint.exists():
                    continue
                if args.limit_sessions is not None and completed >= args.limit_sessions:
                    break
                rebuilt = [extract(client, args.llm_model, session, block,
                                   output / "token_stream.jsonl") for block in blocks]
                write_atomic(checkpoint, (json_line(block) for block in rebuilt))
                completed += 1
                print(f"Completed {session.user_id}/{session.session_id}, {len(rebuilt)} blocks", flush=True)
        finally:
            summary = publish(output, checkpoints, time.perf_counter() - started)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--dataset", choices=(*ARCHIVES, "all"), required=True)
    parser.add_argument("--variant", choices=("m1",), default="m1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--llm-model", default=MODEL)
    parser.add_argument("--api-route", choices=("openai", "relayrouter"), default="openai",
                        help="Use the OPENAI or TSM_JUDGE credential pair, respectively")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reuse-root", type=Path, help="Root containing earlier matching M1 datasets")
    parser.add_argument("--seed-only", action="store_true", help="Reuse saved M1 sessions without sending requests")
    parser.add_argument("--limit-sessions", type=int, help="Maximum new sessions for this invocation")
    args = parser.parse_args()
    if args.limit_sessions is not None and args.limit_sessions < 1:
        parser.error("--limit-sessions must be positive")

    _try_load_dotenv(str(ROOT / ".env"))
    prefix = "TSM_JUDGE" if args.api_route == "relayrouter" else "OPENAI"
    api_key, base_url = os.getenv(f"{prefix}_API_KEY"), os.getenv(f"{prefix}_BASE_URL")
    if not args.seed_only and (not api_key or not base_url):
        parser.error(f"Set {prefix}_API_KEY and {prefix}_BASE_URL for {args.api_route}")

    datasets = tuple(ARCHIVES) if args.dataset == "all" else (args.dataset,)
    output_root = args.output_dir
    connection = (nullcontext() if args.seed_only else
                  OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=120))
    with connection as client:
        for dataset in datasets:
            args.dataset = dataset
            if len(datasets) > 1:
                args.output_dir = output_root / f"{dataset}_m1"
            print(f"Building {dataset} with {args.llm_model} via {args.api_route}", flush=True)
            try:
                print(json_line(rebuild(args, client)), end="", flush=True)
            except (RuntimeError, ValueError) as error:
                parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
