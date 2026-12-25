"""Evaluate a structured Reader using the exact archived LME-S B contexts."""

import argparse
from collections import Counter
import fcntl
import json
from math import comb
from pathlib import Path

from experiments import evaluate_lme100_context as context
from experiments.evaluate_transfer_c import qa_request, qa_result
from experiments.halumem_topic_fixed10.runtime import (
    API, is_content_filter, is_response_format_rejection, read_json, read_jsonl,
    run_jobs, write_json, write_jsonl,
)

OUTPUT = context.fresh.OUTPUT.with_name("lme100_reader")
ARM = "new_reader"
PRACTICAL_GAIN = 5
JSON_MODE = {"type": "json_object"}

READER_PROMPT = """Answer the user's question using the conversation memories below.

Identify the exact person, event, state, or preference being asked about.
For counts or totals, collect the distinct items across sessions and count
each once. For comparisons, ordering, or elapsed time, verify the evidence
for each side before drawing a conclusion. Distinguish when an event
occurred from when it was discussed. Resolve relative dates against the
date of the relevant statement or the question, as appropriate.
For current or previous states, use the state valid at the time asked about.
For recommendations, use the user's stated preferences and give concrete,
useful advice. If a required fact is missing, say what is missing.

Memories:
{memories}

Question date: {question_date}
Question: {question}

Return one JSON object with these fields:
- "evidence": A short list of relevant supporting facts, with dates when available.
- "reasoning": 1–3 brief sentences checking the relevant count, calculation,
  ordering, or state change. For direct factual questions, a short verification is enough.
- "answer": A direct, self-contained answer in the requested units. Give enough
  detail to answer the question. Do not ask follow-up questions.
"""


class JSONModeRejected(RuntimeError):
    """The configured endpoint explicitly rejected JSON Mode."""


def reader_request(row):
    original = qa_request(context.fresh.DATASET, "reader", row, "b")
    prompt = READER_PROMPT.format(memories=row["b"]["context"], question=row["question"],
                                  question_date=row["as_of"] or row["reference_date"])
    return {**original, "messages": [{"role": "user", "content": prompt}], "response_format": JSON_MODE}


def has_answer_value(value):
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(map(has_answer_value, value))
    if isinstance(value, dict):
        return any(map(has_answer_value, value.values()))
    return value is not None


def parse_reader(content):
    if not content or not content.strip():
        return {"reader_failure": "empty_response", "correct": False}
    try:
        parsed = json.loads(content or "")
    except json.JSONDecodeError:
        return {"reader_failure": "invalid_json", "correct": False}
    if not isinstance(parsed, dict):
        return {"reader_failure": "not_json_object", "correct": False}
    answer = parsed.get("answer")
    if not isinstance(answer, (str, list, dict)) or not has_answer_value(answer):
        return {"reader_failure": "missing_or_empty_answer", "correct": False}
    answer = answer.strip() if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    evidence, reasoning = parsed.get("evidence"), parsed.get("reasoning")
    issues = []
    if not isinstance(evidence, list) or any(not isinstance(item, str) for item in evidence):
        issues.append("evidence")
    if not isinstance(reasoning, str) or not reasoning.strip():
        issues.append("reasoning")
    return {"answer": answer, "evidence": evidence, "reasoning": reasoning,
            "auxiliary_field_issues": issues}


def prior_readers(directories):
    by_request = {}
    for directory in directories:
        for record in read_jsonl(directory / "api_calls.jsonl"):
            if record.get("ok") and record["phase"] == "reader" and record["base_url"] == context.ROUTE:
                by_request[context.request_key(record["request"])] = record
    return by_request


def prepare(source, archive):
    rows = read_jsonl(archive / "per_question.jsonl")
    if len(rows) != 100 or len({r["id"] for r in rows}) != 100 or sum(r["b"]["correct"] for r in rows) != 54:
        raise ValueError("Expected the completed 100-question B archive with 54 correct answers")
    directories = (source / "evaluation", archive)
    cache = context.cached_requests(*directories)
    readers = prior_readers(directories)
    frozen = []
    for row in rows:
        baseline = qa_request(context.fresh.DATASET, "reader", row, "b")
        reader = readers.get(context.request_key(baseline))
        judge = qa_request(context.fresh.DATASET, "judge", row, "b")
        historical_judge = cache.get(("judge", context.request_key(judge)), {})
        b = row["b"]
        if (not reader or reader["response"]["choices"][0]["message"]["content"] != b["answer"]
                or reader["input_tokens"] != b["prompt_tokens"] or historical_judge.get("correct") != b["correct"]):
            raise ValueError(f"Historical B request or result mismatch for {row['id']}")
        request = reader_request(row)
        unchanged = {k: v for k, v in request.items() if k not in ("messages", "response_format")}
        if unchanged != {k: v for k, v in baseline.items() if k != "messages"}:
            raise ValueError(f"Unexpected Reader request option change for {row['id']}")
        stem = "Memories:\n" + b["context"]
        suffix = f'\n\nQuestion date: {row["as_of"] or row["reference_date"]}\nQuestion: {row["question"]}'
        if stem + suffix not in request["messages"][0]["content"]:
            raise ValueError(f"New Reader request changed the B context or question for {row['id']}")
        frozen.append({
            **{k: row[k] for k in ("id", "dataset", "kind", "question", "answer", "as_of", "reference_date")},
            "b": {**{k: b[k] for k in ("answer", "correct", "context_complete", "context_ids", "memory_tokens",
                                      "prompt_tokens")},
                  "output_tokens": reader["output_tokens"], "reader_seconds": reader["seconds"]},
            "reader_request": request,
        })
    return frozen


def reader_receipt(content, finish_reason, prompt_tokens, output_tokens):
    if finish_reason == "content_filter":
        parsed = {"reader_failure": "content_filter", "correct": False}
    elif finish_reason == "length":
        parsed = {"reader_failure": "truncated_response", "correct": False}
    else:
        parsed = parse_reader(content)
    return {**parsed, "raw_response": content, "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens, "output_tokens": output_tokens}


def cached_reader_receipt(record):
    choices = record["response"]["choices"]
    choice = choices[0] if choices else {}
    return {**reader_receipt(choice.get("message", {}).get("content"), choice.get("finish_reason"),
                             record["input_tokens"], record["output_tokens"]),
            "cached_reader_seconds": record["seconds"], "reader_reused": True}


def call_reader_once(api, row):
    try:
        result = api.call("chat", "reader", row["id"], **row["reader_request"])
    except RuntimeError as error:
        original = error.__cause__
        if is_response_format_rejection(original):
            raise JSONModeRejected("RelayRouter rejected JSON Mode for gpt-4o-mini") from error
        if is_content_filter(original):
            return reader_receipt(None, "content_filter", None, None)
        raise
    choice = result.choices[0] if result.choices else None
    usage = result.usage
    return reader_receipt(
        choice.message.content if choice else None, choice.finish_reason if choice else None,
        usage.prompt_tokens if usage else None, usage.completion_tokens if usage else None,
    )


def reader_job(api, row, cached=None):
    first = cached if cached is not None else call_reader_once(api, row)
    if "reader_failure" not in first or first["reader_failure"] == "content_filter":
        return first
    final = call_reader_once(api, row)
    return {**final, "reader_retry": {k: first[k] for k in
            ("reader_failure", "finish_reason", "prompt_tokens", "output_tokens")},
            "reader_reused": False}


def judge_jobs(rows, cache):
    requests = {}
    for row in rows:
        result = row[ARM]
        if "answer" not in result:
            continue
        request = qa_request(context.fresh.DATASET, "judge", row, ARM)
        key = context.request_key(request)
        cached = cache.get(("judge", key))
        if cached is not None:
            result.update(cached, judge_reused=True)
            continue
        job = requests.setdefault(key, {"job_id": row["id"], "request": request, "rows": []})
        job["rows"].append(row)
    return list(requests.values())


def restore_readers(output, rows):
    results = {r["job_id"]: r for r in read_jsonl(output / "reader.jsonl") if r["ok"]}
    timings = {}
    for record in read_jsonl(output / "api_calls.jsonl"):
        if record["phase"] == "reader" and record["ok"]:
            timings[record["job_id"]] = timings.get(record["job_id"], 0.0) + record["seconds"]
    for row in rows:
        receipt = results.get(row["id"], {})
        row[ARM] = {k: v for k, v in receipt.items() if k not in ("job_id", "ok")}
        row[ARM]["reader_seconds"] = timings.get(row["id"])


def restore_judges(output, jobs):
    receipts = {r["job_id"]: r["correct"] for r in read_jsonl(output / "judge.jsonl") if r["ok"]}
    for job in jobs:
        if job["job_id"] in receipts:
            for i, row in enumerate(job["rows"]):
                row[ARM].update(correct=receipts[job["job_id"]], judge_reused=i > 0)


def metrics(rows):
    paired = context.paired(rows, "b", ARM, "correct")
    wins, losses = paired.get("increased", 0), paired.get("decreased", 0)
    discordant = wins + losses
    p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
    return {
        "questions": len(rows),
        "accuracy": {arm: {"count": sum(r[arm].get("correct") is True for r in rows),
                           "denominator": sum(r[arm].get("correct") is not None for r in rows)}
                     for arm in ("b", ARM)},
        "paired_correct": paired, "mcnemar_exact_p": p if paired["n"] else None,
        "net_correct": wins - losses if paired["n"] == len(rows) else None,
        "paired_prompt_tokens": context.paired(rows, "b", ARM, "prompt_tokens"),
        "paired_output_tokens": context.paired(rows, "b", ARM, "output_tokens"),
        "usage": {arm: {metric: context.distribution([r[arm][metric] for r in rows
                                                     if r[arm].get(metric) is not None])
                        for metric in ("prompt_tokens", "output_tokens", "reader_seconds")}
                  for arm in ("b", ARM)},
    }


def publish(output, rows, estimate):
    groups = {"all": rows, "b_covered_but_wrong": [
        r for r in rows if r["b"]["context_complete"] and not r["b"]["correct"]
    ]}
    for row in rows:
        groups.setdefault(row["kind"], []).append(row)
    groups = {name: metrics(items) for name, items in groups.items()}
    all_rows = groups["all"]
    result = {
        "status": "complete" if all_rows["net_correct"] is not None else "qa_pending",
        "comparison": "Archived B vs structured Reader with JSON Mode, identical memories",
        "new_calls_estimate": estimate, "groups": groups,
        "reader_failures": dict(Counter(r[ARM]["reader_failure"] for r in rows if "reader_failure" in r[ARM])),
        "auxiliary_field_issues": dict(Counter(field for r in rows for field in r[ARM].get("auxiliary_field_issues", []))),
        "practical_gain_reached": (all_rows["net_correct"] >= PRACTICAL_GAIN
                                   if all_rows["net_correct"] is not None else None),
    }
    write_jsonl(output / "per_question.jsonl", [{k: v for k, v in row.items() if k != "reader_request"} for row in rows])
    write_json(output / "summary.json", result)
    print(f'{all_rows["paired_correct"]["n"]}/{len(rows)} pairs. Summary: {output / "summary.json"}', flush=True)
    return result


def evaluate(output, rows, source, archive, *, run, workers):
    api = API(output)
    restore_readers(output, rows)
    cache = context.cached_requests(source / "evaluation", archive)
    jobs = judge_jobs(rows, cache)
    restore_judges(output, jobs)
    pending_readers = [r for r in rows if not (r[ARM].get("answer") or r[ARM].get("reader_failure"))]
    estimate = {"reader": len(pending_readers), "judge_upper_bound": len(pending_readers)
                + sum(any(r[ARM].get("correct") is None for r in job["rows"]) for job in jobs)}
    print(json.dumps(estimate), flush=True)

    def call_reader(job):
        return reader_job(api, job["row"])

    def call_judge(job):
        result = api.call("chat", "judge", job["job_id"], **job["request"])
        return qa_result(context.fresh.DATASET, "judge", result.choices[0].message.content, None)

    try:
        if run:
            reader_jobs = [{"job_id": row["id"], "row": row} for row in pending_readers]
            if reader_jobs and not any(r[ARM].get("answer") for r in rows):
                run_jobs(output / "reader.jsonl", reader_jobs[:1], call_reader, 1, stop_on=(JSONModeRejected,))
            if reader_jobs:
                run_jobs(output / "reader.jsonl", reader_jobs, call_reader, workers, stop_on=(JSONModeRejected,))
            restore_readers(output, rows)
            jobs = judge_jobs(rows, cache)
            if jobs:
                run_jobs(output / "judge.jsonl", jobs, call_judge, workers)
    finally:
        restore_readers(output, rows)
        jobs = judge_jobs(rows, cache)
        restore_judges(output, jobs)
        result = publish(output, rows, estimate)
    if run and result["status"] != "complete":
        raise RuntimeError("QA is incomplete. Review phase statuses and api_calls.jsonl, then rerun.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("offline", "qa"))
    parser.add_argument("--source-dir", type=Path, default=context.fresh.OUTPUT)
    parser.add_argument("--context-dir", type=Path, default=context.OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source, archive, output = (path.resolve() for path in (args.source_dir, args.context_dir, args.output_dir))
    if any(output.is_relative_to(d) for d in (source, archive)):
        parser.error("Save results outside the input archives")
    output.mkdir(parents=True, exist_ok=True)
    settings = {"source": str(source), "context_archive": str(archive),
                "model": context.fresh.replay.MODEL, "api_route": context.ROUTE,
                "prompt": READER_PROMPT, "response_format": JSON_MODE, "practical_gain": PRACTICAL_GAIN}
    try:
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            settings_path, requests = output / "settings.json", output / "requests.jsonl"
            if settings_path.exists() and read_json(settings_path) != settings:
                raise ValueError("Choose a new output directory to change the archives or Reader")
            if not requests.exists() or not settings_path.exists():
                if args.stage == "qa":
                    raise ValueError("Run offline before qa")
                rows = prepare(source, archive)
                write_jsonl(requests, rows)
                write_json(settings_path, settings)
                print("Verified archived Reader and judge receipts and identical B contexts for all 100 questions.",
                      flush=True)
            evaluate(output, read_jsonl(requests), source, archive,
                     run=args.stage == "qa", workers=args.workers)
    except BlockingIOError:
        parser.exit(1, f"Another process is running in {output}\n")
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
