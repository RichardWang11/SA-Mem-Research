"""Estimate and run paired LoCoMo QA with exact saved-request reuse."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from experiments import evaluate_locomo_htm as retrieval
from experiments import evaluate_locomo_rerank_full_b as old_full
from experiments import evaluate_locomo_rerank_qa as old
from experiments.judge_locomo_saved_answers import MODEL as MEM0_MODEL
from experiments.halumem_topic_fixed10.runtime import (
    API, ConnectionFailure, parse_json, read_json, read_jsonl, run_jobs, write_json, write_jsonl,
)


def request(prompt, model, judge=False):
    result = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    if judge:
        result["response_format"] = {"type": "json_object"}
    return result


def request_key(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def read_cache(paths):
    cache = {}
    for path in paths:
        for row in read_jsonl(path):
            payload, response = row.get("request"), row.get("response")
            if row.get("ok") and payload and response and payload["model"] == row.get("model_returned"):
                content = response["choices"][0]["message"]["content"]
                if content:
                    cache.setdefault(request_key(payload), {"content": content,
                                                            "prompt_tokens": row.get("input_tokens")})
    return cache


def exact_jobs(items, cache):
    jobs, ids = {}, {}
    for name, payload in items:
        key = request_key(payload)
        ids[name] = key
        if key not in cache and key not in jobs:
            jobs[key] = {"job_id": name, "request": payload}
    return ids, list(jobs.values())


def complete_jobs(items, cache, run, api, log, phase):
    ids, jobs = exact_jobs(items, cache)
    if run and jobs:
        def execute(job):
            response = api.call("chat", phase, job["job_id"], **job["request"])
            if response.model != job["request"]["model"]:
                raise ConnectionFailure(f"Requested {job['request']['model']}, received {response.model}")
            content = response.choices[0].message.content
            if not content or not content.strip():
                raise ValueError(f"Empty {phase} response")
            if phase == "strict":
                retrieval.replay.parse_verdict(content)
            if phase == "mem0" and parse_json(content)["label"] not in {"CORRECT", "WRONG"}:
                raise ValueError("Invalid Mem0 verdict")
            return {"content": content, "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
                    "request": job["request"]}

        records = run_jobs(log, jobs, execute, 1)
        for job in jobs:
            record = records[job["job_id"]]
            if record["request"] != job["request"]:
                raise ValueError(f"Stored request changed for {job['job_id']}")
            cache[request_key(job["request"])] = record
    return {name: cache[key] for name, key in ids.items() if key in cache}, len(jobs)


def qa_rows(root, arms):
    rows = []
    for arm in arms:
        group = read_jsonl(root / arm / "per_question.jsonl")
        if len(group) != 1540 or len({row["id"] for row in group}) != 1540:
            raise ValueError(f"Expected a complete offline run for {arm}")
        rows.extend(dict(row, arm=arm, job_id=f"{row['id']}:{arm}") for row in group)
    return rows


def judge_requests(row, answer, template):
    prompt = retrieval.replay.judge_input({"question": row["question"], "answer": row["gold_answer"]}, answer)
    mem0_prompt = template.format(question=row["question"], gold_answer=row["gold_answer"],
                                  generated_answer=answer)
    return {"strict": request(prompt, old.MODEL, judge=True),
            "mem0": request(mem0_prompt, MEM0_MODEL, judge=True)}


def summarize(rows):
    stats = {}
    for arm in dict.fromkeys(row["arm"] for row in rows):
        stats[arm] = {}
        for scope, group in (("all", [r for r in rows if r["arm"] == arm]),
                             ("cross_session", [r for r in rows if r["arm"] == arm and r["cross_session"]])):
            strict = Counter(r["strict"] for r in group)
            mem0 = Counter(r["mem0"] for r in group)
            observed = [r["prompt_tokens"] for r in group if r["prompt_tokens"] is not None]
            stats[arm][scope] = {"questions": len(group), "strict": dict(strict), "mem0": dict(mem0),
                                 "strict_accuracy_pct": 100 * strict["Correct"] / len(group),
                                 "mem0_accuracy_pct": 100 * mem0["CORRECT"] / len(group),
                                 "omission_pct": 100 * strict["Omission"] / len(group),
                                 "prompt_tokens_mean": mean(observed) if observed else None,
                                 "prompt_tokens_missing": len(group) - len(observed)}
    paired = {}
    base = {r["id"]: r for r in rows if r["arm"] == "c"}
    for arm in stats:
        if arm == "c":
            continue
        group = [r for r in rows if r["arm"] == arm]
        diffs = [r["prompt_tokens"] - base[r["id"]]["prompt_tokens"] for r in group
                 if r["prompt_tokens"] is not None and base[r["id"]]["prompt_tokens"] is not None]
        paired[arm] = {"prompt_tokens_delta_mean": mean(diffs) if diffs else None,
                       "prompt_tokens_pairs": len(diffs)}
    if {"d", "e"} <= stats.keys():
        dense = {r["id"]: r for r in rows if r["arm"] == "d"}
        graph = [r for r in rows if r["arm"] == "e"]
        for scope, group in (("all", graph), ("cross_session", [r for r in graph if r["cross_session"]])):
            paired[f"e_minus_d_{scope}"] = {
                "questions": len(group),
                "wrong_to_correct": sum(r["mem0"] == "CORRECT" and dense[r["id"]]["mem0"] == "WRONG"
                                        for r in group),
                "correct_to_wrong": sum(r["mem0"] == "WRONG" and dense[r["id"]]["mem0"] == "CORRECT"
                                        for r in group),
                "omission_delta_pp": 100 * sum(int(r["strict"] == "Omission") -
                                               int(dense[r["id"]]["strict"] == "Omission")
                                               for r in group) / len(group),
            }
    return {"mem0_judge_model": MEM0_MODEL, "metrics": stats, "versus_c": paired}


def evaluate(root, run):
    arms = read_json(root / "summary.json")["qa_arms"]
    rows = qa_rows(root, arms)
    output = root / "qa"
    output.mkdir(parents=True, exist_ok=True)
    archived = [old.OUTPUT / "api_calls.jsonl", old_full.OUTPUT / "api_calls.jsonl"]
    cache = read_cache(archived + [output / "api_calls.jsonl"])
    template = old.PROMPT.read_text(encoding="utf-8")
    reader_items = [(row["job_id"], request(retrieval.replay.PROMPT_QA_ANSWER.format(
        memories=row["context"], question=row["question"]), old.MODEL)) for row in rows]
    api = API(output)
    readers, new_readers = complete_jobs(reader_items, cache, False, api, output / "answers.jsonl", "reader")
    known_pending = {}
    for protocol in ("strict", "mem0"):
        known = [(row["job_id"], judge_requests(row, readers[row["job_id"]]["content"], template)[protocol])
                 for row in rows if row["job_id"] in readers]
        known_pending[protocol] = len(exact_jobs(known, cache)[1])
    estimate = {"arms": arms, "reader_rows": len(rows), "reader_cache_matches": len(readers),
                "new_unique_reader_requests": new_readers, "known_new_judge_requests": known_pending,
                "new_judge_requests_upper_bound": sum(known_pending.values()) + 2 * new_readers}
    write_json(output / "estimate.json", estimate)
    print(json.dumps(estimate, ensure_ascii=False), flush=True)
    if not run:
        return
    readers, _ = complete_jobs(reader_items, cache, True, api, output / "answers.jsonl", "reader")
    verdicts = {}
    for protocol in ("strict", "mem0"):
        items = [(row["job_id"], judge_requests(row, readers[row["job_id"]]["content"], template)[protocol])
                 for row in rows]
        log = f"mem0_{MEM0_MODEL}.jsonl" if protocol == "mem0" else "strict.jsonl"
        verdicts[protocol], _ = complete_jobs(items, cache, True, api, output / log, protocol)
    result = []
    for row in rows:
        key = row["job_id"]
        reader = readers[key]
        result.append({**{field: row[field] for field in ("id", "arm", "cross_session", "memory_tokens",
                                                         "context_ids", "retrieval_ms")},
                       "answer": reader["content"], "prompt_tokens": reader["prompt_tokens"],
                       "prompt_tokens_delta_vs_c": None,
                       "strict": retrieval.replay.parse_verdict(verdicts["strict"][key]["content"]),
                       "mem0": parse_json(verdicts["mem0"][key]["content"])["label"]})
    baseline = {row["id"]: row["prompt_tokens"] for row in result if row["arm"] == "c"}
    for row in result:
        base_tokens = baseline[row["id"]]
        if row["prompt_tokens"] is not None and base_tokens is not None:
            row["prompt_tokens_delta_vs_c"] = row["prompt_tokens"] - base_tokens
    write_jsonl(output / "per_question.jsonl", result)
    write_json(output / "summary.json", summarize(result))


def measure_latency(root, dense_model_dir, reranker_model_dir, device, batch_size):
    arms = read_json(root / "summary.json")["qa_arms"]
    rows = {(r["arm"], r["id"]): r for r in qa_rows(root, arms)}
    ids = sorted(qid for arm, qid in rows if arm == arms[0])
    random.Random(42).shuffle(ids)
    sample = ids[:41]
    _, _, blocks = retrieval.offline.load_inputs()
    reranker = retrieval.offline.LocalReranker(reranker_model_dir, device, batch_size)
    encoder = retrieval.DenseEncoder(dense_model_dir, device) if set(arms) & {"d", "e"} else None
    output = root / "qa_latency"
    output.mkdir(parents=True, exist_ok=True)
    api = API(output)
    indexes = {}
    for arm in arms:
        directory = output / arm
        directory.mkdir(exist_ok=True)
        for user in {rows[arm, qid]["user"] for qid in sample}:
            indexes[arm, user] = retrieval.Dialogue(
                blocks[user], reranker, arm, directory / f"{user}.sqlite",
                encoder if arm in {"d", "e"} else None,
            )
    measured = []
    for number, qid in enumerate(sample):
        rotated = arms[number % len(arms):] + arms[:number % len(arms)]
        for arm in rotated:
            row = rows[arm, qid]
            dialogue = indexes[arm, row["user"]]
            started = perf_counter()
            result = dialogue.retrieve(row["question"], arm, reranker, encoder if arm in {"d", "e"} else None)
            context = result[4]
            if context != row["context"]:
                raise ValueError(f"Latency replay differs from offline context for {arm}/{qid}")
            prompt = retrieval.replay.PROMPT_QA_ANSWER.format(memories=context, question=row["question"])
            ready = perf_counter()
            _, usage = old.call(api, "reader", f"{qid}:{arm}", prompt)
            completed = perf_counter()
            if number:
                measured.append({"id": qid, "arm": arm, "retrieval_ms": (ready - started) * 1000,
                                 "reader_ms": (completed - ready) * 1000,
                                 "end_to_end_ms": (completed - started) * 1000,
                                 "prompt_tokens": usage.prompt_tokens if usage else None})
    write_jsonl(output / "per_question.jsonl", measured)
    write_json(output / "summary.json", {
        arm: {key: {f"p{p}": float(np.percentile([r[key] for r in measured if r["arm"] == arm], p))
                    for p in (50, 95)} for key in ("retrieval_ms", "reader_ms", "end_to_end_ms")}
        for arm in arms
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=retrieval.OUTPUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Submit missing reader and judge requests")
    modes.add_argument("--measure-latency", action="store_true", help="Replay 40 paired live reader requests per arm")
    parser.add_argument("--dense-model-dir", type=Path)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.measure_latency:
        measure_latency(args.output_dir, args.dense_model_dir, args.reranker_model_dir,
                        args.device, args.batch_size)
    else:
        evaluate(args.output_dir, args.run)


if __name__ == "__main__":
    main()
