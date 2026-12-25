"""Run paired LoCoMo QA and latency measurements for the frozen M1 A/B comparison."""

import argparse
import csv
import io
import platform
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from numpy import percentile

from experiments import evaluate_locomo_rerank as offline
from experiments import evaluate_m0_m1 as replay
from experiments.halumem_topic_fixed10.runtime import (
    API, ConnectionFailure, parse_json, read_json, read_jsonl, run_jobs, write_json, write_jsonl,
)
from experiments.judge_locomo_saved_answers import MODEL, PROMPT

OUTPUT = offline.OUTPUT.with_name("locomo_m1_rerank_qa")
SOURCE = offline.OUTPUT / "per_question.jsonl"
ARMS = ("a", "b")
PROTOCOLS = {"strict": "Correct", "mem0": "CORRECT"}
ORDER_SEED = 42


def load_rows():
    rows = sorted((r for r in replay.read_rows(SOURCE) if r["split"] == "holdout"),
                  key=lambda row: row["id"])
    if len(rows) != 655 or len({r["id"] for r in rows}) != 655 or any("b" not in r for r in rows):
        raise ValueError("Expected the complete 655-question offline A/B holdout")
    random.Random(ORDER_SEED).shuffle(rows)
    # Start with one question from each category to exercise both judges in the pilot.
    first_by_kind = {}
    for row in rows:
        first_by_kind.setdefault(row["kind"], row["id"])
    pilot_ids = set(first_by_kind.values())
    rows.sort(key=lambda row: row["id"] not in pilot_ids)
    return rows


def jobs_for(rows):
    jobs = []
    for index, row in enumerate(rows):
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        for position, arm in enumerate(order, 1):
            jobs.append({"job_id": f"{row['id']}:{arm}", "row": row, "arm": arm, "position": position})
    return jobs


class LiveRetrieval:
    def __init__(self, rows):
        self.model = offline.LocalReranker(None, "cpu", 16)
        cohort = replay.read_json(offline.INPUT / "cohort.json")
        self.blocks = replay.shared_blocks(
            cohort, offline.INPUT / "m1", "locomo", {row["user"] for row in rows},
        )
        self.indexes, self.matrices, self.windows, self.references = {}, {}, {}, {}
        for user, blocks in self.blocks.items():
            index = replay.TemporalIndex()
            index.build_from_blocks([b[1] for b in blocks])
            self.indexes[user] = index
            self.matrices[user] = replay.VECTORIZER.transform([replay.vector_text(b[2], b[1]) for b in blocks])
            self.windows[user] = [offline.passage_windows(b[2], self.model.tokenizer) for b in blocks]
            self.references[user] = max(datetime.fromisoformat(b[4].end).replace(tzinfo=None)
                                        for b in blocks if b[4].end != "Unknown")

    def context(self, row, arm):
        user = row["user"]
        blocks = self.blocks[user]
        question = row["question"]
        directive = replay.FastParser.try_parse(question, self.references[user])
        query = replay.VECTORIZER.transform([question])
        pool, _, _ = replay.candidate_pool(set(range(len(blocks))), self.indexes[user], directive)
        scores = (self.matrices[user] @ query.T).toarray().ravel()
        candidates = sorted(pool, key=lambda i: (-scores[i], blocks[i][0]["block_id"]))[:replay.CANDIDATE_K]
        if [blocks[i][0]["block_id"] for i in candidates] != row["candidate_ids"]:
            raise ConnectionFailure(f"Live candidates differ from the offline archive for {row['id']}")
        if arm == "b":
            rerank_scores = self.model.score(question, candidates, self.windows[user])
            candidates.sort(key=rerank_scores.__getitem__, reverse=True)
        selected, context, tokens = replay.pack_context(candidates, blocks, offline.BUDGET)
        archived = row[arm]
        if ([blocks[i][0]["block_id"] for i in selected] != archived["context_ids"]
                or context != archived["context"] or tokens != archived["memory_tokens"]):
            raise ConnectionFailure(f"Live context differs from the offline archive for {row['id']} {arm}")
        return context, tokens, len(selected)


def call(api, phase, job_id, prompt, judge=False):
    request = {"model": MODEL, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    if judge:
        request["response_format"] = {"type": "json_object"}
    try:
        response = api.call("chat", phase, job_id, **request)
    except RuntimeError as error:
        print(error, flush=True)
        raise ConnectionFailure(str(error)) from error
    if response.model != MODEL:
        error = f"{phase}: requested {MODEL}, RelayRouter returned {response.model!r}"
        print(error, flush=True)
        raise ConnectionFailure(error)
    message = response.choices[0].message.content
    if not isinstance(message, str) or not message.strip():
        raise ValueError(f"Empty {phase} output for {job_id}")
    return message, response.usage


def answer_job(api, retrieval, job):
    row, arm = job["row"], job["arm"]
    started = perf_counter()
    try:
        context, tokens, count = retrieval.context(row, arm)
    except ConnectionFailure as error:
        print(error, flush=True)
        raise
    prompt = replay.PROMPT_QA_ANSWER.format(memories=context, question=row["question"])
    ready = perf_counter()
    answer, usage = call(api, "reader", job["job_id"], prompt)
    completed = perf_counter()
    return {
        "answer": answer, "request_position": job["position"],
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "memory_tokens": tokens, "memory_count": count,
        "retrieval_ms": (ready - started) * 1000,
        "reader_ms": (completed - ready) * 1000,
        "end_to_end_ms": (completed - started) * 1000,
    }


def judge_job(api, template, job):
    protocol, row, answer = job["protocol"], job["row"], job["answer"]
    if protocol == "strict":
        prompt = replay.judge_input({"question": row["question"], "answer": row["gold_answer"]}, answer)
    else:
        prompt = template.format(question=row["question"], gold_answer=row["gold_answer"],
                                 generated_answer=answer)
    content, _ = call(api, protocol, job["job_id"], prompt, judge=True)
    if protocol == "strict":
        label = replay.parse_verdict(content)
    else:
        label = parse_json(content)["label"]
        if label not in ("CORRECT", "WRONG"):
            raise ValueError(f"Invalid Mem0 label for {job['job_id']}: {label!r}")
    return {"label": label}


def judgments_for(jobs, readers):
    return [
        {"job_id": f"{job['job_id']}:{protocol}", "row": job["row"], "protocol": protocol,
         "answer": readers[job["job_id"]]["answer"]}
        for job in jobs if job["job_id"] in readers for protocol in PROTOCOLS
    ]


def successful(path):
    return {row["job_id"]: row for row in read_jsonl(path) if row["ok"]}


def paired_metrics(rows):
    stats = {"questions": len(rows)}
    for protocol, correct in PROTOCOLS.items():
        paired = [r for r in rows if all(r[arm]["labels"][protocol] is not None for arm in ARMS)]
        outcomes = Counter(tuple(r[arm]["labels"][protocol] == correct for arm in ARMS) for r in paired)
        stats[protocol] = {
            "paired": len(paired), "a_correct": outcomes[True, True] + outcomes[True, False],
            "b_correct": outcomes[True, True] + outcomes[False, True],
            "wrong_to_correct": outcomes[False, True], "correct_to_wrong": outcomes[True, False],
            "a_accuracy_pct": 100 * (outcomes[True, True] + outcomes[True, False]) / len(paired) if paired else None,
            "b_accuracy_pct": 100 * (outcomes[True, True] + outcomes[False, True]) / len(paired) if paired else None,
            "delta_pp": 100 * (outcomes[False, True] - outcomes[True, False]) / len(paired) if paired else None,
        }
    both = [r for r in rows if all("answer" in r[arm] for arm in ARMS)]
    stats["reader_pairs"] = len(both)
    for metric in ("retrieval_ms", "reader_ms", "end_to_end_ms"):
        stats[metric] = {}
        for arm in ARMS:
            values = [r[arm][metric] for r in both]
            stats[metric][arm] = ({"mean": mean(values), "p50": float(percentile(values, 50)),
                                   "p95": float(percentile(values, 95))} if values else None)
    for metric in ("prompt_tokens", "memory_tokens", "memory_count"):
        paired = [r for r in both if all(r[arm][metric] is not None for arm in ARMS)]
        stats[metric] = {"paired": len(paired),
                         **{arm: mean(r[arm][metric] for r in paired) if paired else None for arm in ARMS},
                         "mean_delta": mean(r[metric + "_delta"] for r in paired) if paired else None}
    return stats


def comparison_rows(report_data):
    scopes = [("all", "all", report_data["all"])]
    for scope in ("by_kind", "by_dialogue", "by_coverage_transition"):
        scopes.extend((scope, name, metrics) for name, metrics in report_data[scope].items())
    for scope, name, metrics in scopes:
        row = {"scope": scope, "name": name, "questions": metrics["questions"]}
        for protocol in PROTOCOLS:
            row.update({f"{protocol}_{key}": value for key, value in metrics[protocol].items()})
        for arm in ARMS:
            e2e = metrics["end_to_end_ms"][arm] or {}
            row.update({
                f"{arm}_prompt_tokens": metrics["prompt_tokens"][arm],
                f"{arm}_memory_tokens": metrics["memory_tokens"][arm],
                f"{arm}_e2e_p50_ms": e2e.get("p50"),
                f"{arm}_e2e_p95_ms": e2e.get("p95"),
            })
        row["prompt_tokens_delta"] = metrics["prompt_tokens"]["mean_delta"]
        yield row


def report(output, source_rows):
    readers = successful(output / "answers.jsonl")
    judged = successful(output / "judgments.jsonl")
    by_kind, by_dialogue, by_coverage = defaultdict(list), defaultdict(list), defaultdict(list)
    rows = []
    for row in source_rows:
        result = {key: row[key] for key in ("id", "user", "kind", "question", "gold_answer")}
        before, after = (row[arm]["complete"] for arm in ARMS)
        transition = ("unlabeled" if before is None else "gained" if not before and after else
                      "lost" if before and not after else "complete_both" if before else "incomplete_both")
        result["coverage_transition"] = transition
        for arm in ARMS:
            job_id = f"{row['id']}:{arm}"
            result[arm] = dict(readers.get(job_id, {}), evidence_complete=row[arm]["complete"],
                               labels={p: judged.get(f"{job_id}:{p}", {}).get("label") for p in PROTOCOLS})
        for key in ("prompt_tokens", "memory_tokens", "memory_count"):
            a, b = (result[arm].get(key) for arm in ARMS)
            result[key + "_delta"] = b - a if a is not None and b is not None else None
        rows.append(result)
        by_kind[row["kind"]].append(result)
        by_dialogue[row["user"]].append(result)
        by_coverage[transition].append(result)
    attempts = read_jsonl(output / "api_calls.jsonl")
    report_data = {
        "all": paired_metrics(rows),
        "by_kind": {key: paired_metrics(group) for key, group in by_kind.items()},
        "by_dialogue": {key: paired_metrics(group) for key, group in by_dialogue.items()},
        "by_coverage_transition": {key: paired_metrics(group) for key, group in by_coverage.items()},
        "calls": {phase: {
            "attempts": sum(r["phase"] == phase for r in attempts),
            "failed_attempts": sum(r["phase"] == phase and not r["ok"] for r in attempts),
        } for phase in ("reader", *PROTOCOLS)},
        "status": "complete" if len(readers) == 2 * len(rows) and len(judged) == 4 * len(rows) else "incomplete",
        "reader_complete": len(readers), "judgments_complete": len(judged),
    }
    by_arm = {}
    for arm in ARMS:
        request_attempts = Counter(r["job_id"] for r in attempts
                                   if r["phase"] == "reader" and r["job_id"].endswith(f":{arm}"))
        by_arm[arm] = {"requests_attempted": len(request_attempts),
                       "requests_retried": sum(n > 1 for n in request_attempts.values()),
                       "requests_without_answer": sum(key not in readers for key in request_attempts)}
    report_data["reader_requests_by_arm"] = by_arm
    write_jsonl(output / "per_question.jsonl", rows)
    write_json(output / "summary.json", report_data)
    table = list(comparison_rows(report_data))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
    replay.write_atomic(output / "comparison.csv", [stream.getvalue()])
    print(f"{len(readers)}/{2 * len(rows)} answers, {len(judged)}/{4 * len(rows)} judgments. "
          f"Summary: {output / 'summary.json'}", flush=True)
    return report_data["status"] == "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--pilot", action="store_true", help="Run four fixed pairs and both judges, then stop")
    action.add_argument("--dry-run", action="store_true", help="Verify the four pilot pairs locally")
    action.add_argument("--report-only", action="store_true", help="Summarize saved responses")
    args = parser.parse_args()
    rows = load_rows()
    jobs = jobs_for(rows)
    if args.report_only:
        return 0 if report(args.output_dir, rows) else 1

    retrieval = LiveRetrieval(rows)
    pilot_jobs = jobs[:8]
    for job in pilot_jobs:
        retrieval.context(job["row"], job["arm"])
    print("Verified live retrieval matches the offline archive for four pilot pairs", flush=True)
    if args.dry_run:
        return 0

    output = args.output_dir
    manifest = {
        "source": str(SOURCE), "host": platform.node(), "model": MODEL, "temperature": 0,
        "reranker": retrieval.model.metadata, "concurrency": 1, "order_seed": ORDER_SEED,
        "question_ids": [row["id"] for row in rows],
        "timing": "Live retrieval and prompt assembly through successful reader return, including API retries",
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        parser.error("The saved run settings or host differ. Use the same environment or a new output directory.")
    write_json(manifest_path, manifest)
    api = API(output)
    template = PROMPT.read_text(encoding="utf-8")
    answers, judgments = output / "answers.jsonl", output / "judgments.jsonl"
    groups = (pilot_jobs,) if args.pilot else (pilot_jobs, jobs)
    try:
        for group in groups:
            readers = run_jobs(answers, group, lambda job: answer_job(api, retrieval, job), 1)
            run_jobs(judgments, judgments_for(group, readers), lambda job: judge_job(api, template, job), 1)
    except RuntimeError as error:
        print(error, flush=True)
        report(output, rows)
        return 1
    complete = report(output, rows)
    return 0 if args.pilot or complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
