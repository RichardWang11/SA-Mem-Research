"""Transfer LoCoMo C to archived M1 histories in HaluMem and LongMemEval-S."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from numpy import percentile

from experiments import evaluate_locomo_htm as htm
from experiments import evaluate_locomo_rerank as rerank
from experiments import evaluate_m0_m1 as replay
from experiments import judge_halumem_saved_answers as halu_judge
from experiments.halumem_topic_fixed10.runtime import (
    API, ConnectionFailure, read_jsonl, run_jobs, write_json, write_jsonl,
)
from scripts.generate_lme import get_anscheck_prompt

ROUND = replay.ROUND
EXPANDED = ROUND / "expanded_validation"
FIFTH = ROUND / "halumem_fifth_user"
OUTPUT = ROUND / "transfer_c"
SOURCES = {
    "halumem": ((EXPANDED, "m1"), (FIFTH, "m1")),
    "longmemeval": ((EXPANDED, "../relayrouter"),),
}
ARMS = ("m1", "c")


def legacy_retrieve(question, dialogue, matrix, eligible, reference):
    started = perf_counter()
    directive = replay.FastParser.try_parse(question, reference)
    pool, _, _ = replay.candidate_pool(eligible, dialogue.index, directive)
    scores = (matrix @ replay.VECTORIZER.transform([question]).T).toarray().ravel()
    candidates = sorted(pool, key=lambda i: (-scores[i], dialogue.ids[i]))[:replay.CANDIDATE_K]
    selected, context, tokens = replay.pack_context(candidates, dialogue.blocks, rerank.BUDGET)
    return candidates, selected, context, tokens, (perf_counter() - started) * 1000


def retrieval_record(dataset, qa, dialogue, result):
    candidates, selected, context, tokens, elapsed = result
    record = dict(context=context, memory_tokens=tokens, memory_count=len(selected),
                  retrieval_ms=elapsed, prompt_tokens=None, correct=None)
    for stage, indices in (("candidate", candidates), ("context", selected)):
        complete, recall = replay.coverage(dataset, qa["targets"], indices, dialogue.blocks)
        record.update({f"{stage}_ids": [dialogue.ids[i] for i in indices],
                       f"{stage}_complete": complete, f"{stage}_recall": recall})
        if dataset == "longmemeval":
            record[f"{stage}_sessions_complete"] = replay.coverage(
                dataset, qa["gold_sessions"], indices, dialogue.blocks)[0]
    return record


def retrieve_user(dataset, user, questions, blocks, model, index_dir):
    prefix = dataset == "halumem"
    path = index_dir / f"{user}.sqlite"
    dialogue = htm.Dialogue(blocks, model, "c", path, None,
                            incremental_lexical=prefix)
    matrix = replay.VECTORIZER.transform(dialogue.texts)
    by_session = defaultdict(list)
    if prefix:
        for i, block in enumerate(dialogue.blocks):
            by_session[int(block[4].session_id.removeprefix("session_"))].append(i)
    eligible = set() if prefix else set(range(len(dialogue.blocks)))
    previous_cutoff = 0
    build_seconds = dialogue.lexical_build_seconds
    rows = []
    for qa in sorted(questions, key=lambda q: q["cutoff"] or 0):
        if prefix and qa["cutoff"] > previous_cutoff:
            additions = [i for session in range(previous_cutoff + 1, qa["cutoff"] + 1)
                         for i in by_session[session]]
            started = perf_counter()
            dialogue.bm25.add((i + 1, dialogue.texts[i]) for i in additions)
            build_seconds += perf_counter() - started
            eligible.update(additions)
            previous_cutoff = qa["cutoff"]
        if qa["as_of"]:
            reference = datetime.strptime(qa["as_of"], "%Y/%m/%d (%a) %H:%M")
        else:
            reference = max(datetime.fromisoformat(dialogue.blocks[i][4].end).replace(tzinfo=None)
                            for i in eligible if dialogue.blocks[i][4].end != "Unknown")
        row = {key: val for key, val in qa.items() if key != "targets"}
        row.update(dataset=dataset, reference_date=reference.isoformat(), eligible_blocks=len(eligible))
        row["m1"] = retrieval_record(dataset, qa, dialogue, legacy_retrieve(
            qa["question"], dialogue, matrix, eligible, reference))
        result = dialogue.retrieve(qa["question"], "c", model, None, eligible=eligible,
                                   reference=reference)
        row["c"] = retrieval_record(dataset, qa, dialogue, result[2:7])
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"{dataset}/{user}: {len(rows)}/{len(questions)}", flush=True)
    dialogue.bm25.connection.close()
    measurement = {"user": user, "blocks": len(eligible),
                   "bm25_build_seconds": build_seconds, "index_bytes": path.stat().st_size}
    print(f"{dataset}/{user}: {len(questions)} questions evaluated", flush=True)
    return rows, measurement


def retrieve(dataset, output, args):
    index_dir = output / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    inputs = ((args.cohort, args.m1_root),) if args.cohort else (
        (source / "cohort.json", source / archive) for source, archive in SOURCES[dataset])
    for cohort_path, m1_root in inputs:
        cohort = replay.read_json(cohort_path)
        grouped = defaultdict(list)
        for qa in replay.question_cases(cohort, dataset, paired_only=False):
            grouped[qa["user"]].append(qa)
        if args.limit is not None:
            subset = [qa for questions in grouped.values() for qa in questions][:args.limit]
            grouped = defaultdict(list)
            for qa in subset:
                grouped[qa["user"]].append(qa)
        blocks = replay.shared_blocks(cohort, m1_root, dataset, grouped)
        for user, questions in grouped.items():
            jobs.append((user, questions, blocks[user]))

    workers = min(args.retrieval_workers, len(jobs))
    models = [rerank.LocalReranker(None, args.device, args.batch_size) for _ in range(workers)]
    metadata = models[0].metadata
    # Each worker owns a tokenizer, model, and SQLite connection for its histories.
    def run_partition(jobs, model):
        return [retrieve_user(dataset, *job, model, index_dir) for job in jobs]

    if workers == 1:
        results = run_partition(jobs, models[0])
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            partitions = [jobs[i::workers] for i in range(workers)]
            futures = [executor.submit(run_partition, partition, model)
                       for partition, model in zip(partitions, models, strict=True)]
            results = [record for started in futures for record in started.result()]
    measurements = [stats for _, stats in results]
    write_json(output / "build_stats.json", {
        "memory_rebuild_requests": 0, "index_build_requests": 0, "reranker": metadata, "retrieval_workers": workers,
        "tokenizer": htm.TOKENIZER, "history_prefix_bm25": dataset == "halumem",
        "bm25_build_seconds": sum(r["bm25_build_seconds"] for r in measurements),
        "index_bytes": sum(r["index_bytes"] for r in measurements), "histories": measurements,
    })

    return [row for rows, _ in results for row in rows]


def restore_old_answers(dataset, rows):
    archived = {}
    for source, _ in SOURCES[dataset]:
        directory = source / "qa"
        for row in replay.read_rows(directory / "paired_questions.jsonl"):
            if row["dataset"] == dataset:
                archived[row["id"]] = row
    verdicts = {r["job_id"]: r["verdict"] for r in read_jsonl(
        halu_judge.OUTPUT / "qa_judgments.jsonl") if r.get("ok")} if dataset == "halumem" else {}
    for row in rows:
        if row["id"] not in archived:
            continue
        prior = archived[row["id"]]
        if replay.reader_prompt(prior, "m1") != replay.reader_prompt(row, "m1"):
            raise ValueError(f"Historical M1 reader prompt differs for {dataset}/{row['id']}")
        old = prior["m1"]
        if old.get("answer") is None:
            continue
        row["m1"].update(answer=old["answer"], prompt_tokens=old["prompt_tokens"],
                         reader_reused=True)
        if dataset == "halumem":
            verdict = old.get("verdict") or verdicts[f"{row['id']}:m1"]
            row["m1"].update(verdict=verdict, correct=verdict == "Correct")
        else:
            row["m1"]["historical_strict_correct"] = old["correct"]
        reuse_reader(row)


def reuse_reader(row):
    old = row["m1"]
    if "answer" in old and row["c"]["context"] == old["context"]:
        for key in ("answer", "prompt_tokens", "correct", "verdict"):
            if key in old:
                row["c"][key] = old[key]
        row["c"]["reader_reused"] = True


def qa_jobs(rows, phase, arms=ARMS):
    jobs = []
    for row in rows:
        # Identical contexts share a single answer and a single verdict.
        active = (("m1",) if arms == ARMS and row["m1"]["context"] == row["c"]["context"]
                  else arms)
        for arm in active:
            cached = "answer" in row[arm] if phase == "reader" else row[arm]["correct"] is not None
            if not cached:
                jobs.append({"job_id": f"{row['id']}:{arm}", "row": row, "arm": arm})
    return jobs


def qa_request(dataset, phase, row, arm):
    opts = {}
    if phase == "reader":
        prompt = replay.reader_prompt(row, arm)
    elif dataset == "halumem":
        prompt = replay.judge_input(row, row[arm]["answer"])
        opts["response_format"] = {"type": "json_object"}
    else:
        prompt = get_anscheck_prompt(row["kind"], row["question"], row["answer"],
                                     row[arm]["answer"], abstention="_abs" in row["id"])
        opts.update(max_tokens=2000, top_p=0.8)
    return dict(model=replay.MODEL, temperature=0, messages=[{"role": "user", "content": prompt}], **opts)


def qa_result(dataset, phase, response, prompt_tokens):
    if phase == "reader":
        if not response:
            raise ValueError("Reader returned no answer")
        return {"answer": response, "prompt_tokens": prompt_tokens, "reader_reused": False}
    if dataset == "halumem":
        verdict = replay.parse_verdict(response)
        return {"verdict": verdict, "correct": verdict == "Correct"}
    label = (response or "").strip().lower().rstrip(".")
    if label not in ("yes", "no"):
        raise ValueError("LongMemEval judge did not return yes or no")
    return {"correct": label == "yes"}


def run_phase(dataset, output, rows, phase, workers, arms=ARMS):
    path = output / f"{phase}.jsonl"
    api = API(output)

    def call(job):
        request = qa_request(dataset, phase, job["row"], job["arm"])
        result = api.call("chat", phase, job["job_id"], **request)
        return qa_result(dataset, phase, result.choices[0].message.content,
                         result.usage.prompt_tokens if result.usage else None)

    jobs = qa_jobs(rows, phase, arms)
    try:
        run_jobs(path, jobs, call, workers)
    finally:
        records = {r["job_id"]: r for r in read_jsonl(path) if r.get("ok")}
        for job in jobs:
            if job["job_id"] in records:
                record = records[job["job_id"]]
                job["row"][job["arm"]].update({k: v for k, v in record.items() if k not in {"ok", "job_id"}})
        if arms == ARMS:
            for row in rows:
                reuse_reader(row)


def summarize(rows):
    grouped = {("all", "all"): rows}
    for row in rows:
        for key in ("kind", "user"):
            grouped.setdefault((key, row[key]), []).append(row)
    report = []
    for (dimension, name), items in grouped.items():
        summary = {"dimension": dimension, "group": name, "questions": len(items)}
        for metric in ("candidate_complete", "context_complete", "candidate_sessions_complete",
                       "context_sessions_complete", "correct", "prompt_tokens"):
            pairs = [(r["m1"].get(metric), r["c"].get(metric)) for r in items
                     if all(r[arm].get(metric) is not None for arm in ARMS)]
            if metric == "prompt_tokens":
                summary[metric] = {"paired": len(pairs), "means": [mean(a) for a in zip(*pairs)],
                                   "mean_delta": mean(b - a for a, b in pairs) if pairs else None}
            elif pairs:
                summary[metric] = dict(paired=len(pairs), m1=sum(a for a, _ in pairs),
                                       c=sum(b for _, b in pairs), gains=sum(b and not a for a, b in pairs),
                                       losses=sum(a and not b for a, b in pairs))
        judged = [r for r in items if all(r[a].get("verdict") for a in ARMS)]
        if judged:
            summary["verdicts"] = {"paired": len(judged), **{
                a: {v: sum(r[a]["verdict"] == v for r in judged) for v in replay.VERDICTS} for a in ARMS}}
        summary["mean_memory_tokens"] = {a: mean(r[a]["memory_tokens"] for r in items) for a in ARMS}
        summary["mean_memory_count"] = {a: mean(r[a]["memory_count"] for r in items) for a in ARMS}
        summary["retrieval_ms"] = {a: {"p50": median(times), "p95": float(percentile(times, 95))}
                                   for a in ARMS if (times := [r[a]["retrieval_ms"] for r in items])}
        summary["changed_contexts"] = sum(r["m1"]["context"] != r["c"]["context"] for r in items)
        report.append(summary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*SOURCES, "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--cohort", type=Path, help="Use a prepared LongMemEval cohort")
    parser.add_argument("--m1-root", type=Path, help="Directory containing the custom longmemeval_m1 archive")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retrieval-workers", type=int, choices=range(1, 6), default=1, metavar="N")
    parser.add_argument("--limit", type=int, help="Local fixture only, per input cohort")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Prepare offline retrieval artifacts")
    mode.add_argument("--answer", action="store_true", help="Resume QA using prepared retrieval artifacts")
    args = parser.parse_args()
    if (bool(args.cohort) != bool(args.m1_root)
            or args.cohort and (args.dataset != "longmemeval" or args.output_dir == OUTPUT)):
        parser.error("Custom inputs require --cohort, --m1-root, --dataset longmemeval and a new --output-dir")
    if args.limit is not None and (args.limit < 1 or args.output_dir == OUTPUT or args.answer):
        parser.error("--limit requires a positive count, an explicit fixture output directory and offline mode")
    for dataset in SOURCES if args.dataset == "all" else (args.dataset,):
        output = args.output_dir / dataset
        path = output / "retrieval.jsonl"
        if not args.answer:
            if (output / "reader.jsonl").exists() or (output / "judge.jsonl").exists():
                parser.error(f"QA receipts exist in {output}; use --answer or a new output directory")
            write_jsonl(path, retrieve(dataset, output, args))
        if not path.is_file():
            parser.error(f"Run the offline stage first: {path}")
        rows = read_jsonl(path)
        restore_old_answers(dataset, rows)
        if not args.answer:
            estimate = {phase: len(qa_jobs(rows, phase)) for phase in ("reader", "judge")}
            write_json(output / "qa_estimate.json", estimate)
            print(f"{dataset}: up to {estimate['reader']} reader and {estimate['judge']} judge calls",
                  flush=True)
        try:
            for phase in ("reader", "judge"):
                if args.answer:
                    run_phase(dataset, output, rows, phase, args.workers)
        except (ConnectionFailure, RuntimeError) as exc:
            print(exc, flush=True)
            return 1
        finally:
            for row in rows:
                prior, current = (row[a]["prompt_tokens"] for a in ARMS)
                row["prompt_tokens_delta"] = current - prior if None not in (prior, current) else None
            write_jsonl(output / "per_question.jsonl", rows)
            groups = summarize(rows)
            write_json(output / "summary.json", {
                "status": "complete" if groups[0].get("correct", {}).get("paired") == len(rows) else "qa_pending",
                "reader_model": replay.MODEL, "judge_model": replay.MODEL,
                "judge_protocol": "SA-Mem three-way" if dataset == "halumem" else "LongMemEval yes/no",
                "candidate_k": {"m1": replay.CANDIDATE_K, "c": 40}, "reader_k": replay.READER_K,
                "memory_budget": rerank.BUDGET, "groups": groups,
            })
            print(f"{dataset}: {len(rows)} questions. Summary: {output / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
