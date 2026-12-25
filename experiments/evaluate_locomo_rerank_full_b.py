"""Complete MiniLM-reranked M1 QA on all 1,540 non-adversarial LoCoMo questions."""

import argparse
import platform
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from numpy import percentile

from experiments import evaluate_locomo_rerank_qa as qa
from experiments.halumem_topic_fixed10.runtime import API, read_json, run_jobs, write_json, write_jsonl

OUTPUT = qa.OUTPUT.with_name("locomo_m1_rerank_full_b")


def load():
    rows = list(qa.replay.read_rows(qa.SOURCE))
    splits = Counter(r["split"] for r in rows)
    if splits != {"development": 885, "holdout": 655} or len({r["id"] for r in rows}) != 1540:
        raise ValueError("Expected 885 development and 655 held-out LoCoMo questions")
    manifest = read_json(qa.OUTPUT / "manifest.json")
    holdout = {r["id"] for r in rows if r["split"] == "holdout"}
    if manifest["model"] != qa.MODEL or set(manifest["question_ids"]) != holdout:
        raise ValueError("The archived holdout must match the model and questions used by this run")
    held_readers = qa.successful(qa.OUTPUT / "answers.jsonl")
    held_judges = qa.successful(qa.OUTPUT / "judgments.jsonl")
    for row in rows:
        if row["id"] not in holdout:
            continue
        job_id = f"{row['id']}:b"
        if (held_readers[job_id]["memory_tokens"] != row["b"]["memory_tokens"] or
            any(f"{job_id}:{p}" not in held_judges for p in qa.PROTOCOLS)):
            raise ValueError(f"Saved B results differ from the offline archive for {row['id']}")
    jobs = [{"job_id": f"{r['id']}:b", "row": r, "arm": "b", "position": 1}
            for r in rows if r["split"] == "development"]
    return rows, jobs, held_readers, held_judges, manifest


def stats(rows):
    result = {"questions": len(rows), "answered": sum(r["answer"] is not None for r in rows)}
    for protocol, correct in qa.PROTOCOLS.items():
        verdicts = Counter(r["labels"][protocol] for r in rows if r["labels"][protocol] is not None)
        judged = verdicts.total()
        result[protocol] = {"judged": judged, "counts": dict(verdicts),
                            "accuracy_pct": 100 * verdicts[correct] / judged if judged else None}
    for key in ("prompt_tokens", "memory_tokens", "end_to_end_ms"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = {"observed": len(values), "mean": mean(values) if values else None}
        if key == "end_to_end_ms":
            for value in (50, 95):
                result[key][f"p{value}"] = float(percentile(values, value)) if values else None
    return result


def publish(output, rows, held_readers, held_judges):
    readers = held_readers | qa.successful(output / "answers.jsonl")
    judgments = held_judges | qa.successful(output / "judgments.jsonl")
    items, splits, kinds = [], defaultdict(list), defaultdict(list)
    for row in rows:
        job_id = f"{row['id']}:b"
        receipt = readers.get(job_id, {})
        item = {key: row[key] for key in ("id", "user", "kind", "split", "question", "gold_answer")}
        item.update({key: receipt.get(key) for key in
                     ("answer", "prompt_tokens", "memory_tokens", "memory_count",
                      "retrieval_ms", "reader_ms", "end_to_end_ms")})
        item["labels"] = {p: judgments.get(f"{job_id}:{p}", {}).get("label") for p in qa.PROTOCOLS}
        items.append(item)
        splits[row["split"]].append(item)
        kinds[row["kind"]].append(item)
    overall = stats(items)
    n_answers = overall["answered"]
    n_judgments = sum(overall[p]["judged"] for p in qa.PROTOCOLS)
    complete = n_answers == 1540 and n_judgments == 3080
    write_jsonl(output / "per_question.jsonl", items)
    write_json(output / "summary.json", {
        "status": "complete" if complete else "incomplete", "model": qa.MODEL,
        "reused_holdout": 655, "all": overall,
        "by_split": {key: stats(group) for key, group in splits.items()},
        "by_kind": {key: stats(group) for key, group in kinds.items()},
    })
    print(f"{n_answers}/1540 answers, {n_judgments}/3080 judgments. "
          f"Summary: {output / 'summary.json'}", flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--report-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output_dir.resolve() == qa.OUTPUT.resolve():
        parser.error("Choose a separate output directory for the full B run")
    rows, jobs, held_readers, held_judges, prior = load()
    if args.report_only:
        return 0 if publish(args.output_dir, rows, held_readers, held_judges) else 1
    retrieval = qa.LiveRetrieval([job["row"] for job in jobs])
    if retrieval.model.metadata != prior["reranker"]:
        parser.error("Use the same MiniLM runtime settings as the original A/B run")
    for job in jobs[:4]:
        retrieval.context(job["row"], "b")
    print("Verified live B contexts for four new questions. 655 reused, 885 to run.", flush=True)
    if args.dry_run:
        return 0

    output = args.output_dir
    manifest = {"model": qa.MODEL, "host": platform.node(), "reranker": retrieval.model.metadata,
                "source": str(qa.SOURCE), "held_out_run": str(qa.OUTPUT),
                "new_question_ids": [job["row"]["id"] for job in jobs]}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        parser.error("Resume with the same settings and host, or choose a new output directory")
    write_json(manifest_path, manifest)
    api = API(output)
    template = qa.PROMPT.read_text(encoding="utf-8")
    try:
        for group in (jobs[:1], jobs):
            readers = run_jobs(output / "answers.jsonl", group,
                               lambda job: qa.answer_job(api, retrieval, job), 1)
            run_jobs(output / "judgments.jsonl", qa.judgments_for(group, readers),
                     lambda job: qa.judge_job(api, template, job), 1)
    except RuntimeError as error:
        print(error, flush=True)
    return 0 if publish(output, rows, held_readers, held_judges) else 1


if __name__ == "__main__":
    raise SystemExit(main())
