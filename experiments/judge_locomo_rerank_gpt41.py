"""Rejudge saved LoCoMo M1+MiniLM answers using the TSM LoCoMo rubric and GPT-4.1-mini."""

import argparse
from collections import Counter
from pathlib import Path

from experiments import judge_locomo_saved_answers as locomo
from experiments.evaluate_locomo_rerank_full_b import OUTPUT as QA_OUTPUT
from experiments.halumem_topic_fixed10.runtime import API, ConnectionFailure, read_jsonl, run_jobs, write_json, write_jsonl

MODEL = "gpt-4.1-mini-2025-04-14"
SOURCE = QA_OUTPUT / "per_question.jsonl"
OUTPUT = QA_OUTPUT.with_name("locomo_m1_rerank_b_gpt41_judge")


def load_jobs():
    rows = read_jsonl(SOURCE)
    if Counter(r["kind"] for r in rows) != locomo.TYPES or len({r["id"] for r in rows}) != 1540:
        raise ValueError("Expected the 1,540 non-adversarial LoCoMo answers")
    template = locomo.PROMPT.read_text(encoding="utf-8")
    jobs = []
    for row in rows:
        if not row["answer"] or row["labels"]["mem0"] not in ("CORRECT", "WRONG"):
            raise ValueError(f"Missing saved answer or original Mem0 label for {row['id']}")
        jobs.append({"job_id": row["id"], "kind": row["kind"], "split": row["split"],
                     "prior_label": row["labels"]["mem0"],
                     "prompt": template.format(question=row["question"], gold_answer=row["gold_answer"],
                                               generated_answer=row["answer"])})
    return jobs


def metrics(rows):
    counts = Counter((r["prior_label"], r["label"]) for r in rows if r["label"] is not None)
    judged = counts.total()
    gains, losses = counts["WRONG", "CORRECT"], counts["CORRECT", "WRONG"]
    correct_both = counts["CORRECT", "CORRECT"]
    return {"expected": len(rows), "judged": judged, "gpt41_correct": correct_both + gains,
            "gpt4o_prior_correct_on_judged": correct_both + losses,
            "gpt41_accuracy_pct": 100 * (correct_both + gains) / judged if judged else None,
            "gpt4o_prior_accuracy_pct": 100 * (correct_both + losses) / judged if judged else None,
            "delta_pp": 100 * (gains - losses) / judged if judged else None,
            "wrong_to_correct": gains, "correct_to_wrong": losses}


def report(output, jobs, path):
    records = {r["job_id"]: r for r in read_jsonl(path) if r["ok"] and r.get("model") == MODEL}
    rows = []
    for job in jobs:
        record = records.get(job["job_id"], {})
        row = {key: value for key, value in job.items() if key != "prompt"}
        row.update({key: record.get(key) for key in ("label", "judge_prompt_tokens", "judge_completion_tokens")})
        rows.append(row)
    overall = metrics(rows)
    complete = overall["judged"] == len(rows)
    write_jsonl(output / "per_answer.jsonl", rows)
    write_json(output / "summary.json", {
        "status": "complete" if complete else "incomplete", "source": str(SOURCE),
        "judge_model": MODEL, "prior_judge_model": locomo.MODEL, "temperature": 0,
        "rubric_reference": "https://aclanthology.org/2026.findings-acl.1496.pdf#page=17",
        "all": overall,
        "by_kind": {kind: metrics([r for r in rows if r["kind"] == kind]) for kind in locomo.TYPES},
    })
    print(f"{overall['judged']}/{len(rows)} verdicts. Summary: {output / 'summary.json'}", flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4, metavar="N")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    jobs = load_jobs()
    print(f"{len(jobs)} saved LoCoMo answers, judge {MODEL}", flush=True)
    if args.dry_run:
        return 0
    output = args.output_dir
    path = output / "judgments.jsonl"
    if not args.report_only:
        api = API(output)

        def judge(job):
            try:
                return locomo.score(api, job, model=MODEL)
            except ConnectionFailure as error:
                print(error, flush=True)
                raise

        try:
            run_jobs(path, jobs[:1], judge, 1)
            run_jobs(path, jobs, judge, args.workers)
        except RuntimeError as error:
            print(error, flush=True)
    return 0 if report(output, jobs, path) else 1


if __name__ == "__main__":
    raise SystemExit(main())
