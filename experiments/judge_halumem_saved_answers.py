"""Measure three-way QA outcomes for the five completed HaluMem users."""

import argparse
from pathlib import Path

from experiments.evaluate_m0_m1 import ARM_NAMES, MODEL, ROUND, VERDICTS, judge_input, parse_verdict
from experiments.halumem_topic_fixed10.runtime import API, ConnectionFailure, read_jsonl, run_jobs, write_json
from experiments.rebuild_memblock import read_rows

SOURCES = (ROUND / "expanded_validation/qa", ROUND / "halumem_fifth_user/qa")
OUTPUT = ROUND / "halumem_five_user_qa_verdicts"


def load_jobs():
    jobs = []
    for source in SOURCES:
        for row in read_rows(source / "paired_questions.jsonl"):
            if row["dataset"] != "halumem":
                continue
            for arm in ARM_NAMES:
                answer = row[arm]
                if not isinstance(answer.get("answer"), str) or not isinstance(answer.get("correct"), bool):
                    raise ValueError(f"Missing saved answer or judgment for {row['id']} {arm}")
                jobs.append({
                    "job_id": f"{row['id']}:{arm}", "question_id": row["id"], "user": row["user"],
                    "arm": arm, "prompt": judge_input(row, answer["answer"]),
                    "prior_correct": answer["correct"], "prior_verdict": answer.get("verdict"),
                })
    if len(jobs) != 1826 or len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Expected 913 distinct HaluMem questions with two saved answers each")
    return jobs


def summarize(jobs, records):
    grouped = {"all": jobs}
    for job in jobs:
        grouped.setdefault(job["user"], []).append(job)
    summary = {}
    for name, group in grouped.items():
        by_question = {}
        for job in group:
            record = records.get(job["job_id"], {})
            verdict = job["prior_verdict"] or (record["verdict"] if record.get("ok") else None)
            if verdict in VERDICTS:
                by_question.setdefault(job["question_id"], {})[job["arm"]] = verdict
        paired = [labels for labels in by_question.values() if len(labels) == len(ARM_NAMES)]
        result = {"questions": len(group) // len(ARM_NAMES), "paired": len(paired)}
        for arm in ARM_NAMES:
            counts = {label: sum(p[arm] == label for p in paired) for label in VERDICTS}
            result[arm] = {
                "counts": counts,
                "rates": {label: count / len(paired) if paired else None for label, count in counts.items()},
                "historical_correct": sum(job["prior_correct"] for job in group if job["arm"] == arm),
            }
        summary[name] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=4, metavar="N")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = load_jobs()
    pending = [job for job in jobs if job["prior_verdict"] not in VERDICTS]
    print(f"{len(jobs) // 2} QA pairs, {len(pending)} historical answers to rejudge, "
          f"{len(jobs) - len(pending)} existing verdicts to reuse", flush=True)
    if args.dry_run:
        return 0

    api = API(args.output_dir)
    judgments = args.output_dir / "qa_judgments.jsonl"

    def judge(job):
        result = api.call("chat", "qa_judge", job["job_id"], model=MODEL, temperature=0,
                          messages=[{"role": "user", "content": job["prompt"]}],
                          response_format={"type": "json_object"})
        return {"verdict": parse_verdict(result.choices[0].message.content)}

    try:
        run_jobs(judgments, pending, judge, args.workers)
    except (ConnectionFailure, RuntimeError) as error:
        print(error, flush=True)
        return 1
    finally:
        records = {row["job_id"]: row for row in read_jsonl(judgments)}
        summary = summarize(jobs, records)
        path = args.output_dir / "summary.json"
        write_json(path, {"judge_model": MODEL, "sources": list(map(str, SOURCES)),
                          "status": "complete" if summary["all"]["paired"] == 913 else "incomplete",
                          "results": summary})
        print(f"{summary['all']['paired']}/913 pairs with both verdicts. Summary: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
