"""Compare archived strict LoCoMo judgments with the Mem0 binary rubric."""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from experiments.halumem_topic_fixed10.runtime import (
    API, ConnectionFailure, parse_json, read_json, read_jsonl, run_jobs, write_json, write_jsonl,
)

ROUND = Path(__file__).resolve().parents[1] / "out/first_round_20261219"
SOURCE = ROUND / "expanded_validation/qa/paired_questions.jsonl"
OUTPUT = ROUND / "locomo_dual_judge"
PROMPT = Path(__file__).with_name("locomo_mem0_judge_prompt.txt")
PROMPT_SOURCE = "https://github.com/mem0ai/mem0/blob/393a4fd5/evaluation/metrics/llm_judge.py"
MODEL = "gpt-4o-mini-2024-07-18"
ARMS = ("m0", "m1")
TYPES = {"single-hop": 841, "temporal": 321, "multi-hop": 282, "open-domain": 96}
DATE = re.compile(
    r"\b(?:19\d{2}|20\d{2}|january|february|march|april|may|june|july|august|"
    r"september|october|november|december|yesterday|tomorrow|"
    r"(?:last|next|this) (?:week|month|year))\b", re.I
)
LIST = re.compile(r"[,;/]|\band\b", re.I)


def load_jobs():
    rows = [row for row in read_jsonl(SOURCE) if row["dataset"] == "locomo"]
    if Counter(row["kind"] for row in rows) != TYPES or len({row["id"] for row in rows}) != 1540:
        raise ValueError("Expected the archived 1,540 distinct non-adversarial LoCoMo questions")
    template = PROMPT.read_text(encoding="utf-8")
    jobs = []
    for row in rows:
        for arm in ARMS:
            saved = row[arm]
            if not isinstance(saved.get("answer"), str) or not isinstance(saved.get("correct"), bool):
                raise ValueError(f"Missing archived answer or strict judgment for {row['id']} {arm}")
            jobs.append({
                "job_id": f"{row['id']}:{arm}", "question_id": row["id"], "arm": arm,
                "kind": row["kind"], "question": row["question"], "gold_answer": row["answer"],
                "generated_answer": saved["answer"], "strict_correct": saved["correct"],
                "reader_prompt_tokens": saved["prompt_tokens"],
                "prompt": template.format(question=row["question"], gold_answer=row["answer"],
                                          generated_answer=saved["answer"]),
            })
    return jobs


def score(api, job, model=MODEL):
    response = api.call(
        "chat", "locomo_mem0_judge", job["job_id"], model=model, temperature=0,
        messages=[{"role": "user", "content": job["prompt"]}],
        response_format={"type": "json_object"},
    )
    if response.model != model:
        raise ConnectionFailure(
            f"Requested snapshot {model}, but RelayRouter returned {response.model!r}"
        )
    label = parse_json(response.choices[0].message.content)["label"]
    if label not in ("CORRECT", "WRONG"):
        raise ValueError(f"Invalid Mem0 label: {label!r}")
    usage = response.usage
    return {"label": label, "model": response.model,
            "judge_prompt_tokens": usage.prompt_tokens if usage else None,
            "judge_completion_tokens": usage.completion_tokens if usage else None}


def comparison(group):
    scored = [row for row in group if row["mem0_label"] is not None]
    n = len(scored)
    archived = sum(row["strict_correct"] for row in group)
    strict = sum(row["strict_correct"] for row in scored)
    mem0 = sum(row["mem0_label"] == "CORRECT" for row in scored)
    up = sum(not row["strict_correct"] and row["mem0_label"] == "CORRECT" for row in scored)
    down = sum(row["strict_correct"] and row["mem0_label"] == "WRONG" for row in scored)
    return {
        "expected": len(group), "judged": n,
        "archived_strict_correct": archived,
        "archived_strict_accuracy_pct": 100 * archived / len(group),
        "strict_correct_on_judged": strict, "mem0_correct": mem0,
        "strict_accuracy_pct": 100 * strict / n if n else None,
        "mem0_accuracy_pct": 100 * mem0 / n if n else None,
        "delta_pp": 100 * (up - down) / n if n else None,
        "strict_wrong_mem0_correct": up, "strict_correct_mem0_wrong": down,
    }


def evidence_for(raw, question_id):
    user, index = map(int, question_id.split(":"))
    conversation = raw[user]["conversation"]
    qa = raw[user]["qa"][index]
    passages = []
    for dia_id in qa.get("evidence", []):
        session = f"session_{dia_id.split(':', 1)[0][1:]}"
        passages.extend(
            {"dia_id": dia_id, "session_date": conversation[f"{session}_date_time"],
             "speaker": turn["speaker"], "text": turn.get("text", "")}
            for turn in conversation.get(session, []) if turn["dia_id"] == dia_id
        )
    return passages


def write_review(output, rows):
    raw = read_json(read_json(ROUND / "cohort.json")["LoCoMo"]["path"])
    rng = random.Random(42)
    selected = []
    used = set()
    flips = [r for r in rows if r["strict_correct"] != (r["mem0_label"] == "CORRECT")]
    filters = {
        "date": lambda r: r["kind"] == "temporal" and DATE.search(str(r["gold_answer"])),
        "multi_element": lambda r: r["kind"] == "multi-hop" and LIST.search(str(r["gold_answer"])),
    }
    for topic, qualifies in filters.items():
        candidates = [r for r in flips if qualifies(r)]
        rng.shuffle(candidates)
        for strict_correct in (False, True):
            subgroup = [r for r in candidates if r["strict_correct"] == strict_correct]
            for row in subgroup:
                if row["question_id"] in used:
                    continue
                selected.append((topic, row))
                used.add(row["question_id"])
                if sum(t == topic and r["strict_correct"] == strict_correct for t, r in selected) == 3:
                    break
        for row in candidates:
            if sum(t == topic for t, _ in selected) == 6:
                break
            if row["question_id"] not in used:
                selected.append((topic, row))
                used.add(row["question_id"])
    rng.shuffle(selected)
    packet, key = [], []
    for number, (topic, row) in enumerate(selected, 1):
        review_id = f"R{number:02d}"
        packet.append({
            "review_id": review_id, "topic": topic, "question": row["question"],
            "gold_answer": row["gold_answer"], "generated_answer": row["generated_answer"],
            "source_turns": evidence_for(raw, row["question_id"]),
            "human_label": None, "human_reason": None,
        })
        key.append({"review_id": review_id, **row})
    write_jsonl(output / "blind_review.jsonl", packet)
    write_jsonl(output / "review_key.jsonl", key)


def report(output, jobs):
    records = {row["job_id"]: row for row in read_jsonl(output / "mem0_judgments.jsonl")
               if row.get("ok") and row.get("model") == MODEL}
    rows = []
    for job in jobs:
        record = records.get(job["job_id"], {})
        row = {key: value for key, value in job.items() if key != "prompt"}
        row["mem0_label"] = record.get("label")
        row["judge_prompt_tokens"] = record.get("judge_prompt_tokens")
        row["judge_completion_tokens"] = record.get("judge_completion_tokens")
        rows.append(row)
    done = sum(row["mem0_label"] is not None for row in rows)
    results = []
    for kind in ("overall", *TYPES):
        for arm in ARMS:
            group = [row for row in rows if row["arm"] == arm and
                     (kind == "overall" or row["kind"] == kind)]
            results.append({"kind": kind, "arm": arm, **comparison(group)})
    complete = done == len(jobs)
    write_jsonl(output / "per_answer.jsonl", rows)
    with (output / "by_question_type.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    review_path = output / "blind_review.jsonl"
    if complete and not review_path.exists():
        write_review(output, rows)
    review = read_jsonl(review_path) if complete else []
    write_json(output / "summary.json", {
        "source": str(SOURCE), "strict_judge_archived_model": "gpt-4o-mini",
        "strict_judge_snapshot": None, "mem0_judge_model": MODEL,
        "mem0_prompt_source": PROMPT_SOURCE,
        "mem0_judge_temperature": 0, "status": "complete" if complete else "incomplete",
        "answers_judged": done, "answers_expected": len(jobs), "results": results,
        "human_review_sample_sizes": dict(Counter(row["topic"] for row in review)),
        "human_reviews_recorded": sum(bool(row["human_label"] and row["human_reason"]) for row in review),
    })
    print(f"{done}/{len(jobs)} Mem0 verdicts. Summary: {output / 'summary.json'}", flush=True)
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
    print(f"{len(jobs) // 2} LoCoMo pairs, {len(jobs)} saved answers, Mem0 judge {MODEL}", flush=True)
    if args.dry_run:
        return 0
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        api = API(output)
        path = output / "mem0_judgments.jsonl"

        def judge(job):
            try:
                return score(api, job)
            except ConnectionFailure as error:
                print(error, flush=True)
                raise

        try:
            # Check the pinned model on a real item before sending the rest of the batch.
            for batch, workers in ((jobs[:1], 1), (jobs, args.workers)):
                run_jobs(path, batch, judge, workers)
        except RuntimeError as error:
            print(error, flush=True)
    return 0 if report(output, jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
