"""Expand the first-round M0/M1 comparison without rebuilding completed histories."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from experiments.evaluate_m0_m1 import ROUND, read_json
from experiments.rebuild_memblock import json_line, load_sessions, read_rows, write_atomic


OUTPUT = ROUND / "expanded_validation"
BASE_M1 = ROUND / "relayrouter"
BASE_QA = ROUND / "m0_m1_evaluation"
HOLDOUT = (6, 7, 8, 9)
NEW_HALU_ARCHIVES = {
    "2f1f897e": "halucp-2f1f897e",
    "1b846c59": "halu-1b846c59-categories",
    "348492a7": "halu-348492a7",
}


def expanded_cohort():
    cohort = read_json(ROUND / "cohort.json")
    locomo = cohort["LoCoMo"]
    raw = read_json(locomo["path"])
    ordered = (*HOLDOUT, *(i for i in range(len(raw)) if i not in HOLDOUT))
    locomo["conversations"] = [
        dict(user_id=i, sample_id=raw[i]["sample_id"],
             qa_indices=[j for j, q in enumerate(raw[i]["qa"]) if q["category"] in (1, 2, 3, 4)])
        for i in ordered
    ]
    halu = cohort["HaluMem"]
    added = {}
    for user in read_rows(Path(halu["path"])):
        uid = user["uuid"]
        prefix = uid.split("-")[0]
        if prefix not in NEW_HALU_ARCHIVES:
            continue
        cases = []
        for session_idx, session in enumerate(user["sessions"]):
            for question_idx, _ in enumerate(session.get("questions", [])):
                cases.append(dict(qa_index=len(cases), session_index=session_idx,
                                  question_index=question_idx))
        added[prefix] = dict(uuid=uid, archive=NEW_HALU_ARCHIVES[prefix], cases=cases)
    original = dict(uuid=halu["uuid"], archive="halu-2e36c193", cases=halu["cases"])
    cohort["HaluMem"] = dict(path=halu["path"], users=[*(added[p] for p in NEW_HALU_ARCHIVES), original],
                             visible_through=halu["visible_through"])
    cohort["stage"] = "expanded_validation"
    return cohort


def build_costs(cohort, m1_root):
    archives = {"locomo": ["locomo-all-user"],
                "halumem": [spec["archive"] for spec in cohort["HaluMem"]["users"]],
                "longmemeval": ["longmemeval_s_gpt_merged_b1"]}
    output = {}
    for dataset, runs in archives.items():
        totals = defaultdict(lambda: dict(requests=0, prompt_tokens=0, completion_tokens=0,
                                          usage_missing=0))
        unverified = []
        for name in runs:
            if dataset == "halumem" and name in NEW_HALU_ARCHIVES.values():
                unverified.append(name)
                continue
            path = ROUND.parent / name / "token_stream.jsonl"
            decoder = json.JSONDecoder()
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    while line.strip():
                        line = line.lstrip()
                        row, offset = decoder.raw_decode(line)
                        line = line[offset:]
                        if row.get("stage") != "build":
                            continue
                        note = row.get("note", "")
                        if re.search(r"_NotePS[12]_", note):
                            scope = "extraction"
                        elif note.endswith("_Overhead_Split"):
                            scope = "segmentation"
                        else:
                            continue
                        total = totals[scope]
                        total["requests"] += 1
                        total["prompt_tokens"] += row.get("in") or 0
                        total["completion_tokens"] += row.get("out") or 0
                        total["usage_missing"] += row.get("in") is None or row.get("out") is None
        m1 = read_json(m1_root / f"{dataset}_m1/build_stats.json")
        if dataset == "longmemeval":
            receipts = m1_root / "longmemeval_m1"
            rows = [row for path in (receipts / "reused_token_stream.jsonl",
                                      receipts / "token_stream.jsonl") if path.exists()
                    for row in read_rows(path) if not row["note"].startswith("U50635ada_")]
            paired_sessions = sum(s["user_id"] != "50635ada" for s in
                                  read_json(receipts / "manifest.json")["sessions"])
            m1 = dict(chat_requests=len(rows), prompt_tokens=sum(r["in"] or 0 for r in rows),
                      completion_tokens=sum(r["out"] or 0 for r in rows),
                      usage_missing=sum(r["in"] is None or r["out"] is None for r in rows),
                      sessions_completed=paired_sessions, sessions_total=paired_sessions,
                      scope="paired nine histories")
        output[dataset] = dict(m0=totals, m1=m1, m0_archives_without_verified_usage=unverified,
                               comparable_history_coverage=not unverified
                               and m1["sessions_completed"] == m1["sessions_total"])
        for entry in (totals["extraction"], totals["segmentation"], m1):
            entry["estimated_usd_at_openai_uncached_rate"] = round(
                (entry["prompt_tokens"] * .15 + entry["completion_tokens"] * .60) / 1_000_000, 6
            )
    return output


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cohort_path = output / "cohort.json"
    cohort = expanded_cohort()
    if cohort_path.exists() and read_json(cohort_path) != cohort:
        raise ValueError(f"Frozen cohort differs in {cohort_path}")
    if not cohort_path.exists():
        write_atomic(cohort_path, [json_line(cohort)])
    m1_root = output / "m1"

    def command(module, *options):
        return subprocess.run([sys.executable, "-B", "-m", module, "--cohort", str(cohort_path),
                               *map(str, options)], check=False).returncode

    def build(dataset, *options):
        return command("experiments.rebuild_memblock", "--dataset", dataset,
                       "--api-route", "relayrouter", "--output-dir", m1_root / f"{dataset}_m1",
                       "--reuse-root", BASE_M1, "--resume", *options)

    def evaluate(mode="--answer"):
        return command("experiments.evaluate_m0_m1", "--m1-root", m1_root,
                       "--output-dir", output / "qa", "--available-only",
                       "--reuse-evaluation", BASE_QA, mode)

    for dataset in ("locomo", "halumem", "longmemeval"):
        if build(dataset, "--seed-only"):
            return 1

    def report_costs():
        report = build_costs(cohort, m1_root)
        write_atomic(output / "build_comparison.json", [json.dumps(report, indent=2) + "\n"])

    if args.stage == "prepare":
        report_costs()
        return evaluate("--cached-only")
    if args.stage == "answer":
        report_costs()
        return evaluate()

    # Prioritize held-out LoCoMo conversations. Count missing sessions so a restart
    # cannot accidentally spend the held-out allocation on the other conversations.
    locomo_dir = m1_root / "locomo_m1"
    n_holdout = sum(int(s.user_id) in HOLDOUT for s in load_sessions(cohort, "locomo"))
    missing = sum(not (locomo_dir / "sessions" / f"{index:04d}.jsonl").exists()
                  for index in range(n_holdout))
    with ThreadPoolExecutor(max_workers=2) as pool:
        halu_job = pool.submit(build, "halumem")
        locomo_early = build("locomo", "--limit-sessions", missing) if missing else 0
        halu_status = halu_job.result()
        report_costs()

        if args.stage == "build":
            locomo_status = build("locomo") if not locomo_early else locomo_early
            report_costs()
            return int(bool(halu_status or locomo_status))

        late_job = pool.submit(build, "locomo") if not locomo_early else None
        answer_status = evaluate()
        locomo_status = late_job.result() if late_job else locomo_early
    report_costs()
    if not locomo_status and not answer_status:
        answer_status = evaluate()
    return int(bool(halu_status or locomo_status or answer_status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--stage", choices=("prepare", "build", "answer", "all"), default="all")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
