"""Prepare, build, and assemble the 100-question LongMemEval-S cohort."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean
import subprocess
import sys
from time import perf_counter

import build_impl
from build_prompts import PROMPT_MSG_CONTINUATION
from experiments import evaluate_m0_m1 as replay
from experiments import rebuild_memblock as rebuild
from experiments.halumem_topic_fixed10.runtime import API, is_content_filter, write_json, write_jsonl

ROUND = replay.ROUND
OUTPUT = ROUND / "lme100"
SEED_ROOT = ROUND / "relayrouter"
SHARDS = 4
ARCHIVES = (
    "longmemeval_s_gpt_merged_b1", "longmemeval_s_gpt_merged_b3", "longmemeval_s_merged",
    "longmemeval_s_gpt3", "longmemeval_s_gpt2", "longmemeval_s_gpt",
)


def covers_history(blocks, sample):
    sessions = defaultdict(list)
    for block in blocks:
        span = block["coverage"]
        sessions[span["session_id"]].append((span["start_idx"], span["end_idx"]))
    if len({b["block_id"] for b in blocks}) != len(blocks):
        return False
    for sid, messages in zip(sample["haystack_session_ids"], sample["haystack_sessions"], strict=True):
        first = 1
        for start, end in sorted(sessions.pop(sid, [])):
            if start != first or not start <= end <= len(messages):
                return False
            first = end + 1
        if first != len(messages) + 1:
            return False
    return not sessions


def archive_blocks(raw):
    usable = {}
    source_by_id = {}
    for archive in ARCHIVES:
        grouped = defaultdict(list)
        for block in rebuild.read_rows(rebuild.ROOT / "out" / archive / "final_boxes_content.jsonl"):
            uid = str(block["user_id"])
            if uid in raw and uid not in usable:
                grouped[uid].append(block)
        for uid, blocks in grouped.items():
            if covers_history(blocks, raw[uid]):
                usable[uid] = blocks
                source_by_id[uid] = archive
    return usable, source_by_id


def prepare(output):
    original = replay.read_json(ROUND / "cohort.json")["LongMemEval_S"]
    samples = replay.read_json(original["path"])
    raw = {r["question_id"]: r for r in samples
           if len(set(r["haystack_session_ids"])) == len(r["haystack_session_ids"])}
    archived, source_by_id = archive_blocks(raw)
    previous = replay.read_json(SEED_ROOT / "longmemeval_m1/build_stats.json")
    seed_ids = {t["question_id"] for t in original["cases"]}
    if not seed_ids.issubset(archived):
        raise ValueError("Existing M1 histories must all have compatible archived spans")
    # Keep all compatible archives and use a fixed seed for the remaining questions.
    pool = sorted(set(raw) - archived.keys())
    Random(20261223).shuffle(pool)
    quota = Counter(r["question_type"] for r in samples)
    chosen = list(archived)
    by_type = Counter(raw[uid]["question_type"] for uid in chosen)
    while len(chosen) < 100:
        kind = max({raw[uid]["question_type"] for uid in pool},
                   key=lambda k: (100 * quota[k] / len(samples) - by_type[k], k))
        uid = next(uid for uid in pool if raw[uid]["question_type"] == kind)
        pool.remove(uid)
        chosen.append(uid)
        by_type[kind] += 1

    def case(uid):
        sample = raw[uid]
        return dict(question_id=uid, question_type=sample["question_type"],
                    sessions=len(sample["haystack_sessions"]))

    def cohort(ids, directory):
        return {"LongMemEval_S": {"path": original["path"], "cases": [case(uid) for uid in ids],
                                 "archive": str(directory / "frozen")}}

    full = cohort(chosen, output)
    if (output / "cohort.json").exists() and replay.read_json(output / "cohort.json") != full:
        raise ValueError("The prepared cohort differs from the existing evaluation")
    write_json(output / "cohort.json", full)
    missing_by_shard = []
    for shard in range(SHARDS):
        directory = output / f"shard_{shard}"
        ids = chosen[shard::SHARDS]
        write_json(directory / "cohort.json", cohort(ids, directory))
        write_jsonl(directory / "archived.jsonl", [b for uid in ids for b in archived.get(uid, ())])
        missing = [uid for uid in ids if uid not in archived]
        write_json(directory / "missing.json", missing)
        missing_by_shard.append(len(missing))
    need_segment = [uid for uid in chosen if uid not in archived]
    calls = sum(max(0, len(turns) - 2) for uid in need_segment for turns in raw[uid]["haystack_sessions"])
    mean_blocks = mean(len(blocks) for blocks in archived.values())
    estimate = {
        "questions": len(chosen), "question_types": dict(by_type), "archived_sources": source_by_id,
        "existing_m1_histories": len(seed_ids), "archived_segmentation_histories": len(archived),
        "new_segmentation_histories": len(need_segment), "new_segmentation_histories_by_shard": missing_by_shard,
        "segmentation_calls_upper_bound": calls,
        "estimated_m1_calls": round(sum(len(archived[uid]) for uid in chosen if uid in archived and uid not in seed_ids)
                                    + mean_blocks * len(need_segment)),
        "historical_m1_seconds_per_request": previous["wall_seconds"] / previous["chat_requests"],
    }
    write_json(output / "estimate.json", estimate)
    return estimate


class SplitOnly(build_impl.MemoryBuilder):
    def _seal(self, meta, user_id, session_id):
        if not self.msgs:
            return
        self.boxes.append({"user_id": user_id, "block_id": self.bid, "coverage": {
            "session_id": session_id, "start_idx": self.msgs[0]["_temp_idx"],
            "end_idx": self.msgs[-1]["_temp_idx"],
        }})
        self.bid += 1
        self.msgs = []


class RelationWorker:
    def __init__(self, output, *, split_on_filter=False):
        self.api = API(output)
        self.calls = 0
        self.split_on_filter = split_on_filter
        self.filtered_checks = 0

    def check_relation(self, previous, current, note):
        self.calls += 1
        prompt = PROMPT_MSG_CONTINUATION.format(ref="\n".join(previous), curr=current)
        try:
            response = self.api.call("chat", "segment", f"{note}:{self.calls}", model=rebuild.MODEL,
                                     messages=[{"role": "user", "content": prompt}], temperature=0)
        except RuntimeError as error:
            if not self.split_on_filter or not is_content_filter(error.__cause__):
                raise
        else:
            choice = response.choices[0]
            if not self.split_on_filter or choice.finish_reason != "content_filter":
                return "Yes" if "yes" in (choice.message.content or "").lower() else "No"
        self.filtered_checks += 1
        print(f"Content filter during segmentation of {note}; starting a new block", flush=True)
        return "No"


def segment(directory, *, fresh=False):
    cohort = replay.read_json(directory / "cohort.json")["LongMemEval_S"]
    missing = ([case["question_id"] for case in cohort["cases"]] if fresh
               else replay.read_json(directory / "missing.json"))
    if not missing:
        write_jsonl(directory / "frozen/final_boxes_content.jsonl",
                    list(rebuild.read_rows(directory / "archived.jsonl")))
        return
    raw = {r["question_id"]: r for r in replay.read_json(cohort["path"]) if r["question_id"] in missing}
    mx = build_impl._mx()
    mx.Config.BUILD_PREV_MSGS = 2
    mx.Config.BUILD_TRACE_FILE = str(directory / "split_trace.jsonl")
    worker = RelationWorker(directory, split_on_filter=fresh)
    paths = []
    for uid in missing:
        sample = raw[uid]
        builder = SplitOnly(worker)
        for sid, timestamp, messages in zip(sample["haystack_session_ids"], sample["haystack_dates"],
                                             sample["haystack_sessions"], strict=True):
            checkpoint = directory / "split_sessions" / uid / f"{len(paths):04d}.jsonl"
            paths.append(checkpoint)
            if checkpoint.exists():
                builder.bid += sum(1 for _ in rebuild.read_rows(checkpoint))
                continue
            session = rebuild.make_session(uid, sid, timestamp, timestamp, messages)
            started = perf_counter()
            filtered_before = worker.filtered_checks
            for i, msg in enumerate(session.messages, 1):
                builder._process(msg.copy(), {}, uid, sid, i)
            builder._seal({}, uid, sid)
            write_jsonl(checkpoint, builder.boxes)
            if fresh:
                print(f"Segmented {uid}/{sid} in {perf_counter() - started:.2f}s", flush=True)
                if worker.filtered_checks > filtered_before:
                    print(f"{uid}/{sid}: {worker.filtered_checks - filtered_before} filtered split checks", flush=True)
            builder.boxes = []
        print(f"Segmented {uid}", flush=True)
    all_blocks = [] if fresh else list(rebuild.read_rows(directory / "archived.jsonl"))
    for path in paths:
        all_blocks.extend(rebuild.read_rows(path))
    write_jsonl(directory / "frozen/final_boxes_content.jsonl", all_blocks)


def assemble(output):
    ids = set()
    old, rebuilt = [], []
    for shard in range(SHARDS):
        directory = output / f"shard_{shard}"
        result = replay.read_json(directory / "m1/longmemeval_m1/build_stats.json")
        if result["sessions_completed"] != result["sessions_total"]:
            raise ValueError(f"Shard {shard} M1 extraction is incomplete")
        old.extend(rebuild.read_rows(directory / "frozen/final_boxes_content.jsonl"))
        for row in rebuild.read_rows(directory / "m1/longmemeval_m1/final_boxes_content.jsonl"):
            ids.add(str(row["user_id"]))
            rebuilt.append(row)
    cohort = replay.read_json(output / "cohort.json")
    if ids != {r["question_id"] for r in cohort["LongMemEval_S"]["cases"]}:
        raise ValueError("The assembled M1 histories differ from the 100-question cohort")
    write_jsonl(output / "frozen/final_boxes_content.jsonl", old)
    write_jsonl(output / "m1/longmemeval_m1/final_boxes_content.jsonl", rebuilt)
    print(f"Assembled {len(ids)} histories, {len(rebuilt)} MemBlocks", flush=True)


def run(output):
    prefix = [sys.executable, "-B", "-m"]
    processes = []
    for shard in range(SHARDS):
        log = output / f"shard_{shard}/build.log"
        with log.open("a", encoding="utf-8") as handle:
            processes.append(subprocess.Popen(
                [*prefix, "experiments.evaluate_lme100", "build",
                 "--shard", str(shard), "--output-dir", str(output)],
                stdout=handle, stderr=subprocess.STDOUT,
            ))
        print(f"Shard {shard} log: {log}", flush=True)
    failures = [shard for shard, process in enumerate(processes) if process.wait()]
    if failures:
        print(f"Build incomplete for shards {failures}. Rerun to resume.", flush=True)
        return 1
    assemble(output)
    qa_output = output / "evaluation"
    command = [*prefix, "experiments.evaluate_transfer_c", "--dataset", "longmemeval",
               "--output-dir", str(qa_output)]
    if not (qa_output / "longmemeval/retrieval.jsonl").exists():
        status = subprocess.run([
            *command, "--offline", "--cohort", str(output / "cohort.json"),
            "--m1-root", str(output / "m1"), "--device", "cpu", "--retrieval-workers", "4",
        ], check=False).returncode
        if status:
            return status
    return subprocess.run([*command, "--answer", "--workers", "4"], check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "build", "assemble", "run"))
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.stage == "prepare":
        estimate = prepare(output)
        print({k: v for k, v in estimate.items() if k != "archived_sources"}, flush=True)
        return 0
    if args.stage == "assemble":
        assemble(output)
        return 0
    if args.stage == "run":
        if not (output / "cohort.json").exists():
            prepare(output)
        return run(output)
    if args.shard is None:
        parser.error("build requires --shard")
    directory = output / f"shard_{args.shard}"
    if not (directory / "frozen/final_boxes_content.jsonl").exists():
        segment(directory)
    return subprocess.run([
        sys.executable, "-B", "-m", "experiments.rebuild_memblock",
        "--dataset", "longmemeval", "--cohort", str(directory / "cohort.json"),
        "--api-route", "relayrouter", "--reuse-root", str(SEED_ROOT),
        "--output-dir", str(directory / "m1/longmemeval_m1"), "--resume",
    ], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
