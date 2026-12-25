"""Prepare and resume length-Buffer M1 builds on disjoint 100-question LME-S shards."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime
import fcntl
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from experiments import evaluate_lme100_boundaries as boundaries
from experiments import evaluate_lme100_whole as whole

evidence, fresh = whole.evidence, whole.fresh
rebuild = fresh.rebuild
OUTPUT = fresh.OUTPUT.with_name("lme_buffer_expansion")
SHARD_SIZE, LANES, SEED = 100, 10, 20261224
DEFAULT_ARM = "h1"


def canonical_sample(row):
    """Preserve every occurrence and map gold IDs to their annotated occurrences."""
    original = row["haystack_session_ids"]
    used = set(original)
    seen = Counter()
    mapping = defaultdict(list)
    normalized = []
    for sid, messages in zip(original, row["haystack_sessions"], strict=True):
        seen[sid] += 1
        key = sid
        if seen[sid] > 1:
            key = f"{sid}__lme_occurrence_{seen[sid]}"
            while key in used:
                key += "_"
            used.add(key)
        normalized.append(key)
        mapping[sid].append((key, any(msg.get("has_answer") is True for msg in messages)))
    gold = []
    for sid in row["answer_session_ids"]:
        candidates = mapping.get(sid, ())
        marked = [key for key, has_answer in candidates if has_answer]
        if len(candidates) > 1 and not marked:
            raise ValueError(f"Ambiguous repeated gold session {sid} in {row['question_id']}")
        gold.extend(marked or [key for key, _ in candidates] or [sid])
    return {**row, "haystack_session_ids": normalized, "answer_session_ids": list(dict.fromkeys(gold))}


def split_ids(samples, development):
    remaining = defaultdict(list)
    for qid, row in samples.items():
        if qid not in development:
            remaining[row["question_type"]].append(qid)
    rng = Random(SEED)
    order = [development]
    for _ in range(4):
        total = sum(map(len, remaining.values()))
        fractions = {kind: divmod(SHARD_SIZE * len(items), total) for kind, items in remaining.items()}
        remainder = SHARD_SIZE - sum(q for q, _ in fractions.values())
        extra = set(sorted(fractions, key=lambda k: (-fractions[k][1], k))[:remainder])
        ids = []
        for kind in sorted(remaining):
            take = fractions[kind][0] + (kind in extra)
            chosen = rng.sample(sorted(remaining[kind]), take)
            ids.extend(chosen)
            selected = set(chosen)
            remaining[kind] = [qid for qid in remaining[kind] if qid not in selected]
        order.append(sorted(ids))
    if len({qid for ids in order for qid in ids}) != 500 or any(len(ids) != SHARD_SIZE for ids in order):
        raise ValueError("Expected five disjoint 100-question LME-S shards")
    return order


def length_blocks(session, block_id, *, dialogue_limit=boundaries.DIALOGUE_LIMIT):
    lines = boundaries.numbered_lines(session)
    pairs = boundaries.rounds(session)
    sizes = [boundaries.encode_size(msg["text"]) if msg["role"] == "user" else 0
             for msg in session.messages]
    chunks = boundaries.length_buffers(pairs, [sum(sizes[a - 1:b]) for a, b in pairs],
                                       ["\n".join(lines[a - 1:b]) for a, b in pairs], dialogue_limit=dialogue_limit)
    spans = [(chunk[0][0], chunk[-1][1]) for chunk in chunks]
    boundaries.check_partition(session, spans)
    return [
        {"user_id": session.user_id, "block_id": block_id + i,
         "coverage": {"session_id": session.session_id, "start_idx": start, "end_idx": end}}
        for i, (start, end) in enumerate(spans)
    ]


def prepare_lane(directory, samples, dialogue_limit):
    fresh.write_cohort(directory, samples)
    cohort = evidence.read_json(directory / "cohort.json")
    ids = Counter()
    blocks = []
    for session in rebuild.load_sessions(cohort, fresh.DATASET):
        current = length_blocks(session, ids[session.user_id], dialogue_limit=dialogue_limit)
        ids[session.user_id] += len(current)
        blocks.extend(current)
    evidence.write_jsonl(directory / "frozen" / "final_boxes_content.jsonl", blocks)
    return len(blocks)


def prepare(args):
    raw = evidence.read_json(args.data)
    samples = {row["question_id"]: canonical_sample(row) for row in raw}
    manifest_path = args.output_dir / "manifest.json"
    existing = evidence.read_json(manifest_path) if manifest_path.exists() else None
    source_manifest = args.source_dir / "manifest.json"
    if source_manifest.exists():
        source_groups = evidence.read_json(source_manifest)["groups"]
        development = [qid for ids in source_groups.values() for qid in ids]
    else:
        chosen, _ = fresh.stratified_sample(raw)
        pilot = [min((r for r in chosen if r["question_type"] == kind),
                     key=lambda row: (fresh.question_size(row), row["question_id"]))
                 for kind in ("single-session-assistant", "temporal-reasoning")]
        pilot_ids = {r["question_id"] for r in pilot}
        remaining = [r for r in chosen if r["question_id"] not in pilot_ids]
        development = [r["question_id"] for r in pilot]
        development.extend(r["question_id"] for i in range(len(fresh.SHARDS))
                           for r in remaining[i::len(fresh.SHARDS)])
    splits = split_ids(samples, development)
    duplicate_questions = [r["question_id"] for r in raw
                           if len(set(r["haystack_session_ids"])) != len(r["haystack_session_ids"])]
    settings = {
        "dataset": str(args.data.resolve()), "development_source": str(args.source_dir.resolve()),
        "seed": SEED, "model": rebuild.MODEL, "user_buffer_tokens": boundaries.USER_LIMIT,
        "dialogue_buffer_tokens": args.dialogue_limit,
        "normalized_duplicate_session_questions": sorted(duplicate_questions),
        "shards": {f"{i + 1:02d}": ids for i, ids in enumerate(splits)}, "lanes_per_shard": LANES,
    }
    if existing and any(existing[k] != val for k, val in settings.items()):
        raise ValueError("Data, split or construction settings changed; use a new output directory")
    totals = dict(existing["prepared_blocks"]) if existing else {}
    for shard, ids in list(settings["shards"].items())[:args.shards]:
        if shard not in totals:
            totals[shard] = sum(
                prepare_lane(args.output_dir / shard / f"lane_{lane:02d}",
                             [samples[qid] for qid in ids[lane::LANES]], args.dialogue_limit)
                for lane in range(LANES)
            )
        print(f"Shard {shard}: {len(ids)} questions, {totals[shard]} frozen blocks", flush=True)
    audit = boundaries.OUTPUT / "summary.json"
    if args.dialogue_limit == boundaries.DIALOGUE_LIMIT and audit.exists():
        expected = evidence.read_json(audit)["groups"]["all"]["length"]["blocks"]
        if totals["01"] != expected:
            raise ValueError(f"Development split no longer reproduces the archived {expected} length-Buffer blocks")
    settings["prepared_blocks"] = totals
    evidence.write_json(manifest_path, settings)


def freeze_arm(output, whole_dir, arm=None):
    lock = output / "frozen_eval.json"
    if not (whole_dir / "summary.json").exists():
        if arm not in (None, DEFAULT_ARM):
            raise ValueError("H2 requires the archived paired H1/H2 evaluation")
        frozen = {"arm": DEFAULT_ARM, "retrieval": {"blocks": 5, "budget": None},
                  "reader_model": rebuild.MODEL, "reranker": fresh.rerank.REVISION}
        if lock.exists():
            if any(evidence.read_json(lock).get(key) != value for key, value in frozen.items()):
                raise ValueError("Existing frozen evaluation settings differ from H1")
            return
        evidence.write_json(lock, frozen)
        return
    report = evidence.read_json(whole_dir / "summary.json")
    result = report["groups"]["all"]
    if any(result[name]["correct"]["denominator"] != SHARD_SIZE for name in whole.ARMS):
        raise ValueError("Complete both H1 and H2 QA runs on development before freezing evaluation")
    selected = arm or DEFAULT_ARM
    correct = result[selected]["correct"]["count"]
    frozen = {"arm": selected, "development_correct": correct, "development_summary": str(whole_dir.resolve()),
              "retrieval": report["settings"][selected], "reader_model": rebuild.MODEL,
              "reranker": report["settings"]["reranker"]}
    if lock.exists() and evidence.read_json(lock) != frozen and any(output.glob("evaluation_*")):
        raise ValueError("Evaluation artifacts already exist for a different frozen configuration")
    evidence.write_json(lock, frozen)


def build_lane(directory):
    api = fresh.API(directory)
    args = SimpleNamespace(cohort=directory / "cohort.json", dataset=fresh.DATASET,
                           output_dir=directory / "m1", llm_model=rebuild.MODEL,
                           limit_sessions=None, resume=True, api_route="relayrouter")
    result = rebuild.rebuild(args, api, extract=fresh.extract_with_retry)
    if result["sessions_completed"] != result["sessions_total"]:
        raise ValueError(f"Incomplete M1 lane {directory}")
    return result


def build(args):
    manifest = evidence.read_json(args.output_dir / "manifest.json")
    shards = list(manifest["shards"])[:args.shards]
    if any(shard not in manifest["prepared_blocks"] for shard in shards):
        raise ValueError("Prepare the requested shards before construction")
    lanes = [lane for shard in shards for lane in sorted((args.output_dir / shard).glob("lane_*"))]
    stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(build_lane, lane): lane for lane in lanes}
        try:
            for job in as_completed(jobs):
                lane = jobs[job]
                stats[str(lane.relative_to(args.output_dir))] = job.result()
        except Exception:
            for job in jobs:
                job.cancel()
            raise
    evidence.write_json(args.output_dir / f"build_stats_{len(shards) * SHARD_SIZE}.json", stats)


def hybrid_order(row, history, model, encoder):
    # Same user-only BM25 and M1-event route as the archived hybrid experiment.
    entries = []
    for session, block in sorted(history, key=lambda item: item[1]["block_id"]):
        if passages := fresh.history_passages(session, block):
            entries.append((session, block, *passages))
    temporal = fresh.replay.TemporalIndex()
    temporal.build_from_blocks([entry[3] for entry in entries])
    texts, owners = evidence.dense_inputs(entries)
    vectors = encoder.encode(texts)
    bm25 = fresh.htm.BM25(":memory:", [entry[2] for entry in entries])
    started = perf_counter()
    with closing(bm25.connection):
        reference = datetime.fromisoformat(rebuild.normalize_time(row["as_of"])).replace(tzinfo=None)
        directive = fresh.replay.FastParser.try_parse(row["question"], reference)
        pool, _, _ = fresh.replay.candidate_pool(set(range(len(entries))), temporal, directive)
        limit = min(fresh.TOP_K, len(pool))
        lexical = fresh.htm.unique_prefix(limit, bm25.rank(row["question"], pool), sorted(pool))
        dense = []
        if len(vectors):
            values = vectors @ encoder.encode([row["question"]])[0]
            block_scores = np.full(len(entries), -np.inf)
            np.maximum.at(block_scores, owners, values)
            dense = sorted((i for i in pool if np.isfinite(block_scores[i])),
                           key=lambda i: (-block_scores[i], i))[:limit]
    candidates = fresh.htm.fuse(lexical, dense)[:limit]
    ordered = whole.rerank(row["question"], entries, candidates, model)
    return entries, candidates, ordered, reference, started


def hybrid_context(row, history, arm, model, encoder):
    entries, candidates, ordered, reference, started = hybrid_order(row, history, model, encoder)
    packed = fresh.pack_context(ordered, entries, memory_budget=None) if arm == "h1" else whole.pack_h2(ordered, entries)
    ids = [entries[i][1]["block_id"] for i in candidates]
    turns = {(span.session, span.turn) for span in evidence.whole_spans(entries, candidates)}
    result = whole.arm_result(row, packed, ids, turns, (perf_counter() - started) * 1000)
    result["retrieval_ms"] = result.pop("replay_ms")
    return {**row, "reference_date": reference.isoformat(), "dataset": fresh.DATASET, arm: result}


def publish_eval(output, rows, settings):
    arm = settings["arm"]
    grouped = defaultdict(list, {"all": rows})
    for row in rows:
        grouped[row["shard"]].append(row)
        grouped[f"{row['shard']}/{row['kind']}"].append(row)
        grouped["development" if row["shard"] == "01" else "heldout"].append(row)
    groups = {}
    for group, items in grouped.items():
        result = {}
        for metric in ("correct", "candidate_complete", "context_complete"):
            vals = [row[arm][metric] for row in items if row[arm].get(metric) is not None]
            result[metric] = {"count": sum(vals), "denominator": len(vals)}
        for metric in ("memory_tokens", "prompt_tokens", "output_tokens", "retrieval_ms"):
            result[metric] = whole.context.distribution([row[arm][metric] for row in items
                                                       if row[arm].get(metric) is not None])
        groups[group] = {arm: result}
    report = {"settings": settings, "questions": len(rows), "groups": groups}
    evidence.write_jsonl(output / "per_question.jsonl", rows)
    evidence.write_json(output / "summary.json", report)
    return report


def archived_offline(settings, manifest, archives):
    rows = {}
    arm = settings["arm"]
    for archive in archives:
        prior = evidence.read_json(archive / "summary.json")["settings"]
        shards = prior["shards"]
        expected = list(manifest["shards"])[:int(archive.name.removeprefix("evaluation_")) // SHARD_SIZE]
        if shards != expected or any(prior[key] != value for key, value in settings.items() if key != "shards"):
            raise ValueError(f"Frozen settings differ in {archive}")
        requests = {r["id"]: r["request"]
                    for r in evidence.read_jsonl(archive / arm / "requests.jsonl")}
        for shard in shards:
            for qid in manifest["shards"][shard]:
                path = archive / "offline" / f"{qid}.json"
                if not path.exists():
                    continue
                row = evidence.read_json(path)
                request = evidence.reader.reader_request({**row, "b": row[arm]})
                if row["id"] != qid or row["shard"] != shard or (requests and requests.get(qid) != request):
                    raise ValueError(f"Archived retrieval or Reader request mismatch for {qid}")
                rows[qid] = row
    return rows


def prior_evaluations(root, shard_count):
    return tuple(path for n in range(1, shard_count)
                 if (path := root / f"evaluation_{n * SHARD_SIZE}").joinpath("summary.json").exists())


def evaluate(args):
    settings = evidence.read_json(args.output_dir / "frozen_eval.json")
    arm = settings["arm"]
    manifest = evidence.read_json(args.output_dir / "manifest.json")
    settings["shards"] = list(manifest["shards"])[:args.shards]
    args.arm = arm
    root = args.output_dir
    archives = prior_evaluations(root, args.shards)
    args.output_dir = root / f"evaluation_{args.shards * SHARD_SIZE}"
    args.output_dir.mkdir(exist_ok=True)
    args.context_dir, args.reader_dir, args.previous_dir = whole.context.OUTPUT, evidence.reader.OUTPUT, args.whole_dir
    results = args.output_dir / "per_question.jsonl"
    if results.exists():
        rows = evidence.read_jsonl(results)
    elif args.stage == "offline":
        reused = archived_offline(settings, manifest, archives)
        rows_by_id = dict(reused)
        model = encoder = None
        for shard in settings["shards"]:
            for qid in manifest["shards"][shard]:
                path = args.output_dir / "offline" / f"{qid}.json"
                if qid not in rows_by_id and path.exists():
                    rows_by_id[qid] = evidence.read_json(path)
            if all(qid in rows_by_id for qid in manifest["shards"][shard]):
                continue
            if model is None:
                frozen_reranker = settings["reranker"]
                model_dir = None if frozen_reranker == fresh.rerank.REVISION else Path(frozen_reranker)
                model = fresh.rerank.LocalReranker(model_dir, "cpu", 16)
                model.torch.set_num_threads(4)
                encoder = fresh.htm.DenseEncoder(None, "cpu")
            for lane in sorted((root / shard).glob("lane_*")):
                stats = evidence.read_json(lane / "m1" / "build_stats.json")
                if stats["sessions_completed"] != stats["sessions_total"]:
                    raise ValueError(f"Complete M1 construction before evaluating {lane}")
                cohort = evidence.read_json(lane / "cohort.json")
                pending = [row for row in fresh.replay.question_cases(cohort, fresh.DATASET, paired_only=False)
                           if row["id"] not in rows_by_id]
                if not pending:
                    continue
                sessions = {(s.user_id, s.session_id): s for s in rebuild.load_sessions(cohort, fresh.DATASET)}
                histories = defaultdict(list)
                for block in rebuild.read_rows(lane / "m1" / "final_boxes_content.jsonl"):
                    qid = block["user_id"]
                    histories[qid].append((sessions[qid, block["coverage"]["session_id"]], block))
                for row in pending:
                    qid = row["id"]
                    result = hybrid_context({**row, "shard": shard}, histories[qid], arm, model, encoder)
                    evidence.write_json(args.output_dir / "offline" / f"{qid}.json", result)
                    rows_by_id[qid] = result
                    if len(rows_by_id) % 20 == 0:
                        print(f"Expansion replay: {len(rows_by_id)}/{args.shards * SHARD_SIZE}", flush=True)
        rows = [rows_by_id[qid] for shard in settings["shards"] for qid in manifest["shards"][shard]]
        print(f"Reused {len(reused)} archived retrieval rows", flush=True)
    else:
        raise ValueError("Run expansion offline after completing construction")
    expected_shards = {qid: shard for shard in settings["shards"] for qid in manifest["shards"][shard]}
    if len(rows) != len(expected_shards) or {r["id"]: r["shard"] for r in rows} != expected_shards:
        raise ValueError("Expansion evaluation does not cover all requested questions")
    summary = publish_eval(args.output_dir, rows, settings)
    if args.stage == "qa":
        summary = evidence.run_qa(args, rows, settings, arms=(arm,), publish_results=publish_eval,
                                  archives=(*(archive / arm for archive in archives), root / "reader_repair_200"))
    print({shard: result[arm]["correct"] for shard, result in summary["groups"].items()
           if "/" not in shard}, flush=True)


def judge_jobs(dest, jobs, workers, archives=()):
    request_path = dest / "requests.jsonl"
    if request_path.exists() and evidence.read_jsonl(request_path) != jobs:
        raise ValueError("Saved answers changed since this judge run was prepared")
    if not request_path.exists():
        evidence.write_jsonl(request_path, jobs)
    api = fresh.API(dest)
    cache = whole.context.cached_requests(*archives)

    def judge(job):
        request = job["request"]
        cached = cache.get(("judge", whole.context.request_key(request)))
        if cached is not None:
            return {**cached, "judge_reused": True}
        response = api.call("chat", "judge", job["job_id"], **request)
        return evidence.reader.qa_result(fresh.DATASET, "judge", response.choices[0].message.content, None)

    records = evidence.reader.run_jobs(dest / "judge.jsonl", jobs, judge, workers)
    return {job["job_id"]: records[job["job_id"]]["correct"] for job in jobs}


def repair_readers(args):
    archive = args.output_dir / "evaluation_200"
    arm = evidence.read_json(archive / "summary.json")["settings"]["arm"]
    dest = args.output_dir / "reader_repair_200"
    archived_reader = {r["job_id"]: r for r in evidence.read_jsonl(archive / arm / "reader.jsonl") if r["ok"]}
    requests = {r["id"]: r["request"] for r in evidence.read_jsonl(archive / arm / "requests.jsonl")}
    repaired, jobs = {}, []
    for row in evidence.read_jsonl(archive / "per_question.jsonl"):
        qid = row["id"]
        receipt = archived_reader[qid]
        if receipt.get("reader_failure") != "missing_or_empty_answer":
            continue
        if evidence.reader.reader_request({**row, "b": row[arm]}) != requests[qid]:
            raise ValueError(f"Archived Reader request mismatch for {qid}")
        recovered = evidence.reader.parse_reader(receipt["raw_response"])
        if "answer" not in recovered or receipt["finish_reason"] != "stop":
            continue
        row[arm].update(recovered)
        repaired[qid] = recovered["answer"]
        for model in ("gpt-4o-mini", "gpt-4.1-mini"):
            request = evidence.reader.qa_request(fresh.DATASET, "judge", row, arm)
            request["model"] = model
            jobs.append({"job_id": f"{qid}/{model}", "request": request})
    if not jobs:
        raise ValueError("No structured answers recovered from the 200-question archive")
    evidence.write_json(dest / "recovered_answers.json", repaired)
    verdicts = judge_jobs(dest, jobs, args.workers)
    summary = {qid: {model: verdicts[f"{qid}/{model}"] for model in ("gpt-4o-mini", "gpt-4.1-mini")}
               for qid in repaired}
    evidence.write_json(dest / "summary.json", summary)
    print(summary, flush=True)


def judge_tsm(args):
    root = args.output_dir / f"evaluation_{args.shards * SHARD_SIZE}"
    settings = evidence.read_json(root / "summary.json")["settings"]
    rows = evidence.read_jsonl(root / "per_question.jsonl")
    arm = settings["arm"]
    if len(rows) != args.shards * SHARD_SIZE or any(row[arm].get("correct") is None for row in rows):
        raise ValueError("Complete the original judge pass before the TSM judge pass")
    dest = root / "tsm_gpt41_mini"
    dest.mkdir(exist_ok=True)
    jobs, failures = [], set()
    for row in rows:
        if row[arm].get("reader_failure"):
            failures.add(row["id"])
            continue
        request = evidence.reader.qa_request(fresh.DATASET, "judge", row, arm)
        request["model"] = "gpt-4.1-mini"
        jobs.append({"job_id": row["id"], "request": request})
    archives = prior_evaluations(args.output_dir, args.shards)
    records = judge_jobs(dest, jobs, args.workers, (
        *(archive / "tsm_gpt41_mini" for archive in archives), args.output_dir / "reader_repair_200",
    ))
    records.update(dict.fromkeys(failures, False))
    groups = defaultdict(list, {"all": rows})
    for row in rows:
        groups[row["shard"]].append(row)
        groups[f"{row['shard']}/{row['kind']}"].append(row)
        groups["development" if row["shard"] == "01" else "heldout"].append(row)
    summary = {"judge_model": "gpt-4.1-mini", "prompt_protocol": "TSM Appendix A.4 (LongMemEval)",
               "reader_model": settings["reader_model"], "arm": arm,
               "groups": {k: {"correct": sum(records[r["id"]] for r in items), "denominator": len(items),
                              "original_judge_correct": sum(r[arm]["correct"] for r in items)}
                          for k, items in groups.items()}}
    evidence.write_json(dest / "summary.json", summary)
    print(summary["groups"]["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "build", "freeze", "offline", "qa", "judge-tsm", "repair-readers"))
    parser.add_argument("--data", type=Path, default=fresh.DATA)
    parser.add_argument("--source-dir", type=Path, default=fresh.OUTPUT)
    parser.add_argument("--whole-dir", type=Path, default=whole.OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--dialogue-limit", type=int, default=boundaries.DIALOGUE_LIMIT, help="Serialized dialogue cap during prepare")
    parser.add_argument("--shards", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=9)
    parser.add_argument("--arm", choices=whole.ARMS)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if any(args.output_dir.is_relative_to(path.resolve()) for path in (args.source_dir, args.whole_dir)):
        parser.error("Save expansion artifacts outside the input archives")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_name = ".reader_repair.lock" if args.stage == "repair-readers" else ".lock"
    with (args.output_dir / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "freeze":
            freeze_arm(args.output_dir, args.whole_dir, args.arm)
        else:
            {"prepare": prepare, "build": build, "offline": evaluate, "qa": evaluate,
             "judge-tsm": judge_tsm, "repair-readers": repair_readers}[args.stage](args)


if __name__ == "__main__":
    main()
