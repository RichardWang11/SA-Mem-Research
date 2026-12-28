"""Compare archived M0 and rebuilt M1 on the frozen development cohort."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
import json
import os
import re
from pathlib import Path
from statistics import mean
from time import sleep

import httpx
from openai import APIConnectionError, OpenAI
from sklearn.feature_extraction.text import HashingVectorizer
import tiktoken

from experiments.halumem_memblock_ablation.core import evidence_state
from experiments.rebuild_memblock import (
    ARCHIVES, MODEL, ROOT, _try_load_dotenv, block_messages, json_line,
    halumem_users, prepare_sessions, read_rows, write_atomic,
)
from generate_prompts import EVALUATION_PROMPT_FOR_QUESTION, PROMPT_QA_ANSWER
from retrieval.interval_tree_index import TemporalIndex
from retrieval.query_pasing_byllm import FastParser, dispatch_temporal_filter


ROUND = ROOT / "out/first_round_20261219"
HALU_AUDIT = ROOT / "out/halumem_memblock_ablation"
ARM_NAMES = ("m0", "m1")
VERDICTS = ("Correct", "Hallucination", "Omission")
CANDIDATE_K = 20
READER_K = 5
RECONNECT_DELAYS = (0, 5, 15, 30, 60)
ENCODING = tiktoken.get_encoding("o200k_base")
VECTORIZER = HashingVectorizer(ngram_range=(1, 2), stop_words="english", alternate_sign=False)
LOCOMO_TYPES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
AUDITED_HALU_USER = "2e36c193-a605-8cc7-70ff-80b2336d4980"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def question_cases(cohort, dataset, *, paired_only=True):
    if dataset == "locomo":
        config = cohort["LoCoMo"]
        raw = read_json(config["path"])
        for entry in config["conversations"]:
            uid = entry["user_id"]
            for index in entry["qa_indices"]:
                qa = raw[uid]["qa"][index]
                yield dict(id=f"{uid}:{index}", user=str(uid), question=qa["question"],
                           answer=qa["answer"], kind=LOCOMO_TYPES[qa["category"]],
                           targets=qa.get("evidence") or [], cutoff=None, as_of=None)
    elif dataset == "halumem":
        config = cohort["HaluMem"]
        specs = halumem_users(config)
        wanted = {spec["uuid"] for spec in specs}
        raw_users = {r["uuid"]: r for r in read_rows(Path(config["path"])) if r["uuid"] in wanted}
        audit_questions = {r["qa_idx"]: r["question"] for r in
                           read_rows(HALU_AUDIT / "run_02/questions.jsonl")}
        reviews = {r["qa_idx"]: r for r in read_rows(HALU_AUDIT / "run_04/frozen_evidence.jsonl")}
        for spec in specs:
            uid = spec["uuid"]
            raw = raw_users[uid]
            for entry in spec["cases"]:
                index = entry["qa_index"]
                session = raw["sessions"][entry["session_index"]]
                qa = session["questions"][entry["question_index"]]
                review = reviews.get(index) if uid == AUDITED_HALU_USER else None
                if review is not None and qa["question"] != audit_questions[index]:
                    raise ValueError(f"HaluMem audited question differs at index {index}")
                qid = str(index) if uid == AUDITED_HALU_USER else f"{uid}:{index}"
                yield dict(id=qid, user=uid, question=qa["question"], answer=qa["answer"],
                           kind=qa["question_type"], targets=review, cutoff=entry["session_index"] + 1,
                           as_of=None, judge_points=qa["evidence"])
    else:
        config = cohort["LongMemEval_S"]
        # b1 holds the original dual-stage archive. The tenth history has merged extraction only.
        selected = {r["question_id"] for r in config["cases"]}
        if paired_only:
            ids = {str(b["user_id"]) for b in read_rows(
                ROOT / "out" / ARCHIVES[dataset][0] / "final_boxes_content.jsonl"
            )}
            selected &= ids
            if len(selected) != 9:
                raise ValueError(f"Expected nine paired LongMemEval-S histories, found {len(selected)}")
        for qa in read_json(config["path"]):
            uid = qa["question_id"]
            if uid in selected:
                gold_sessions = set(qa["answer_session_ids"])
                targets, session_only = [], []
                for sid, turns in zip(qa["haystack_session_ids"], qa["haystack_sessions"], strict=True):
                    if sid not in gold_sessions:
                        continue
                    annotated = [f"{sid}:{i}" for i, turn in enumerate(turns, 1)
                                 if turn.get("has_answer") is True]
                    targets.extend(annotated or [sid])
                    if not annotated:
                        session_only.append(sid)
                yield dict(id=uid, user=uid, question=qa["question"], answer=qa["answer"],
                           kind=qa["question_type"], targets=targets,
                           gold_sessions=qa["answer_session_ids"], session_only=session_only,
                           cutoff=None, as_of=qa["question_date"])


def source_ids(session, messages, dataset):
    if dataset == "locomo":
        return {message["dia_id"] for message in messages.values()}
    if dataset == "halumem":
        return {f"{session.session_id}:{i}": len(message["text"]) for i, message in messages.items()}
    return {session.session_id, *(f"{session.session_id}:{i}" for i in messages)}


def shared_blocks(cohort, m1_root, dataset, users, available_only=False):
    rebuilt = defaultdict(dict)
    for row in read_rows(m1_root / f"{dataset}_m1/final_boxes_content.jsonl"):
        rebuilt[str(row["user_id"])][row["block_id"]] = row

    if dataset == "halumem":
        audited = read_json(HALU_AUDIT / "run_02/utterances.json")
    result = defaultdict(list)
    incomplete = set()
    for session, frozen in prepare_sessions(cohort, dataset):
        if session.user_id not in users:
            continue
        for block in frozen:
            bid = block["block_id"]
            new = rebuilt[session.user_id].get(bid)
            if new is None and available_only:
                incomplete.add(session.user_id)
                continue
            if new is None:
                raise ValueError(f"M1 rebuild missing for {dataset}/{session.user_id}/{bid}")
            if new["coverage"] != block["coverage"]:
                raise ValueError(f"Block spans differ for {session.user_id}/{bid}")
            messages = block_messages(session, block)
            raw = [f"Session window: {session.start} -> {session.end}"]
            for message in messages.values():
                stamp = message["time"] if message["time"] != "Unknown" else session.start
                raw.append(f"{stamp} {message['role']}: {message['text']}")
            sources = source_ids(session, messages, dataset)
            if dataset == "halumem" and session.user_id == AUDITED_HALU_USER:
                for i, msg in messages.items():
                    key = f"{session.session_id}:{i}"
                    if audited[key]["text"] != msg["text"]:
                        raise ValueError(f"HaluMem audited source differs at {key}")
            result[session.user_id].append((block, new, "\n".join(raw), sources, session))
    return {uid: blocks for uid, blocks in result.items() if uid not in incomplete}


def vector_text(text, block):
    topic = block["features"].get("topic_kw_text", "")
    events = [event["description"] for event in block["events"] if event.get("description")][:20]
    return " ".join((text, topic, " | ".join(events)))


def candidate_pool(eligible, index, directive):
    if not directive or directive["intent"] in {"STATIC", "PLANNING"}:
        return eligible, None, False
    match = directive.get("_time_match")
    axis = directive["time_axis"]
    if not match or match.boundary in {"ANCHOR", "NONE"} or axis == "NONE":
        return eligible, None, False

    def lookup(event_axis):
        return eligible.intersection(index.query_temporal(
            match.start or match.end, match.end, match.boundary, use_event_time=event_axis
        ))

    matched, mode = dispatch_temporal_filter(axis, lambda: lookup(True), lambda: lookup(False))
    return matched or eligible, mode, not matched


def audit_locomo_sources(targets, available):
    """Separate audit metric. Do not change the benchmark's raw evidence IDs."""
    normalized = set()
    for group in targets:
        if group in available:
            normalized.add(group)
            continue
        for token in re.split(r"[\s;]+", group.strip()):
            match = re.fullmatch(r"D:?(\d+):(\d+)", token)
            if not match:
                return None
            source = f"D{int(match[1])}:{int(match[2])}"
            if source not in available:
                return None
            normalized.add(source)
    return normalized or None


def coverage(dataset, targets, indices, blocks):
    if not targets:
        return None, None
    if dataset == "halumem":
        spans = {sid: end for i in indices for sid, end in blocks[i][3].items()}
        selected = {i: blocks[i][3] for i in indices}
        state = evidence_state(indices, spans, targets, selected)
        groups = state["complete_groups"]
        complete = None if groups is None else bool(groups)
        count = len(targets["evidence"])
        recall = len(state["evidence"]) / count if count and len(state["mapped"]) == count else None
        return complete, recall
    required = set(targets)
    found = {source for i in indices for source in blocks[i][3]}
    return required <= found, len(required & found) / len(required)


def pack_context(candidates, blocks, budget):
    used, context, selected = 0, "", []
    for i in candidates:
        proposed = "\n\n".join(filter(None, (context, blocks[i][2])))
        tokens = len(ENCODING.encode_ordinary(proposed))
        if tokens <= budget:
            used, context = tokens, proposed
            selected.append(i)
            if len(selected) == READER_K:
                break
    return selected, context, used


def evaluate_question(dataset, qa, blocks, indexes, matrices, budget):
    eligible = {i for i, row in enumerate(blocks) if qa["cutoff"] is None
                or int(row[4].session_id.removeprefix("session_")) <= qa["cutoff"]}
    base = datetime.strptime(qa["as_of"], "%Y/%m/%d (%a) %H:%M") if qa["as_of"] else None
    if base is None:
        base = max(datetime.fromisoformat(blocks[i][4].end).replace(tzinfo=None) for i in eligible
                   if blocks[i][4].end != "Unknown")
    directive = FastParser.try_parse(qa["question"], base)
    query = VECTORIZER.transform([qa["question"]])
    record = {k: v for k, v in qa.items() if k != "targets"}
    eligible_complete, eligible_recall = coverage(dataset, qa["targets"], eligible, blocks)
    record.update(dataset=dataset, eligible_blocks=len(eligible), reference_date=base.isoformat(),
                  query_axis=directive["time_axis"] if directive else None,
                  eligible_complete=eligible_complete, eligible_recall=eligible_recall)
    for arm, index, vectors in zip(ARM_NAMES, indexes, matrices, strict=True):
        pool, mode, fallback = candidate_pool(eligible, index, directive)
        scores = (vectors @ query.T).toarray().ravel()
        candidates = sorted(pool, key=lambda i: (-scores[i], blocks[i][0]["block_id"]))[:CANDIDATE_K]
        selected, context, used = pack_context(candidates, blocks, budget)
        metrics = {"filter_mode": mode, "empty_filter_fallback": fallback,
                   "pool_blocks": len(pool), "memory_tokens": used, "memory_count": len(selected),
                   "context": context, "prompt_tokens": None, "correct": None}
        for stage, indices in (("pool", pool), ("candidate", candidates), ("context", selected)):
            complete, recall = coverage(dataset, qa["targets"], indices, blocks)
            metrics[f"{stage}_complete"], metrics[f"{stage}_recall"] = complete, recall
            if dataset == "longmemeval":
                session_complete, _ = coverage(dataset, qa["gold_sessions"], indices, blocks)
                metrics[f"{stage}_sessions_complete"] = session_complete
            if stage != "pool":
                metrics[f"{stage}_ids"] = [blocks[i][0]["block_id"] for i in indices]
        record[arm] = metrics
    record["memory_tokens_delta"] = record["m1"]["memory_tokens"] - record["m0"]["memory_tokens"]
    record["prompt_tokens_delta"] = None
    return record


def retrieve(args):
    cohort = read_json(args.cohort)
    for dataset in (ARCHIVES if args.dataset == "all" else (args.dataset,)):
        grouped = defaultdict(list)
        for qa in question_cases(cohort, dataset):
            grouped[qa["user"]].append(qa)
        available = shared_blocks(cohort, args.m1_root, dataset, grouped, args.available_only)
        missing = set(grouped) - available.keys()
        if missing:
            print(f"{dataset}: {sum(len(grouped[uid]) for uid in missing)} questions waiting for "
                  f"completed histories ({', '.join(sorted(missing))})", flush=True)
        for uid, blocks in available.items():
            indexes, matrices = [], []
            for arm in range(2):
                index = TemporalIndex()
                index.build_from_blocks([b[arm] for b in blocks])
                indexes.append(index)
                matrices.append(VECTORIZER.transform([vector_text(b[2], b[arm]) for b in blocks]))
            for qa in grouped[uid]:
                yield evaluate_question(dataset, qa, blocks, indexes, matrices, args.memory_budget)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], "all"].append(row)
        groups[row["dataset"], row["kind"]].append(row)
    summary = []
    for (dataset, kind), items in groups.items():
        report = dict(dataset=dataset, kind=kind, questions=len(items),
                      mean_memory_tokens=[round(mean(r[a]["memory_tokens"] for r in items), 2)
                                          for a in ARM_NAMES])
        eligible = [r["eligible_complete"] for r in items if r["eligible_complete"] is not None]
        report["eligible_complete"] = dict(labeled=len(eligible), complete=sum(eligible))
        for metric in ("pool_complete", "candidate_complete", "context_complete", "correct"):
            pairs = [(r["m0"][metric], r["m1"][metric]) for r in items
                     if all(r[a][metric] is not None for a in ARM_NAMES)]
            report[metric] = dict(paired=len(pairs), m0=sum(a for a, _ in pairs),
                                  m1=sum(b for _, b in pairs),
                                  gains=sum(not a and b for a, b in pairs),
                                  losses=sum(a and not b for a, b in pairs))
        labeled = [r for r in items if all(r[a].get("verdict") in VERDICTS for a in ARM_NAMES)]
        if labeled:
            report["verdicts"] = {"paired": len(labeled)}
            for arm in ARM_NAMES:
                counts = {label: sum(r[arm]["verdict"] == label for r in labeled) for label in VERDICTS}
                report["verdicts"][arm] = {
                    "counts": counts, "rates": {label: count / len(labeled) for label, count in counts.items()}
                }
        for stage in ("pool", "candidate", "context"):
            metric = f"{stage}_recall"
            pairs = [(r["m0"][metric], r["m1"][metric]) for r in items
                     if all(r[a][metric] is not None for a in ARM_NAMES)]
            report[metric] = dict(paired=len(pairs),
                                  means=[round(mean(values), 4) for values in zip(*pairs)])
        usage = [(r["m0"]["prompt_tokens"], r["m1"]["prompt_tokens"]) for r in items
                 if r["prompt_tokens_delta"] is not None]
        report["prompt_tokens"] = dict(
            paired=len(usage), means=[mean(values) for values in zip(*usage)],
            mean_delta=mean(m1 - m0 for m0, m1 in usage) if usage else None,
        )
        report["time_filtered"] = sum(r["m0"]["filter_mode"] is not None for r in items)
        report["empty_filter_fallback"] = [sum(r[a]["empty_filter_fallback"] for r in items)
                                           for a in ARM_NAMES]
        summary.append(report)
    return summary


def summarize_splits(rows):
    splits = {
        "locomo_holdout": [r for r in rows if r["dataset"] == "locomo"
                           and r["user"] in {"6", "7", "8", "9"}],
        "halumem_added_users": [r for r in rows if r["dataset"] == "halumem"
                                and r["user"] != AUDITED_HALU_USER],
    }
    for uid in dict.fromkeys(r["user"] for r in rows if r["dataset"] == "halumem"):
        splits[uid] = [r for r in rows if r["dataset"] == "halumem" and r["user"] == uid]
    return {name: summarize(items) for name, items in splits.items() if items}


class ReaderConnectionFailure(RuntimeError):
    pass


def chat_completion(client, row, arm, phase, **request):
    try:
        return client.chat.completions.create(**request)
    except APIConnectionError as error:
        causes = []
        cause = error
        while cause is not None:
            causes.append(cause)
            cause = cause.__cause__
        chain = " -> ".join(type(cause).__name__ for cause in causes)
        detail = " ".join(str(cause).lower() for cause in causes)
        if "name resolution" in detail or "getaddrinfo" in detail or "name or service not known" in detail:
            hint = "DNS lookup failed"
        elif any(isinstance(cause, httpx.ProxyError) for cause in causes):
            hint = "proxy connection failed"
        elif "certificate_verify_failed" in detail or "ssl" in detail or "tls" in detail:
            hint = "TLS connection failed"
        elif "connection refused" in detail:
            hint = "connection refused by endpoint or proxy"
        elif "operation not permitted" in detail or "permission denied" in detail:
            hint = "network access denied by the runtime"
        else:
            hint = "network connection interrupted"
        raise ReaderConnectionFailure(
            f"RelayRouter {phase} failed for {row['dataset']}/{row['id']} {arm}: "
            f"{hint} ({chain})."
        ) from error


def judge_input(row, response):
    return EVALUATION_PROMPT_FOR_QUESTION.format(
        question=row["question"], reference_answer=row["answer"],
        key_memory_points=json.dumps(row.get("judge_points", []), ensure_ascii=False),
        response=response,
    )


def parse_verdict(content):
    verdict = json.loads(content)["evaluation_result"]
    if verdict not in VERDICTS:
        raise ValueError(f"Invalid judge classification: {verdict!r}")
    return verdict


def reader_prompt(row, arm):
    question = row["question"]
    if row["dataset"] != "locomo":
        question = f"Question date: {row['as_of'] or row['reference_date']}\n{question}"
    return PROMPT_QA_ANSWER.format(memories=row[arm]["context"], question=question)


def answer_question(client, row, arm, model, cached, save):
    prompt = reader_prompt(row, arm)
    receipt = cached.get((row["dataset"], row["id"], arm, model), {})
    if receipt.get("reader_prompt") != prompt:
        receipt = {}
    if "answer" not in receipt:
        if client is None:
            return
        result = chat_completion(
            client, row, arm, "reader",
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0
        )
        receipt = dict(dataset=row["dataset"], id=row["id"], arm=arm, model=model,
                       reader_prompt=prompt, answer=result.choices[0].message.content,
                       prompt_tokens=result.usage.prompt_tokens if result.usage else None)
        save(receipt)
    row[arm].update({k: receipt[k] for k in ("answer", "prompt_tokens")})
    judge_prompt = judge_input(row, receipt["answer"])
    if receipt.get("judge_prompt", judge_prompt) != judge_prompt:
        receipt = {k: v for k, v in receipt.items() if k not in {"correct", "verdict"}}
    if "correct" not in receipt:
        if client is None:
            return
        result = chat_completion(
            client, row, arm, "judge",
            model=model, messages=[{"role": "user", "content": judge_prompt}], temperature=0,
            response_format={"type": "json_object"},
        )
        verdict = parse_verdict(result.choices[0].message.content)
        receipt["correct"] = verdict == "Correct"
        receipt["verdict"] = verdict
        receipt["judge_prompt"] = judge_prompt
        save(receipt)
    row[arm]["correct"] = receipt["correct"]
    if "verdict" in receipt:
        row[arm]["verdict"] = receipt["verdict"]


def answer(args, rows):
    _try_load_dotenv(str(ROOT / ".env"))
    path = args.output_dir / "qa_receipts.jsonl"
    cached = {}
    if args.reuse_evaluation:
        source = args.reuse_evaluation
        previous = {(r["dataset"], r["id"]): r for r in read_rows(source / "paired_questions.jsonl")}
        for r in read_rows(source / "qa_receipts.jsonl"):
            key = r["dataset"], r["id"], r["arm"], r["model"]
            prior = previous.get(key[:2])
            cached[key] = r.copy()
            if "correct" in r and prior and prior[r["arm"]].get("answer") == r["answer"]:
                cached[key].setdefault("judge_prompt", judge_input(prior, r["answer"]))
            else:
                cached[key].pop("correct", None)
                cached[key].pop("verdict", None)
    if path.exists():
        for r in read_rows(path):
            cached[r["dataset"], r["id"], r["arm"], r["model"]] = r
    recorded = sum(r["model"] == args.model and "correct" in r for r in cached.values())
    print(f"Loaded {recorded} completed reader/judge arms for {args.model}", flush=True)
    def connect():
        return OpenAI(api_key=os.environ["TSM_JUDGE_API_KEY"],
                      base_url=os.environ["TSM_JUDGE_BASE_URL"],
                      timeout=httpx.Timeout(120, connect=15), max_retries=2)

    with ExitStack() as connection, path.open("a", encoding="utf-8") as stream:
        client = None if args.cached_only else connection.enter_context(connect())

        def save(receipt):
            stream.write(json_line(receipt))
            stream.flush()
            key = (receipt["dataset"], receipt["id"], receipt["arm"], receipt["model"])
            cached[key] = receipt.copy()

        for index, row in enumerate(rows, start=1):
            try:
                for arm in ARM_NAMES:
                    for delay in RECONNECT_DELAYS:
                        if delay:
                            print(f"{failure} Reconnecting with a fresh connection in {delay}s.",
                                  flush=True)
                            connection.close()
                            sleep(delay)
                            client = connection.enter_context(connect())
                        try:
                            answer_question(client, row, arm, args.model, cached, save)
                        except ReaderConnectionFailure as error:
                            failure = error
                        else:
                            break
                    else:
                        raise failure
            finally:
                m0, m1 = (row[arm]["prompt_tokens"] for arm in ARM_NAMES)
                if m0 is not None and m1 is not None:
                    row["prompt_tokens_delta"] = m1 - m0
            if index % 25 == 0 or index == len(rows):
                print(f"Completed answer evaluation for {index}/{len(rows)} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=ROUND / "cohort.json")
    parser.add_argument("--m1-root", type=Path, default=ROUND / "relayrouter")
    parser.add_argument("--output-dir", type=Path, default=ROUND / "m0_m1_evaluation")
    parser.add_argument("--memory-budget", type=int, default=4000)
    answer_mode = parser.add_mutually_exclusive_group()
    answer_mode.add_argument("--answer", action="store_true",
                             help="Run the fixed reader and judge via RelayRouter")
    answer_mode.add_argument("--cached-only", action="store_true",
                             help="Load matching saved answers and scores without API requests")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--dataset", choices=(*ARCHIVES, "all"), default="all")
    parser.add_argument("--available-only", action="store_true",
                        help="Evaluate only users or histories whose M1 rebuild is complete")
    parser.add_argument("--reuse-evaluation", type=Path, help="Read matching first-round QA receipts")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "paired_questions.jsonl"
    rows = list(retrieve(args))
    print(f"Computed {len(rows)} offline pairs", flush=True)
    try:
        if args.answer or args.cached_only:
            answer(args, rows)
    except ReaderConnectionFailure as error:
        parser.exit(1, f"{error} Reconnection attempts exhausted. "
                       "Rerun with the same output directory to resume.\n")
    finally:
        write_atomic(path, map(json_line, rows))
        report = dict(config=dict(candidate_k=CANDIDATE_K, reader_k=READER_K,
                                 memory_budget=args.memory_budget, reader_model=args.model,
                                 judge_model=args.model, graph=False,
                                 ranker="cosine on hashed English unigrams and bigrams",
                                 time_parser="local FastParser, anchors disabled",
                                 longmemeval_evidence="has_answer turns with session fallback where unannotated",
                                 cohort=str(args.cohort), m1_root=str(args.m1_root)),
                      groups=summarize(rows), splits=summarize_splits(rows))
        write_atomic(args.output_dir / "summary.json", [json.dumps(report, indent=2) + "\n"])


if __name__ == "__main__":
    main()
