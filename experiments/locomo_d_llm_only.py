"""Full LoCoMo D evaluation for LLM-only temporal parsing (QueryParser PROMPT_LITE).

Forces all 1,540 questions through the repository's original QueryParser LLM branch
(reusing the 1,131 already-cached LLM parses from locomo_d_time_ablation and running
the remaining 409 FastParser-intercepted questions through the exact same PROMPT_LITE
+ DateResolver pipeline). Evaluates BOTH:
  1. LLM-Only + Hard Filtering (matching D-Rule)
  2. LLM-Only + Soft-S3 (matching D-Soft-S3: dual-channel 30+10, raw, event, uniform, tau=14, lam=6.0)
Retains full detailed per-question retrieval traces (pools, channels, CE scores,
temporal scores, day gaps, combined scores) for Rule vs LLM advantage analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import comb
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep
from types import SimpleNamespace
from typing import Dict, List

from experiments import evaluate_locomo_htm as htm, evaluate_locomo_htm_qa as qa
from experiments.locomo_d_full import BASE, ENV, OUT as SOURCE, client, m1, read, save
from experiments.locomo_d_soft_offline import (
    OFF_ROOT,
    OUT as SOFT_CACHE_ROOT,
    block_temporal_score,
    extract_block_intervals,
    load_inputs,
    parse_iso_date,
)
from retrieval.query_pasing_byllm import FastParser, PROMPT_LITE, QueryParser

OUT = SOURCE.with_name("locomo_d_llm_only")
SOFT_RULE_ROOT = SOURCE.with_name("locomo_d_soft_s3")
MODEL = qa.old.MODEL
replay = htm.replay

SOFT_CONFIG = {
    "channel": "S3-30+10",
    "rerank_budget": 40,
    "norm": "raw",
    "granularity": "event",
    "axis_mode": "uniform",
    "tau_days": 14.0,
    "lambda": 6.0,
}


def checkpoint(path: Path, fn):
    if path.exists():
        return read(path)
    for n in range(6):
        try:
            result = fn()
            save(path, result)
            return result
        except Exception as e:
            if n == 5:
                raise
            print("retry", path.name, type(e).__name__, str(e)[:120], flush=True)
            sleep(2 ** min(n, 4))


def summarize_fast(fast):
    if not fast:
        return None
    tm = fast.get("_time_match")
    return {
        "intent": fast.get("intent"),
        "axis": fast.get("time_axis"),
        "time_kind": (fast.get("time") or {}).get("kind"),
        "time_text": (fast.get("time") or {}).get("text"),
        "boundary": tm.boundary if tm else "NONE",
        "start": tm.start if tm else None,
        "end": tm.end if tm else None,
        "is_fuzzy": bool(tm.is_fuzzy) if tm else False,
    }


def directive_from_llm_record(rec: dict) -> dict:
    d = rec["directive"]
    tc = d["time_constraint"]
    match = SimpleNamespace(start=tc["start"], end=tc["end"], boundary=tc["type"])
    return {
        "intent": d["intent"],
        "time_axis": d["time_axis"],
        "_time_match": match,
    }


def is_active_constraint(d: dict) -> bool:
    if not d or d["intent"] in {"STATIC", "PLANNING"}:
        return False
    tm = d.get("_time_match")
    axis = d.get("time_axis")
    if not tm or tm.boundary in {"ANCHOR", "NONE"} or axis == "NONE":
        return False
    return bool(tm.start or tm.end)


def parse_all():
    OUT.mkdir(exist_ok=True, parents=True)
    rule_rows, _, _, refs = load_inputs()
    prior_parses = {
        r["id"]: r for r in m1.read_rows(OFF_ROOT / "parses.jsonl")
    }
    assert len(prior_parses) == 1540

    dest = OUT / "parses"
    dest.mkdir(exist_ok=True, parents=True)

    with client(ENV) as api:
        parser = QueryParser(client=api, model=MODEL)

        def parse_one(row):
            qid = row["id"]
            q = row["question"]
            base = refs[row["user"]]
            prior = prior_parses[qid]
            assert prior["question"] == q and prior["base"] == base.isoformat()
            fast = FastParser.try_parse(q, base)
            fast_sum = summarize_fast(fast)

            # A former fallback may now take the fast path in the hybrid arm.
            saved = OFF_ROOT / "parses" / f"{qid.replace(':', '_')}.json"
            if prior["source"] == "FAST" and saved.exists():
                old = read(saved)
                if (old["question"], old["base"], old["model"]) == (q, base.isoformat(), MODEL):
                    prior = old
            if prior["source"] == "LLM":
                rec = dict(prior)
                rec["directive"] = asdict(parser._construct_directive(q.strip(), rec["raw"], "LLM", base))
                rec["reused_from_ablation"] = True
                rec["fast_summary"] = fast_sum
                return rec

            def run():
                t0 = perf_counter()
                data = parser._request_json(PROMPT_LITE.replace("{query}", q.strip()))
                directive = asdict(
                    parser._construct_directive(q.strip(), data, "LLM", base)
                )
                return {
                    "id": qid,
                    "question": q,
                    "base": base.isoformat(),
                    "source": "LLM",
                    "model": MODEL,
                    "reused_from_ablation": False,
                    "raw": data,
                    "directive": directive,
                    "elapsed_ms": 1000.0 * (perf_counter() - t0),
                }

            p = checkpoint(dest / f"{qid.replace(':', '_')}.json", run)
            assert (p["question"], p["base"]) == (q, base.isoformat())
            p = dict(p)
            p["directive"] = asdict(parser._construct_directive(q.strip(), p["raw"], "LLM", base))
            p["fast_summary"] = fast_sum
            return p

        with ThreadPoolExecutor(10) as pool:
            parsed = list(pool.map(parse_one, rule_rows))

    assert len(parsed) == 1540
    m1.write_atomic(OUT / "parses.jsonl", map(m1.json_line, parsed))
    reused = sum(r["reused_from_ablation"] for r in parsed)
    active = sum(is_active_constraint(directive_from_llm_record(r)) for r in parsed)
    types = Counter(r["directive"]["time_constraint"]["type"] for r in parsed)
    intents = Counter(r["directive"]["intent"] for r in parsed)
    print(
        f"Parsed all 1540 via LLM-Only: reused={reused}, new={1540-reused}, "
        f"active_constraints={active}, types={dict(types)}, intents={dict(intents)}",
        flush=True,
    )


def retrieve_both():
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    soft_rule_rows = {
        r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")
    }
    parsed_map = {r["id"]: r for r in m1.read_rows(OUT / "parses.jsonl")}
    assert len(parsed_map) == 1540

    # Load existing offline CE score cache (247 questions) to avoid redundant CPU reranking
    prior_ce_cache: Dict[str, Dict[int, float]] = {}
    for p in (SOFT_CACHE_ROOT / "cache").glob("*.json"):
        c = read(p)
        prior_ce_cache[c["id"]] = {int(k): float(v) for k, v in c["ce_scores"].items()}

    index_dir = OUT / "index"
    index_dir.mkdir(exist_ok=True, parents=True)
    hard_dir = OUT / "hard"
    soft_dir = OUT / "soft_s3"
    hard_dir.mkdir(exist_ok=True, parents=True)
    soft_dir.mkdir(exist_ok=True, parents=True)
    detail_cache = OUT / "retrieval_cache"
    detail_cache.mkdir(exist_ok=True, parents=True)

    ranker = encoder = None
    users_sorted = sorted(groups, key=int)
    by_user_rows: Dict[str, List[dict]] = {}
    for row in rule_rows:
        by_user_rows.setdefault(row["user"], []).append(row)

    hard_results_map: Dict[str, dict] = {}
    soft_results_map: Dict[str, dict] = {}

    for u in users_sorted:
        blocks = sorted(groups[u], key=lambda b: b[0]["block_id"])
        ids = [b[0]["block_id"] for b in blocks]
        full = set(range(len(blocks)))
        u_intervals = [extract_block_intervals(b[1]) for b in blocks]
        t_index = replay.TemporalIndex()
        t_index.build_from_blocks([b[1] for b in blocks])
        dialogue = None

        u_rows = by_user_rows[u]
        active_u = 0
        for row in u_rows:
            qid = row["id"]
            q = row["question"]
            off_r = off_rows[qid]
            soft_rule_r = soft_rule_rows[qid]
            prec = parsed_map[qid]
            ldir = directive_from_llm_record(prec)
            tc = prec["directive"]["time_constraint"]
            active = is_active_constraint(ldir)

            llm_meta = {
                "llm_intent": prec["directive"]["intent"],
                "llm_axis": prec["directive"]["time_axis"],
                "llm_boundary": tc["type"],
                "llm_start": tc["start"],
                "llm_end": tc["end"],
                "llm_is_fuzzy": bool(tc["is_fuzzy"]),
                "llm_raw_text": tc["raw_text"],
                "llm_use_tree": bool(prec["directive"]["use_interval_tree"]),
                "llm_active": active,
            }

            if not active:
                # Identical to D-No-Time for both Hard and Soft-S3
                hr = dict(off_r)
                hr.update(
                    mode="llm_hard",
                    **llm_meta,
                    filter_mode=None,
                    empty_filter_fallback=False,
                    full_size=len(full),
                    pool_size=len(full),
                    pool_ids=list(ids),
                    pool_changed_vs_off=False,
                    pool_changed_vs_rule=off_r["pool_changed"],
                    candidate_ce_scores=None,
                    context_changed_vs_off=False,
                    context_changed_vs_rule=off_r["context"] != row["context"],
                )
                sr = dict(off_r)
                sr.update(
                    mode="llm_soft_s3",
                    soft_applied=False,
                    **llm_meta,
                    near14_pool_size=None,
                    time_channel_ids=[],
                    semantic_channel_ids=off_r["candidate_ids"][:30],
                    candidate_ce_scores=None,
                    candidate_time_scores=None,
                    candidate_min_gap_days=None,
                    candidate_combined_scores=None,
                    temporal_matched_in_top5=0,
                    context_changed_vs_off=False,
                    context_changed_vs_rule=off_r["context"] != row["context"],
                    context_changed_vs_rule_soft=off_r["context"] != soft_rule_r["context"],
                )
                hard_results_map[qid] = hr
                soft_results_map[qid] = sr
                continue

            active_u += 1
            cpath = detail_cache / f"{qid.replace(':', '_')}.json"
            bundle = read(cpath) if cpath.exists() else {}
            if bundle.get("query_meta") != llm_meta or bundle.get("question") != q:
                if ranker is None:
                    ranker = htm.offline.LocalReranker(
                        BASE / "ms-marco-MiniLM-L6-v2", "cpu", 16
                    )
                    encoder = htm.DenseEncoder(BASE / "all-MiniLM-L6-v2", "cpu")
                if dialogue is None:
                    dialogue = htm.Dialogue(
                        blocks, ranker, "d", index_dir / f"{u}.sqlite", encoder
                    )

                # Full lexical + dense rankings (computed once per active question)
                t0 = perf_counter()
                lexical_full = dialogue.bm25.rank(q, full)
                event_scores = dialogue.events.vectors @ encoder.encode([q])[0]
                dense_all = dialogue.events.dense_blocks(event_scores, full, ())
                fallback_full = sorted(full)

                # Exact D-No-Time Top-40 semantic candidates
                prefix_full = lexical_full[:20]
                dense_after_prefix = [
                    i for i in dense_all if i not in set(prefix_full)
                ]
                cand_off = htm.unique_prefix(
                    40, prefix_full, dense_after_prefix, lexical_full, fallback_full
                )

                # 1. Hard filtering pool & candidates (identical logic to Dialogue.retrieve)
                hard_pool, filter_mode, empty_fallback = replay.candidate_pool(
                    full, t_index, ldir
                )
                hard_limit = min(40, len(hard_pool))
                lex_hard = [i for i in lexical_full if i in hard_pool]
                prefix_hard = lex_hard[:20]
                dense_hard = [
                    i
                    for i in dense_all
                    if i in hard_pool and i not in set(prefix_hard)
                ]
                cand_hard = htm.unique_prefix(
                    hard_limit,
                    prefix_hard,
                    dense_hard,
                    lex_hard,
                    sorted(hard_pool),
                )

                # 2. Soft-S3 near-14d temporal pool & dual-channel 30+10 candidates
                qs = parse_iso_date(tc["start"])
                qe = parse_iso_date(tc["end"])
                near14_pool = set()
                for i, iv in enumerate(u_intervals):
                    _, min_gap = block_temporal_score(
                        iv,
                        tc["type"],
                        qs,
                        qe,
                        "BOTH_UNION",
                        tau=SOFT_CONFIG["tau_days"],
                        granularity=SOFT_CONFIG["granularity"],
                        axis_mode=SOFT_CONFIG["axis_mode"],
                    )
                    if min_gap is not None and min_gap <= 14:
                        near14_pool.add(i)

                lex_near = [i for i in lexical_full if i in near14_pool]
                den_near = [i for i in dense_all if i in near14_pool]
                time_cand_near14 = htm.unique_prefix(
                    15, lex_near[:10], den_near, lex_near, sorted(near14_pool)
                )
                cand_soft = htm.unique_prefix(
                    SOFT_CONFIG["rerank_budget"],
                    cand_off[:30],
                    time_cand_near14[:10],
                    cand_off,
                )

                # Score union with MiniLM (reusing cached block CE scores when available)
                ce_known = dict(prior_ce_cache.get(qid, {}))
                need_score = sorted(
                    (set(cand_hard) | set(cand_soft) | set(cand_off)) - ce_known.keys()
                )
                if need_score:
                    ce_known.update(ranker.score(q, need_score, dialogue.windows))
                elapsed_ms = 1000.0 * (perf_counter() - t0)

                # Sanity check: cand_off reproduces off_r['context_ids']
                ord_off = sorted(cand_off, key=ce_known.__getitem__, reverse=True)
                sel_off, _, _ = replay.pack_context(ord_off, blocks, htm.offline.BUDGET)
                if [ids[i] for i in sel_off] != off_r["context_ids"]:
                    raise ValueError(f"Zero-drift check failed on {qid}")

                # Compute Soft-S3 temporal & combined scores for all cand_soft
                t_scores = {}
                gap_days = {}
                comb_scores = {}
                for i in cand_soft:
                    ts, mg = block_temporal_score(
                        u_intervals[i],
                        tc["type"],
                        qs,
                        qe,
                        prec["directive"]["time_axis"],
                        tau=SOFT_CONFIG["tau_days"],
                        granularity=SOFT_CONFIG["granularity"],
                        axis_mode=SOFT_CONFIG["axis_mode"],
                    )
                    t_scores[i] = float(ts)
                    gap_days[i] = mg
                    comb_scores[i] = float(ce_known[i] + SOFT_CONFIG["lambda"] * ts)

                ord_hard = sorted(cand_hard, key=lambda i: (-ce_known[i], i))
                sel_hard, ctx_hard, tok_hard = replay.pack_context(
                    ord_hard, blocks, htm.offline.BUDGET
                )
                ord_soft = sorted(
                    cand_soft, key=lambda i: (-comb_scores[i], -ce_known[i], i)
                )
                sel_soft, ctx_soft, tok_soft = replay.pack_context(
                    ord_soft, blocks, htm.offline.BUDGET
                )

                targets = row["gold_sources"]
                def cov(idxs):
                    return replay.coverage("locomo", targets, idxs, blocks)

                bundle = {
                    "id": qid,
                    "query_meta": llm_meta,
                    "question": q,
                    "elapsed_ms": elapsed_ms,
                    "hard": {
                        "filter_mode": filter_mode,
                        "empty_filter_fallback": bool(empty_fallback),
                        "full_size": len(full),
                        "pool_size": len(hard_pool),
                        "pool_ids": [ids[i] for i in sorted(hard_pool)],
                        "pool_complete": cov(hard_pool)[0],
                        "prefix_ids": [ids[i] for i in prefix_hard],
                        "prefix_recall": cov(prefix_hard)[1],
                        "dense_ids": [ids[i] for i in dense_hard[:40]],
                        "candidate_ids": [ids[i] for i in cand_hard],
                        "candidate_complete": cov(cand_hard)[0],
                        "candidate_recall": cov(cand_hard)[1],
                        "context_ids": [ids[i] for i in sel_hard],
                        "final_complete": cov(sel_hard)[0],
                        "final_recall": cov(sel_hard)[1],
                        "context": ctx_hard,
                        "memory_tokens": tok_hard,
                        "candidate_ce_scores": {
                            ids[i]: round(float(ce_known[i]), 6) for i in ord_hard
                        },
                    },
                    "soft": {
                        "near14_pool_size": len(near14_pool),
                        "semantic_channel_ids": [ids[i] for i in cand_off[:30]],
                        "time_channel_ids": [ids[i] for i in time_cand_near14[:10]],
                        "candidate_ids": [ids[i] for i in cand_soft],
                        "candidate_complete": cov(cand_soft)[0],
                        "candidate_recall": cov(cand_soft)[1],
                        "context_ids": [ids[i] for i in sel_soft],
                        "final_complete": cov(sel_soft)[0],
                        "final_recall": cov(sel_soft)[1],
                        "context": ctx_soft,
                        "memory_tokens": tok_soft,
                        "candidate_ce_scores": {
                            ids[i]: round(float(ce_known[i]), 6) for i in ord_soft
                        },
                        "candidate_time_scores": {
                            ids[i]: round(float(t_scores[i]), 6) for i in ord_soft
                        },
                        "candidate_min_gap_days": {
                            ids[i]: gap_days[i] for i in ord_soft
                        },
                        "candidate_combined_scores": {
                            ids[i]: round(float(comb_scores[i]), 6) for i in ord_soft
                        },
                        "temporal_matched_in_top5": sum(
                            t_scores[i] > 0.01 for i in sel_soft
                        ),
                    },
                }
                save(cpath, bundle)

            hb = bundle["hard"]
            hr = dict(off_r)
            hr.update(
                mode="llm_hard",
                **llm_meta,
                **hb,
                retrieval_ms=bundle["elapsed_ms"],
                pool_changed_vs_off=hb["pool_size"] < hb["full_size"],
                pool_changed_vs_rule=set(hb["pool_ids"]) != {ids[i] for i in replay.candidate_pool(
                    full, t_index, FastParser.try_parse(q, refs[u]))[0]},
                context_changed_vs_off=hb["context"] != off_r["context"],
                context_changed_vs_rule=hb["context"] != row["context"],
            )
            sb = bundle["soft"]
            sr = dict(off_r)
            sr.update(
                mode="llm_soft_s3",
                soft_applied=True,
                **llm_meta,
                **sb,
                retrieval_ms=bundle["elapsed_ms"],
                context_changed_vs_off=sb["context"] != off_r["context"],
                context_changed_vs_rule=sb["context"] != row["context"],
                context_changed_vs_rule_soft=sb["context"] != soft_rule_r["context"],
            )
            hard_results_map[qid] = hr
            soft_results_map[qid] = sr

        print(f"user {u}: {len(u_rows)} qs ({active_u} LLM-active)", flush=True)

    hard_rows = [hard_results_map[r["id"]] for r in rule_rows]
    soft_rows = [soft_results_map[r["id"]] for r in rule_rows]
    assert len(hard_rows) == len(soft_rows) == 1540
    m1.write_atomic(hard_dir / "retrieval.jsonl", map(m1.json_line, hard_rows))
    m1.write_atomic(soft_dir / "retrieval.jsonl", map(m1.json_line, soft_rows))

    for label, rows in [("LLM-Hard", hard_rows), ("LLM-Soft-S3", soft_rows)]:
        lab = [r for r in rows if r["final_complete"] is not None]
        fc = sum(bool(r["final_complete"]) for r in lab)
        rec = 100.0 * mean(r["final_recall"] for r in lab)
        chg_off = sum(r["context_changed_vs_off"] for r in rows)
        print(
            f"{label:12s}: FC={fc}/{len(lab)} ({100*fc/len(lab):.2f}%), "
            f"Rec={rec:.2f}%, ctx_changed_vs_off={chg_off}",
            flush=True,
        )


def score_mode(mode_name: str):
    dest = OUT / mode_name
    rows = list(m1.read_rows(dest / "retrieval.jsonl"))

    # All previously verified QA sets we can reuse byte-identically
    ref_sets = [
        (
            "off",
            {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")},
        ),
        (
            "rule",
            {x["id"]: x for x in m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl")},
            {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")},
        ),
        (
            "rule_soft",
            {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")},
        ),
    ]
    # Also reuse the sibling mode if already scored
    sibling = "soft_s3" if mode_name == "hard" else "hard"
    if (OUT / sibling / "qa.jsonl").exists():
        ref_sets.append(
            (
                sibling,
                {x["id"]: x for x in m1.read_rows(OUT / sibling / "retrieval.jsonl")},
                {x["id"]: x for x in m1.read_rows(OUT / sibling / "qa.jsonl")},
            )
        )

    off_qa = ref_sets[0][2]
    template = qa.old.PROMPT.read_text(encoding="utf8")
    reused_counts = Counter()

    prior_req_dirs = [
        OFF_ROOT / "requests",
        SOFT_RULE_ROOT / "requests",
        OUT / "requests",
    ]

    with client(ENV) as api:
        def evaluate(row):
            qid = row["id"]
            base = off_qa[qid]
            answer = dict(base)
            answer.update(
                mode=row["mode"],
                llm_active=row["llm_active"],
                context_ids=row["context_ids"],
                final_complete=row["final_complete"],
                final_recall=row["final_recall"],
            )

            # 1. Exact context match reuse across all prior verified runs
            for rname, r_ret, r_qa in ref_sets:
                if row["context"] == r_ret[qid]["context"]:
                    assert row["context_ids"] == r_qa[qid]["context_ids"]
                    ref_a = r_qa[qid]
                    answer.update(
                        answer=ref_a["answer"],
                        prompt_tokens=ref_a.get("prompt_tokens"),
                        strict=ref_a["strict"],
                        mem0=ref_a["mem0"],
                    )
                    reused_counts[f"ctx_{rname}"] += 1
                    return answer

            def request(phase, payload):
                key = hashlib.sha256(qa.request_key(payload).encode()).hexdigest()
                for d in prior_req_dirs:
                    p = d / phase / f"{key}.json"
                    if p.exists():
                        resp = read(p)
                        if resp["request"] == payload and resp["model"] == MODEL:
                            return resp
                folder = OUT / "requests" / phase
                folder.mkdir(exist_ok=True, parents=True)

                def call():
                    res = api.chat.completions.create(**payload)
                    choice = res.choices[0]
                    text = choice.message.content
                    if (
                        res.model != MODEL
                        or choice.finish_reason != "stop"
                        or not text
                        or not text.strip()
                    ):
                        raise ValueError(f"{phase}: {res.model}, {choice.finish_reason}")
                    if phase == "strict":
                        replay.parse_verdict(text)
                    if phase == "mem0" and qa.parse_json(text)["label"] not in (
                        "CORRECT",
                        "WRONG",
                    ):
                        raise ValueError("Unexpected Mem0 verdict")
                    return dict(
                        request=payload,
                        content=text,
                        model=res.model,
                        tokens=res.usage.prompt_tokens if res.usage else None,
                    )

                resp = checkpoint(folder / f"{key}.json", call)
                assert resp["request"] == payload and resp["model"] == MODEL
                return resp

            reader = request(
                "reader",
                qa.request(
                    replay.PROMPT_QA_ANSWER.format(
                        question=row["question"], memories=row["context"]
                    ),
                    MODEL,
                ),
            )
            gen_text = reader["content"]
            answer.update(answer=gen_text, prompt_tokens=reader["tokens"])

            # 2. Exact answer match reuse across prior runs
            for rname, _, r_qa in ref_sets:
                if gen_text == r_qa[qid]["answer"]:
                    answer.update(
                        strict=r_qa[qid]["strict"], mem0=r_qa[qid]["mem0"]
                    )
                    reused_counts[f"ans_{rname}"] += 1
                    return answer

            reused_counts["fresh_judged"] += 1
            jobs = qa.judge_requests(row, gen_text, template)
            answer.update(
                strict=replay.parse_verdict(request("strict", jobs["strict"])["content"]),
                mem0=qa.parse_json(request("mem0", jobs["mem0"])["content"])["label"],
            )
            return answer

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(evaluate, rows))

    assert len(results) == 1540
    m1.write_atomic(dest / "qa.jsonl", map(m1.json_line, results))
    print(f"Scored {mode_name}:", dict(reused_counts), flush=True)


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def report():
    arms = {
        "no_time": (
            {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")},
        ),
        "rule_hard": (
            {x["id"]: x for x in m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl")},
            {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")},
        ),
        "rule_soft": (
            {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")},
        ),
        "llm_hard": (
            {x["id"]: x for x in m1.read_rows(OUT / "hard/retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(OUT / "hard/qa.jsonl")},
        ),
        "llm_soft": (
            {x["id"]: x for x in m1.read_rows(OUT / "soft_s3/retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(OUT / "soft_s3/qa.jsonl")},
        ),
    }

    all_ids = list(arms["rule_hard"][1].keys())
    for name, (ret_m, qa_m) in arms.items():
        assert len(ret_m) == len(qa_m) == 1540
        assert set(ret_m) == set(qa_m) == set(all_ids)
        for qid in all_ids:
            r = qa_m[qid]
            assert r["question"] == arms["rule_hard"][1][qid]["question"]
            assert r["answer"].strip()
            assert r["context_ids"] == ret_m[qid]["context_ids"]
            assert r["strict"] in replay.VERDICTS
            assert r["mem0"] in ("CORRECT", "WRONG")

    def metrics(qids, target_qa, ref_qa=None):
        rows = [target_qa[q] for q in qids]
        labeled = [r for r in rows if r["final_complete"] is not None]
        s = {
            "n": len(rows),
            "labeled": len(labeled),
            "recall_pct": 100.0 * mean(r["final_recall"] for r in labeled) if labeled else 0.0,
        }
        for key, truth in [
            ("strict", "Correct"),
            ("mem0", "CORRECT"),
            ("final_complete", True),
        ]:
            grp = labeled if key == "final_complete" else rows
            cnt = sum(r[key] == truth for r in grp)
            entry = {"correct": cnt, "pct": 100.0 * cnt / len(grp) if grp else 0.0}
            if ref_qa is not None:
                pairs = Counter(
                    (ref_qa[r["id"]][key] == truth, r[key] == truth) for r in grp
                )
                g, l = pairs[False, True], pairs[True, False]
                entry.update(gain=g, loss=l, net=g - l, mcnemar_p=mcnemar_p(g, l))
            s[key] = entry
        return s

    cats = sorted({r["kind"] for r in arms["rule_hard"][1].values()})
    parses = {r["id"]: r for r in m1.read_rows(OUT / "parses.jsonl")}

    # Detailed Rule vs LLM parser comparison
    rule_active_ids = set()
    llm_active_ids = set()
    parser_agreement = Counter()
    window_diffs = Counter()
    llm_only_examples = []
    rule_only_examples = []
    both_diff_examples = []

    for qid in all_ids:
        p = parses[qid]
        fs = p["fast_summary"]
        r_act = bool(
            fs
            and fs["intent"] not in {"STATIC", "PLANNING"}
            and fs["boundary"] not in {"ANCHOR", "NONE"}
            and fs["axis"] != "NONE"
            and (fs["start"] or fs["end"])
        )
        l_act = is_active_constraint(directive_from_llm_record(p))
        if r_act:
            rule_active_ids.add(qid)
        if l_act:
            llm_active_ids.add(qid)
        parser_agreement[(r_act, l_act)] += 1

        tc = p["directive"]["time_constraint"]
        if r_act and l_act:
            same_win = (fs["start"], fs["end"], fs["boundary"]) == (
                tc["start"],
                tc["end"],
                tc["type"],
            )
            same_ax = fs["axis"] == p["directive"]["time_axis"]
            window_diffs[(same_win, same_ax)] += 1
            if not same_win:
                both_diff_examples.append(
                    {
                        "id": qid,
                        "kind": arms["rule_hard"][1][qid]["kind"],
                        "question": p["question"],
                        "rule": fs,
                        "llm": {
                            "intent": p["directive"]["intent"],
                            "axis": p["directive"]["time_axis"],
                            "boundary": tc["type"],
                            "start": tc["start"],
                            "end": tc["end"],
                            "is_fuzzy": tc["is_fuzzy"],
                            "raw_text": tc["raw_text"],
                        },
                    }
                )
        elif r_act and not l_act:
            rule_only_examples.append(
                {
                    "id": qid,
                    "kind": arms["rule_hard"][1][qid]["kind"],
                    "question": p["question"],
                    "rule": fs,
                    "llm_intent": p["directive"]["intent"],
                    "llm_raw": p["raw"],
                    "llm_tc": tc,
                }
            )
        elif l_act and not r_act:
            llm_only_examples.append(
                {
                    "id": qid,
                    "kind": arms["rule_hard"][1][qid]["kind"],
                    "question": p["question"],
                    "rule": fs,
                    "llm_intent": p["directive"]["intent"],
                    "llm_raw": p["raw"],
                    "llm_tc": tc,
                }
            )

    union_active = sorted(rule_active_ids | llm_active_ids)

    # Collect paired QA differences between Rule and LLM under both Hard and Soft
    def collect_flips(left_name, right_name):
        lq = arms[left_name][1]
        rq = arms[right_name][1]
        out_flips = {"right_wins_mem0": [], "left_wins_mem0": []}
        for qid in all_ids:
            lm = lq[qid]["mem0"] == "CORRECT"
            rm = rq[qid]["mem0"] == "CORRECT"
            if lm == rm:
                continue
            p = parses[qid]
            item = {
                "id": qid,
                "kind": lq[qid]["kind"],
                "question": p["question"],
                "gold": lq[qid]["gold_answer"],
                "rule_parse": p["fast_summary"],
                "llm_parse": {
                    "intent": p["directive"]["intent"],
                    "axis": p["directive"]["time_axis"],
                    "tc": p["directive"]["time_constraint"],
                    "raw_time": (p["raw"] or {}).get("time"),
                },
                f"{left_name}_fc": lq[qid]["final_complete"],
                f"{right_name}_fc": rq[qid]["final_complete"],
                f"{left_name}_ans": lq[qid]["answer"],
                f"{right_name}_ans": rq[qid]["answer"],
            }
            if rm and not lm:
                out_flips["right_wins_mem0"].append(item)
            else:
                out_flips["left_wins_mem0"].append(item)
        return out_flips

    summary = {
        "model": MODEL,
        "soft_config": SOFT_CONFIG,
        "memory_sha256": hashlib.sha256(
            (SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()
        ).hexdigest(),
        "overall": {
            name: metrics(all_ids, qa_m, arms["no_time"][1])
            for name, (_, qa_m) in arms.items()
        },
        "overall_vs_rule_hard": {
            name: metrics(all_ids, qa_m, arms["rule_hard"][1])
            for name, (_, qa_m) in arms.items()
        },
        "overall_vs_rule_soft": {
            name: metrics(all_ids, qa_m, arms["rule_soft"][1])
            for name, (_, qa_m) in arms.items()
        },
        "categories": {
            name: {
                k: metrics(
                    [q for q in all_ids if arms["rule_hard"][1][q]["kind"] == k],
                    qa_m,
                    arms["no_time"][1],
                )
                for k in cats
            }
            for name, (_, qa_m) in arms.items()
        },
        "union_active_subset": {
            "n": len(union_active),
            "rule_active": len(rule_active_ids),
            "llm_active": len(llm_active_ids),
            "both_active": parser_agreement[(True, True)],
            "rule_only_active": parser_agreement[(True, False)],
            "llm_only_active": parser_agreement[(False, True)],
            "neither_active": parser_agreement[(False, False)],
            "metrics": {
                name: metrics(union_active, qa_m, arms["no_time"][1])
                for name, (_, qa_m) in arms.items()
            },
        },
        "both_active_window_axis_agreement": {
            f"same_win={k[0]},same_axis={k[1]}": v for k, v in window_diffs.items()
        },
        "rule_only_active_breakdown": Counter(
            (
                x["llm_intent"],
                (x["llm_raw"].get("time") or {}).get("kind"),
                x["llm_tc"]["type"],
            )
            for x in rule_only_examples
        ),
    }
    # Convert tuple keys in rule_only_active_breakdown to strings for JSON
    summary["rule_only_active_breakdown"] = {
        str(k): v for k, v in summary["rule_only_active_breakdown"].items()
    }
    save(OUT / "summary.json", summary)

    analysis = {
        "rule_only_active_cases": rule_only_examples,
        "llm_only_active_cases": llm_only_examples,
        "both_active_window_diff_cases": both_diff_examples,
        "hard_flips_rule_vs_llm": collect_flips("rule_hard", "llm_hard"),
        "soft_flips_rule_vs_llm": collect_flips("rule_soft", "llm_soft"),
    }
    save(OUT / "rule_vs_llm_analysis.json", analysis)

    print("\n=== 2x2 Matrix + No-Time (Full 1,540 LoCoMo) ===")
    for name in ("no_time", "rule_hard", "llm_hard", "rule_soft", "llm_soft"):
        m = summary["overall"][name]
        print(
            f"{name:<10} | FC={m['final_complete']['correct']:4d} ({m['final_complete']['pct']:5.2f}%) "
            f"| Rec={m['recall_pct']:5.2f}% "
            f"| Strict={m['strict']['correct']:4d} ({m['strict']['pct']:5.2f}%) "
            f"| Mem0={m['mem0']['correct']:4d} ({m['mem0']['pct']:5.2f}%) "
            f"| vsOff Mem0={m['mem0']['net']:+3d} (p={m['mem0']['mcnemar_p']:.4g})"
        )

    print("\n=== Parser Trigger Agreement (1,540 Qs) ===")
    ua = summary["union_active_subset"]
    print(
        f"Rule active={ua['rule_active']}, LLM active={ua['llm_active']} | "
        f"Both={ua['both_active']}, Rule-only={ua['rule_only_active']}, "
        f"LLM-only={ua['llm_only_active']}, Neither={ua['neither_active']}"
    )
    print("Both-active window/axis match:", summary["both_active_window_axis_agreement"])
    print("Rule-only breakdown (llm_intent, raw_kind, tc_type):", summary["rule_only_active_breakdown"])

    print("\n=== By Category Mem0% ===")
    for k in cats:
        vals = " | ".join(
            f"{n}:{summary['categories'][n][k]['mem0']['pct']:5.2f}%"
            for n in ("no_time", "rule_hard", "llm_hard", "rule_soft", "llm_soft")
        )
        print(f"  {k:<12}: {vals}")

    print("\n=== Rule vs LLM Paired Flips ===")
    for tag, fl in [
        ("Hard (llm vs rule)", analysis["hard_flips_rule_vs_llm"]),
        ("Soft (llm vs rule)", analysis["soft_flips_rule_vs_llm"]),
    ]:
        print(
            f"  {tag}: LLM wins={len(fl['right_wins_mem0'])}, "
            f"Rule wins={len(fl['left_wins_mem0'])}, "
            f"net={len(fl['right_wins_mem0'])-len(fl['left_wins_mem0']):+d}"
        )


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("parse", "retrieve", "score-hard", "score-soft", "report", "all")
    )
    args = parser.parse_args()
    if args.stage in ("parse", "all"):
        parse_all()
    if args.stage in ("retrieve", "all"):
        retrieve_both()
    if args.stage in ("score-hard", "all"):
        score_mode("hard")
    if args.stage in ("score-soft", "all"):
        score_mode("soft_s3")
    if args.stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
