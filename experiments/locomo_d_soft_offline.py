"""Offline Phase-1 ablation for soft temporal constraints on LoCoMo D (1,540 Qs).

Zero LLM API cost: caches MiniLM cross-encoder scores once on the ~247 questions
with FastParser temporal constraints, verifies 100% match with D-No-Time, then
runs fast offline sweeps across S1/S2/S3/S4, normalization, granularity, tau,
lambda, and 10-fold Leave-One-Conversation-Out CV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

from experiments import evaluate_locomo_htm as htm
from experiments.locomo_d_full import BASE, OUT as SOURCE, m1, read, save
from retrieval.query_pasing_byllm import FastParser

OUT = SOURCE.with_name("locomo_d_soft_offline")
OFF_ROOT = SOURCE.with_name("locomo_d_time_ablation")
replay = htm.replay


def parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value or value == "Unknown":
        return None
    try:
        if "T" in value:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
        return date.fromisoformat(value[:10])
    except Exception:
        return None


def interval_gap_days(
    boundary: str,
    q_start: Optional[date],
    q_end: Optional[date],
    m_start: Optional[date],
    m_end: Optional[date],
) -> Optional[int]:
    """Minimum day distance between query constraint and memory interval [m_start, m_end]."""
    if m_start is None or m_end is None:
        return None
    if m_start > m_end:
        m_start, m_end = m_end, m_start
    b = (boundary or "RANGE").upper()
    if b == "POINT":
        ref = q_start or q_end
        if ref is None:
            return None
        if m_start <= ref <= m_end:
            return 0
        return (ref - m_end).days if m_end < ref else (m_start - ref).days
    if b in ("BEFORE", "UNTIL"):
        ref = q_start or q_end
        if ref is None:
            return None
        return 0 if m_end <= ref else (m_end - ref).days
    if b in ("AFTER", "SINCE"):
        ref = q_start or q_end
        if ref is None:
            return None
        return 0 if m_start >= ref else (ref - m_start).days
    if b == "RANGE":
        if q_start is None and q_end is None:
            return None
        if q_start is not None and q_end is not None:
            lo, hi = (q_start, q_end) if q_start <= q_end else (q_end, q_start)
            if m_start <= hi and m_end >= lo:
                return 0
            return (lo - m_end).days if m_end < lo else (m_start - hi).days
        if q_start is not None:
            return 0 if m_end >= q_start else (q_start - m_end).days
        return 0 if m_start <= q_end else (m_start - q_end).days
    return None


def extract_block_intervals(block_json: dict) -> dict:
    ti = block_json.get("temporal_index", {})
    sess = (
        parse_iso_date(ti.get("sessionstart_time")),
        parse_iso_date(ti.get("sessionend_time")),
    )
    if sess[0] and not sess[1]:
        sess = (sess[0], sess[0])
    elif sess[1] and not sess[0]:
        sess = (sess[1], sess[1])

    bbox = (
        parse_iso_date(ti.get("block_event_start_time")),
        parse_iso_date(ti.get("block_event_end_time")),
    )
    if bbox[0] and not bbox[1]:
        bbox = (bbox[0], bbox[0])
    elif bbox[1] and not bbox[0]:
        bbox = (bbox[1], bbox[1])

    events: List[Tuple[date, date]] = []
    for ev in block_json.get("events", []):
        md = ev.get("time_metadata") or {}
        es = parse_iso_date(md.get("startTime"))
        ee = parse_iso_date(md.get("endTime"))
        if es and ee:
            events.append((min(es, ee), max(es, ee)))
        elif es:
            events.append((es, es))
        elif ee:
            events.append((ee, ee))

    return {
        "session": sess if (sess[0] and sess[1]) else None,
        "block_event": bbox if (bbox[0] and bbox[1]) else None,
        "events": events,
    }


def block_temporal_score(
    intervals: dict,
    boundary: str,
    q_start: Optional[date],
    q_end: Optional[date],
    axis: str,
    tau: float,
    granularity: str = "event",
    axis_mode: str = "soft",
) -> Tuple[float, Optional[int]]:
    """Compute continuous temporal affinity in [0, 1] and minimum gap days."""
    sess = intervals["session"]
    s_gap = (
        interval_gap_days(boundary, q_start, q_end, sess[0], sess[1])
        if sess is not None
        else None
    )

    if granularity == "event":
        ev_gaps = [
            g
            for es, ee in intervals["events"]
            if (g := interval_gap_days(boundary, q_start, q_end, es, ee)) is not None
        ]
        e_gap = min(ev_gaps) if ev_gaps else None
    else:
        bbox = intervals["block_event"]
        e_gap = (
            interval_gap_days(boundary, q_start, q_end, bbox[0], bbox[1])
            if bbox is not None
            else None
        )

    def kernel(gap: Optional[int]) -> float:
        if gap is None:
            return 0.0
        if gap <= 0:
            return 1.0
        if tau <= 0.01:
            return 0.0
        return math.exp(-gap / tau)

    s_ev = kernel(e_gap)
    s_sess = kernel(s_gap)

    if axis_mode == "uniform":
        w_ev, w_sess = 1.0, 1.0
    elif axis_mode == "strict_axis":
        if axis == "EVENT":
            w_ev, w_sess = 1.0, 0.0
        elif axis == "SESSION":
            w_ev, w_sess = 0.0, 1.0
        else:
            w_ev, w_sess = 1.0, 1.0
    else:  # "soft"
        if axis == "EVENT":
            w_ev, w_sess = 1.0, 0.70
        elif axis == "SESSION":
            w_ev, w_sess = 0.70, 1.0
        else:
            w_ev, w_sess = 1.0, 0.85

    score = max(w_ev * s_ev, w_sess * s_sess)
    gaps = [g for g in (e_gap, s_gap) if g is not None]
    return score, (min(gaps) if gaps else None)


def load_inputs():
    OUT.mkdir(exist_ok=True, parents=True)
    cohort = read(SOURCE / "cohort.json")
    assert hashlib.sha256(Path(cohort["LoCoMo"]["path"]).read_bytes()).hexdigest() == cohort["sha256"]
    m1.ARCHIVES["locomo"] = (str(SOURCE / "spans"),)
    rule_rows = list(m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl"))
    off_rows = {r["id"]: r for r in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")}
    assert len(rule_rows) == len(off_rows) == 1540
    groups = replay.shared_blocks(cohort, SOURCE, "locomo", {r["user"] for r in rule_rows})
    refs = {
        u: max(
            datetime.fromisoformat(b[4].end).replace(tzinfo=None)
            for b in bs
            if b[4].end != "Unknown"
        )
        for u, bs in groups.items()
    }
    return rule_rows, off_rows, groups, refs


def matches_directive(record, row, directive):
    tm = directive["_time_match"]
    return (record["question"], record["intent"], record["axis"], record["boundary"],
            record["start"], record["end"]) == (
        row["question"], directive["intent"], directive["time_axis"], tm.boundary, tm.start, tm.end)


def build_cache(output=OUT):
    rule_rows, off_rows, groups, refs = load_inputs()
    cache_dir = output / "cache"
    cache_dir.mkdir(exist_ok=True, parents=True)
    index_dir = output / "index"
    index_dir.mkdir(exist_ok=True, parents=True)

    ranker = htm.offline.LocalReranker(BASE / "ms-marco-MiniLM-L6-v2", "cpu", 16)
    encoder = htm.DenseEncoder(BASE / "all-MiniLM-L6-v2", "cpu")

    # Group questions by user and identify all FastParser-constrained questions
    by_user_q: Dict[str, List[Tuple[dict, dict, bool]]] = {}
    for row in rule_rows:
        u = row["user"]
        d = FastParser.try_parse(row["question"], refs[u])
        if not d:
            continue
        tm = d.get("_time_match")
        ax = d.get("time_axis")
        if not tm or tm.boundary in {"ANCHOR", "NONE"} or ax == "NONE":
            continue
        is_active = d["intent"] not in {"STATIC", "PLANNING"}
        by_user_q.setdefault(u, []).append((row, d, is_active))

    total_q = sum(len(v) for v in by_user_q.values())
    active_q = sum(1 for v in by_user_q.values() for _, _, act in v if act)
    print(f"Caching {total_q} temporal-constrained questions ({active_q} active + {total_q - active_q} STATIC/PLANNING)", flush=True)

    done = 0
    started_all = perf_counter()
    for user in sorted(groups, key=int):
        q_items = by_user_q.get(user, [])
        if not q_items:
            continue
        blocks = sorted(groups[user], key=lambda b: b[0]["block_id"])
        ids = [b[0]["block_id"] for b in blocks]
        full = set(range(len(blocks)))
        block_intervals = [extract_block_intervals(b[1]) for b in blocks]

        # Check if all questions for this user are already cached
        missing = set()
        for row, d, _ in q_items:
            cached_path = cache_dir / f"{row['id'].replace(':', '_')}.json"
            if not cached_path.exists() or not matches_directive(read(cached_path), row, d):
                missing.add(row["id"])
        if not missing:
            done += len(q_items)
            print(f"user {user}: all {len(q_items)} already cached ({done}/{total_q})", flush=True)
            continue

        dialogue = htm.Dialogue(blocks, ranker, "d", index_dir / f"{user}.sqlite", encoder)
        t_index = dialogue.index

        for row, d, is_active in q_items:
            qid = row["id"]
            cpath = cache_dir / f"{qid.replace(':', '_')}.json"
            if qid not in missing:
                done += 1
                continue
            q = row["question"]
            tm = d["_time_match"]
            q_start = parse_iso_date(tm.start)
            q_end = parse_iso_date(tm.end)

            # Full-pool lexical & dense rankings
            lexical_full = dialogue.bm25.rank(q, full)
            event_scores = dialogue.events.vectors @ encoder.encode([q])[0]
            dense_all = dialogue.events.dense_blocks(event_scores, full, ())
            fallback = sorted(full)

            # Exact D-No-Time Top-40 candidates
            prefix_full = lexical_full[:20]
            dense_after_prefix = [i for i in dense_all if i not in set(prefix_full)]
            cand_off = htm.unique_prefix(40, prefix_full, dense_after_prefix, lexical_full, fallback)

            # Hard pools for diagnostics
            hard_rule_pool, _, _ = replay.candidate_pool(full, t_index, d)
            hard_union_pool, _, _ = replay.candidate_pool(full, t_index, dict(d, time_axis="BOTH_UNION"))
            unknown_ev_blocks = {i for i, iv in enumerate(block_intervals) if iv["block_event"] is None}
            hard_keep_unk_pool = hard_rule_pool | unknown_ev_blocks

            # Near-14d temporal pool (event-level OR session-level gap <= 14 days)
            near14_pool = set()
            exact_ev_or_sess_pool = set()
            for i, iv in enumerate(block_intervals):
                _, min_gap = block_temporal_score(
                    iv, tm.boundary, q_start, q_end, "BOTH_UNION", tau=14.0, granularity="event", axis_mode="uniform"
                )
                if min_gap is not None and min_gap <= 14:
                    near14_pool.add(i)
                if min_gap is not None and min_gap == 0:
                    exact_ev_or_sess_pool.add(i)

            def top_in_pool(pool_set, limit=15):
                if not pool_set:
                    return []
                lex_p = [i for i in lexical_full if i in pool_set]
                den_p = [i for i in dense_all if i in pool_set]
                return htm.unique_prefix(limit, lex_p[:10], den_p, lex_p, sorted(pool_set))

            time_cand_near14 = top_in_pool(near14_pool, 15)
            time_cand_exact = top_in_pool(exact_ev_or_sess_pool, 15)
            cand_hard_union = top_in_pool(hard_union_pool, 40)
            cand_hard_keep_unk = top_in_pool(hard_keep_unk_pool, 40)

            score_pool = sorted(
                set(cand_off)
                | set(time_cand_near14)
                | set(time_cand_exact)
                | set(cand_hard_union)
                | set(cand_hard_keep_unk)
            )
            scores = ranker.score(q, score_pool, dialogue.windows)

            # Zero-drift assertion against D-No-Time (off/retrieval.jsonl)
            off_row = off_rows[qid]
            ordered_off = sorted(cand_off, key=scores.__getitem__, reverse=True)
            sel_off, _, _ = replay.pack_context(ordered_off, blocks, htm.offline.BUDGET)
            reproduced_ids = [ids[i] for i in sel_off]
            if reproduced_ids != off_row["context_ids"]:
                raise ValueError(
                    f"Drift on {qid}: reproduced {reproduced_ids} != off {off_row['context_ids']}"
                )

            record = {
                "id": qid,
                "user": user,
                "kind": row["kind"],
                "question": q,
                "is_active": is_active,
                "intent": d["intent"],
                "axis": d["time_axis"],
                "boundary": tm.boundary,
                "start": tm.start,
                "end": tm.end,
                "lexical_full": lexical_full,
                "dense_all": dense_all,
                "cand_off": cand_off,
                "hard_union_pool": sorted(hard_union_pool),
                "hard_keep_unk_pool": sorted(hard_keep_unk_pool),
                "near14_pool": sorted(near14_pool),
                "exact_pool": sorted(exact_ev_or_sess_pool),
                "time_cand_near14": time_cand_near14,
                "time_cand_exact": time_cand_exact,
                "cand_hard_union": cand_hard_union,
                "cand_hard_keep_unk": cand_hard_keep_unk,
                "ce_scores": {str(k): float(v) for k, v in scores.items()},
            }
            save(cpath, record)
            done += 1
            if done % 25 == 0 or done == total_q:
                elapsed = perf_counter() - started_all
                print(f"cached {done}/{total_q} ({elapsed:.1f}s)", flush=True)


def normalize_scores(raw_map: Dict[int, float], mode: str) -> Dict[int, float]:
    vals = list(raw_map.values())
    if not vals or mode == "raw":
        return dict(raw_map)
    if mode == "zscore":
        mu = mean(vals)
        sd = pstdev(vals)
        if sd < 1e-8:
            return {k: 0.0 for k in raw_map}
        return {k: (v - mu) / sd for k, v in raw_map.items()}
    if mode == "minmax":
        lo, hi = min(vals), max(vals)
        span = hi - lo
        if span < 1e-8:
            return {k: 0.0 for k in raw_map}
        return {k: (v - lo) / span for k, v in raw_map.items()}
    if mode == "sigmoid":
        return {k: 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, v)))) for k, v in raw_map.items()}
    raise ValueError(f"Unknown norm mode: {mode}")


def leave_one_out(configs, users, labeled):
    """Select on other conversations only. Ties favor lower weight, then lower tau."""
    total, chosen = 0, {}
    for hold in users:
        best = max(configs, key=lambda r: (
            sum(v for u, v in r["by_user_fc"].items() if u != hold),
            -r["meta"]["lam"], -r["meta"]["tau"]))
        total += best["by_user_fc"][hold]
        chosen[hold] = f"tau={best['meta']['tau']:g},lam={best['meta']['lam']:.2f}"
    return dict(oof_final_complete=total, oof_final_complete_pct=100 * total / labeled,
                chosen_per_fold=chosen)


RAW_TAUS = (0.001, 7, 14, 30)
RAW_WEIGHTS = (0, 1.5, 3, 4, 5, 6, 7, 8, 10)


def run_sweep(output=OUT, rule_path=None):
    rule_rows, off_rows, groups, refs = load_inputs()
    if rule_path:
        rule_rows = list(m1.read_rows(rule_path))
    cache_dir = output / "cache"
    rule_map = {r["id"]: r for r in rule_rows}
    users_sorted = sorted(groups, key=int)

    # Precompute block data per user
    blocks_by_user = {}
    intervals_by_user = {}
    for u in users_sorted:
        bs = sorted(groups[u], key=lambda b: b[0]["block_id"])
        blocks_by_user[u] = bs
        intervals_by_user[u] = [extract_block_intervals(b[1]) for b in bs]

    cached: Dict[str, dict] = {}
    for p in sorted(cache_dir.glob("*.json")):
        rec = read(p)
        cached[rec["id"]] = rec
    active_ids = sorted(qid for qid, r in cached.items() if r["is_active"])
    for qid, rec in cached.items():
        row = rule_map[qid]
        d = FastParser.try_parse(row["question"], refs[row["user"]])
        if not d or not d.get("_time_match") or not matches_directive(rec, row, d):
            raise ValueError(f"Stale calendar cache on {qid}. Rebuild the cache before sweeping.")
    static_ids = sorted(qid for qid, r in cached.items() if not r["is_active"])
    affected_ids = sorted(qid for qid, r in off_rows.items()
                          if (rule_map[qid]["pool_changed"] if rule_path else r["pool_changed"]))
    print(f"Loaded {len(cached)} cached records ({len(active_ids)} active, {len(static_ids)} STATIC/PLANNING, {len(affected_ids)} originally affected)")

    # Reuse the selected prefix only when it fits without skipping any block.
    packed = {}
    def eval_method(name: str, rank_fn, target_ids: Sequence[str]):
        per_q = {}
        # Start from D-No-Time for all 1,540 questions
        for qid, off_r in off_rows.items():
            per_q[qid] = {
                "id": qid,
                "user": off_r["user"],
                "kind": off_r["kind"],
                "cand_complete": off_r["candidate_complete"],
                "cand_recall": off_r["candidate_recall"],
                "final_complete": off_r["final_complete"],
                "final_recall": off_r["final_recall"],
                "context_ids": off_r["context_ids"],
            }
        # Re-evaluate target_ids
        for qid in target_ids:
            rec = cached[qid]
            u = rec["user"]
            bs = blocks_by_user[u]
            targets = rule_map[qid]["gold_sources"]
            cands, ordered = rank_fn(rec, intervals_by_user[u])
            key = (u, tuple(ordered[:replay.READER_K]))
            selected = packed.get(key)
            if selected is None:
                selected, _, _ = replay.pack_context(ordered, bs, htm.offline.BUDGET)
                if tuple(selected) == key[1]:
                    packed[key] = selected
            cc, cr = replay.coverage("locomo", targets, cands, bs)
            fc, fr = replay.coverage("locomo", targets, selected, bs)
            per_q[qid].update(
                cand_complete=cc,
                cand_recall=cr,
                final_complete=fc,
                final_recall=fr,
                context_ids=[bs[i][0]["block_id"] for i in selected],
            )

        def stats_for(qids):
            labeled = [per_q[q] for q in qids if per_q[q]["final_complete"] is not None]
            fc_cnt = sum(bool(x["final_complete"]) for x in labeled)
            cc_cnt = sum(bool(x["cand_complete"]) for x in labeled)
            fr_mean = 100.0 * mean(x["final_recall"] for x in labeled)
            cr_mean = 100.0 * mean(x["cand_recall"] for x in labeled)
            vs_rule = Counter(
                (bool(rule_map[x["id"]]["final_complete"]), bool(x["final_complete"]))
                for x in labeled
            )
            vs_off = Counter(
                (bool(off_rows[x["id"]]["final_complete"]), bool(x["final_complete"]))
                for x in labeled
            )
            ctx_vs_off = sum(per_q[q]["context_ids"] != off_rows[q]["context_ids"] for q in qids)
            return {
                "n": len(qids),
                "labeled": len(labeled),
                "cand_complete": cc_cnt,
                "cand_complete_pct": 100.0 * cc_cnt / len(labeled),
                "cand_recall_pct": cr_mean,
                "final_complete": fc_cnt,
                "final_complete_pct": 100.0 * fc_cnt / len(labeled),
                "final_recall_pct": fr_mean,
                "vs_rule_gain": vs_rule[False, True],
                "vs_rule_loss": vs_rule[True, False],
                "vs_off_gain": vs_off[False, True],
                "vs_off_loss": vs_off[True, False],
                "ctx_changed_vs_off": ctx_vs_off,
            }

        all_ids = list(off_rows.keys())
        by_kind = {
            k: stats_for([q for q in all_ids if off_rows[q]["kind"] == k])
            for k in sorted({r["kind"] for r in off_rows.values()})
        }
        return {
            "name": name,
            "overall": stats_for(all_ids),
            f"affected{len(affected_ids)}": stats_for(affected_ids),
            f"active{len(active_ids)}": stats_for(active_ids),
            "by_kind": by_kind,
            "by_user_fc": {
                u: sum(
                    bool(per_q[q]["final_complete"])
                    for q in all_ids
                    if off_rows[q]["user"] == u and per_q[q]["final_complete"] is not None
                )
                for u in users_sorted
            },
        }

    # Build candidate & ranking helpers
    def make_soft_fn(
        channel: str,
        norm: str,
        tau: float,
        lam: float,
        granularity: str = "event",
        axis_mode: str = "soft",
        time_source: str = "near14",
    ):
        def fn(rec, u_intervals):
            ce_all = {int(k): v for k, v in rec["ce_scores"].items()}
            t_cands = rec["time_cand_near14"] if time_source == "near14" else rec["time_cand_exact"]
            if channel == "S2-40":
                cands = rec["cand_off"]
            elif channel == "S3-30+10":
                cands = htm.unique_prefix(40, rec["cand_off"][:30], t_cands[:10], rec["cand_off"])
            elif channel == "S3-40+10":
                cands = htm.unique_prefix(50, rec["cand_off"], t_cands[:10])
            elif channel == "Hard-Union":
                cands = rec["cand_hard_union"]
            elif channel == "Hard-KeepUnk":
                cands = rec["cand_hard_keep_unk"]
            else:
                raise ValueError(channel)

            ce_sub = {i: ce_all[i] for i in cands}
            if lam == 0.0:
                ordered = sorted(cands, key=lambda i: (-ce_sub[i], i))
                return cands, ordered

            ce_norm = normalize_scores(ce_sub, norm)
            q_s = parse_iso_date(rec["start"])
            q_e = parse_iso_date(rec["end"])
            combined = {}
            for i in cands:
                ts, _ = block_temporal_score(
                    u_intervals[i],
                    rec["boundary"],
                    q_s,
                    q_e,
                    rec["axis"],
                    tau=tau,
                    granularity=granularity,
                    axis_mode=axis_mode,
                )
                combined[i] = ce_norm[i] + lam * ts
            ordered = sorted(cands, key=lambda i: (-combined[i], -ce_sub[i], i))
            return cands, ordered

        return fn

    def make_rrf_fn(channel: str, tau: float, k_rrf: float, w_time: float):
        def fn(rec, u_intervals):
            ce_all = {int(k): v for k, v in rec["ce_scores"].items()}
            if channel == "S2-40":
                cands = rec["cand_off"]
            else:
                cands = htm.unique_prefix(50, rec["cand_off"], rec["time_cand_near14"][:10])
            ce_ranked = sorted(cands, key=lambda i: (-ce_all[i], i))
            q_s = parse_iso_date(rec["start"])
            q_e = parse_iso_date(rec["end"])
            t_scores = {
                i: block_temporal_score(u_intervals[i], rec["boundary"], q_s, q_e, rec["axis"], tau=tau)[0]
                for i in cands
            }
            # Only rank blocks with positive temporal score in the temporal channel
            t_pos = [i for i in cands if t_scores[i] > 0.01]
            t_ranked = sorted(t_pos, key=lambda i: (-t_scores[i], -ce_all[i], i))
            rrf = {i: 1.0 / (k_rrf + r) for r, i in enumerate(ce_ranked, 1)}
            for r, i in enumerate(t_ranked, 1):
                rrf[i] += w_time / (k_rrf + r)
            ordered = sorted(cands, key=lambda i: (-rrf[i], -ce_all[i], i))
            return cands, ordered

        return fn

    results = []

    # 0. Baselines
    # D-Rule directly from rule_map
    labeled_all = [r for r in rule_rows if r["final_complete"] is not None]
    d_rule_summary = {
        "name": "Baseline: D-Rule (Hard)",
        "overall": {
            "final_complete": sum(bool(r["final_complete"]) for r in labeled_all),
            "final_complete_pct": 100.0 * mean(bool(r["final_complete"]) for r in labeled_all),
            "final_recall_pct": 100.0 * mean(r["final_recall"] for r in labeled_all),
            "cand_complete": sum(bool(r["candidate_complete"]) for r in labeled_all),
            "cand_complete_pct": 100.0 * mean(bool(r["candidate_complete"]) for r in labeled_all),
            "vs_off_gain": sum(bool(rule_map[q]["final_complete"]) and not bool(off_rows[q]["final_complete"]) for q in off_rows if off_rows[q]["final_complete"] is not None),
            "vs_off_loss": sum(not bool(rule_map[q]["final_complete"]) and bool(off_rows[q]["final_complete"]) for q in off_rows if off_rows[q]["final_complete"] is not None),
        },
        "by_kind": {
            k: {
                "final_complete": sum(bool(r["final_complete"]) for r in labeled_all if r["kind"] == k),
                "final_complete_pct": 100.0 * mean(bool(r["final_complete"]) for r in labeled_all if r["kind"] == k),
                "final_recall_pct": 100.0 * mean(r["final_recall"] for r in labeled_all if r["kind"] == k),
            }
            for k in sorted({r["kind"] for r in labeled_all})
        },
        f"affected{len(affected_ids)}": {
            "final_complete": sum(bool(rule_map[q]["final_complete"]) for q in affected_ids if rule_map[q]["final_complete"] is not None),
            "final_complete_pct": 100.0 * mean(bool(rule_map[q]["final_complete"]) for q in affected_ids if rule_map[q]["final_complete"] is not None),
            "final_recall_pct": 100.0 * mean(rule_map[q]["final_recall"] for q in affected_ids if rule_map[q]["final_complete"] is not None),
        },
    }
    results.append(d_rule_summary)

    # D-No-Time (sanity check: S2-40 lam=0)
    results.append(eval_method("Baseline: D-No-Time", make_soft_fn("S2-40", "zscore", 14.0, 0.0), active_ids))
    # Hard variants
    results.append(eval_method("Hard: BOTH_UNION", make_soft_fn("Hard-Union", "zscore", 14.0, 0.0), active_ids))
    results.append(eval_method("Hard: KeepUnknown", make_soft_fn("Hard-KeepUnk", "zscore", 14.0, 0.0), active_ids))
    # S1: Dual-channel union only
    results.append(eval_method("S1: DualUnion 30+10 (lam=0)", make_soft_fn("S3-30+10", "zscore", 14.0, 0.0), active_ids))
    results.append(eval_method("S1: DualUnion 40+10 (lam=0)", make_soft_fn("S3-40+10", "zscore", 14.0, 0.0), active_ids))

    # S2 & S3 grid sweeps (zscore, event granularity, soft axis)
    grid_records = []
    for channel in ("S2-40", "S3-30+10", "S3-40+10"):
        for tau in (0.001, 7.0, 14.0, 30.0):
            for lam in (0.15, 0.25, 0.35, 0.50, 0.70, 1.00, 1.50):
                tag = f"{channel}|zscore|ev|soft|tau={tau:g}|lam={lam:.2f}"
                res = eval_method(tag, make_soft_fn(channel, "zscore", tau, lam, "event", "soft"), active_ids)
                res["meta"] = dict(channel=channel, norm="zscore", gran="event", axis="soft", tau=tau, lam=lam)
                grid_records.append(res)

    # Granularity / normalization / axis ablations around representative (tau=14, lam)
    extra_ablations = []
    for norm, lams in (("minmax", (0.10, 0.15, 0.20, 0.30, 0.40)), ("raw", (0.5, 1.0, 1.5, 2.0, 3.0))):
        for lam in lams:
            tag = f"S3-40+10|{norm}|ev|soft|tau=14|lam={lam:g}"
            extra_ablations.append(eval_method(tag, make_soft_fn("S3-40+10", norm, 14.0, lam, "event", "soft"), active_ids))
    for gran in ("event", "bbox"):
        for ax_mode in ("soft", "uniform", "strict_axis"):
            for lam in (0.35, 0.50, 0.70):
                tag = f"S3-40+10|zscore|{gran}|{ax_mode}|tau=14|lam={lam:.2f}"
                extra_ablations.append(eval_method(tag, make_soft_fn("S3-40+10", "zscore", 14.0, lam, gran, ax_mode), active_ids))
    # RRF baseline
    for k_rrf in (20.0, 60.0):
        for w_t in (0.2, 0.4, 0.6, 1.0):
            tag = f"S4-RRF|40+10|tau=14|k={k_rrf:g}|wt={w_t:g}"
            extra_ablations.append(eval_method(tag, make_rrf_fn("S3-40+10", 14.0, k_rrf, w_t), active_ids))

    # Leave-One-Conversation-Out CV for each channel
    loco_cv = {}
    for channel in ("S2-40", "S3-30+10", "S3-40+10"):
        cand_cfgs = [r for r in grid_records if r["meta"]["channel"] == channel]
        loco_cv[channel] = leave_one_out(cand_cfgs, users_sorted, len(labeled_all))

    # Keep the original zscore/soft-axis sweep separate from the deployed raw/uniform grid.
    raw_grid, raw_cv = [], {}
    for channel in ("S2-40", "S3-30+10"):
        for tau in RAW_TAUS:
            for lam in RAW_WEIGHTS:
                name = f"{channel}|raw|ev|uniform|tau={tau:g}|lam={lam:g}"
                result = eval_method(name, make_soft_fn(channel, "raw", tau, lam, "event", "uniform"), active_ids)
                result["meta"] = dict(channel=channel, norm="raw", gran="event", axis="uniform", tau=tau, lam=lam)
                raw_grid.append(result)
        raw_cv[channel] = leave_one_out([r for r in raw_grid if r["meta"]["channel"] == channel],
                                         users_sorted, len(labeled_all))

    # Check the effect of also enabling STATIC/PLANNING on best S3-40+10
    best_s3 = max(
        [r for r in grid_records if r["meta"]["channel"] == "S3-40+10"],
        key=lambda r: (r["overall"]["final_complete"], r["overall"]["final_recall_pct"]),
    )
    bm = best_s3["meta"]
    with_static = eval_method(
        f"S3-40+10+StaticPlanning|tau={bm['tau']:g}|lam={bm['lam']:.2f}",
        make_soft_fn("S3-40+10", "zscore", bm["tau"], bm["lam"], "event", "soft"),
        active_ids + static_ids,
    )

    # Print concise report
    def fmt_row(r):
        ov = r["overall"]
        af = r[f"affected{len(affected_ids)}"]
        tp = r["by_kind"]["temporal"]
        sh = r["by_kind"]["single-hop"]
        mh = r["by_kind"]["multi-hop"]
        return (
            f"{r['name']:<46} | FC={ov['final_complete']:4d} ({ov['final_complete_pct']:5.2f}%) "
            f"| Rec={ov['final_recall_pct']:5.2f}% | Temp={tp['final_complete']:3d} ({tp['final_complete_pct']:5.2f}%) "
            f"| SH={sh['final_complete']:3d} | MH={mh['final_complete']:3d} "
            f"| Aff{len(affected_ids)}={af['final_complete']:3d} ({af['final_complete_pct']:5.2f}%) "
            f"| vsOff=+{ov.get('vs_off_gain',0)}/-{ov.get('vs_off_loss',0)}"
        )

    print("\n=== Baselines & S1 ===")
    for r in results:
        print(fmt_row(r))

    print("\n=== Top-5 per Channel (S2-40, S3-30+10, S3-40+10) ===")
    for channel in ("S2-40", "S3-30+10", "S3-40+10"):
        print(f"--- {channel} ---")
        top5 = sorted(
            [r for r in grid_records if r["meta"]["channel"] == channel],
            key=lambda r: (-r["overall"]["final_complete"], -r["overall"]["final_recall_pct"]),
        )[:5]
        for r in top5:
            print(fmt_row(r))

    print("\n=== Leave-One-Conversation-Out CV (out-of-fold final_complete / 1536) ===")
    for ch, info in loco_cv.items():
        print(f"  {ch:<10}: OOF FC={info['oof_final_complete']}/1536 ({info['oof_final_complete_pct']:.2f}%) | folds={Counter(info['chosen_per_fold'].values())}")

    print("\n=== Extra Ablations (Top-10 by Final Complete) ===")
    for r in sorted(extra_ablations, key=lambda x: (-x["overall"]["final_complete"], -x["overall"]["final_recall_pct"]))[:10]:
        print(fmt_row(r))

    print(f"\n=== Including {len(static_ids)} STATIC/PLANNING questions ===")
    print(fmt_row(with_static))

    save(
        output / "sweep_summary.json",
        {
            "baselines": results,
            "grid": grid_records,
            "extra_ablations": extra_ablations,
            "loco_cv": loco_cv,
            "raw_uniform_grid": raw_grid,
            "raw_uniform_loco_cv": raw_cv,
            "with_static": with_static,
        },
    )


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "sweep", "all"))
    args = parser.parse_args()
    if args.stage in ("cache", "all"):
        build_cache()
    if args.stage in ("sweep", "all"):
        run_sweep()


if __name__ == "__main__":
    main()
