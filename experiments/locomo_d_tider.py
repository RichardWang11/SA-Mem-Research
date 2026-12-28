"""TIDER-Timeline temporal query parsing & Soft-S3 integration on LoCoMo D (1,540 Qs).

Implements the recommended tiered TIDER-Timeline architecture:
  - Tier 0: FastParser active constraints (no API call)
  - Tier 1: Lightweight rule/regex gate catching event anchors, unresolved
            relative/seasonal expressions, and STATIC/PLANNING explicit dates
            while skipping pure non-temporal and pure "When" questions
  - Tier 2: Local 100%-coverage Event+Session Timeline (local all-MiniLM-L6-v2
            Dense + SQLite FTS5 BM25 RRF Top-20, chronological, explicitly
            annotating [YYYY-MM-DD] (event date) vs [~YYYY-MM-DD] (mentioned date))
            + gpt-4o-mini-2024-07-18 Structured Outputs (strict JSON Schema)
            preserving multi-window outputs without flattening.
  - Downstream: Multi-window Soft-S3 dual-channel (30+10) retrieval & continuous
                exponential decay temporal reranking.

Also parses Tier 0 through TIDER-Timeline so we can directly compare:
  1. D-Soft-TIDER-Routed      (Tier 0 FastParser + Tier 1->2 TIDER-Timeline + Soft-S3)
  2. D-Soft-TIDER-AllTemporal (Tier 0+1 all via TIDER-Timeline + Soft-S3)
  3. D-Hard-TIDER-Routed      (ablation: hard filtering on TIDER-Routed windows)
against D-No-Time, D-Rule-Hard, D-Soft-S3 (Rule), and LLM-Soft-S3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from math import comb
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments import evaluate_locomo_htm as htm, evaluate_locomo_htm_qa as qa
from experiments.locomo_d_full import BASE, ENV, OUT as SOURCE, client, m1, read, save
from experiments.locomo_d_soft_offline import (
    OFF_ROOT,
    OUT as SOFT_CACHE_ROOT,
    extract_block_intervals,
    interval_gap_days,
    load_inputs,
    parse_iso_date,
)
from retrieval.query_pasing_byllm import FastParser

OUT = SOURCE.with_name("locomo_d_tider")
SOFT_RULE_ROOT = SOURCE.with_name("locomo_d_soft_s3")
LLM_ONLY_ROOT = SOURCE.with_name("locomo_d_llm_only")
MODEL = qa.old.MODEL
replay = htm.replay

# Fixed Tier-0 Soft-S3 config (identical to D-Soft-S3)
TIER0_SOFT_CONFIG = {
    "channel": "S3-30+10",
    "rerank_budget": 40,
    "norm": "raw",
    "granularity": "event",
    "axis_mode": "uniform",
    "tau_days": 14.0,
    "lambda": 6.0,
}

TIMELINE_TOP_K = 20

# ---------------- Tier 1 Lightweight Gate ----------------

ANCHOR_CUE_RE = re.compile(
    r"\b(?:after|before|during|while|since|until|prior\s+to|following|"
    r"as\s+soon\s+as|once\s+(?:he|she|they|it|the|[A-Z][a-z]+)|"
    r"right\s+after|shortly\s+after|just\s+before|soon\s+after|"
    r"around\s+the\s+time|at\s+the\s+time\s+(?:of|when)|"
    r"back\s+when|ever\s+since|since\s+then)\b"
    r"|(?<!^)\bwhen\b",
    re.I,
)

RELATIVE_CUE_RE = re.compile(
    r"\b(?:yesterday|today|tomorrow|"
    r"last\s+(?:week|weekend|month|year|night|summer|winter|spring|fall|autumn|time|season)|"
    r"next\s+(?:week|weekend|month|year|summer|winter|spring|fall|autumn|season)|"
    r"this\s+(?:week|weekend|month|year|morning|summer|winter|spring|fall|autumn|season)|"
    r"past\s+(?:few\s+)?(?:days?|weeks?|months?|years?)|"
    r"(?:a\s+few|\d+|one|two|three|four|five|six|several|couple\s+of)\s+"
    r"(?:days?|weeks?|months?|years?)\s+(?:ago|back|later|earlier|before|after)|"
    r"recent(?:ly)?|lately|nowadays|currently|previously|earlier|originally|initially|formerly|"
    r"in\s+the\s+(?:summer|winter|spring|fall|autumn)|"
    r"(?:first|second|third|fourth|last)\s+week\s+of\s+"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)|"
    r"(?:early|mid|late)\s+(?:20\d{2}|january|february|march|april|may|june|july|august|september|october|november|december))\b",
    re.I,
)

EXPLICIT_DATE_RE = re.compile(
    r"\b(?:(?:19|20)\d{2}|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)|"
    r"(?:in|on|during|of)\s+(?:january|february|march|april|may|june|july|august|september|october|november|december))\b",
    re.I,
)

PURE_ASKING_TIME_START_RE = re.compile(
    r"^\s*(?:when\b|what\s+(?:year|month|day|date|time)\b|"
    r"which\s+(?:year|month|week|day|date)\b|"
    r"in\s+which\s+(?:year|month|week)\b|"
    r"how\s+(?:long|many\s+(?:days?|weeks?|months?|years?))\b)",
    re.I,
)


def classify_tier(question: str, ref_time: datetime) -> Tuple[str, List[str], Optional[dict]]:
    """Classify a question into 'tier0' (FastParser active), 'tier1' (TIDER gate), or 'none'."""
    fast = FastParser.try_parse(question, ref_time)
    if fast:
        tm = fast.get("_time_match")
        ax = fast.get("time_axis")
        if (
            tm
            and tm.boundary not in {"ANCHOR", "NONE"}
            and ax != "NONE"
            and (tm.start or tm.end)
        ):
            if fast["intent"] not in {"STATIC", "PLANNING"}:
                return "tier0", ["fast_active"], fast
            return "tier1", [f"fast_{fast['intent'].lower()}"], fast

    reasons = []
    if fast and fast.get("_time_match") and fast["_time_match"].boundary == "ANCHOR":
        reasons.append("fast_anchor")
    if ANCHOR_CUE_RE.search(question):
        reasons.append("anchor_re")
    if RELATIVE_CUE_RE.search(question):
        reasons.append("rel_re")
    if EXPLICIT_DATE_RE.search(question) and not PURE_ASKING_TIME_START_RE.search(question):
        reasons.append("explicit_date_re")

    if reasons:
        return "tier1", reasons, fast
    return "none", [], fast


# ---------------- TIDER-Timeline Prompt & Strict JSON Schema ----------------

TIDER_SYSTEM_PROMPT = """You are a temporal query parser for a long-term conversational memory retrieval system.

Your task is to determine whether a query contains a meaningful, resolvable temporal constraint and output one or more date windows in ISO format (YYYY-MM-DD).

You are given:
- Reference Date: the date of the latest conversation (when the query is asked).
- Query: the user's question.
- Event Timeline: top retrieved memory events sorted chronologically.

Each timeline entry has one of two date annotations:
- `[YYYY-MM-DD] (event date)` or `[YYYY-MM-DD to YYYY-MM-DD] (event date)`: the explicit occurrence date/range of the event.
- `[~YYYY-MM-DD] (mentioned date)`: the date of the conversation in which the event was mentioned (no explicit event date was extracted; the event typically occurred on or shortly before this date). You MAY use `mentioned date` as an approximate anchor for event-anchored constraints.

The timeline is incomplete and may contain irrelevant events.

# 1. When to set temporal=true vs temporal=false

Set temporal=true ONLY when the query has a genuine, resolvable time constraint:
- Explicit calendar dates, months, years, weeks, or explicit intervals (e.g., "in June 2023", "on 11 December, 2023", "second week of November").
- Relative time expressions resolvable from Reference Date or an unambiguous timeline event (e.g., "last summer", "two weeks before August 11, 2023").
- Specific dated event anchors found in the timeline (e.g., "after returning from Chicago", "before he adopted Toby", "during his visit to Ireland", "after the roadtrip", "while healing his knee").
- Multiple distinct requested time periods (return separate windows, do NOT merge them).

Set temporal=false (windows=null, constraint_type="NONE") when:
- The query has NO meaningful time constraint.
- The query asks for a date, year, month, or duration itself (e.g., "When did Caroline go to the LGBTQ support group?") WITHOUT an independent second time constraint. NEVER copy the target event's own date from the timeline as a filter window!
- Note: A "When" question WITH an independent anchor (e.g., "When did John meet with his teammates after returning from Chicago?") IS temporal=true using ONLY the independent anchor ("returning from Chicago" -> [anchor_date, null]), NEVER narrowing to the answer event's date!
- The clause with "when/while/during/after/before" describes a HABITUAL, RECURRING, HYPOTHETICAL, or GENERAL condition rather than a specific dated event (e.g., "when she has a negative experience", "while she writes", "while working in the city", "what could John do after his basketball career", "what alternative career might Nate consider after gaming").
- The referenced anchor event is NOT present in the timeline or its date cannot be reliably determined.

# 2. How to compute date windows (all non-null bounds are inclusive)

- Explicit date ("on May 23, 2023"): ["2023-05-23", "2023-05-23"].
- Explicit month ("in June 2023"): full calendar month ["2023-06-01", "2023-06-30"].
- Explicit year ("in 2022"): ["2022-01-01", "2022-12-31"].
- Never narrow an explicit period (month/year/season) to a single retrieved event date.
- Season without year ("during the summer", "last summer"): infer the year from the Reference Date or matching timeline event; summer=Jun-Aug, fall/autumn=Sep-Nov, winter=Dec-Feb, spring=Mar-May.
- Event anchor X located at [Xs, Xe] (or single date Xd where Xs=Xe=Xd):
  - "during X" / "while X" / "at X" / "when X happened": [Xs, Xe] (if X is a mentioned date [~Xd], use [Xd, Xd]).
  - "after X" / "since X" / "following X": [Xe, null] (inclusive of Xe so same-day reactions or follow-ups are included).
  - "before X" / "prior to X" / "until X": [null, Xs] (inclusive of Xs so same-day setup/context is included).
- Relative offset from an explicit date ("two weeks before August 11, 2023"): compute the target date/week accurately.
- Multiple distinct periods: output multiple [start, end] entries in `windows`.
- Use null for unbounded endpoints; never invent fake min/max dates like 1900-01-01 or 2099-12-31.
- Every non-null date MUST be a valid calendar date in YYYY-MM-DD format with start <= end.

# 3. constraint_type field
- "NONE": when temporal=false
- "EXPLICIT": explicit calendar date/month/year/week
- "RELATIVE": relative date/period (e.g., last summer, recently, two weeks before X)
- "ANCHOR": anchored to a timeline event (e.g., before/after/during event X)
- "MULTI_WINDOW": multiple distinct date windows

Return ONLY the JSON object matching the required schema."""

TIDER_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "tider_temporal_windows",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "temporal": {"type": "boolean"},
                "constraint_type": {
                    "type": "string",
                    "enum": ["NONE", "EXPLICIT", "RELATIVE", "ANCHOR", "MULTI_WINDOW"],
                },
                "windows": {
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": ["string", "null"]},
                                "minItems": 2,
                                "maxItems": 2,
                            },
                        },
                    ]
                },
            },
            "required": ["temporal", "constraint_type", "windows"],
            "additionalProperties": False,
        },
    },
}


def validate_tider_output(
    obj: dict, question: str
) -> Tuple[bool, str, List[Tuple[Optional[str], Optional[str]]], Optional[str]]:
    """Validate and sanitize structured TIDER output.

    Returns (temporal, constraint_type, clean_windows, guard_note).
    """
    temporal = bool(obj.get("temporal"))
    ctype = str(obj.get("constraint_type") or "NONE")
    raw_windows = obj.get("windows")
    if not temporal or not raw_windows:
        return False, "NONE", [], None

    # Guardrail: pure asking-for-time question without any anchor cue should never trigger
    if PURE_ASKING_TIME_START_RE.search(question) and not ANCHOR_CUE_RE.search(question) and not EXPLICIT_DATE_RE.search(question) and not RELATIVE_CUE_RE.search(question):
        return False, "NONE", [], "blocked_pure_when"

    clean: List[Tuple[Optional[str], Optional[str]]] = []
    for pair in raw_windows:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        s, e = pair[0], pair[1]
        ds = parse_iso_date(s) if s is not None else None
        de = parse_iso_date(e) if e is not None else None
        if s is not None and ds is None:
            continue
        if e is not None and de is None:
            continue
        if ds is None and de is None:
            continue
        if ds is not None and de is not None and ds > de:
            ds, de = de, ds
        clean.append((ds.isoformat() if ds else None, de.isoformat() if de else None))

    if not clean:
        return False, "NONE", [], "empty_after_validation"
    if len(clean) > 1:
        ctype = "MULTI_WINDOW"
    elif ctype == "NONE":
        ctype = "ANCHOR"
    return True, ctype, clean, None


# ---------------- Full-Coverage Local Event Timeline Builder ----------------

class FullCoverageTimeline:
    """Zero-API-cost hybrid (local Dense + FTS5 BM25 RRF) 100%-coverage Event Timeline."""

    def __init__(self, blocks: list, encoder: htm.DenseEncoder, db_path: Path):
        self.items: List[dict] = []
        for b_idx, b in enumerate(blocks):
            bjson = b[1]
            bid = b[0]["block_id"]
            ti = bjson.get("temporal_index", {})
            ss = parse_iso_date(ti.get("sessionstart_time"))
            se = parse_iso_date(ti.get("sessionend_time")) or ss
            sess_s = ss.isoformat() if ss else None
            sess_e = se.isoformat() if se else None

            evs = sorted(bjson.get("events", []), key=lambda x: x["event_id"])
            added_for_block = 0
            for ev in evs:
                desc = (ev.get("description") or "").strip()
                if not desc:
                    continue
                md = ev.get("time_metadata") or {}
                es = parse_iso_date(md.get("startTime"))
                ee = parse_iso_date(md.get("endTime"))
                if es or ee:
                    s_str = es.isoformat() if es else None
                    e_str = ee.isoformat() if ee else None
                    if s_str and e_str and s_str > e_str:
                        s_str, e_str = e_str, s_str
                    if s_str and e_str:
                        label = f"[{s_str}] (event date)" if s_str == e_str else f"[{s_str} to {e_str}] (event date)"
                    elif s_str:
                        label = f"[from {s_str}] (event date)"
                    else:
                        label = f"[until {e_str}] (event date)"
                    sort_date = s_str or e_str
                    source = "event"
                elif sess_s:
                    label = f"[~{sess_s}] (mentioned date)"
                    sort_date = sess_s
                    source = "mentioned"
                else:
                    continue
                self.items.append(
                    {
                        "item_id": ev["event_id"],
                        "block_idx": b_idx,
                        "block_id": bid,
                        "sort_date": sort_date,
                        "source": source,
                        "text": desc,
                        "line": f"- {label} {desc}",
                    }
                )
                added_for_block += 1

            # Ensure even zero-event blocks (47/859) are represented in the timeline
            if added_for_block == 0 and sess_s:
                topic = (bjson.get("features", {}).get("topic_kw_text") or "").strip()
                snippet = topic or b[2].replace("\n", " ")[:180].strip()
                if snippet:
                    self.items.append(
                        {
                            "item_id": f"block_{bid}",
                            "block_idx": b_idx,
                            "block_id": bid,
                            "sort_date": sess_s,
                            "source": "mentioned",
                            "text": snippet,
                            "line": f"- [~{sess_s}] (mentioned date) {snippet}",
                        }
                    )

        self.vectors = encoder.encode([it["text"] for it in self.items])
        self.bm25 = htm.BM25(db_path, [it["text"] for it in self.items])
        self.full_idx = set(range(len(self.items)))

    def query_timeline(
        self, question: str, q_vec: np.ndarray, top_k: int = TIMELINE_TOP_K
    ) -> Tuple[List[dict], str]:
        dense_scores = self.vectors @ q_vec
        dense_ranked = np.argsort(-dense_scores, kind="stable").tolist()
        bm25_ranked = self.bm25.rank(question, self.full_idx)

        rrf: Dict[int, float] = {}
        for r, idx in enumerate(dense_ranked[:60], 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r)
        for r, idx in enumerate(bm25_ranked[:60], 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r)

        chosen = sorted(rrf, key=lambda idx: (-rrf[idx], -float(dense_scores[idx]), idx))[:top_k]
        chosen_sorted = sorted(chosen, key=lambda idx: (self.items[idx]["sort_date"], self.items[idx]["item_id"]))
        selected = [self.items[idx] for idx in chosen_sorted]
        text = "\n".join(it["line"] for it in selected)
        return selected, text


# ---------------- Multi-Window Continuous Temporal Scoring ----------------

def window_to_gap(
    intervals: dict,
    w_start: Optional[date],
    w_end: Optional[date],
    granularity: str = "event",
) -> Tuple[Optional[int], Optional[int]]:
    """Return (event_gap_days, session_gap_days) for a single inclusive window [w_start, w_end].

    Uses boundary='RANGE' which handles closed [s, e], right-open [s, None], and left-open [None, e]
    with exact interval overlap semantics.
    """
    sess = intervals["session"]
    s_gap = (
        interval_gap_days("RANGE", w_start, w_end, sess[0], sess[1])
        if sess is not None
        else None
    )
    if granularity == "event":
        ev_gaps = [
            g
            for es, ee in intervals["events"]
            if (g := interval_gap_days("RANGE", w_start, w_end, es, ee)) is not None
        ]
        e_gap = min(ev_gaps) if ev_gaps else None
    else:
        bbox = intervals["block_event"]
        e_gap = (
            interval_gap_days("RANGE", w_start, w_end, bbox[0], bbox[1])
            if bbox is not None
            else None
        )
    return e_gap, s_gap


def multi_window_temporal_score(
    intervals: dict,
    windows: Sequence[Tuple[Optional[date], Optional[date]]],
    tau: float = 14.0,
    granularity: str = "event",
) -> Tuple[float, Optional[int]]:
    """Compute max temporal affinity in [0, 1] and min gap days across multiple windows."""
    if not windows:
        return 0.0, None
    best_score = 0.0
    best_gap: Optional[int] = None
    for ws, we in windows:
        e_gap, s_gap = window_to_gap(intervals, ws, we, granularity=granularity)
        for g in (e_gap, s_gap):
            if g is None:
                continue
            if best_gap is None or g < best_gap:
                best_gap = g
            sc = 1.0 if g <= 0 else (0.0 if tau <= 0.01 else math.exp(-g / tau))
            if sc > best_score:
                best_score = sc
    return best_score, best_gap


def fast_to_windows(fast_dict: dict) -> List[Tuple[Optional[str], Optional[str]]]:
    """Convert a FastParser active directive into a normalized [start, end] window list."""
    tm = fast_dict["_time_match"]
    b = (tm.boundary or "RANGE").upper()
    s, e = tm.start, tm.end
    if b == "POINT":
        d = s or e
        return [(d, d)]
    if b in ("BEFORE", "UNTIL"):
        d = s or e
        return [(None, d)]
    if b in ("AFTER", "SINCE"):
        d = s or e
        return [(d, None)]
    return [(s, e)]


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
            print("retry", path.name, type(e).__name__, str(e)[:140], flush=True)
            sleep(2 ** min(n, 4))


# ---------------- Stage 1: Build Timelines & Parse ----------------

def stage_parse():
    OUT.mkdir(exist_ok=True, parents=True)
    rule_rows, _, groups, refs = load_inputs()

    tier_map: Dict[str, Tuple[str, List[str], Optional[dict]]] = {}
    for row in rule_rows:
        tier_map[row["id"]] = classify_tier(row["question"], refs[row["user"]])

    tier_counts = Counter(v[0] for v in tier_map.values())
    print("Tier routing counts:", dict(tier_counts), flush=True)

    # Build zero-cost local timelines for all tier0 + tier1 questions
    tl_path = OUT / "timelines.jsonl"
    if tl_path.exists():
        timelines = {r["id"]: r for r in m1.read_rows(tl_path)}
    else:
        encoder = htm.DenseEncoder(BASE / "all-MiniLM-L6-v2", "cpu")
        tl_index_dir = OUT / "timeline_index"
        tl_index_dir.mkdir(exist_ok=True, parents=True)
        timelines = {}
        t0_all = perf_counter()
        for u in sorted(groups, key=int):
            blocks = sorted(groups[u], key=lambda b: b[0]["block_id"])
            u_rows = [r for r in rule_rows if r["user"] == u and tier_map[r["id"]][0] in ("tier0", "tier1")]
            if not u_rows:
                continue
            tl_builder = FullCoverageTimeline(blocks, encoder, tl_index_dir / f"{u}.sqlite")
            q_vecs = encoder.encode([r["question"] for r in u_rows])
            for row, q_vec in zip(u_rows, q_vecs):
                t0 = perf_counter()
                sel, tl_text = tl_builder.query_timeline(row["question"], q_vec, TIMELINE_TOP_K)
                elapsed_ms = 1000.0 * (perf_counter() - t0)
                tier, reasons, _ = tier_map[row["id"]]
                ref_date = refs[u].date().isoformat()
                user_msg = (
                    f"Reference Date: {ref_date}\n\n"
                    f"Query:\n{row['question']}\n\n"
                    f"Event Timeline:\n{tl_text}\n\n"
                    "Output:"
                )
                timelines[row["id"]] = {
                    "id": row["id"],
                    "user": u,
                    "kind": row["kind"],
                    "tier": tier,
                    "gate_reasons": reasons,
                    "question": row["question"],
                    "reference_date": ref_date,
                    "timeline_ms": round(elapsed_ms, 3),
                    "n_events": len(sel),
                    "n_event_dated": sum(it["source"] == "event" for it in sel),
                    "n_mentioned_dated": sum(it["source"] == "mentioned" for it in sel),
                    "timeline_ids": [it["item_id"] for it in sel],
                    "user_message": user_msg,
                }
            print(f"timeline user {u}: {len(u_rows)} qs, {len(tl_builder.items)} total items", flush=True)
        ordered_tl = [timelines[r["id"]] for r in rule_rows if r["id"] in timelines]
        m1.write_atomic(tl_path, map(m1.json_line, ordered_tl))
        print(f"Built {len(ordered_tl)} timelines in {perf_counter() - t0_all:.1f}s", flush=True)

    # Call gpt-4o-mini with strict JSON Schema on all tier0 + tier1 questions
    parse_dir = OUT / "parses"
    parse_dir.mkdir(exist_ok=True, parents=True)
    target_ids = [r["id"] for r in rule_rows if tier_map[r["id"]][0] in ("tier0", "tier1")]

    with client(ENV) as api:
        def parse_one(qid: str):
            tl = timelines[qid]
            cpath = parse_dir / f"{qid.replace(':', '_')}.json"

            def call():
                t0 = perf_counter()
                res = api.chat.completions.create(
                    model=MODEL,
                    temperature=0.0,
                    max_tokens=200,
                    response_format=TIDER_JSON_SCHEMA,
                    messages=[
                        {"role": "system", "content": TIDER_SYSTEM_PROMPT},
                        {"role": "user", "content": tl["user_message"]},
                    ],
                )
                elapsed_ms = 1000.0 * (perf_counter() - t0)
                choice = res.choices[0]
                text = choice.message.content
                if res.model != MODEL or choice.finish_reason != "stop" or not text:
                    raise ValueError(f"Bad response on {qid}: {res.model}, {choice.finish_reason}")
                raw_obj = json.loads(text)
                temporal, ctype, windows, guard_note = validate_tider_output(raw_obj, tl["question"])
                return {
                    "id": qid,
                    "user": tl["user"],
                    "kind": tl["kind"],
                    "tier": tl["tier"],
                    "gate_reasons": tl["gate_reasons"],
                    "question": tl["question"],
                    "reference_date": tl["reference_date"],
                    "model": res.model,
                    "raw": raw_obj,
                    "temporal": temporal,
                    "constraint_type": ctype,
                    "windows": [list(w) for w in windows],
                    "guard_note": guard_note,
                    "llm_ms": round(elapsed_ms, 2),
                    "timeline_ms": tl["timeline_ms"],
                    "prompt_tokens": res.usage.prompt_tokens if res.usage else None,
                    "completion_tokens": res.usage.completion_tokens if res.usage else None,
                }

            rec = checkpoint(cpath, call)
            assert rec["question"] == tl["question"] and rec["reference_date"] == tl["reference_date"]
            # The timeline prompt is shared by both tiers. Re-evaluate the
            # routing metadata even if the model response was cached.
            tier, reasons, _ = tier_map[qid]
            return dict(rec, tier=tier, gate_reasons=reasons)

        t0_p = perf_counter()
        with ThreadPoolExecutor(10) as pool:
            parsed = list(pool.map(parse_one, target_ids))
        print(f"Parsed {len(parsed)} queries via TIDER-Timeline in {perf_counter() - t0_p:.1f}s", flush=True)

    m1.write_atomic(OUT / "parses.jsonl", map(m1.json_line, parsed))

    for tname in ("tier0", "tier1"):
        sub = [p for p in parsed if p["tier"] == tname]
        trig = [p for p in sub if p["temporal"]]
        ctypes = Counter(p["constraint_type"] for p in sub)
        guards = Counter(p["guard_note"] for p in sub if p["guard_note"])
        multi = sum(len(p["windows"]) > 1 for p in trig)
        mean_ms = mean(p["llm_ms"] + p["timeline_ms"] for p in sub) if sub else 0.0
        print(
            f"  {tname}: n={len(sub)}, temporal=True: {len(trig)} ({100*len(trig)/len(sub):.1f}%), "
            f"multi_window={multi}, types={dict(ctypes)}, guards={dict(guards)}, mean_ms={mean_ms:.1f}",
            flush=True,
        )


# ---------------- Stage 2: Cache CE Scores & Offline Sweep ----------------

def stage_offline():
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    parsed_map = {r["id"]: r for r in m1.read_rows(OUT / "parses.jsonl")}

    # Reuse existing CE score caches (247 from offline + active from llm_only)
    prior_ce: Dict[str, Dict[int, float]] = {}
    for p in (SOFT_CACHE_ROOT / "cache").glob("*.json"):
        c = read(p)
        prior_ce[c["id"]] = {int(k): float(v) for k, v in c["ce_scores"].items()}

    ce_cache_dir = OUT / "ce_cache"
    ce_cache_dir.mkdir(exist_ok=True, parents=True)
    idx_dir = OUT / "index"
    idx_dir.mkdir(exist_ok=True, parents=True)

    ranker = encoder = None
    users_sorted = sorted(groups, key=int)
    blocks_by_user = {}
    intervals_by_user = {}

    # Identify all questions where TIDER returned temporal=True (both tier0 and tier1)
    tider_active_ids = [qid for qid, p in parsed_map.items() if p["temporal"]]
    print(f"TIDER temporal=True total: {len(tider_active_ids)} (tier0={sum(parsed_map[q]['tier']=='tier0' for q in tider_active_ids)}, tier1={sum(parsed_map[q]['tier']=='tier1' for q in tider_active_ids)})", flush=True)

    for u in users_sorted:
        blocks = sorted(groups[u], key=lambda b: b[0]["block_id"])
        ids = [b[0]["block_id"] for b in blocks]
        full = set(range(len(blocks)))
        u_intervals = [extract_block_intervals(b[1]) for b in blocks]
        blocks_by_user[u] = blocks
        intervals_by_user[u] = u_intervals

        u_qids = [qid for qid in tider_active_ids if parsed_map[qid]["user"] == u]
        missing = [qid for qid in u_qids if not (ce_cache_dir / f"{qid.replace(':', '_')}.json").exists()]
        if not missing:
            continue

        if ranker is None:
            ranker = htm.offline.LocalReranker(BASE / "ms-marco-MiniLM-L6-v2", "cpu", 16)
            encoder = htm.DenseEncoder(BASE / "all-MiniLM-L6-v2", "cpu")
        dialogue = htm.Dialogue(blocks, ranker, "d", idx_dir / f"{u}.sqlite", encoder)

        for qid in missing:
            row = rule_map[qid]
            off_r = off_rows[qid]
            p = parsed_map[qid]
            q = row["question"]
            wins = [(parse_iso_date(a), parse_iso_date(b)) for a, b in p["windows"]]

            lexical_full = dialogue.bm25.rank(q, full)
            event_scores = dialogue.events.vectors @ encoder.encode([q])[0]
            dense_all = dialogue.events.dense_blocks(event_scores, full, ())
            fallback_full = sorted(full)

            prefix_full = lexical_full[:20]
            dense_after_prefix = [i for i in dense_all if i not in set(prefix_full)]
            cand_off = htm.unique_prefix(40, prefix_full, dense_after_prefix, lexical_full, fallback_full)

            near14_pool = set()
            near30_pool = set()
            exact_pool = set()
            for i, iv in enumerate(u_intervals):
                _, mg = multi_window_temporal_score(iv, wins, tau=14.0, granularity="event")
                if mg is not None:
                    if mg == 0:
                        exact_pool.add(i)
                    if mg <= 14:
                        near14_pool.add(i)
                    if mg <= 30:
                        near30_pool.add(i)

            def top_in_pool(pool_set: set, limit: int = 15) -> List[int]:
                if not pool_set:
                    return []
                lex_p = [i for i in lexical_full if i in pool_set]
                den_p = [i for i in dense_all if i in pool_set]
                return htm.unique_prefix(limit, lex_p[:10], den_p, lex_p, sorted(pool_set))

            time_cand_near14 = top_in_pool(near14_pool, 15)
            time_cand_near30 = top_in_pool(near30_pool, 15)
            # Hard pool = exact_pool (or fallback to full if empty)
            hard_pool = exact_pool if exact_pool else full
            lex_h = [i for i in lexical_full if i in hard_pool]
            den_h = [i for i in dense_all if i in hard_pool and i not in set(lex_h[:20])]
            cand_hard = htm.unique_prefix(min(40, len(hard_pool)), lex_h[:20], den_h, lex_h, sorted(hard_pool))

            ce_known = dict(prior_ce.get(qid, {}))
            need = sorted((set(cand_off) | set(time_cand_near14) | set(time_cand_near30) | set(cand_hard)) - ce_known.keys())
            if need:
                ce_known.update(ranker.score(q, need, dialogue.windows))

            # Zero-drift assertion against D-No-Time
            ord_off = sorted(cand_off, key=ce_known.__getitem__, reverse=True)
            sel_off, _, _ = replay.pack_context(ord_off, blocks, htm.offline.BUDGET)
            if [ids[i] for i in sel_off] != off_r["context_ids"]:
                raise ValueError(f"Zero-drift failed on {qid}")

            save(
                ce_cache_dir / f"{qid.replace(':', '_')}.json",
                {
                    "id": qid,
                    "user": u,
                    "tier": p["tier"],
                    "constraint_type": p["constraint_type"],
                    "windows": p["windows"],
                    "cand_off": cand_off,
                    "exact_pool_size": len(exact_pool),
                    "near14_pool_size": len(near14_pool),
                    "near30_pool_size": len(near30_pool),
                    "time_cand_near14": time_cand_near14,
                    "time_cand_near30": time_cand_near30,
                    "cand_hard": cand_hard,
                    "ce_scores": {str(k): float(v) for k, v in ce_known.items()},
                },
            )
        print(f"cached CE for user {u}: {len(missing)} new ({len(u_qids)} total active)", flush=True)

    # Load all cached records
    ce_cache = {r["id"]: r for r in (read(p) for p in sorted(ce_cache_dir.glob("*.json")))}
    # Scores remain valid when a rule changes which tier handles a question.
    tier1_active = sorted(q for q in tider_active_ids if parsed_map[q]["tier"] == "tier1")
    tier0_active = sorted(q for q in tider_active_ids if parsed_map[q]["tier"] == "tier0")
    all_tider_active = sorted(tider_active_ids)
    print(f"Loaded CE cache: {len(ce_cache)} (tier0={len(tier0_active)}, tier1={len(tier1_active)})", flush=True)

    # Offline evaluation helper
    def eval_config(name: str, base_ret_map: Dict[str, dict], target_qids: Sequence[str], mode: str, tau: float, lam_explicit: float, lam_anchor: float):
        per_q = {}
        for qid, br in base_ret_map.items():
            per_q[qid] = {
                "id": qid,
                "user": br["user"],
                "kind": br["kind"],
                "final_complete": br["final_complete"],
                "final_recall": br["final_recall"],
                "context_ids": br["context_ids"],
            }
        for qid in target_qids:
            rec = ce_cache[qid]
            u = rec["user"]
            bs = blocks_by_user[u]
            ce = {int(k): v for k, v in rec["ce_scores"].items()}
            wins = [(parse_iso_date(a), parse_iso_date(b)) for a, b in rec["windows"]]
            if mode == "hard":
                cands = rec["cand_hard"]
                ordered = sorted(cands, key=lambda i: (-ce[i], i))
            else:
                t_cands = rec["time_cand_near14"] if tau <= 15.0 else rec["time_cand_near30"]
                cands = htm.unique_prefix(40, rec["cand_off"][:30], t_cands[:10], rec["cand_off"])
                lam = lam_explicit if rec["constraint_type"] in ("EXPLICIT", "RELATIVE", "MULTI_WINDOW") else lam_anchor
                comb_s = {}
                for i in cands:
                    ts, _ = multi_window_temporal_score(intervals_by_user[u][i], wins, tau=tau, granularity="event")
                    comb_s[i] = ce[i] + lam * ts
                ordered = sorted(cands, key=lambda i: (-comb_s[i], -ce[i], i))
            sel, _, _ = replay.pack_context(ordered, bs, htm.offline.BUDGET)
            fc, fr = replay.coverage("locomo", rule_map[qid]["gold_sources"], sel, bs)
            per_q[qid].update(
                final_complete=fc,
                final_recall=fr,
                context_ids=[bs[i][0]["block_id"] for i in sel],
            )

        all_ids = list(base_ret_map.keys())
        labeled = [per_q[q] for q in all_ids if per_q[q]["final_complete"] is not None]
        fc_cnt = sum(bool(x["final_complete"]) for x in labeled)
        rec_pct = 100.0 * mean(x["final_recall"] for x in labeled)
        temp_lab = [x for x in labeled if x["kind"] == "temporal"]
        temp_fc = sum(bool(x["final_complete"]) for x in temp_lab)
        t1_lab = [per_q[q] for q in tier1_active if per_q[q]["final_complete"] is not None]
        t1_fc = sum(bool(x["final_complete"]) for x in t1_lab)
        vs_s3 = Counter(
            (bool(soft_rule_ret[x["id"]]["final_complete"]), bool(x["final_complete"]))
            for x in labeled
        )
        ctx_chg = sum(per_q[q]["context_ids"] != soft_rule_ret[q]["context_ids"] for q in all_ids)
        by_user_fc = {
            u: sum(bool(per_q[q]["final_complete"]) for q in all_ids if per_q[q]["user"] == u and per_q[q]["final_complete"] is not None)
            for u in users_sorted
        }
        return {
            "name": name,
            "mode": mode,
            "tau": tau,
            "lam_explicit": lam_explicit,
            "lam_anchor": lam_anchor,
            "fc": fc_cnt,
            "fc_pct": 100.0 * fc_cnt / len(labeled),
            "recall_pct": rec_pct,
            "temp_fc": temp_fc,
            "temp_fc_pct": 100.0 * temp_fc / len(temp_lab),
            "tier1_fc": t1_fc,
            "tier1_n": len(t1_lab),
            "vs_soft_s3_gain": vs_s3[False, True],
            "vs_soft_s3_loss": vs_s3[True, False],
            "vs_soft_s3_net": vs_s3[False, True] - vs_s3[True, False],
            "ctx_changed_vs_soft_s3": ctx_chg,
            "by_user_fc": by_user_fc,
        }

    # Baseline: D-Soft-S3 (Rule only)
    base_s3 = eval_config("Baseline: D-Soft-S3 (Rule)", soft_rule_ret, [], "soft", 14.0, 0.0, 0.0)
    print(f"\n{base_s3['name']:<48} | FC={base_s3['fc']} ({base_s3['fc_pct']:.2f}%) | Rec={base_s3['recall_pct']:.2f}% | Temp={base_s3['temp_fc']} | T1={base_s3['tier1_fc']}/{base_s3['tier1_n']}")

    # 1. Routed (Tier 0 FastParser fixed + Tier 1 TIDER-Timeline)
    routed_sweep = []
    routed_sweep.append(eval_config("Routed: Hard on Tier1", soft_rule_ret, tier1_active, "hard", 14.0, 0.0, 0.0))
    for tau in (14.0, 30.0):
        for lam_exp in (3.0, 4.5, 6.0):
            for lam_anc in (1.0, 2.0, 3.0, 4.5, 6.0):
                if lam_anc > lam_exp:
                    continue
                tag = f"Routed-Soft|tau={tau:g}|exp={lam_exp:g}|anc={lam_anc:g}"
                routed_sweep.append(eval_config(tag, soft_rule_ret, tier1_active, "soft", tau, lam_exp, lam_anc))

    # 2. AllTemporal (TIDER-Timeline replaces FastParser on Tier 0 too, starting from D-No-Time)
    all_sweep = []
    all_sweep.append(eval_config("AllTemporal: Hard on Tier0+1", off_rows, all_tider_active, "hard", 14.0, 0.0, 0.0))
    for tau in (14.0, 30.0):
        for lam_exp in (4.5, 6.0):
            for lam_anc in (1.5, 3.0, 4.5, 6.0):
                if lam_anc > lam_exp:
                    continue
                tag = f"AllTemp-Soft|tau={tau:g}|exp={lam_exp:g}|anc={lam_anc:g}"
                all_sweep.append(eval_config(tag, off_rows, all_tider_active, "soft", tau, lam_exp, lam_anc))

    # LOCO-CV for Routed-Soft
    soft_routed_only = [r for r in routed_sweep if r["mode"] == "soft"]
    oof_fc = 0
    folds = {}
    for hold_u in users_sorted:
        best_c = max(
            soft_routed_only,
            key=lambda r: (sum(v for u, v in r["by_user_fc"].items() if u != hold_u), -r["lam_anchor"], -r["lam_explicit"]),
        )
        oof_fc += best_c["by_user_fc"][hold_u]
        folds[hold_u] = f"tau={best_c['tau']:g},exp={best_c['lam_explicit']:g},anc={best_c['lam_anchor']:g}"

    def show_table(title: str, rows_list: list, top_n: int = 12):
        print(f"\n=== {title} ===")
        ordered = sorted(rows_list, key=lambda r: (-r["fc"], -r["recall_pct"], r["lam_anchor"]))
        for r in ordered[:top_n]:
            print(
                f"{r['name']:<48} | FC={r['fc']:4d} ({r['fc_pct']:5.2f}%) "
                f"| Rec={r['recall_pct']:5.2f}% | Temp={r['temp_fc']:3d} "
                f"| T1={r['tier1_fc']:3d}/{r['tier1_n']} "
                f"| vsS3=+{r['vs_soft_s3_gain']}/-{r['vs_soft_s3_loss']} ({r['vs_soft_s3_net']:+d}) "
                f"| chg={r['ctx_changed_vs_soft_s3']}"
            )

    show_table("D-Soft-TIDER-Routed Offline Sweep (Top 12)", routed_sweep, 12)
    print(f"LOCO-CV OOF FC (Routed-Soft): {oof_fc}/1536 ({100*oof_fc/1536:.2f}%) | folds={Counter(folds.values())}")
    show_table("D-Soft-TIDER-AllTemporal Offline Sweep (Top 10)", all_sweep, 10)

    save(
        OUT / "offline_sweep.json",
        {
            "baseline_soft_s3": base_s3,
            "routed_sweep": routed_sweep,
            "routed_loco_cv": {"oof_fc": oof_fc, "oof_fc_pct": 100.0 * oof_fc / 1536, "folds": folds},
            "all_temporal_sweep": all_sweep,
        },
    )


# ---------------- Stage 3: End-to-End Retrieval, QA Scoring & Report ----------------

def build_arm_retrieval(arm_name: str, tau: float, lam_exp: float, lam_anc: float):
    """Materialize full 1,540-row retrieval.jsonl for 'routed' or 'all_temporal'."""
    rule_rows, off_rows, groups, _ = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    parsed_map = {r["id"]: r for r in m1.read_rows(OUT / "parses.jsonl")}
    ce_cache = {r["id"]: r for r in (read(p) for p in sorted((OUT / "ce_cache").glob("*.json")))}

    users_sorted = sorted(groups, key=int)
    blocks_by_user = {u: sorted(groups[u], key=lambda b: b[0]["block_id"]) for u in users_sorted}
    intervals_by_user = {
        u: [extract_block_intervals(b[1]) for b in blocks_by_user[u]] for u in users_sorted
    }

    base_map = soft_rule_ret if arm_name == "routed" else off_rows
    target_tiers = {"tier1"} if arm_name == "routed" else {"tier0", "tier1"}

    results = []
    for row in rule_rows:
        qid = row["id"]
        br = base_map[qid]
        p = parsed_map.get(qid)
        if not p or p["tier"] not in target_tiers or not p["temporal"]:
            out_r = dict(br)
            out_r.update(
                mode=f"tider_{arm_name}",
                tider_applied=False,
                tider_tier=p["tier"] if p else "none",
                tider_type=p["constraint_type"] if p else "NONE",
                tider_windows=p["windows"] if p else [],
                context_changed_vs_soft_s3=out_r["context"] != soft_rule_ret[qid]["context"],
                context_changed_vs_off=out_r["context"] != off_rows[qid]["context"],
            )
            results.append(out_r)
            continue

        rec = ce_cache[qid]
        u = rec["user"]
        bs = blocks_by_user[u]
        ids = [b[0]["block_id"] for b in bs]
        ce = {int(k): v for k, v in rec["ce_scores"].items()}
        wins = [(parse_iso_date(a), parse_iso_date(b)) for a, b in rec["windows"]]
        t_cands = rec["time_cand_near14"] if tau <= 15.0 else rec["time_cand_near30"]
        cands = htm.unique_prefix(40, rec["cand_off"][:30], t_cands[:10], rec["cand_off"])
        lam = lam_exp if rec["constraint_type"] in ("EXPLICIT", "RELATIVE", "MULTI_WINDOW") else lam_anc
        t_scores = {}
        comb_s = {}
        for i in cands:
            ts, _ = multi_window_temporal_score(intervals_by_user[u][i], wins, tau=tau, granularity="event")
            t_scores[i] = ts
            comb_s[i] = ce[i] + lam * ts
        ordered = sorted(cands, key=lambda i: (-comb_s[i], -ce[i], i))
        selected, context, tokens = replay.pack_context(ordered, bs, htm.offline.BUDGET)
        cc, cr = replay.coverage("locomo", row["gold_sources"], cands, bs)
        fc, fr = replay.coverage("locomo", row["gold_sources"], selected, bs)

        out_r = dict(br)
        out_r.update(
            mode=f"tider_{arm_name}",
            tider_applied=True,
            tider_tier=p["tier"],
            tider_type=p["constraint_type"],
            tider_windows=p["windows"],
            tider_lambda=lam,
            tider_tau=tau,
            candidate_ids=[ids[i] for i in cands],
            context_ids=[ids[i] for i in selected],
            candidate_complete=cc,
            candidate_recall=cr,
            final_complete=fc,
            final_recall=fr,
            context=context,
            memory_tokens=tokens,
            temporal_matched_in_top5=sum(t_scores[i] > 0.01 for i in selected),
            context_changed_vs_soft_s3=context != soft_rule_ret[qid]["context"],
            context_changed_vs_off=context != off_rows[qid]["context"],
        )
        results.append(out_r)

    assert len(results) == 1540
    dest = OUT / arm_name
    dest.mkdir(exist_ok=True, parents=True)
    m1.write_atomic(dest / "retrieval.jsonl", map(m1.json_line, results))
    save(
        dest / "config.json",
        {"arm": arm_name, "tau": tau, "lam_explicit": lam_exp, "lam_anchor": lam_anc, "model": MODEL},
    )
    lab = [r for r in results if r["final_complete"] is not None]
    fc = sum(bool(r["final_complete"]) for r in lab)
    chg = sum(r["context_changed_vs_soft_s3"] for r in results)
    print(f"Built {arm_name}/retrieval.jsonl: FC={fc}/{len(lab)} ({100*fc/len(lab):.2f}%), ctx_changed_vs_soft_s3={chg}", flush=True)


def score_arm(arm_name: str):
    dest = OUT / arm_name
    rows = list(m1.read_rows(dest / "retrieval.jsonl"))

    # Reuse exact verified QA outputs across all prior verified runs
    ref_sets = [
        (
            "soft_rule",
            {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")},
        ),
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
    ]
    if (LLM_ONLY_ROOT / "soft_s3/qa.jsonl").exists():
        ref_sets.append(
            (
                "llm_soft",
                {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")},
                {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/qa.jsonl")},
            )
        )
    sibling = "all_temporal" if arm_name == "routed" else "routed"
    if (OUT / sibling / "qa.jsonl").exists():
        ref_sets.append(
            (
                sibling,
                {x["id"]: x for x in m1.read_rows(OUT / sibling / "retrieval.jsonl")},
                {x["id"]: x for x in m1.read_rows(OUT / sibling / "qa.jsonl")},
            )
        )

    soft_base_qa = ref_sets[0][2]
    template = qa.old.PROMPT.read_text(encoding="utf8")
    reused = Counter()
    prior_req_dirs = [
        OFF_ROOT / "requests",
        SOFT_RULE_ROOT / "requests",
        LLM_ONLY_ROOT / "requests",
        OUT / "requests",
        SOURCE.with_name("locomo_d_single_window_v21") / "requests",
    ]

    with client(ENV) as api:
        def evaluate(row):
            qid = row["id"]
            base = soft_base_qa[qid]
            answer = dict(base)
            answer.update(
                mode=row["mode"],
                tider_applied=row["tider_applied"],
                tider_tier=row["tider_tier"],
                tider_type=row["tider_type"],
                context_ids=row["context_ids"],
                final_complete=row["final_complete"],
                final_recall=row["final_recall"],
            )

            for rname, r_ret, r_qa in ref_sets:
                if row["context"] == r_ret[qid]["context"]:
                    assert row["context_ids"] == r_qa[qid]["context_ids"]
                    ra = r_qa[qid]
                    answer.update(
                        answer=ra["answer"],
                        prompt_tokens=ra.get("prompt_tokens"),
                        strict=ra["strict"],
                        mem0=ra["mem0"],
                    )
                    reused[f"ctx_{rname}"] += 1
                    return answer

            def request(phase: str, payload: dict):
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
                    if res.model != MODEL or choice.finish_reason != "stop" or not text or not text.strip():
                        raise ValueError(f"{phase}: {res.model}, {choice.finish_reason}")
                    if phase == "strict":
                        replay.parse_verdict(text)
                    if phase == "mem0" and qa.parse_json(text)["label"] not in ("CORRECT", "WRONG"):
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
                    replay.PROMPT_QA_ANSWER.format(question=row["question"], memories=row["context"]),
                    MODEL,
                ),
            )
            gen_text = reader["content"]
            answer.update(answer=gen_text, prompt_tokens=reader["tokens"])

            for rname, _, r_qa in ref_sets:
                if gen_text == r_qa[qid]["answer"]:
                    answer.update(strict=r_qa[qid]["strict"], mem0=r_qa[qid]["mem0"])
                    reused[f"ans_{rname}"] += 1
                    return answer

            reused["fresh_judged"] += 1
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
    print(f"Scored {arm_name}:", dict(reused), flush=True)


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def stage_report():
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
        "llm_soft": (
            {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")},
            {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/qa.jsonl")},
        ),
    }
    for arm_name in ("routed", "all_temporal"):
        if (OUT / arm_name / "qa.jsonl").exists():
            arms[f"tider_{arm_name}"] = (
                {x["id"]: x for x in m1.read_rows(OUT / arm_name / "retrieval.jsonl")},
                {x["id"]: x for x in m1.read_rows(OUT / arm_name / "qa.jsonl")},
            )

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
        for key, truth in [("strict", "Correct"), ("mem0", "CORRECT"), ("final_complete", True)]:
            grp = labeled if key == "final_complete" else rows
            cnt = sum(r[key] == truth for r in grp)
            entry = {"correct": cnt, "pct": 100.0 * cnt / len(grp) if grp else 0.0}
            if ref_qa is not None:
                pairs = Counter((ref_qa[r["id"]][key] == truth, r[key] == truth) for r in grp)
                g, l = pairs[False, True], pairs[True, False]
                entry.update(gain=g, loss=l, net=g - l, mcnemar_p=mcnemar_p(g, l))
            s[key] = entry
        return s

    parses = {r["id"]: r for r in m1.read_rows(OUT / "parses.jsonl")}
    tier1_all = [q for q, p in parses.items() if p["tier"] == "tier1"]
    tier1_trig = [q for q, p in parses.items() if p["tier"] == "tier1" and p["temporal"]]
    cats = sorted({r["kind"] for r in arms["rule_hard"][1].values()})

    summary = {
        "model": MODEL,
        "memory_sha256": hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest(),
        "tier_stats": {
            "tier0_total": sum(p["tier"] == "tier0" for p in parses.values()),
            "tier0_tider_triggered": sum(p["tier"] == "tier0" and p["temporal"] for p in parses.values()),
            "tier1_total": len(tier1_all),
            "tier1_tider_triggered": len(tier1_trig),
            "tier1_types": dict(Counter(parses[q]["constraint_type"] for q in tier1_all)),
        },
        "overall_vs_rule_soft": {k: metrics(all_ids, v[1], arms["rule_soft"][1]) for k, v in arms.items()},
        "overall_vs_no_time": {k: metrics(all_ids, v[1], arms["no_time"][1]) for k, v in arms.items()},
        "overall_vs_rule_hard": {k: metrics(all_ids, v[1], arms["rule_hard"][1]) for k, v in arms.items()},
        "tier1_all_vs_rule_soft": {k: metrics(tier1_all, v[1], arms["rule_soft"][1]) for k, v in arms.items()},
        "tier1_triggered_vs_rule_soft": {k: metrics(tier1_trig, v[1], arms["rule_soft"][1]) for k, v in arms.items()},
        "categories": {
            k: {c: metrics([q for q in all_ids if arms["rule_hard"][1][q]["kind"] == c], v[1], arms["rule_soft"][1]) for c in cats}
            for k, v in arms.items()
        },
    }

    # Detailed flip logs for tider_routed vs rule_soft
    if "tider_routed" in arms:
        flips = []
        r_qa = arms["rule_soft"][1]
        t_qa = arms["tider_routed"][1]
        for qid in tier1_trig:
            if r_qa[qid]["mem0"] != t_qa[qid]["mem0"] or r_qa[qid]["final_complete"] != t_qa[qid]["final_complete"]:
                flips.append(
                    {
                        "id": qid,
                        "kind": r_qa[qid]["kind"],
                        "question": r_qa[qid]["question"],
                        "gold": r_qa[qid]["gold_answer"],
                        "tider_type": parses[qid]["constraint_type"],
                        "tider_windows": parses[qid]["windows"],
                        "rule_soft_fc": r_qa[qid]["final_complete"],
                        "tider_fc": t_qa[qid]["final_complete"],
                        "rule_soft_mem0": r_qa[qid]["mem0"],
                        "tider_mem0": t_qa[qid]["mem0"],
                        "rule_soft_ans": r_qa[qid]["answer"],
                        "tider_ans": t_qa[qid]["answer"],
                    }
                )
        summary["routed_vs_rule_soft_flips"] = flips

    save(OUT / "summary.json", summary)

    print("\n=== FULL 1,540 LoCoMo Comparison ===")
    for k, m in summary["overall_vs_rule_soft"].items():
        print(
            f"{k:<20} | FC={m['final_complete']['correct']:4d} ({m['final_complete']['pct']:5.2f}%) "
            f"| Rec={m['recall_pct']:5.2f}% "
            f"| Strict={m['strict']['correct']:4d} ({m['strict']['pct']:5.2f}%) "
            f"| Mem0={m['mem0']['correct']:4d} ({m['mem0']['pct']:5.2f}%) "
            f"| vsRuleSoft Mem0={m['mem0']['net']:+d} (+{m['mem0']['gain']}/-{m['mem0']['loss']}, p={m['mem0']['mcnemar_p']:.4g})"
        )

    print(f"\n=== Tier-1 Triggered Subset (n={len(tier1_trig)}) ===")
    for k, m in summary["tier1_triggered_vs_rule_soft"].items():
        print(
            f"{k:<20} | FC={m['final_complete']['correct']:3d}/{m['final_complete']['correct']+0 if not m['labeled'] else m['labeled']} ({m['final_complete']['pct']:5.2f}%) "
            f"| Rec={m['recall_pct']:5.2f}% | Strict={m['strict']['pct']:5.2f}% "
            f"| Mem0={m['mem0']['correct']:3d}/{m['n']} ({m['mem0']['pct']:5.2f}%)"
        )

    print("\n=== By Category (Mem0%) ===")
    for c in cats:
        line = f"  {c:<12}: " + " | ".join(
            f"{k}={summary['categories'][k][c]['mem0']['pct']:.2f}%" for k in arms
        )
        print(line)


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parse", "offline", "eval", "report"))
    parser.add_argument("--arm", choices=("routed", "all_temporal", "both"), default="both")
    parser.add_argument("--tau", type=float, default=14.0)
    parser.add_argument("--lam-exp", type=float, default=6.0)
    parser.add_argument("--lam-anc", type=float, default=3.0)
    args = parser.parse_args()

    if args.stage == "parse":
        stage_parse()
    elif args.stage == "offline":
        stage_offline()
    elif args.stage == "eval":
        arms = ("routed", "all_temporal") if args.arm == "both" else (args.arm,)
        for a in arms:
            build_arm_retrieval(a, args.tau, args.lam_exp, args.lam_anc)
            score_arm(a)
        stage_report()
    elif args.stage == "report":
        stage_report()


if __name__ == "__main__":
    main()
