"""Single-window v2.1: Decoupled Calendar Step A (P0) + Role Router Step B + Role-Locked Stage 2 (P1/P2).

Implements the exact v2.1 refinements from GPT/Codex review:
  - Step A (Shared No-Timeline Pure Calendar Parser — P0):
      Schema: {cue, start, end} ONLY (all null => NONE, else derived QUERY).
      Eliminates 4-way distraction so P0 focuses 100% on explicit/relative calendar recall & arithmetic.
  - Step B (Shared No-Timeline Role Router on Step-A misses ONLY):
      Schema: {route in {ANCHOR, TARGET, NONE}, cue}.
      Dedicated to separating independent event anchors (before/during/after/between event A)
      from localized single-event targets (TARGET) and timeless/habitual/aggregative queries (NONE).
  - Stage 2 (Role-Locked Deterministic Projection on frozen 25-item Block & Flat timelines):
      * P1-ANCHOR (route=="ANCHOR"): {relation in {AFTER,BEFORE,DURING,BETWEEN,NONE}, anchor_id, anchor2_id}
      * P2-ANCHOR-TIGHTEN (reuses P1's verified AFTER/BEFORE anchor to isolate tightening!):
          {target_id: str|null}; strict T_start>=A_end / T_end<=A_start; if invalid after retry,
          safely degrades to P1's open anchor (never drops a valid anchor!) with explicit degrade_reason.
      * P2-TARGET (route=="TARGET"): {target_id: str|null}; strictly rejects TOPIC_CLUE, STATE,
          ATTRIBUTE, UNKNOWN, incomplete single-ended event bounds, and >45-day spans.
          Main P2 setting uses event-dated LOCATE only; mentioned-dated LOCATE is reported separately.

Also supports full 1,540-Q end-to-end Reader + Strict/Mem0 Judge evaluation (stage `eval` & `report`)
with non-diag (1,329-Q) pure holdout reporting and per-conversation paired deltas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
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
    extract_block_intervals,
    load_inputs,
    parse_iso_date,
)
from experiments.locomo_d_single_window import (
    BLOCK_TOP_K,
    LLM_ONLY_ROOT,
    PURE_ASK_TIME_RE,
    REGRESSION_QIDS,
    SOFT_RULE_ROOT,
    TIMELINE_BUDGET_ITEMS,
    select_target_qids,
    single_window_temporal_score,
)

OUT = SOURCE.with_name("locomo_d_single_window_v21")
MODEL = qa.old.MODEL
VALIDATOR_VERSION = "v2.1"
TIMELINE_VERSION = "v2.1_25items_dualbounds"
ENCODER_ID = "all-MiniLM-L6-v2"
RERANKER_ID = "ms-marco-MiniLM-L6-v2"
replay = htm.replay

ALL_ARMS = ("p0", "p1_block", "p1_flat", "p2_block", "p2_flat")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def schema_hash(schema: dict) -> str:
    return sha256_text(json.dumps(schema, sort_keys=False, ensure_ascii=False))


def _norm_sub(text: str) -> str:
    """Normalize case, whitespace, and punctuation spacing for faithful substring verification."""
    s = text.lower().strip()
    s = re.sub(r"\s*([,.;:?!'\"()-])\s*", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s


def is_query_substring(cue: str, question: str) -> bool:
    nc, nq = _norm_sub(cue), _norm_sub(question)
    return bool(nc) and nc in nq


# ============================================================================
# Compact Prompts (<= 550 words each; 100% synthetic few-shot examples)
# ============================================================================

PROMPT_STEP_A = """Extract the exact time phrase (`cue`) from the query first.
If the query contains ANY self-contained explicit year, month, date, week/weekend, season, or relative time expression (including inside counts, plans, states, "When" questions, or "after/before <event> on/in <date>"), copy the exact phrase into `cue` and compute ONE inclusive ISO window [start, end] (YYYY-MM-DD or null, start <= end).
Otherwise (no self-contained calendar/relative time — e.g. pure undated event anchors like "after his trip to Kyoto", pure "When did X happen?", or timeless queries), output {"cue":null,"start":null,"end":null}.

# Strict Calendar & Scope Rules
- Exact day: [d, d]; Whole month ("in April 2022"): [2022-04-01, 2022-04-30]; Whole year ("in 2023", "in 2010"): [YYYY-01-01, YYYY-12-31]. NEVER skip a bare year or month even in counts/states ("How many times ... in 2023?", "health incidents in 2023").
- Early / mid / late month: 01..10 / 11..20 / 21..month_end.
- Month weeks: 1st=01..07, 2nd=08..14, 3rd=15..21, 4th=22..28, last=last 7 days; "first weekend of <month>" = first Sat..Sun of that month.
- Missing year (e.g., "in October", "first week of November"): ALWAYS choose the most recent occurrence ON OR BEFORE Reference Date — NEVER pick a future year after Reference Date! Keep the full period.
- Seasons: spring=Mar-May, summer=Jun-Aug, fall=Sep-Nov, winter=Dec-Feb. "last <season>" = most recent COMPLETED season before RefDate.
- "last week"=prev Mon..Sun; "last weekend"=prev Sat..Sun; "last month"=prev calendar month; "last year"=prev calendar year.
- "recently"/"lately" alone: [RefDate - 29d, RefDate]. If paired with a specific month/date ("recently in May 2022"), use the specific month/date.
- "N years ago" (including "one year ago", "4 years ago"): FULL calendar year [RefYear-N-01-01, RefYear-N-12-31] (NOT a single day!). "N months ago": that calendar month.
- Relative offset from an explicit date -> compute TARGET date (NOT anchor date):
  * "two weeks before 2024-08-11" -> [2024-07-28, 2024-07-28].
  * "the week before 2024-08-11" -> 7 days strictly prior: [2024-08-04, 2024-08-10] (excludes anchor day).
  * Strict weekday after/before a date: if the anchor date IS already that weekday, shift by ±7 days! E.g. "the Saturday after 2024-10-26 (Saturday)" -> [2024-11-02, 2024-11-02]; "the Monday before 2024-07-22 (Monday)" -> [2024-07-15, 2024-07-15].
- Preserve scope & direction:
  * "after <event> on 2024-03-12" -> [2024-03-12, null]; "after <event> in August 2024" -> [2024-08-01, null].
  * "before <event> on 2024-03-12" -> [null, 2024-03-12].
  * "by <date/month>" or "as of <date/month>" -> ALWAYS left-open [null, end_of_date_or_month] (e.g. "as of 1 May, 2024" -> [null, "2024-05-01"]; "as of November 2024" -> [null, "2024-11-30"]).
  * "as mentioned on <date>" -> [date, date].
  * Explicit date in a relative clause ("the expo he attended on 9 October, 2024") -> [2024-10-09, 2024-10-09].

# Synthetic Examples (RefDate: 2024-01-12 (Friday))
Q: "When did Alice join the pottery studio?" -> {"cue":null,"start":null,"end":null}
Q: "What did Bob do after his trip to Kyoto?" -> {"cue":null,"start":null,"end":null}
Q: "How many times did Alice hike in 2023?" -> {"cue":"in 2023","start":"2023-01-01","end":"2023-12-31"}
Q: "Which town did Alice visit in the second week of November?" -> {"cue":"the second week of November","start":"2023-11-08","end":"2023-11-14"}
Q: "Where did Bob move from one year ago?" -> {"cue":"one year ago","start":"2023-01-01","end":"2023-12-31"}
Q: "What is Bob's new project as of 1 May, 2023?" -> {"cue":"as of 1 May, 2023","start":null,"end":"2023-05-01"}
Q: "What did Alice plan for the Friday after January 5, 2024?" -> {"cue":"the Friday after January 5, 2024","start":"2024-01-12","end":"2024-01-12"}
Q: "When did Bob meet his coach after his trip in August 2023?" -> {"cue":"after his trip in August 2023","start":"2023-08-01","end":null}
Q: "What game did Bob play at the expo he attended on 9 October, 2023?" -> {"cue":"on 9 October, 2023","start":"2023-10-09","end":"2023-10-09"}
Q: "What issues has Alice faced lately?" -> {"cue":"lately","start":"2023-12-14","end":"2024-01-12"}"""

SCHEMA_STEP_A = {
    "type": "json_schema",
    "json_schema": {
        "name": "step_a_calendar",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "cue": {"type": ["string", "null"]},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]},
            },
            "required": ["cue", "start", "end"],
            "additionalProperties": False,
        },
    },
}


PROMPT_STEP_B = """This query has NO self-contained calendar date. Classify its temporal role into ONE of {ANCHOR, TARGET, NONE} and output JSON: {route, cue}.

# Roles (Check strictly in order)
1. `ANCHOR`: The query asks about a target event/fact T AND explicitly times or situates T relative to a SPECIFIC, DIFFERENT past event or bounded episode A using a temporal relation ("after / before / during / while / since / until / following / prior to / between ... and ... / when <specific past event A>").
   - Note: A sub-event happening INSIDE a specific bounded activity/trip/retreat/incident ("before traveling to Chicago", "during his trip to Canada", "during the beach outing", "during the flood incident", "during the workshop") IS anchored by that broader activity A -> route="ANCHOR"!
   - Copy the exact verbatim phrase containing BOTH the relation word and anchor event A into `cue`.
   - NEVER treat a leading interrogative "When" ("When did X happen?") as an anchor!
   - NEVER classify habitual, recurring, general, or hypothetical clauses ("when she feels stressed", "while working in the city", "what career might he try after retiring") as `ANCHOR` -> those are `NONE`.
2. `TARGET`: NO anchor event A, AND the query clearly asks about ONE specific, localized historical event or episode (including pure "When did X happen?" or single-episode "What/Where/Who/Why..." questions). MUST set `cue`=null.
3. `NONE`: Static/timeless facts, traits, ongoing hobbies/jobs/preferences, habitual/recurring/hypothetical questions, or undated multi-period lists/counts/evolutions. MUST set `cue`=null.

# Synthetic Examples
Q: "Which town was Bob in before traveling to Osaka?" -> {"route":"ANCHOR","cue":"before traveling to Osaka"}
Q: "Whose number did Alice get during the kayak outing?" -> {"route":"ANCHOR","cue":"during the kayak outing"}
Q: "When did Bob visit his sister after his trip to Kyoto?" -> {"route":"ANCHOR","cue":"after his trip to Kyoto"}
Q: "When did Alice join the pottery studio?" -> {"route":"TARGET","cue":null}
Q: "What gift did Alice bring to her cousin's housewarming party?" -> {"route":"TARGET","cue":null}
Q: "What does Alice do when she feels overwhelmed?" -> {"route":"NONE","cue":null}
Q: "What outdoor hobbies does Bob enjoy?" -> {"route":"NONE","cue":null}
Q: "What career might Bob consider after retiring?" -> {"route":"NONE","cue":null}"""

SCHEMA_STEP_B = {
    "type": "json_schema",
    "json_schema": {
        "name": "step_b_role_router",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "route": {"type": "string", "enum": ["ANCHOR", "TARGET", "NONE"]},
                "cue": {"type": ["string", "null"]},
            },
            "required": ["route", "cue"],
            "additionalProperties": False,
        },
    },
}


TIMELINE_LEGEND = """# Timeline Legend (partial memory of ONE user; session order != true chronological order)
- `(event YYYY-MM-DD)` or `(event YYYY-MM-DD to YYYY-MM-DD)`: explicit extracted occurrence date.
- `(mentioned YYYY-MM-DD)`: conversation date when mentioned (may refer to a past memory, ongoing state, or future `[INTENTION]` plan — NOT guaranteed to be the occurrence date).
- `[TOPIC_CLUE]`: coarse keywords for a zero-event block — NEVER cite `[TOPIC_CLUE]`."""


PROMPT_STAGE2_P1_ANCHOR = f"""Locate the anchor event A named in `Anchor Cue` inside the Event Timeline.
Identify the target event T being asked about: an anchor A MUST be a DIFFERENT event/episode explicitly used to time T. Asking for the date of T itself supplies NO anchor A.

{TIMELINE_LEGEND}

# Rules
1. Match person + specific event/activity A from `Anchor Cue`. Prefer `(event ...)` + `[OCCURRENCE]` over `(mentioned ...)`. NEVER cite `[TOPIC_CLUE]`.
2. Choose `relation`:
   - `AFTER`: "after / since / following / right after A" -> `anchor_id`=A, `anchor2_id`=null.
   - `BEFORE`: "before / prior to / until A" -> `anchor_id`=A, `anchor2_id`=null.
   - `DURING`: "during / while / at / when A happened" -> `anchor_id`=A, `anchor2_id`=null.
   - `BETWEEN`: "between A1 and A2 / from A1 to A2" -> BOTH distinct `anchor_id`=A1 (earlier) and `anchor2_id`=A2 (later) with A1_start <= A2_end.
   - `NONE`: anchor A is missing, ambiguous across unrelated occurrences, or is habitual/hypothetical/same as T -> both IDs null.

# Synthetic Examples
Query: "When did Bob visit his sister after his trip to Kyoto?" | Anchor Cue: "after his trip to Kyoto"
Timeline: E1 | (event 2024-05-12 to 2024-05-18) [OCCURRENCE] Bob traveled to Kyoto. / E2 | (mentioned 2024-06-05) [OCCURRENCE] Bob visited his sister.
Output: {{"relation":"AFTER","anchor_id":"E1","anchor2_id":null}}

Query: "Whose number did Alice get during the kayak outing?" | Anchor Cue: "during the kayak outing"
Timeline: E1 | (event 2024-06-08) [OCCURRENCE] Alice went on a weekend kayak outing with friends.
Output: {{"relation":"DURING","anchor_id":"E1","anchor2_id":null}}

Query: "What did Alice do after her marathon?" | Anchor Cue: "after her marathon"
Timeline: E1 | (mentioned 2024-02-10) [ATTRIBUTE] Alice enjoys jogging in the park.
Output: {{"relation":"NONE","anchor_id":null,"anchor2_id":null}}"""

SCHEMA_STAGE2_P1_ANCHOR = {
    "type": "json_schema",
    "json_schema": {
        "name": "stage2_p1_anchor",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "relation": {"type": "string", "enum": ["AFTER", "BEFORE", "DURING", "BETWEEN", "NONE"]},
                "anchor_id": {"type": ["string", "null"]},
                "anchor2_id": {"type": ["string", "null"]},
            },
            "required": ["relation", "anchor_id", "anchor2_id"],
            "additionalProperties": False,
        },
    },
}


PROMPT_STAGE2_P2_TIGHTEN = f"""An anchor event A (`Anchor ID`) and direction (`Relation`: AFTER or BEFORE) have ALREADY been located in the Event Timeline.
Decide whether the timeline ALSO contains a UNIQUE, unmistakable target event Y that directly answers the query and can safely tighten the open anchor interval, OR return null to keep the open anchor interval.

{TIMELINE_LEGEND}

# Strict Tightening Rules
Return `target_id` ONLY IF ALL hold:
1. `target_id` is a valid timeline ID DIFFERENT from `Anchor ID`, and is NOT `[TOPIC_CLUE]`, `[STATE]`, or `[ATTRIBUTE]`.
2. Y uniquely and directly answers the query (exact match on person, action/object, and completed `[OCCURRENCE]` vs planned `[INTENTION]` status).
3. Strict non-overlapping temporal order:
   - If Relation is `AFTER`: Y_start >= A_end.
   - If Relation is `BEFORE`: Y_end <= A_start.
4. If the query asks broadly about everything since/before A, or no unique unmistakable target Y appears, return {{"target_id":null}}."""

SCHEMA_STAGE2_P2_TIGHTEN = {
    "type": "json_schema",
    "json_schema": {
        "name": "stage2_p2_tighten",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "target_id": {"type": ["string", "null"]},
            },
            "required": ["target_id"],
            "additionalProperties": False,
        },
    },
}


PROMPT_STAGE2_P2_TARGET = f"""Given a query about ONE specific localized past event (no explicit date or anchor), decide whether the Event Timeline contains a UNIQUE, unmistakable match for the exact event asked about, and output its item ID (`target_id`) or null.

{TIMELINE_LEGEND}

# Strict Rules
Output `target_id` ONLY IF ALL hold:
1. Exact match on person + action + object + reality status (`[OCCURRENCE]` for completed events vs `[INTENTION]` for plans).
2. NEVER cite `[TOPIC_CLUE]`, `[STATE]`, or `[ATTRIBUTE]`.
3. Unique in the timeline (if multiple conflicting dates exist for the same event, return null).
4. Compact localized date: NEVER cite a full-year or multi-month (>45 days) item or an open-ended `(event from ...)` / `(event until ...)` item.
5. Prefer items with explicit `(event ...)` occurrence dates. For pure asking-for-time questions ("When did X happen?", "What date was X?"), ONLY cite explicit `(event ...)` items — NEVER cite `(mentioned ...)`.
Abstaining (`target_id: null`) is strictly better than citing an uncertain or overly broad item.

# Synthetic Examples
Query: "When did Alice join the pottery studio?"
Timeline: E1 | (event 2024-04-01) [OCCURRENCE] Alice joined a local pottery studio. / E2 | (event 2024-06-14) [OCCURRENCE] Alice sold a vase.
Output: {{"target_id":"E1"}}

Query: "What novel did Alice recommend to Bob?"
Timeline: E1 | (mentioned 2024-04-05) [ATTRIBUTE] Alice loves reading historical novels.
Output: {{"target_id":null}}"""

SCHEMA_STAGE2_P2_TARGET = {
    "type": "json_schema",
    "json_schema": {
        "name": "stage2_p2_target",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "target_id": {"type": ["string", "null"]},
            },
            "required": ["target_id"],
            "additionalProperties": False,
        },
    },
}


# ============================================================================
# Dual Timeline Builder (Preserves exact bounds, has_both_bounds, real etype, span_days)
# ============================================================================

def _extract_user_items_v21(blocks: list) -> Tuple[List[dict], Dict[int, List[int]]]:
    items: List[dict] = []
    block_to_items: Dict[int, List[int]] = {i: [] for i in range(len(blocks))}
    for b_idx, b in enumerate(blocks):
        bjson = b[1]
        bid = b[0]["block_id"]
        ti = bjson.get("temporal_index", {})
        ss = parse_iso_date(ti.get("sessionstart_time"))
        sess_s = ss.isoformat() if ss else None

        evs = sorted(bjson.get("events", []), key=lambda x: x["event_id"])
        added = 0
        for ev in evs:
            desc = (ev.get("description") or "").strip()
            if not desc:
                continue
            raw_et = ev.get("event_temporal_type")
            etype = str(raw_et).strip().upper() if raw_et else "UNKNOWN"
            md = ev.get("time_metadata") or {}
            es = parse_iso_date(md.get("startTime"))
            ee = parse_iso_date(md.get("endTime"))
            if es or ee:
                has_both = (es is not None and ee is not None)
                if has_both and es > ee:
                    es, ee = ee, es
                s_str = es.isoformat() if es else None
                e_str = ee.isoformat() if ee else None
                if has_both:
                    dlabel = f"(event {s_str})" if s_str == e_str else f"(event {s_str} to {e_str})"
                    span_days = (ee - es).days + 1
                    start_d, end_d = s_str, e_str
                elif s_str:
                    dlabel = f"(event from {s_str})"
                    span_days = None
                    start_d, end_d = s_str, None
                else:
                    dlabel = f"(event until {e_str})"
                    span_days = None
                    start_d, end_d = None, e_str
                sort_date = start_d or end_d
                tag = "event"
            elif sess_s:
                has_both = True
                dlabel = f"(mentioned {sess_s})"
                start_d, end_d, sort_date = sess_s, sess_s, sess_s
                span_days = 1
                tag = "mentioned"
            else:
                continue

            idx = len(items)
            items.append(
                {
                    "raw_id": ev["event_id"],
                    "block_idx": b_idx,
                    "block_id": bid,
                    "session_date": sess_s or sort_date,
                    "start_date": start_d,
                    "end_date": end_d,
                    "has_both_bounds": has_both,
                    "span_days": span_days,
                    "sort_date": sort_date,
                    "tag": tag,
                    "etype": etype,
                    "dlabel": dlabel,
                    "text": desc,
                }
            )
            block_to_items[b_idx].append(idx)
            added += 1

        if added == 0 and sess_s:
            topic = (bjson.get("features", {}).get("topic_kw_text") or "").strip()
            snippet = topic or b[2].replace("\n", " ")[:180].strip()
            if snippet:
                idx = len(items)
                items.append(
                    {
                        "raw_id": f"block_{bid}",
                        "block_idx": b_idx,
                        "block_id": bid,
                        "session_date": sess_s,
                        "start_date": sess_s,
                        "end_date": sess_s,
                        "has_both_bounds": False,
                        "span_days": None,
                        "sort_date": sess_s,
                        "tag": "topic_clue",
                        "etype": "TOPIC_CLUE",
                        "dlabel": f"(topic_clue, session {sess_s})",
                        "text": snippet,
                    }
                )
                block_to_items[b_idx].append(idx)
    return items, block_to_items


class UserDualTimelineBuilderV21:
    """Budget-matched (25-item) Block-Aggregated and Flat Event timelines for ONE user."""

    def __init__(self, blocks: list, encoder: htm.DenseEncoder, idx_dir: Path, user: str):
        self.blocks = blocks
        self.n_blocks = len(blocks)
        self.full_blocks = set(range(self.n_blocks))
        self.items, self.block_to_items = _extract_user_items_v21(blocks)
        self.full_items = set(range(len(self.items)))

        self.item_vecs = encoder.encode([it["text"] for it in self.items])
        self.item_bm25 = htm.BM25(idx_dir / f"u{user}_flat.sqlite", [it["text"] for it in self.items])
        self.block_bm25 = htm.BM25(idx_dir / f"u{user}_block.sqlite", [b[2] for b in blocks])
        self.block_session_dates = [
            (parse_iso_date(b[1].get("temporal_index", {}).get("sessionstart_time")) or date(9999, 12, 31)).isoformat()
            for b in blocks
        ]

    def _pack_meta(self, it: dict) -> dict:
        return {
            "raw_id": it["raw_id"],
            "block_id": it["block_id"],
            "block_idx": it["block_idx"],
            "tag": it["tag"],
            "etype": it["etype"],
            "start_date": it["start_date"],
            "end_date": it["end_date"],
            "has_both_bounds": it["has_both_bounds"],
            "span_days": it["span_days"],
            "session_date": it["session_date"],
        }

    def build_both(self, question: str, q_vec: np.ndarray) -> Tuple[dict, dict]:
        t0 = perf_counter()
        item_dense = self.item_vecs @ q_vec

        # Flat Top-25 (RRF Item Dense + Item BM25)
        dense_rank = np.argsort(-item_dense, kind="stable").tolist()
        bm25_rank = self.item_bm25.rank(question, self.full_items)
        rrf_flat: Dict[int, float] = {}
        for r, idx in enumerate(dense_rank[:60], 1):
            rrf_flat[idx] = rrf_flat.get(idx, 0.0) + 1.0 / (60.0 + r)
        for r, idx in enumerate(bm25_rank[:60], 1):
            rrf_flat[idx] = rrf_flat.get(idx, 0.0) + 1.0 / (60.0 + r)
        flat_chosen = sorted(rrf_flat, key=lambda i: (-rrf_flat[i], -float(item_dense[i]), i))[:TIMELINE_BUDGET_ITEMS]
        flat_sorted = sorted(flat_chosen, key=lambda i: (self.items[i]["sort_date"], self.items[i]["session_date"], self.items[i]["raw_id"]))

        flat_lines, flat_meta = [], {}
        for k, idx in enumerate(flat_sorted, 1):
            eid = f"E{k}"
            it = self.items[idx]
            sess_note = f" [session {it['session_date']}]" if it["tag"] == "event" else ""
            flat_lines.append(f"{eid} | {it['dlabel']} [{it['etype']}]{sess_note} {it['text']}")
            flat_meta[eid] = self._pack_meta(it)
        flat_ms = 1000.0 * (perf_counter() - t0)

        # Block Top-15 blocks, capped at 25 items via fair round-robin
        t1 = perf_counter()
        block_bm25_rank = self.block_bm25.rank(question, self.full_blocks)
        block_dense_scores = np.full(self.n_blocks, -1e9, dtype=np.float32)
        for b_idx, i_list in self.block_to_items.items():
            if i_list:
                block_dense_scores[b_idx] = float(max(item_dense[i] for i in i_list))
        block_dense_rank = np.argsort(-block_dense_scores, kind="stable").tolist()

        rrf_blk: Dict[int, float] = {}
        for r, b_idx in enumerate(block_bm25_rank[:40], 1):
            rrf_blk[b_idx] = rrf_blk.get(b_idx, 0.0) + 1.0 / (60.0 + r)
        for r, b_idx in enumerate(block_dense_rank[:40], 1):
            if block_dense_scores[b_idx] > -1e8:
                rrf_blk[b_idx] = rrf_blk.get(b_idx, 0.0) + 1.0 / (60.0 + r)
        chosen_blocks = sorted(rrf_blk, key=lambda b: (-rrf_blk[b], -float(block_dense_scores[b]), b))[:BLOCK_TOP_K]

        per_block_ranked: Dict[int, List[int]] = {}
        for b_idx in chosen_blocks:
            seen_txt = set()
            ranked = sorted(self.block_to_items[b_idx], key=lambda i: (-float(item_dense[i]), i))
            dedup = []
            for i in ranked:
                nt = self.items[i]["text"].lower()
                if nt not in seen_txt:
                    seen_txt.add(nt)
                    dedup.append(i)
            per_block_ranked[b_idx] = dedup

        picked_by_block: Dict[int, List[int]] = {b: [] for b in chosen_blocks}
        total_picked = 0
        for b_idx in chosen_blocks:
            if per_block_ranked[b_idx] and total_picked < TIMELINE_BUDGET_ITEMS:
                picked_by_block[b_idx].append(per_block_ranked[b_idx][0])
                total_picked += 1
        if total_picked < TIMELINE_BUDGET_ITEMS:
            pool_extra = [
                (float(item_dense[i]), b_idx, i)
                for b_idx in chosen_blocks
                for i in per_block_ranked[b_idx][1:4]
            ]
            pool_extra.sort(key=lambda x: (-x[0], x[1], x[2]))
            for _, b_idx, i in pool_extra:
                if total_picked >= TIMELINE_BUDGET_ITEMS:
                    break
                picked_by_block[b_idx].append(i)
                total_picked += 1

        blocks_chrono = sorted(
            [b for b in chosen_blocks if picked_by_block[b]],
            key=lambda b: (self.block_session_dates[b], self.blocks[b][0]["block_id"]),
        )
        blk_lines, blk_meta = [], {}
        eid_num = 1
        for b_idx in blocks_chrono:
            sdate = self.block_session_dates[b_idx]
            blk_lines.append(f"[Session {sdate}]")
            b_items = sorted(picked_by_block[b_idx], key=lambda i: (self.items[i]["sort_date"], self.items[i]["raw_id"]))
            for idx in b_items:
                eid = f"E{eid_num}"
                eid_num += 1
                it = self.items[idx]
                blk_lines.append(f"  {eid} | {it['dlabel']} [{it['etype']}] {it['text']}")
                blk_meta[eid] = self._pack_meta(it)
        block_ms = 1000.0 * (perf_counter() - t1)

        return (
            {"text": "\n".join(blk_lines), "items": blk_meta, "n_items": len(blk_meta), "n_blocks": len(blocks_chrono), "ms": round(block_ms, 3)},
            {"text": "\n".join(flat_lines), "items": flat_meta, "n_items": len(flat_meta), "n_blocks": len({v["block_id"] for v in flat_meta.values()}), "ms": round(flat_ms, 3)},
        )


def ensure_timelines_v21(
    target_qids: Sequence[str], rule_map: dict, groups: dict, refs: dict, mem_sha: str
) -> Dict[str, dict]:
    """Build & fingerprint-verify per-question frozen Block + Flat timelines."""
    tl_dir = OUT / "timelines"
    tl_dir.mkdir(exist_ok=True, parents=True)
    idx_dir = OUT / "timeline_index"
    idx_dir.mkdir(exist_ok=True, parents=True)

    def expected_fp(qid: str) -> str:
        r = rule_map[qid]
        ref_dt = refs[r["user"]].date().isoformat()
        return sha256_text(f"{mem_sha}|{TIMELINE_VERSION}|{ENCODER_ID}|{qid}|{r['question']}|{ref_dt}")

    missing = []
    cached_ok = {}
    for q in target_qids:
        p = tl_dir / f"{q.replace(':', '_')}.json"
        fp = expected_fp(q)
        if p.exists():
            c = read(p)
            if c.get("fingerprint") == fp:
                cached_ok[q] = c
                continue
        missing.append(q)

    if missing:
        encoder = htm.DenseEncoder(BASE / ENCODER_ID, "cpu")
        t0 = perf_counter()
        by_user: Dict[str, List[str]] = {}
        for q in missing:
            by_user.setdefault(rule_map[q]["user"], []).append(q)
        for u in sorted(by_user, key=int):
            blocks = sorted(groups[u], key=lambda b: b[0]["block_id"])
            builder = UserDualTimelineBuilderV21(blocks, encoder, idx_dir, u)
            u_qids = by_user[u]
            q_vecs = encoder.encode([rule_map[q]["question"] for q in u_qids])
            ref_dt = refs[u].date()
            ref_wd = f"{ref_dt.isoformat()} ({ref_dt.strftime('%A')})"
            for qid, q_vec in zip(u_qids, q_vecs):
                row = rule_map[qid]
                blk, flt = builder.build_both(row["question"], q_vec)
                rec = {
                    "id": qid,
                    "user": u,
                    "question": row["question"],
                    "reference_date": ref_dt.isoformat(),
                    "reference_date_wd": ref_wd,
                    "fingerprint": expected_fp(qid),
                    "block": blk,
                    "flat": flt,
                }
                save(tl_dir / f"{qid.replace(':', '_')}.json", rec)
                cached_ok[qid] = rec
        print(f"Built {len(missing)} v2.1 dual timelines in {perf_counter() - t0:.1f}s", flush=True)

    return cached_ok


# ============================================================================
# Strict Validators & Deterministic Projection (Addressing Every Code Review Item)
# ============================================================================

def validate_step_a(obj: dict, question: str) -> Tuple[bool, Optional[str], dict]:
    cue = obj.get("cue")
    s_raw, e_raw = obj.get("start"), obj.get("end")

    if cue is None and s_raw is None and e_raw is None:
        return True, None, {"cue": None, "is_query": False, "start": None, "end": None}

    if not cue or not str(cue).strip():
        return False, "window_without_cue", {}
    c_str = str(cue).strip()
    if not is_query_substring(c_str, question):
        return False, f"cue_not_verbatim_substring({c_str!r})", {}

    ds = parse_iso_date(s_raw) if s_raw is not None else None
    de = parse_iso_date(e_raw) if e_raw is not None else None
    if s_raw is not None and ds is None:
        return False, f"invalid_start_date({s_raw})", {}
    if e_raw is not None and de is None:
        return False, f"invalid_end_date({e_raw})", {}
    if ds is None and de is None:
        return False, f"cue_without_window({c_str!r})", {}
    if ds is not None and de is not None and ds > de:
        return False, f"start_after_end({ds}>{de})", {}

    return True, None, {
        "cue": c_str,
        "is_query": True,
        "start": ds.isoformat() if ds else None,
        "end": de.isoformat() if de else None,
    }


def validate_step_b(obj: dict, question: str) -> Tuple[bool, Optional[str], dict]:
    route = obj.get("route")
    cue = obj.get("cue")
    if route == "ANCHOR":
        if not cue or not str(cue).strip():
            return False, "ANCHOR_missing_cue", {}
        c_str = str(cue).strip()
        if c_str.lower() in ("when", "where", "what", "who", "how", "why"):
            return False, f"ANCHOR_bare_wh({c_str})", {}
        if not is_query_substring(c_str, question):
            return False, f"ANCHOR_cue_not_substring({c_str!r})", {}
        return True, None, {"route": "ANCHOR", "cue": c_str}
    if route in ("TARGET", "NONE"):
        if cue is not None:
            return False, f"{route}_must_have_null_cue({cue!r})", {}
        return True, None, {"route": route, "cue": None}
    return False, f"unknown_route({route})", {}


def validate_p1_anchor(obj: dict, tl_items: Dict[str, dict]) -> Tuple[bool, Optional[str], dict]:
    rel = obj.get("relation")
    aid = obj.get("anchor_id")
    a2id = obj.get("anchor2_id")

    if rel == "NONE":
        if aid is not None or a2id is not None:
            return False, f"NONE_with_ids({aid},{a2id})", {}
        return True, None, {
            "source": "NONE",
            "relation": "NONE",
            "anchor_id": None,
            "anchor2_id": None,
            "target_id": None,
            "date_type": "none",
            "temporal": False,
            "start": None,
            "end": None,
        }

    if not aid or aid not in tl_items:
        return False, f"unknown_anchor_id({aid})", {}
    a1 = tl_items[aid]
    if a1["tag"] == "topic_clue":
        return False, f"topic_clue_anchor({aid})", {}

    if rel == "BETWEEN":
        if not a2id or a2id not in tl_items or a2id == aid:
            return False, f"invalid_between_anchor2({a2id})", {}
        a2 = tl_items[a2id]
        if a2["tag"] == "topic_clue":
            return False, f"topic_clue_anchor2({a2id})", {}
        s1 = parse_iso_date(a1["start_date"])
        e2 = parse_iso_date(a2["end_date"])
        if s1 is None or e2 is None or s1 > e2:
            return False, f"between_invalid_order({s1},{e2})", {}
        tags = {a1["tag"], a2["tag"]}
        dt = next(iter(tags)) if len(tags) == 1 else "mixed"
        return True, None, {
            "source": "TIMELINE_ANCHOR_BETWEEN",
            "relation": "BETWEEN",
            "anchor_id": aid,
            "anchor2_id": a2id,
            "target_id": None,
            "date_type": dt,
            "temporal": True,
            "start": s1.isoformat(),
            "end": e2.isoformat(),
        }

    if a2id is not None:
        return False, f"non_BETWEEN_has_anchor2({rel},{a2id})", {}

    if rel == "DURING":
        if a1["start_date"] is None and a1["end_date"] is None:
            return False, f"anchor_missing_dates({aid})", {}
        return True, None, {
            "source": "TIMELINE_ANCHOR_DURING",
            "relation": "DURING",
            "anchor_id": aid,
            "anchor2_id": None,
            "target_id": None,
            "date_type": a1["tag"],
            "temporal": True,
            "start": a1["start_date"],
            "end": a1["end_date"],
        }

    if rel == "AFTER":
        ref_d = a1["end_date"] or a1["start_date"]
        if ref_d is None:
            return False, f"after_anchor_no_date({aid})", {}
        return True, None, {
            "source": "TIMELINE_ANCHOR_OPEN",
            "relation": "AFTER",
            "anchor_id": aid,
            "anchor2_id": None,
            "target_id": None,
            "date_type": a1["tag"],
            "temporal": True,
            "start": ref_d,
            "end": None,
        }

    if rel == "BEFORE":
        ref_d = a1["start_date"] or a1["end_date"]
        if ref_d is None:
            return False, f"before_anchor_no_date({aid})", {}
        return True, None, {
            "source": "TIMELINE_ANCHOR_OPEN",
            "relation": "BEFORE",
            "anchor_id": aid,
            "anchor2_id": None,
            "target_id": None,
            "date_type": a1["tag"],
            "temporal": True,
            "start": None,
            "end": ref_d,
        }

    return False, f"unknown_relation({rel})", {}


def validate_p2_tighten(
    obj: dict, p1_res: dict, tl_items: Dict[str, dict]
) -> Tuple[bool, Optional[str], dict]:
    """Validate optional target_id for tightening an ALREADY verified P1 AFTER/BEFORE anchor."""
    tid = obj.get("target_id")
    if tid is None:
        return True, None, {"tightened": False, "target_id": None}

    aid = p1_res["anchor_id"]
    rel = p1_res["relation"]
    if tid not in tl_items or tid == aid:
        return False, f"invalid_or_same_target_id({tid})", {}
    t_it = tl_items[tid]
    if t_it["tag"] == "topic_clue":
        return False, f"topic_clue_target({tid})", {}
    if t_it["etype"] in ("STATE", "ATTRIBUTE", "UNKNOWN"):
        return False, f"disallowed_target_etype({t_it['etype']})", {}
    if not t_it["has_both_bounds"]:
        return False, f"target_incomplete_bounds({tid})", {}

    a_it = tl_items[aid]
    t_start = parse_iso_date(t_it["start_date"])
    t_end = parse_iso_date(t_it["end_date"])
    if rel == "AFTER":
        a_end = parse_iso_date(a_it["end_date"] or a_it["start_date"])
        if a_end is None or t_start is None or t_start < a_end:
            return False, f"tight_after_overlap_or_reverse(T_start={t_start}<A_end={a_end})", {}
        w_s, w_e = a_end.isoformat(), t_end.isoformat()
    else:  # BEFORE
        a_start = parse_iso_date(a_it["start_date"] or a_it["end_date"])
        if a_start is None or t_end is None or t_end > a_start:
            return False, f"tight_before_overlap_or_reverse(T_end={t_end}>A_start={a_start})", {}
        w_s, w_e = t_start.isoformat(), a_start.isoformat()

    tags = {a_it["tag"], t_it["tag"]}
    dt = next(iter(tags)) if len(tags) == 1 else "mixed"
    return True, None, {
        "tightened": True,
        "target_id": tid,
        "date_type": dt,
        "start": w_s,
        "end": w_e,
    }


def validate_p2_target(obj: dict, question: str, tl_items: Dict[str, dict]) -> Tuple[bool, Optional[str], dict]:
    """Strict validation for direct single-event localization (no STATE/ATTR/TOPIC_CLUE, 1..45d, both bounds)."""
    tid = obj.get("target_id")
    if tid is None:
        return True, None, {
            "source": "NONE",
            "relation": "NONE",
            "target_id": None,
            "date_type": "none",
            "target_etype": None,
            "temporal": False,
            "start": None,
            "end": None,
        }
    if tid not in tl_items:
        return False, f"unknown_target_id({tid})", {}
    it = tl_items[tid]
    if it["tag"] == "topic_clue":
        return False, f"topic_clue_target({tid})", {}
    if it["etype"] in ("STATE", "ATTRIBUTE", "UNKNOWN"):
        return False, f"disallowed_locate_etype({it['etype']})", {}
    if not it["has_both_bounds"] or it["span_days"] is None:
        return False, f"incomplete_bounds_locate({tid})", {}
    if not (1 <= it["span_days"] <= 45):
        return False, f"locate_span_exceeds_45d({it['span_days']}d)", {}
    if PURE_ASK_TIME_RE.search(question) and it["tag"] != "event":
        return False, f"pure_when_cited_mentioned({tid})", {}

    return True, None, {
        "source": "TIMELINE_LOCATE",
        "relation": "LOCATE",
        "target_id": tid,
        "date_type": it["tag"],
        "target_etype": it["etype"],
        "target_span_days": it["span_days"],
        "temporal": True,
        "start": it["start_date"],
        "end": it["end_date"],
    }


# ============================================================================
# Generic Validated LLM Call (1 retry on validation failure, full cost logging)
# ============================================================================

def call_validated_llm(api, sys_prompt: str, schema: dict, user_msg: str, validator_fn, tag: str):
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]
    total_ms = 0.0
    ptoks = 0
    ctoks = 0
    last_err = None
    last_raw = None
    first_err = None
    first_raw = None

    for attempt in range(2):
        for net_try in range(5):
            try:
                t0 = perf_counter()
                res = api.chat.completions.create(
                    model=MODEL,
                    temperature=0.0,
                    max_tokens=140,
                    response_format=schema,
                    messages=messages,
                )
                total_ms += 1000.0 * (perf_counter() - t0)
                break
            except Exception as e:
                if net_try == 4:
                    raise
                print(f"retry net {tag}: {type(e).__name__} {str(e)[:120]}", flush=True)
                sleep(2 ** min(net_try, 4))

        ch = res.choices[0]
        txt = ch.message.content
        if res.usage:
            ptoks += res.usage.prompt_tokens
            ctoks += res.usage.completion_tokens
        if res.model != MODEL or ch.finish_reason != "stop" or not txt:
            last_err = f"bad_api({res.model},{ch.finish_reason})"
            if attempt == 0:
                first_err = last_err
            continue
        try:
            raw_obj = json.loads(txt)
        except Exception as e:
            last_err = f"json_err({e})"
            if attempt == 0:
                first_err = last_err
            continue
        last_raw = raw_obj
        if attempt == 0:
            first_raw = raw_obj
        ok, err, norm = validator_fn(raw_obj)
        if ok:
            return {
                "valid": True,
                "attempts": attempt + 1,
                "validation_error": None,
                "first_error": first_err,
                "first_raw": first_raw if attempt > 0 else None,
                "raw": raw_obj,
                **norm,
                "llm_ms": round(total_ms, 2),
                "prompt_tokens": ptoks,
                "completion_tokens": ctoks,
            }
        last_err = err
        if attempt == 0:
            first_err = err
        messages = messages + [
            {"role": "assistant", "content": txt},
            {
                "role": "user",
                "content": (
                    f"Validation error: {err}. Fix strictly (verbatim cue from query, valid ISO dates, "
                    "start<=end, valid timeline IDs, no STATE/ATTRIBUTE/TOPIC_CLUE, <=45d, strict order)."
                ),
            },
        ]

    return {
        "valid": False,
        "attempts": 2,
        "validation_error": last_err,
        "first_error": first_err,
        "first_raw": first_raw,
        "raw": last_raw,
        "llm_ms": round(total_ms, 2),
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
    }


# ============================================================================
# Stage 1 (Step A + Step B) & Stage 2 Parsing Pipeline
# ============================================================================

def stage_parse(subset: str, arms: Sequence[str]):
    OUT.mkdir(exist_ok=True, parents=True)
    rule_rows, _, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    mem_sha = hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest()[:16]
    target_qids, strata = select_target_qids(rule_rows, refs, subset)
    print(f"[v2.1] Target subset={subset}: n={len(target_qids)}, strata={dict(Counter(strata.values()))}", flush=True)

    timelines = ensure_timelines_v21(target_qids, rule_map, groups, refs, mem_sha)

    with client(ENV) as api:
        # ---- Step A: Shared Pure Calendar Parser (P0) ----
        a_dir = OUT / "step_a_calendar"
        a_dir.mkdir(exist_ok=True, parents=True)
        a_psha, a_ssha = sha256_text(PROMPT_STEP_A), schema_hash(SCHEMA_STEP_A)

        def run_step_a(qid: str):
            row = rule_map[qid]
            ref_dt = refs[row["user"]].date()
            ref_wd = f"{ref_dt.isoformat()} ({ref_dt.strftime('%A')})"
            umsg = f"Reference Date: {ref_wd}\nQuery: {row['question']}"
            usha = sha256_text(umsg)
            cpath = a_dir / f"{qid.replace(':', '_')}.json"
            if cpath.exists():
                c = read(cpath)
                if (
                    c.get("memory_sha") == mem_sha
                    and c.get("prompt_sha") == a_psha
                    and c.get("schema_sha") == a_ssha
                    and c.get("user_msg_sha") == usha
                    and c.get("validator_version") == VALIDATOR_VERSION
                    and c.get("model") == MODEL
                ):
                    c["stratum"] = strata[qid]
                    return c

            res = call_validated_llm(
                api, PROMPT_STEP_A, SCHEMA_STEP_A, umsg,
                lambda o: validate_step_a(o, row["question"]), f"A_{qid}"
            )
            if not res["valid"]:
                res.update(cue=None, is_query=False, start=None, end=None)
            rec = {
                "id": qid,
                "user": row["user"],
                "kind": row["kind"],
                "split": row["split"],
                "stratum": strata[qid],
                "question": row["question"],
                "reference_date": ref_dt.isoformat(),
                "model": MODEL,
                "memory_sha": mem_sha,
                "prompt_sha": a_psha,
                "schema_sha": a_ssha,
                "user_msg_sha": usha,
                "validator_version": VALIDATOR_VERSION,
                **res,
            }
            save(cpath, rec)
            return rec

        t0 = perf_counter()
        with ThreadPoolExecutor(12) as pool:
            step_a_list = list(pool.map(run_step_a, target_qids))
        step_a = {r["id"]: r for r in step_a_list}
        a_hits = sum(r["is_query"] for r in step_a_list)
        a_ret = sum(r["attempts"] > 1 for r in step_a_list)
        a_inv = sum(not r["valid"] for r in step_a_list)
        print(
            f"  [Step A P0] n={len(step_a_list)} | QUERY={a_hits} ({100*a_hits/len(step_a_list):.1f}%) "
            f"| retry={a_ret}/{len(step_a_list)} | inv={a_inv} "
            f"| tok={mean(r['prompt_tokens'] for r in step_a_list):.0f}+{mean(r['completion_tokens'] for r in step_a_list):.0f} "
            f"| wall={perf_counter()-t0:.1f}s",
            flush=True,
        )

        # ---- Step B: Shared Role Router on Step-A Misses ONLY ----
        b_dir = OUT / "step_b_router"
        b_dir.mkdir(exist_ok=True, parents=True)
        b_psha, b_ssha = sha256_text(PROMPT_STEP_B), schema_hash(SCHEMA_STEP_B)
        b_qids = [q for q in target_qids if not step_a[q]["is_query"]]

        def run_step_b(qid: str):
            row = rule_map[qid]
            umsg = f"Query: {row['question']}"
            usha = sha256_text(umsg)
            cpath = b_dir / f"{qid.replace(':', '_')}.json"
            if cpath.exists():
                c = read(cpath)
                if (
                    c.get("memory_sha") == mem_sha
                    and c.get("prompt_sha") == b_psha
                    and c.get("schema_sha") == b_ssha
                    and c.get("user_msg_sha") == usha
                    and c.get("validator_version") == VALIDATOR_VERSION
                    and c.get("model") == MODEL
                ):
                    c["stratum"] = strata[qid]
                    return c

            res = call_validated_llm(
                api, PROMPT_STEP_B, SCHEMA_STEP_B, umsg,
                lambda o: validate_step_b(o, row["question"]), f"B_{qid}"
            )
            if not res["valid"]:
                res.update(route="NONE", cue=None)
            rec = {
                "id": qid,
                "user": row["user"],
                "stratum": strata[qid],
                "question": row["question"],
                "model": MODEL,
                "memory_sha": mem_sha,
                "prompt_sha": b_psha,
                "schema_sha": b_ssha,
                "user_msg_sha": usha,
                "validator_version": VALIDATOR_VERSION,
                **res,
            }
            save(cpath, rec)
            return rec

        t1 = perf_counter()
        with ThreadPoolExecutor(12) as pool:
            step_b_list = list(pool.map(run_step_b, b_qids))
        step_b = {r["id"]: r for r in step_b_list}
        print(
            f"  [Step B Rt] n={len(step_b_list)} | routes={dict(Counter(r['route'] for r in step_b_list))} "
            f"| retry={sum(r['attempts']>1 for r in step_b_list)}/{len(step_b_list)} "
            f"| inv={sum(not r['valid'] for r in step_b_list)} "
            f"| tok={mean(r['prompt_tokens'] for r in step_b_list):.0f}+{mean(r['completion_tokens'] for r in step_b_list):.0f} "
            f"| wall={perf_counter()-t1:.1f}s",
            flush=True,
        )

        # Save P0 (stops right after Step A!)
        p0_rows = []
        for qid in target_qids:
            sa = step_a[qid]
            sb = step_b.get(qid)
            p0_rows.append(
                {
                    "id": qid,
                    "arm": "p0",
                    "user": sa["user"],
                    "kind": sa["kind"],
                    "split": sa["split"],
                    "stratum": strata[qid],
                    "question": sa["question"],
                    "reference_date": sa["reference_date"],
                    "route": "QUERY" if sa["is_query"] else sb["route"],
                    "cue": sa["cue"] if sa["is_query"] else sb["cue"],
                    "source": "QUERY" if sa["is_query"] else "NONE",
                    "relation": "QUERY" if sa["is_query"] else "NONE",
                    "anchor_id": None,
                    "anchor2_id": None,
                    "target_id": None,
                    "date_type": "none",
                    "temporal": sa["is_query"],
                    "start": sa["start"],
                    "end": sa["end"],
                    "valid": sa["valid"],
                    "degraded_from_tight": False,
                    "stage2_called": False,
                    "prompt_tokens": sa["prompt_tokens"],
                    "completion_tokens": sa["completion_tokens"],
                    "llm_ms": sa["llm_ms"],
                    "timeline_ms": 0.0,
                }
            )
        m1.write_atomic(OUT / f"parses_p0_{subset}.jsonl", map(m1.json_line, p0_rows))

        # ---- Stage 2A: P1-ANCHOR for Block & Flat (reused as anchor backbone for P2!) ----
        p1_psha, p1_ssha = sha256_text(PROMPT_STAGE2_P1_ANCHOR), schema_hash(SCHEMA_STAGE2_P1_ANCHOR)
        t_psha, t_ssha = sha256_text(PROMPT_STAGE2_P2_TIGHTEN), schema_hash(SCHEMA_STAGE2_P2_TIGHTEN)
        loc_psha, loc_ssha = sha256_text(PROMPT_STAGE2_P2_TARGET), schema_hash(SCHEMA_STAGE2_P2_TARGET)

        for tl_kind in ("block", "flat"):
            p1_arm, p2_arm = f"p1_{tl_kind}", f"p2_{tl_kind}"
            if p1_arm not in arms and p2_arm not in arms:
                continue

            # 1) Run P1-ANCHOR on Step-B ANCHOR questions
            p1_dir = OUT / "stage2" / f"anchor_{tl_kind}"
            p1_dir.mkdir(exist_ok=True, parents=True)
            anc_qids = [q for q in b_qids if step_b[q]["route"] == "ANCHOR"]

            def run_p1_anchor(qid: str):
                tl = timelines[qid]
                sb = step_b[qid]
                bundle = tl[tl_kind]
                umsg = (
                    f"Reference Date: {tl['reference_date_wd']}\n\n"
                    f"Event Timeline:\n{bundle['text']}\n\n"
                    f"Query: {tl['question']}\n"
                    f"Anchor Cue: {sb['cue']}\n"
                    "Output:"
                )
                usha = sha256_text(umsg)
                cpath = p1_dir / f"{qid.replace(':', '_')}.json"
                if cpath.exists():
                    c = read(cpath)
                    if (
                        c.get("memory_sha") == mem_sha
                        and c.get("prompt_sha") == p1_psha
                        and c.get("schema_sha") == p1_ssha
                        and c.get("user_msg_sha") == usha
                        and c.get("validator_version") == VALIDATOR_VERSION
                        and c.get("model") == MODEL
                    ):
                        return c
                res = call_validated_llm(
                    api, PROMPT_STAGE2_P1_ANCHOR, SCHEMA_STAGE2_P1_ANCHOR, umsg,
                    lambda o: validate_p1_anchor(o, bundle["items"]), f"p1_{tl_kind}_{qid}"
                )
                if not res["valid"]:
                    res.update(
                        source="NONE", relation="NONE", anchor_id=None, anchor2_id=None,
                        target_id=None, date_type="none", temporal=False, start=None, end=None,
                    )
                rec = {
                    "id": qid,
                    "model": MODEL,
                    "memory_sha": mem_sha,
                    "prompt_sha": p1_psha,
                    "schema_sha": p1_ssha,
                    "user_msg_sha": usha,
                    "validator_version": VALIDATOR_VERSION,
                    "timeline_ms": bundle["ms"],
                    **res,
                }
                save(cpath, rec)
                return rec

            t_p1 = perf_counter()
            with ThreadPoolExecutor(12) as pool:
                p1_anc_map = {r["id"]: r for r in pool.map(run_p1_anchor, anc_qids)}

            # Materialize P1 arm
            p1_rows = []
            for qid in target_qids:
                sa = step_a[qid]
                if sa["is_query"]:
                    p1_rows.append({**p0_rows[target_qids.index(qid)], "arm": p1_arm})
                    continue
                sb = step_b[qid]
                if sb["route"] != "ANCHOR":
                    p1_rows.append(
                        {
                            "id": qid, "arm": p1_arm, "user": sa["user"], "kind": sa["kind"],
                            "split": sa["split"], "stratum": strata[qid], "question": sa["question"],
                            "reference_date": sa["reference_date"], "route": sb["route"], "cue": sb["cue"],
                            "source": "NONE", "relation": "NONE", "anchor_id": None, "anchor2_id": None,
                            "target_id": None, "date_type": "none", "temporal": False, "start": None, "end": None,
                            "valid": sa["valid"] and sb["valid"], "degraded_from_tight": False, "stage2_called": False,
                            "prompt_tokens": sa["prompt_tokens"] + sb["prompt_tokens"],
                            "completion_tokens": sa["completion_tokens"] + sb["completion_tokens"],
                            "llm_ms": round(sa["llm_ms"] + sb["llm_ms"], 2), "timeline_ms": 0.0,
                        }
                    )
                    continue
                r1 = p1_anc_map[qid]
                p1_rows.append(
                    {
                        "id": qid, "arm": p1_arm, "user": sa["user"], "kind": sa["kind"],
                        "split": sa["split"], "stratum": strata[qid], "question": sa["question"],
                        "reference_date": sa["reference_date"], "route": "ANCHOR", "cue": sb["cue"],
                        "source": r1["source"], "relation": r1["relation"],
                        "anchor_id": r1["anchor_id"], "anchor2_id": r1["anchor2_id"], "target_id": None,
                        "date_type": r1["date_type"], "temporal": r1["temporal"],
                        "start": r1["start"], "end": r1["end"],
                        "valid": r1["valid"], "attempts_s2": r1["attempts"],
                        "validation_error": r1.get("validation_error"),
                        "degraded_from_tight": False, "stage2_called": True,
                        "prompt_tokens": sa["prompt_tokens"] + sb["prompt_tokens"] + r1["prompt_tokens"],
                        "completion_tokens": sa["completion_tokens"] + sb["completion_tokens"] + r1["completion_tokens"],
                        "llm_ms": round(sa["llm_ms"] + sb["llm_ms"] + r1["llm_ms"], 2),
                        "timeline_ms": r1["timeline_ms"],
                    }
                )
            m1.write_atomic(OUT / f"parses_{p1_arm}_{subset}.jsonl", map(m1.json_line, p1_rows))
            p1_ret = sum(r["attempts"] > 1 for r in p1_anc_map.values())
            p1_inv = sum(not r["valid"] for r in p1_anc_map.values())
            print(
                f"  [{p1_arm:<8}] anc_called={len(anc_qids):3d} | trig={sum(r['temporal'] for r in p1_rows):3d} "
                f"| s2_retry={p1_ret}/{len(anc_qids)} | s2_inv={p1_inv} "
                f"| src={dict(Counter(r['source'] for r in p1_rows if r['temporal']))} | wall={perf_counter()-t_p1:.1f}s",
                flush=True,
            )

            if p2_arm not in arms:
                continue

            # 2) Run P2-TIGHTEN ONLY on verified P1 AFTER/BEFORE anchors (strict tightening isolation!)
            tight_dir = OUT / "stage2" / f"tighten_{tl_kind}"
            tight_dir.mkdir(exist_ok=True, parents=True)
            tight_qids = [q for q in anc_qids if p1_anc_map[q]["temporal"] and p1_anc_map[q]["relation"] in ("AFTER", "BEFORE")]

            def run_p2_tighten(qid: str):
                tl = timelines[qid]
                r1 = p1_anc_map[qid]
                bundle = tl[tl_kind]
                umsg = (
                    f"Reference Date: {tl['reference_date_wd']}\n\n"
                    f"Event Timeline:\n{bundle['text']}\n\n"
                    f"Query: {tl['question']}\n"
                    f"Anchor ID: {r1['anchor_id']} | Relation: {r1['relation']}\n"
                    "Output:"
                )
                usha = sha256_text(umsg)
                cpath = tight_dir / f"{qid.replace(':', '_')}.json"
                if cpath.exists():
                    c = read(cpath)
                    if (
                        c.get("memory_sha") == mem_sha
                        and c.get("prompt_sha") == t_psha
                        and c.get("schema_sha") == t_ssha
                        and c.get("user_msg_sha") == usha
                        and c.get("validator_version") == VALIDATOR_VERSION
                        and c.get("model") == MODEL
                    ):
                        return c
                res = call_validated_llm(
                    api, PROMPT_STAGE2_P2_TIGHTEN, SCHEMA_STAGE2_P2_TIGHTEN, umsg,
                    lambda o: validate_p2_tighten(o, r1, bundle["items"]), f"p2t_{tl_kind}_{qid}"
                )
                rec = {
                    "id": qid, "model": MODEL, "memory_sha": mem_sha,
                    "prompt_sha": t_psha, "schema_sha": t_ssha, "user_msg_sha": usha,
                    "validator_version": VALIDATOR_VERSION, **res,
                }
                save(cpath, rec)
                return rec

            # 3) Run P2-TARGET ONLY on Step-B TARGET questions
            loc_dir = OUT / "stage2" / f"target_{tl_kind}"
            loc_dir.mkdir(exist_ok=True, parents=True)
            tgt_qids = [q for q in b_qids if step_b[q]["route"] == "TARGET"]

            def run_p2_target(qid: str):
                tl = timelines[qid]
                bundle = tl[tl_kind]
                umsg = (
                    f"Reference Date: {tl['reference_date_wd']}\n\n"
                    f"Event Timeline:\n{bundle['text']}\n\n"
                    f"Query: {tl['question']}\n"
                    "Output:"
                )
                usha = sha256_text(umsg)
                cpath = loc_dir / f"{qid.replace(':', '_')}.json"
                if cpath.exists():
                    c = read(cpath)
                    if (
                        c.get("memory_sha") == mem_sha
                        and c.get("prompt_sha") == loc_psha
                        and c.get("schema_sha") == loc_ssha
                        and c.get("user_msg_sha") == usha
                        and c.get("validator_version") == VALIDATOR_VERSION
                        and c.get("model") == MODEL
                    ):
                        return c
                res = call_validated_llm(
                    api, PROMPT_STAGE2_P2_TARGET, SCHEMA_STAGE2_P2_TARGET, umsg,
                    lambda o: validate_p2_target(o, tl["question"], bundle["items"]), f"p2l_{tl_kind}_{qid}"
                )
                if not res["valid"]:
                    res.update(
                        source="NONE", relation="NONE", target_id=None, date_type="none",
                        target_etype=None, temporal=False, start=None, end=None,
                    )
                rec = {
                    "id": qid, "model": MODEL, "memory_sha": mem_sha,
                    "prompt_sha": loc_psha, "schema_sha": loc_ssha, "user_msg_sha": usha,
                    "validator_version": VALIDATOR_VERSION, "timeline_ms": bundle["ms"], **res,
                }
                save(cpath, rec)
                return rec

            t_p2 = perf_counter()
            with ThreadPoolExecutor(12) as pool:
                tight_map = {r["id"]: r for r in pool.map(run_p2_tighten, tight_qids)}
                loc_map = {r["id"]: r for r in pool.map(run_p2_target, tgt_qids)}

            p1_by_id = {r["id"]: r for r in p1_rows}
            p2_rows = []
            for qid in target_qids:
                r1_row = dict(p1_by_id[qid])
                r1_row["arm"] = p2_arm
                if r1_row["route"] == "QUERY" or r1_row["route"] == "NONE":
                    p2_rows.append(r1_row)
                    continue
                if r1_row["route"] == "ANCHOR":
                    if qid in tight_map:
                        rt = tight_map[qid]
                        r1_row["attempts_s2"] += rt["attempts"]
                        r1_row["tighten_called"] = True
                        r1_row["prompt_tokens"] += rt["prompt_tokens"]
                        r1_row["completion_tokens"] += rt["completion_tokens"]
                        r1_row["llm_ms"] = round(r1_row["llm_ms"] + rt["llm_ms"], 2)
                        if rt["valid"] and rt.get("tightened"):
                            r1_row.update(
                                source="TIMELINE_ANCHOR_TIGHT",
                                target_id=rt["target_id"],
                                date_type=rt["date_type"],
                                start=rt["start"],
                                end=rt["end"],
                            )
                        elif not rt["valid"]:
                            # Safe degradation: KEEP P1's valid open anchor, record degrade reason!
                            r1_row["degraded_from_tight"] = True
                            r1_row["degrade_reason"] = rt.get("validation_error")
                    p2_rows.append(r1_row)
                    continue
                # route == "TARGET"
                sa = step_a[qid]
                sb = step_b[qid]
                rl = loc_map[qid]
                p2_rows.append(
                    {
                        "id": qid, "arm": p2_arm, "user": sa["user"], "kind": sa["kind"],
                        "split": sa["split"], "stratum": strata[qid], "question": sa["question"],
                        "reference_date": sa["reference_date"], "route": "TARGET", "cue": None,
                        "source": rl["source"], "relation": rl["relation"],
                        "anchor_id": None, "anchor2_id": None, "target_id": rl["target_id"],
                        "date_type": rl["date_type"], "target_etype": rl.get("target_etype"),
                        "target_span_days": rl.get("target_span_days"),
                        "temporal": rl["temporal"], "start": rl["start"], "end": rl["end"],
                        "valid": rl["valid"], "attempts_s2": rl["attempts"],
                        "validation_error": rl.get("validation_error"),
                        "degraded_from_tight": False, "stage2_called": True,
                        "prompt_tokens": sa["prompt_tokens"] + sb["prompt_tokens"] + rl["prompt_tokens"],
                        "completion_tokens": sa["completion_tokens"] + sb["completion_tokens"] + rl["completion_tokens"],
                        "llm_ms": round(sa["llm_ms"] + sb["llm_ms"] + rl["llm_ms"], 2),
                        "timeline_ms": rl["timeline_ms"],
                    }
                )

            m1.write_atomic(OUT / f"parses_{p2_arm}_{subset}.jsonl", map(m1.json_line, p2_rows))
            print(f"  [{p2_arm}] stage2_questions={sum(r['stage2_called'] for r in p2_rows)} "
                  f"stage2_tasks={len(anc_qids)+len(tight_qids)+len(tgt_qids)} "
                  f"stage2_attempts={sum(r.get('attempts_s2', 0) for r in p2_rows)}")
            t_deg = sum(r["degraded_from_tight"] for r in p2_rows)
            l_ret = sum(r["attempts"] > 1 for r in loc_map.values())
            l_inv = sum(not r["valid"] for r in loc_map.values())
            t_ret = sum(r["attempts"] > 1 for r in tight_map.values())
            print(
                f"  [{p2_arm:<8}] tight_called={len(tight_qids):2d} (ret={t_ret},deg={t_deg}) "
                f"| tgt_called={len(tgt_qids):3d} (ret={l_ret}/{len(tgt_qids)},inv={l_inv}) "
                f"| trig={sum(r['temporal'] for r in p2_rows):3d} "
                f"| src={dict(Counter(r['source'] for r in p2_rows if r['temporal']))} "
                f"| dt={dict(Counter(r['date_type'] for r in p2_rows if r['temporal']))} | wall={perf_counter()-t_p2:.1f}s",
                flush=True,
            )


# ============================================================================
# Stage 2: Fingerprint-Verified CE Cache & Offline Evaluation
# ============================================================================

def load_ce_v21(target_qids, arm_parses, rule_rows, off_rows, groups, mem_sha, *, read_only=False):
    rule_map = {r["id"]: r for r in rule_rows}
    users_sorted = sorted(groups, key=int)
    blocks_by_user = {u: sorted(groups[u], key=lambda b: b[0]["block_id"]) for u in users_sorted}
    intervals_by_user = {u: [extract_block_intervals(b[1]) for b in blocks_by_user[u]] for u in users_sorted}

    ce_dir = OUT / "ce_scores_by_block"
    ce_dir.mkdir(exist_ok=True, parents=True)
    rank_dir = OUT / "base_rankings"
    rank_dir.mkdir(exist_ok=True, parents=True)
    idx_dir = OUT / "d_index"
    idx_dir.mkdir(exist_ok=True, parents=True)
    ce_cache_ver = "v2.1_clean_ce"

    ranker = encoder = None
    dialogues = {}

    def get_dialogue(u: str):
        nonlocal ranker, encoder
        if u not in dialogues:
            if ranker is None:
                ranker = htm.offline.LocalReranker(BASE / RERANKER_ID, "cpu", 16)
                encoder = htm.DenseEncoder(BASE / ENCODER_ID, "cpu")
            dialogues[u] = htm.Dialogue(blocks_by_user[u], ranker, "d", idx_dir / f"{u}.sqlite", encoder)
        return dialogues[u]

    by_user_q: Dict[str, List[str]] = {}
    for q in target_qids:
        by_user_q.setdefault(rule_map[q]["user"], []).append(q)

    base_ranks: Dict[str, dict] = {}
    for u in sorted(by_user_q, key=int):
        bs = blocks_by_user[u]
        full = set(range(len(bs)))
        for qid in by_user_q[u]:
            r = rule_map[qid]
            rfp = sha256_text(f"{mem_sha}|{ENCODER_ID}|{qid}|{r['question']}|{len(bs)}")
            rpath = rank_dir / f"{qid.replace(':', '_')}.json"
            if rpath.exists():
                c = read(rpath)
                if c.get("fingerprint") == rfp:
                    base_ranks[qid] = c
                    continue
            if read_only:
                raise ValueError(f"Missing or stale base ranking for {qid}")
            dlg = get_dialogue(u)
            lex = dlg.bm25.rank(r["question"], full)
            ev_s = dlg.events.vectors @ encoder.encode([r["question"]])[0]
            den = dlg.events.dense_blocks(ev_s, full, ())
            pref = lex[:20]
            den_after = [i for i in den if i not in set(pref)]
            cand_off = htm.unique_prefix(40, pref, den_after, lex, sorted(full))
            rec = {"id": qid, "user": u, "fingerprint": rfp, "lexical_full": lex, "dense_all": den, "cand_off": cand_off}
            save(rpath, rec)
            base_ranks[qid] = rec

    needed: Dict[str, set] = {q: set() for q in target_qids}
    for qid in target_qids:
        u = rule_map[qid]["user"]
        u_ivs = intervals_by_user[u]
        br = base_ranks[qid]
        lex, den = br["lexical_full"], br["dense_all"]
        full_set = set(range(len(u_ivs)))

        any_act = False
        for pmap in arm_parses.values():
            p = pmap.get(qid)
            if not p or not p["temporal"]:
                continue
            any_act = True
            ws, we = parse_iso_date(p["start"]), parse_iso_date(p["end"])
            exact_p, near14_p = set(), set()
            for i, iv in enumerate(u_ivs):
                _, mg = single_window_temporal_score(iv, ws, we, tau=14.0, granularity="event")
                if mg is not None:
                    if mg == 0:
                        exact_p.add(i)
                    if mg <= 14:
                        near14_p.add(i)
            if near14_p:
                lp = [i for i in lex if i in near14_p]
                dp = [i for i in den if i in near14_p]
                needed[qid].update(htm.unique_prefix(10, lp[:10], dp, lp, sorted(near14_p)))
            hp = exact_p if exact_p else full_set
            lh = [i for i in lex if i in hp]
            dh = [i for i in den if i in hp and i not in set(lh[:20])]
            needed[qid].update(htm.unique_prefix(min(40, len(hp)), lh[:20], dh, lh, sorted(hp)))
        if any_act:
            needed[qid].update(br["cand_off"])

    ce_scores: Dict[str, Dict[int, float]] = {}
    new_pairs = 0
    for u in sorted(by_user_q, key=int):
        bs = blocks_by_user[u]
        ids = [b[0]["block_id"] for b in bs]
        for qid in by_user_q[u]:
            if not needed[qid]:
                continue
            r = rule_map[qid]
            cfp = sha256_text(f"{ce_cache_ver}|{mem_sha}|{RERANKER_ID}|{qid}|{r['question']}|{len(bs)}")
            fname = f"{qid.replace(':', '_')}.json"
            cpath = ce_dir / fname
            known: Dict[int, float] = {}
            if cpath.exists():
                c = read(cpath)
                if c.get("fingerprint") == cfp:
                    known = {int(k): float(v) for k, v in c["scores"].items()}
            miss = sorted(needed[qid] - known.keys())
            if miss:
                if read_only:
                    raise ValueError(f"Missing or stale CE scores for {qid}")
                dlg = get_dialogue(u)
                known.update(ranker.score(r["question"], miss, dlg.windows))
                new_pairs += len(miss)
            # Zero-drift assertion (checks both context_ids and full packed context text!)
            cand_off = base_ranks[qid]["cand_off"]
            ord_off = sorted(cand_off, key=known.__getitem__, reverse=True)
            sel_off, ctx_off, _ = replay.pack_context(ord_off, bs, htm.offline.BUDGET)
            if [ids[i] for i in sel_off] != off_rows[qid]["context_ids"] or ctx_off != off_rows[qid]["context"]:
                raise ValueError(f"Zero-drift check FAILED on {qid}!")
            if miss:
                save(cpath, {"id": qid, "user": u, "fingerprint": cfp, "scores": {str(k): float(v) for k, v in sorted(known.items())}})
            ce_scores[qid] = known

    print(f"CE cache ready: {len(ce_scores)} active Qs, {new_pairs} new pairs scored, 100% full-context zero-drift verified.", flush=True)
    return blocks_by_user, intervals_by_user, base_ranks, ce_scores


def eval_variant(
    name: str,
    target_qids: Sequence[str],
    pmap: Dict[str, dict],
    rule_map: dict,
    off_rows: dict,
    soft_rule_ret: dict,
    blocks_by_user: dict,
    intervals_by_user: dict,
    base_ranks: dict,
    ce_scores: dict,
    mode: str = "s3",
    tau: float = 14.0,
    lam_map: Optional[Dict[str, float]] = None,
    allow_sources: Optional[set] = None,
    locate_event_only: bool = True,
) -> dict:
    if lam_map is None:
        lam_map = {
            "QUERY": 6.0,
            "TIMELINE_ANCHOR_OPEN": 6.0,
            "TIMELINE_ANCHOR_DURING": 6.0,
            "TIMELINE_ANCHOR_BETWEEN": 6.0,
            "TIMELINE_ANCHOR_TIGHT": 6.0,
            "TIMELINE_LOCATE": 6.0,
        }

    per_q = {}
    empty_hard = 0
    active_cnt = 0

    for qid in target_qids:
        off_r = off_rows[qid]
        p = pmap[qid]
        src = p["source"]
        use_p = bool(p["temporal"])
        if use_p and allow_sources is not None and src not in allow_sources:
            use_p = False
        if use_p and locate_event_only and src == "TIMELINE_LOCATE" and p["date_type"] != "event":
            use_p = False

        if not use_p:
            per_q[qid] = {
                "id": qid, "user": off_r["user"], "kind": off_r["kind"], "split": off_r["split"],
                "active": False, "source": "NONE",
                "final_complete": off_r["final_complete"], "final_recall": off_r["final_recall"],
                "context_ids": off_r["context_ids"],
                **{k: off_r[k] for k in ("candidate_ids", "candidate_complete", "candidate_recall",
                                          "pool_ids", "pool_complete", "prefix_ids", "prefix_recall",
                                          "dense_ids", "unmatched_padding", "fallback")},
            }
            continue

        active_cnt += 1
        u = off_r["user"]
        bs = blocks_by_user[u]
        ids = [b[0]["block_id"] for b in bs]
        u_ivs = intervals_by_user[u]
        br = base_ranks[qid]
        ce = ce_scores[qid]
        ws, we = parse_iso_date(p["start"]), parse_iso_date(p["end"])

        exact_p, near14_p = set(), set()
        for i, iv in enumerate(u_ivs):
            _, mg = single_window_temporal_score(iv, ws, we, tau=14.0, granularity="event")
            if mg is not None:
                if mg == 0:
                    exact_p.add(i)
                if mg <= 14:
                    near14_p.add(i)

        hp = set(range(len(bs)))
        lh, dh = br["lexical_full"], br["dense_all"]
        if mode == "hard":
            if not exact_p:
                empty_hard += 1
            hp = exact_p if exact_p else set(range(len(bs)))
            lh = [i for i in br["lexical_full"] if i in hp]
            dh = [i for i in br["dense_all"] if i in hp and i not in set(lh[:20])]
            cands = htm.unique_prefix(min(40, len(hp)), lh[:20], dh, lh, sorted(hp))
            ordered = sorted(cands, key=lambda i: (-ce[i], i))
        elif mode == "s2":
            cands = list(br["cand_off"])
            lam = lam_map.get(src, 6.0)
            t_s = {i: single_window_temporal_score(u_ivs[i], ws, we, tau=tau, granularity="event")[0] for i in cands}
            ordered = sorted(cands, key=lambda i: (-(ce[i] + lam * t_s[i]), -ce[i], i))
        else:
            t_cands = []
            if near14_p:
                lp = [i for i in br["lexical_full"] if i in near14_p]
                dp = [i for i in br["dense_all"] if i in near14_p]
                t_cands = htm.unique_prefix(10, lp[:10], dp, lp, sorted(near14_p))
            cands = htm.unique_prefix(40, br["cand_off"][:30], t_cands[:10], br["cand_off"])
            lam = lam_map.get(src, 6.0)
            t_s = {i: single_window_temporal_score(u_ivs[i], ws, we, tau=tau, granularity="event")[0] for i in cands}
            ordered = sorted(cands, key=lambda i: (-(ce[i] + lam * t_s[i]), -ce[i], i))

        sel, _, _ = replay.pack_context(ordered, bs, htm.offline.BUDGET)
        gold = rule_map[qid]["gold_sources"]
        fc, fr = replay.coverage("locomo", gold, sel, bs)
        cc, cr = replay.coverage("locomo", gold, cands, bs)
        assert set(sel) <= set(cands) <= hp
        prefix = lh[:20]
        dense = [i for i in dh if i not in prefix]
        per_q[qid] = {
            "id": qid, "user": u, "kind": off_r["kind"], "split": off_r["split"],
            "active": True, "source": src,
            "final_complete": fc, "final_recall": fr,
            "context_ids": [ids[i] for i in sel],
            "candidate_ids": [ids[i] for i in cands],
            "candidate_complete": cc, "candidate_recall": cr,
            "pool_ids": [ids[i] for i in sorted(hp)],
            "pool_complete": replay.coverage("locomo", gold, hp, bs)[0],
            "fallback": mode == "hard" and not exact_p,
            "prefix_ids": [ids[i] for i in prefix],
            "prefix_recall": replay.coverage("locomo", gold, prefix, bs)[1],
            "dense_ids": [ids[i] for i in dense[:40]],
            "unmatched_padding": len(set(cands) - set(lh) - set(dense)),
        }

    def sum_q(qlist):
        lab = [per_q[q] for q in qlist if per_q[q]["final_complete"] is not None]
        fc = sum(bool(x["final_complete"]) for x in lab)
        rec = 100.0 * mean(x["final_recall"] for x in lab) if lab else 0.0
        vs_off = Counter((bool(off_rows[x["id"]]["final_complete"]), bool(x["final_complete"])) for x in lab)
        vs_rs = Counter((bool(soft_rule_ret[x["id"]]["final_complete"]), bool(x["final_complete"])) for x in lab)
        return {
            "n": len(qlist), "labeled": len(lab), "fc": fc,
            "fc_pct": 100.0 * fc / len(lab) if lab else 0.0, "recall_pct": rec,
            "vs_off": f"+{vs_off[False,True]}/-{vs_off[True,False]} ({vs_off[False,True]-vs_off[True,False]:+d})",
            "vs_rs": f"+{vs_rs[False,True]}/-{vs_rs[True,False]} ({vs_rs[False,True]-vs_rs[True,False]:+d})",
        }

    dev_ids = [q for q in target_qids if off_rows[q]["split"] == "development"]
    hold_ids = [q for q in target_qids if off_rows[q]["split"] == "holdout"]
    temp_ids = [q for q in target_qids if off_rows[q]["kind"] == "temporal"]

    return {
        "name": name, "mode": mode, "active": active_cnt, "empty_hard": empty_hard,
        "all": sum_q(target_qids), "dev": sum_q(dev_ids), "holdout": sum_q(hold_ids), "temporal": sum_q(temp_ids),
        "per_q": per_q,
    }


def stage_offline(subset: str, arms: Sequence[str]):
    # parse always creates the shared P0 records, including for a single arm.
    arms = list(dict.fromkeys(["p0", *arms]))
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    mem_sha = hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest()[:16]
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    llm_lite_ret = {r["id"]: r for r in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")}
    target_qids, strata = select_target_qids(rule_rows, refs, subset)

    arm_parses = {a: {r["id"]: r for r in m1.read_rows(OUT / f"parses_{a}_{subset}.jsonl")} for a in arms}
    for a in arms:
        assert set(arm_parses[a].keys()) == set(target_qids), f"Batch mismatch on {a}"

    # 1. Hard assertions on QUERY invariance & P1 pure-When isolation
    p0_q = [q for q in target_qids if arm_parses["p0"][q]["source"] == "QUERY"]
    for a in arms:
        if a == "p0":
            continue
        for q in p0_q:
            r0, ra = arm_parses["p0"][q], arm_parses[a][q]
            assert (
                ra["source"] == "QUERY"
                and ra["start"] == r0["start"]
                and ra["end"] == r0["end"]
                and ra["anchor_id"] is None
                and ra["target_id"] is None
                and not ra["stage2_called"]
            ), f"QUERY invariance violated on {a} {q}"
    when_qs = [q for q in target_qids if strata[q] == "when_other"]
    for a in ("p1_block", "p1_flat"):
        if a in arm_parses:
            w_trig = [q for q in when_qs if arm_parses[a][q]["temporal"]]
            print(f"P1 When-other isolation [{a}]: triggered={len(w_trig)}/{len(when_qs)} -> {[(q, arm_parses[a][q]['route'], arm_parses[a][q]['cue']) for q in w_trig]}")

    # 2. Step A & B route breakdown + missed explicit_rel audit
    print("\n=== 1. Step A+B Route Breakdown by Stratum (v2.1) ===")
    for st in ("regression", "explicit_rel", "anchor_complex", "when_other", "non_temporal"):
        sq = [q for q in target_qids if strata[q] == st]
        if sq:
            print(f"  {st:<15} (n={len(sq):3d}): {dict(Counter(arm_parses['p0'][q]['route'] for q in sq))}")

    missed_exp = [q for q in target_qids if strata[q] == "explicit_rel" and arm_parses["p0"][q]["route"] != "QUERY"]
    print(f"\n=== 2. FastParser explicit_rel not captured by Step A (coverage only, no gold windows) "
          f"({len(missed_exp)}/{sum(strata[q]=='explicit_rel' for q in target_qids)}) ===")
    for q in missed_exp:
        p = arm_parses["p0"][q]
        print(f"  [{q}] route={p['route']:<6} cue={p['cue']!r} | {rule_map[q]['question']}")

    # 3. Regression 11 QIDs + extra GPT-flagged calendar cases
    audit_qids = REGRESSION_QIDS + [q for q in ("4:45", "4:46", "8:119", "9:75") if q in arm_parses["p0"]]
    print("\n=== 3. Regression & Calendar Audit QIDs (v2.1) ===")
    for q in audit_qids:
        p0 = arm_parses["p0"][q]
        p1b = arm_parses.get("p1_block", {}).get(q, {})
        p2b = arm_parses.get("p2_block", {}).get(q, {})
        print(
            f"  [{q:<5}] (ref={p0['reference_date']}) route={p0['route']:<6} cue={p0['cue']!r} "
            f"| p0=[{p0['start']},{p0['end']}] "
            f"| p1b={p1b.get('source')}[{p1b.get('start')},{p1b.get('end')}] "
            f"| p2b={p2b.get('source')}[{p2b.get('start')},{p2b.get('end')}] | {rule_map[q]['question']}"
        )

    # 4. Build CE & run unified offline evaluation
    blocks_by_user, intervals_by_user, base_ranks, ce_scores = load_ce_v21(
        target_qids, arm_parses, rule_rows, off_rows, groups, mem_sha
    )

    def show_base(label, rmap):
        lab = [rmap[q] for q in target_qids if rmap[q]["final_complete"] is not None]
        fc = sum(bool(x["final_complete"]) for x in lab)
        rec = 100.0 * mean(x["final_recall"] for x in lab)
        tl = [x for x in lab if x["kind"] == "temporal"]
        tfc = sum(bool(x["final_complete"]) for x in tl)
        print(f"  {label:<34} | act=  —  | FC={fc:4d}/{len(lab)} ({100*fc/len(lab):5.2f}%) | Rec={rec:5.2f}% | Temp={tfc:3d}/{len(tl)}")

    print(f"\n=== 4. Offline Retrieval Comparison on {subset} (n={len(target_qids)}, unified λ=6.0, τ=14d) ===")
    show_base("Baseline: D-No-Time", off_rows)
    show_base("Baseline: D-Rule-Soft-S3", soft_rule_ret)
    show_base("Baseline: LLM-LITE-Soft-S3", llm_lite_ret)

    summary_rows = []
    per_arm_s3 = {}
    for a in arms:
        for m in ("s3", "s2", "hard"):
            res = eval_variant(
                f"{a} [{m}]", target_qids, arm_parses[a], rule_map, off_rows, soft_rule_ret,
                blocks_by_user, intervals_by_user, base_ranks, ce_scores, mode=m, locate_event_only=True
            )
            if m == "s3":
                per_arm_s3[a] = res["per_q"]
            summary_rows.append({k: v for k, v in res.items() if k != "per_q"})
            al, dv, ho, tm = res["all"], res["dev"], res["holdout"], res["temporal"]
            extra = f"empty={res['empty_hard']}" if m == "hard" else f"dev={dv['fc']}/{dv['labeled']},ho={ho['fc']}/{ho['labeled']}"
            print(
                f"  {res['name']:<34} | act={res['active']:4d} | FC={al['fc']:4d}/{al['labeled']} ({al['fc_pct']:5.2f}%) "
                f"| Rec={al['recall_pct']:5.2f}% | Temp={tm['fc']:3d}/{tm['labeled']} "
                f"| vsOff={al['vs_off']:<12} | vsRS={al['vs_rs']:<12} | {extra}"
            )

        if a.startswith("p2_"):
            for tag, allow, ev_only in [
                (f"{a}_P2a(tightOnly) [s3]", {"QUERY", "TIMELINE_ANCHOR_OPEN", "TIMELINE_ANCHOR_DURING", "TIMELINE_ANCHOR_BETWEEN", "TIMELINE_ANCHOR_TIGHT"}, True),
                (f"{a}_withMentionedLoc [s3]", None, False),
            ]:
                res = eval_variant(
                    tag, target_qids, arm_parses[a], rule_map, off_rows, soft_rule_ret,
                    blocks_by_user, intervals_by_user, base_ranks, ce_scores,
                    mode="s3", allow_sources=allow, locate_event_only=ev_only,
                )
                summary_rows.append({k: v for k, v in res.items() if k != "per_q"})
                al, dv, ho, tm = res["all"], res["dev"], res["holdout"], res["temporal"]
                print(
                    f"  {res['name']:<34} | act={res['active']:4d} | FC={al['fc']:4d}/{al['labeled']} ({al['fc_pct']:5.2f}%) "
                    f"| Rec={al['recall_pct']:5.2f}% | Temp={tm['fc']:3d}/{tm['labeled']} "
                    f"| vsOff={al['vs_off']:<12} | vsRS={al['vs_rs']:<12} | dev={dv['fc']}/{dv['labeled']},ho={ho['fc']}/{ho['labeled']}"
                )

    # 5. Marginal FC Gains/Losses vs P0 (strictly over labeled questions only!)
    print("\n=== 5. Marginal FC Gains/Losses vs P0 [s3] (labeled Qs only) ===")
    p0_pq = per_arm_s3["p0"]
    flips_out = {}
    for a in arms:
        if a == "p0":
            continue
        pq = per_arm_s3[a]
        gs = [q for q in target_qids if p0_pq[q]["final_complete"] is not None and not p0_pq[q]["final_complete"] and pq[q]["final_complete"]]
        ls = [q for q in target_qids if p0_pq[q]["final_complete"] is not None and p0_pq[q]["final_complete"] and not pq[q]["final_complete"]]
        flips_out[a] = {"gains": gs, "losses": ls}
        print(f"  {a:<9} vs p0: +{len(gs)}/-{len(ls)} ({len(gs)-len(ls):+d})")
        for q in gs:
            p = arm_parses[a][q]
            print(f"    GAIN [{q}] ({strata[q]}, {off_rows[q]['split']}) {p['source']} dt={p['date_type']} [{p['start']},{p['end']}] | {rule_map[q]['question']}")
        for q in ls:
            p = arm_parses[a][q]
            print(f"    LOSS [{q}] ({strata[q]}, {off_rows[q]['split']}) {p['source']} dt={p['date_type']} [{p['start']},{p['end']}] | {rule_map[q]['question']}")

    # Save full reproducible per-question offline results & flip lists
    save(
        OUT / (f"offline_report_{subset}" + ("" if set(arms) == set(ALL_ARMS) else "_" + "_".join(arms)) + ".json"),
        {
            "subset": subset, "n": len(target_qids), "memory_sha": mem_sha,
            "summary": summary_rows, "flips_vs_p0": flips_out,
            "per_question_s3": {a: per_arm_s3[a] for a in arms},
        },
    )


# ============================================================================
# Stage 3: Full 1,540-Q End-to-End Materialization, QA Scoring & Paired Report
# ============================================================================

def materialize_retrieval(out_name, rule_rows, off_rows, soft_rule_ret, pmap, blocks_by_user, res, mem_sha):
    rows_ret = []
    for row in rule_rows:
        qid = row["id"]
        pq = res["per_q"][qid]
        p = pmap[qid]
        bs = blocks_by_user[row["user"]]
        ids = [b[0]["block_id"] for b in bs]
        id_to_idx = {bid: i for i, bid in enumerate(ids)}
        sel_idx = [id_to_idx[bid] for bid in pq["context_ids"]]
        repacked_idx, ctx, toks = replay.pack_context(sel_idx, bs, htm.offline.BUDGET)
        assert [ids[i] for i in repacked_idx] == pq["context_ids"], f"Repack ID mismatch on {qid}"
        out_r = dict(off_rows[qid])
        out_r.update(pq)
        assert set(pq["context_ids"]) <= set(pq["candidate_ids"]) <= set(pq["pool_ids"])
        out_r.update(
            arm=out_name,
            mode=out_name,
            memory_sha=mem_sha,
            parse_route=p["route"],
            raw_parse_source=p["source"],
            raw_parse_temporal=bool(p["temporal"]),
            applied_source=pq["source"],
            applied_temporal=bool(pq["active"]),
            parse_window=[p["start"], p["end"]],
            parse_date_type=p.get("date_type", "none"),
            context_ids=pq["context_ids"],
            final_complete=pq["final_complete"],
            final_recall=pq["final_recall"],
            context=ctx,
            memory_tokens=toks,
            retrieval_ms=None,
            axis="BOTH_UNION" if pq["active"] else None,
            pool_changed=pq["pool_ids"] != off_rows[qid]["pool_ids"],
            context_changed=ctx != off_rows[qid]["context"],
            context_changed_vs_off=ctx != off_rows[qid]["context"],
            context_changed_vs_rule_soft=ctx != soft_rule_ret[qid]["context"],
        )
        rows_ret.append(out_r)
    return rows_ret


def build_and_score_arm(arm: str, mode: str = "s3", locate_event_only: bool = True, tag_suffix: str = ""):
    rule_rows, off_rows, groups, _ = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    mem_sha = hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest()[:16]
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    all_ids = [r["id"] for r in rule_rows]

    pmap = {r["id"]: r for r in m1.read_rows(OUT / f"parses_{arm}_full.jsonl")}
    assert len(pmap) == 1540

    blocks_by_user, intervals_by_user, base_ranks, ce_scores = load_ce_v21(
        all_ids, {arm: pmap}, rule_rows, off_rows, groups, mem_sha
    )
    res = eval_variant(
        f"{arm}_{mode}{tag_suffix}", all_ids, pmap, rule_map, off_rows, soft_rule_ret,
        blocks_by_user, intervals_by_user, base_ranks, ce_scores, mode=mode, locate_event_only=locate_event_only
    )

    if not locate_event_only and not tag_suffix:
        tag_suffix = "_withMentLoc"
    out_name = f"{arm}_{mode}{tag_suffix}"
    dest = OUT / "eval" / out_name
    dest.mkdir(exist_ok=True, parents=True)

    rows_ret = materialize_retrieval(out_name, rule_rows, off_rows, soft_rule_ret, pmap, blocks_by_user, res, mem_sha)
    m1.write_atomic(dest / "retrieval.jsonl", map(m1.json_line, rows_ret))

    # Fixed verified baseline reference sets ONLY (never scan arbitrary sibling dirs!)
    ref_sets = [
        ("soft_rule", {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")}),
        ("off", {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")}),
        ("rule", {x["id"]: x for x in m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl")}, {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")}),
    ]
    if (LLM_ONLY_ROOT / "soft_s3/qa.jsonl").exists():
        ref_sets.append(("llm_soft", {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/qa.jsonl")}))
    # Allow reuse from fixed canonical v2.1 sibling arms ONLY if same memory_sha
    for canon_a in ALL_ARMS:
        sib_name = f"{canon_a}_{mode}{tag_suffix}"
        sib = OUT / "eval" / sib_name
        if sib_name != out_name and (sib / "qa.jsonl").exists() and (sib / "retrieval.jsonl").exists():
            sib_ret = {x["id"]: x for x in m1.read_rows(sib / "retrieval.jsonl")}
            if len(sib_ret) == 1540 and next(iter(sib_ret.values())).get("memory_sha") == mem_sha:
                ref_sets.append((sib_name, sib_ret, {x["id"]: x for x in m1.read_rows(sib / "qa.jsonl")}))

    soft_base_qa = ref_sets[0][2]
    template = qa.old.PROMPT.read_text(encoding="utf8")
    prior_req_dirs = [OFF_ROOT / "requests", SOFT_RULE_ROOT / "requests", LLM_ONLY_ROOT / "requests",
                      OUT / "requests", SOURCE.with_name("locomo_d_tider") / "requests"]
    reused = Counter()

    def checkpoint(path: Path, fn):
        if path.exists():
            return read(path)
        for n in range(6):
            try:
                val = fn()
                save(path, val)
                return val
            except Exception as e:
                if n == 5:
                    raise
                print("retry", path.name, type(e).__name__, str(e)[:120], flush=True)
                sleep(2 ** min(n, 4))

    with client(ENV) as api:
        def evaluate(row):
            qid = row["id"]
            base = soft_base_qa[qid]
            assert base["question"] == row["question"] and base["gold_answer"] == row["gold_answer"]
            ans = {
                "id": qid,
                "arm": out_name,
                "mode": out_name,
                "memory_sha": mem_sha,
                "kind": row["kind"],
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "cross_session": row["cross_session"],
                "raw_parse_source": row["raw_parse_source"],
                "raw_parse_temporal": row["raw_parse_temporal"],
                "applied_source": row["applied_source"],
                "applied_temporal": row["applied_temporal"],
                "context_ids": row["context_ids"],
                "final_complete": row["final_complete"],
                "final_recall": row["final_recall"],
            }
            for rname, r_ret, r_qa in ref_sets:
                if (row["context"] == r_ret[qid]["context"]
                        and r_qa[qid]["context_ids"] == row["context_ids"]):
                    ra = r_qa[qid]
                    assert ra["question"] == row["question"] and ra["gold_answer"] == row["gold_answer"]
                    ans.update(answer=ra["answer"], prompt_tokens=ra.get("prompt_tokens"), strict=ra["strict"], mem0=ra["mem0"])
                    reused[f"ctx_{rname}"] += 1
                    return ans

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
                    r = api.chat.completions.create(**payload)
                    ch = r.choices[0]
                    txt = ch.message.content
                    if r.model != MODEL or ch.finish_reason != "stop" or not txt or not txt.strip():
                        raise ValueError(f"{phase}: {r.model}, {ch.finish_reason}")
                    if phase == "strict":
                        replay.parse_verdict(txt)
                    if phase == "mem0" and qa.parse_json(txt)["label"] not in ("CORRECT", "WRONG"):
                        raise ValueError("Unexpected Mem0 verdict")
                    return dict(request=payload, content=txt, model=r.model, tokens=r.usage.prompt_tokens if r.usage else None)

                resp = checkpoint(folder / f"{key}.json", call)
                assert resp["request"] == payload and resp["model"] == MODEL
                return resp

            reader = request("reader", qa.request(replay.PROMPT_QA_ANSWER.format(question=row["question"], memories=row["context"]), MODEL))
            gen_text = reader["content"]
            ans.update(answer=gen_text, prompt_tokens=reader["tokens"])

            for rname, _, r_qa in ref_sets:
                if gen_text == r_qa[qid]["answer"]:
                    ans.update(strict=r_qa[qid]["strict"], mem0=r_qa[qid]["mem0"])
                    reused[f"ans_{rname}"] += 1
                    return ans

            reused["fresh_judged"] += 1
            jobs = qa.judge_requests(row, gen_text, template)
            ans.update(
                strict=replay.parse_verdict(request("strict", jobs["strict"])["content"]),
                mem0=qa.parse_json(request("mem0", jobs["mem0"])["content"])["label"],
            )
            return ans

        with ThreadPoolExecutor(8) as pool:
            qa_rows = list(pool.map(evaluate, rows_ret))

    m1.write_atomic(dest / "qa.jsonl", map(m1.json_line, qa_rows))
    print(f"Scored {out_name}: {dict(reused)}", flush=True)


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def stage_report(mode: str = "s3", tag_suffix: str = ""):
    mem_sha = hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest()[:16]
    # Freeze the exact 211 diagnostic IDs directly from parses_p0_diag.jsonl (never re-sample!)
    diag_file = OUT / "parses_p0_diag.jsonl"
    assert diag_file.exists(), f"Missing frozen diagnostic ID list: {diag_file}"
    diag_ids = [r["id"] for r in m1.read_rows(diag_file)]
    diag_set = set(diag_ids)
    assert len(diag_ids) == len(diag_set) == 211, f"Unexpected diag_ids len={len(diag_ids)}"

    arms = {
        "no_time": {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")},
        "rule_hard": {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")},
        "rule_soft": {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")},
        "llm_lite_soft": {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/qa.jsonl")},
    }
    canon_names = [f"{a}_{mode}{tag_suffix}" for a in ALL_ARMS]
    for cname in canon_names:
        qpath = OUT / "eval" / cname / "qa.jsonl"
        assert qpath.exists(), f"Missing required canonical arm output: {qpath}"
        qmap = {x["id"]: x for x in m1.read_rows(qpath)}
        assert len(qmap) == 1540 and next(iter(qmap.values())).get("memory_sha") == mem_sha, f"Integrity failed on {cname}"
        arms[cname] = qmap

    ret_meta = {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    all_ids = list(ret_meta.keys())
    nondiag_ids = [q for q in all_ids if q not in diag_set]
    assert len(nondiag_ids) == 1329 and set(nondiag_ids).isdisjoint(diag_set) and (set(nondiag_ids) | diag_set) == set(all_ids)
    hold_ids = [q for q in all_ids if ret_meta[q]["split"] == "holdout"]
    hold_nondiag_ids = [q for q in hold_ids if q not in diag_set]
    temp_ids = [q for q in all_ids if ret_meta[q]["kind"] == "temporal"]

    # Strict cross-arm alignment check
    ref_base = arms["rule_soft"]
    for name, qmap in arms.items():
        assert set(qmap.keys()) == set(all_ids), f"ID set mismatch on {name}"
        for q in all_ids:
            assert qmap[q]["question"] == ref_base[q]["question"] and qmap[q]["gold_answer"] == ref_base[q]["gold_answer"]
            assert qmap[q]["strict"] in replay.VERDICTS and qmap[q]["mem0"] in ("CORRECT", "WRONG")

    def summarize(qids, qmap, ref_map):
        rows = [qmap[q] for q in qids]
        lab = [r for r in rows if r["final_complete"] is not None]
        fc = sum(bool(r["final_complete"]) for r in lab)
        rec = 100.0 * mean(r["final_recall"] for r in lab)
        st = sum(r["strict"] == "Correct" for r in rows)
        m0 = sum(r["mem0"] == "CORRECT" for r in rows)
        p_m0 = Counter((ref_map[r["id"]]["mem0"] == "CORRECT", r["mem0"] == "CORRECT") for r in rows)
        p_st = Counter((ref_map[r["id"]]["strict"] == "Correct", r["strict"] == "Correct") for r in rows)
        p_fc = Counter((bool(ref_map[r["id"]]["final_complete"]), bool(r["final_complete"])) for r in lab)
        g, l = p_m0[False, True], p_m0[True, False]
        return {
            "n": len(rows), "labeled": len(lab),
            "fc": fc, "fc_pct": 100.0 * fc / len(lab), "rec_pct": rec,
            "fc_net": p_fc[False, True] - p_fc[True, False], "fc_gain": p_fc[False, True], "fc_loss": p_fc[True, False],
            "strict": st, "strict_pct": 100.0 * st / len(rows),
            "strict_net": p_st[False, True] - p_st[True, False], "strict_p": mcnemar_p(p_st[False, True], p_st[True, False]),
            "mem0": m0, "mem0_pct": 100.0 * m0 / len(rows),
            "vs_ref_gain": g, "vs_ref_loss": l, "vs_ref_net": g - l, "mcnemar_p": mcnemar_p(g, l),
        }

    ref_key = f"p0_{mode}{tag_suffix}"
    users_sorted = sorted({ret_meta[q]["user"] for q in all_ids}, key=int)
    print(f"\n=== FULL 1,540 End-to-End Report (paired vs {ref_key}; non-diag={len(nondiag_ids)}, non-diag-holdout={len(hold_nondiag_ids)}) ===")
    report = {"memory_sha": mem_sha, "ref_arm": ref_key, "diag_n": len(diag_ids), "non_diag_n": len(nondiag_ids), "arms": {}}
    for k, qmap in arms.items():
        s_all = summarize(all_ids, qmap, arms[ref_key])
        s_nd = summarize(nondiag_ids, qmap, arms[ref_key])
        s_hold = summarize(hold_ids, qmap, arms[ref_key])
        s_hnd = summarize(hold_nondiag_ids, qmap, arms[ref_key])
        s_tmp = summarize(temp_ids, qmap, arms[ref_key])
        by_u_all = {
            u: sum(qmap[q]["mem0"] == "CORRECT" for q in all_ids if ret_meta[q]["user"] == u)
            - sum(arms[ref_key][q]["mem0"] == "CORRECT" for q in all_ids if ret_meta[q]["user"] == u)
            for u in users_sorted
        }
        by_u_nd = {
            u: sum(qmap[q]["mem0"] == "CORRECT" for q in nondiag_ids if ret_meta[q]["user"] == u)
            - sum(arms[ref_key][q]["mem0"] == "CORRECT" for q in nondiag_ids if ret_meta[q]["user"] == u)
            for u in users_sorted
        }
        report["arms"][k] = {
            "all_1540": s_all,
            "non_diag_1329": s_nd,
            "holdout_655": s_hold,
            "holdout_non_diag_552": s_hnd,
            "temporal_321": s_tmp,
            "by_user_mem0_net_all": by_u_all,
            "by_user_mem0_net_non_diag": by_u_nd,
        }
        print(
            f"  {k:<22} | FC={s_all['fc']:4d}/{s_all['labeled']} ({s_all['fc_pct']:5.2f}%) | Rec={s_all['rec_pct']:5.2f}% "
            f"| Strict={s_all['strict_pct']:5.2f}% | Mem0={s_all['mem0']:4d} ({s_all['mem0_pct']:5.2f}%) "
            f"| NonDiag1329={s_nd['mem0_pct']:5.2f}% | Hold552={s_hnd['mem0_pct']:5.2f}% | Temp={s_tmp['mem0_pct']:5.2f}% "
            f"| vs{ref_key}={s_all['vs_ref_net']:+d} (+{s_all['vs_ref_gain']}/-{s_all['vs_ref_loss']}, p={s_all['mcnemar_p']:.3g})"
        )
    save(OUT / f"full_summary_{mode}{tag_suffix}.json", report)


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parse", "offline", "eval", "report"))
    parser.add_argument("--subset", choices=("diag", "full"), default="diag")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    parser.add_argument("--mode", choices=("s3", "s2", "hard"), default="s3")
    parser.add_argument("--include-mentioned-loc", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    tag_eff = args.tag or ("_withMentLoc" if args.include_mentioned_loc else "")
    if args.stage == "parse":
        stage_parse(args.subset, args.arms)
    elif args.stage == "offline":
        stage_offline(args.subset, args.arms)
    elif args.stage == "eval":
        for a in args.arms:
            build_and_score_arm(a, args.mode, not args.include_mentioned_loc, tag_eff)
        if set(args.arms) == set(ALL_ARMS):
            stage_report(args.mode, tag_eff)
        else:
            print("Selected arms saved. Run report after completing all arms.")
    elif args.stage == "report":
        stage_report(args.mode, tag_eff)


if __name__ == "__main__":
    main()
