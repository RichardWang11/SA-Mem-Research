"""Single-window v2: Shared rule-free LLM routing (P0) + Role-locked Stage-2 Timeline resolution (P1/P2).

Architecture (designed jointly with Codex / GPT review):
  Stage 1 (Shared No-Timeline Pure LLM Router & Calendar Parser — P0):
    - Input : Reference Date (with weekday) + Query ONLY (zero FastParser, zero regex, zero Timeline)
    - Output: {cue, route in {QUERY, ANCHOR, TARGET, NONE}, start, end}
      * QUERY  -> self-contained explicit/relative calendar constraint (copied verbatim by all 5 arms!)
      * ANCHOR -> undated event anchor A distinct from target event T (routed to Stage 2 ANCHOR)
      * TARGET -> single localized episode without explicit date/anchor (routed ONLY to P2 TARGET)
      * NONE   -> static / habitual / hypothetical / undated aggregative (No-Time for all arms)

  Stage 2 (Role-Locked Timeline Resolution on frozen 25-item Block & Flat timelines):
    - P1 (Constraint-Based)      : called ONLY on route=="ANCHOR"
        Output {relation in {AFTER, BEFORE, DURING, BETWEEN, NONE}, anchor_id, anchor2_id}
        Deterministic projection from cited item's real [start_date, end_date] + relation!
        Pure "When" questions are already routed to TARGET in Stage 1 -> 0% P1 When-leakage by construction!
    - P2 (Evidence-Target Locate):
        * ANCHOR branch (route=="ANCHOR"): adds nullable target_id for verified tightening [Xe, Ye]/[Ys, Xs] (P2a)
        * TARGET branch (route=="TARGET"): outputs ONLY {target_id} for unique single-event localization (P2b)
        Deterministic projection from cited item's real dates; separates event vs mentioned date_type.

  5 Comparable Arms (all using gpt-4o-mini-2024-07-18, zero regex/FastParser):
    - p0       : Stage 1 QUERY only
    - p1_block : Stage 1 QUERY + Stage 2 P1-ANCHOR (Block-aggregated 25-item Timeline)
    - p1_flat  : Stage 1 QUERY + Stage 2 P1-ANCHOR (Flat 25-item Timeline)
    - p2_block : Stage 1 QUERY + Stage 2 P2-ANCHOR + P2-TARGET (same frozen Block Timeline)
    - p2_flat  : Stage 1 QUERY + Stage 2 P2-ANCHOR + P2-TARGET (same frozen Flat Timeline)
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
    interval_gap_days,
    load_inputs,
    parse_iso_date,
)
from experiments.locomo_d_single_window import (
    BLOCK_TOP_K,
    LLM_ONLY_ROOT,
    REGRESSION_QIDS,
    SOFT_RULE_ROOT,
    TIMELINE_BUDGET_ITEMS,
    WHEN_START_RE,
    PURE_ASK_TIME_RE,
    select_target_qids,
    single_window_temporal_score,
)

OUT = SOURCE.with_name("locomo_d_single_window_v2")
V1_OUT = SOURCE.with_name("locomo_d_single_window")
MODEL = qa.old.MODEL
VALIDATOR_VERSION = "v2.0"
replay = htm.replay

ALL_ARMS = ("p0", "p1_block", "p1_flat", "p2_block", "p2_flat")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def schema_hash(schema: dict) -> str:
    # Preserve key order (sort_keys=False) so field-order changes invalidate cache
    return sha256_text(json.dumps(schema, sort_keys=False, ensure_ascii=False))


# ============================================================================
# Compact Prompts (P0 <= 600 tok, Stage 2 prompts <= 550 tok each)
# All few-shot examples are 100% synthetic!
# ============================================================================

PROMPT_STAGE1_P0 = """Extract the exact time or event-anchor phrase (`cue`) from the query first before deciding. A year, month, explicit date, weekend, or relative phrase counts as `QUERY` even for counts, plans, states, or "When" questions with an independent constraint.

Given Reference Date (with weekday) and Query, output JSON: {cue, route, start, end}.

# Routes
1. `QUERY`: Query contains a self-contained date/month/year/week/weekend/range OR a relative expression resolvable from Reference Date or an explicit date in the query.
   - Copy the exact time phrase into `cue`. Output ONE inclusive ISO window [start, end] (YYYY-MM-DD or null, start <= end; never fake bounds).
   - Rules:
     * Day: [d, d]; Month: [YYYY-MM-01, month_end]; Year: [YYYY-01-01, YYYY-12-31].
     * Early/mid/late month: 01..10 / 11..20 / 21..month_end.
     * Month weeks: 1st=01..07, 2nd=08..14, 3rd=15..21, 4th=22..28, last=last 7 days; "first weekend of <month>" = first Sat..Sun of that month.
     * Seasons: spring=Mar-May, summer=Jun-Aug, fall=Sep-Nov, winter=Dec-Feb. "last <season>" = most recent COMPLETED season before RefDate.
     * "last week"=prev Mon..Sun; "last weekend"=prev Sat..Sun; "last month"=prev calendar month; "last year"=prev calendar year.
     * "recently"/"lately" (alone): [RefDate - 29d, RefDate]. If paired with a specific month/date ("recently in May 2022"), use the specific month/date.
     * "N years ago": calendar year [RefYear-N-01-01, RefYear-N-12-31]; "N months ago": that calendar month.
     * Offset from explicit date -> compute TARGET date: "two weeks before 2024-08-11" -> [2024-07-28, 2024-07-28]; strict weekday after/before same weekday shifts ±7 days ("Saturday after Sat 2024-10-26" -> [2024-11-02, 2024-11-02]; "Monday before Mon 2024-07-22" -> [2024-07-15, 2024-07-15]).
     * Preserve scope & direction: "after <event> on 2024-03-12" -> [2024-03-12, null]; "after <event> in Aug 2024" -> [2024-08-01, null]; "before <event> on 2024-03-12" -> [null, 2024-03-12]; "by/as of <date/month>" -> [null, end_of_period]; "as mentioned on <date>" -> [date, date].
     * Missing year ("in October"): most recent occurrence on or before RefDate, full period.
2. `ANCHOR`: NO self-contained calendar/relative date, BUT query times target event T relative to a DIFFERENT specific past event A ("after/before/during/while/since/until/between ..."). Copy exact relation+event phrase into `cue`; start=null, end=null. NEVER treat leading "When" as an anchor!
3. `TARGET`: NO calendar date and NO different anchor event A, AND query asks about ONE specific localized past event/episode (including pure "When did X happen?"). cue=null, start=null, end=null.
4. `NONE`: Timeless attribute/trait/hobby/job, habitual/hypothetical clause ("when stressed", "might do after retiring"), or undated multi-period count/list. cue=null, start=null, end=null.

# Synthetic Examples (RefDate: 2024-09-10 (Tuesday))
Q: "When did Alice join the pottery studio?" -> {"cue":null,"route":"TARGET","start":null,"end":null}
Q: "What does Alice do when she feels overwhelmed?" -> {"cue":null,"route":"NONE","start":null,"end":null}
Q: "When did Bob meet his coach after his trip to Kyoto?" -> {"cue":"after his trip to Kyoto","route":"ANCHOR","start":null,"end":null}
Q: "How many races had Bob won by May 20, 2024?" -> {"cue":"by May 20, 2024","route":"QUERY","start":null,"end":"2024-05-20"}
Q: "What book did Bob buy two weeks before June 15, 2024?" -> {"cue":"two weeks before June 15, 2024","route":"QUERY","start":"2024-06-01","end":"2024-06-01"}
Q: "What habit did Alice adopt after her workshop on March 12, 2024?" -> {"cue":"after her workshop on March 12, 2024","route":"QUERY","start":"2024-03-12","end":null}
Q: "What issues has Bob faced lately?" -> {"cue":"lately","route":"QUERY","start":"2024-08-12","end":"2024-09-10"}
Q: "Which class did Alice start in 2023?" -> {"cue":"in 2023","route":"QUERY","start":"2023-01-01","end":"2023-12-31"}
Q: "When did Alice go camping in June?" -> {"cue":"in June","route":"QUERY","start":"2024-06-01","end":"2024-06-30"}
Q: "What did Bob photograph in November 2023?" -> {"cue":"in November 2023","route":"QUERY","start":"2023-11-01","end":"2023-11-30"}"""

SCHEMA_STAGE1_P0 = {
    "type": "json_schema",
    "json_schema": {
        "name": "stage1_p0_router",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "cue": {"type": ["string", "null"]},
                "route": {"type": "string", "enum": ["QUERY", "ANCHOR", "TARGET", "NONE"]},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]},
            },
            "required": ["cue", "route", "start", "end"],
            "additionalProperties": False,
        },
    },
}


TIMELINE_SHORT_LEGEND = """# Timeline Legend (partial memory of ONE user; session order != true chronological order)
- `(event YYYY-MM-DD)` or `(event YYYY-MM-DD to YYYY-MM-DD)`: explicit extracted occurrence date.
- `(mentioned YYYY-MM-DD)`: conversation date when mentioned (may refer to a past memory, ongoing state, or future `[INTENTION]` plan — NOT guaranteed to be the occurrence date).
- `[TOPIC_CLUE]`: coarse keywords for a zero-event block — NEVER cite `[TOPIC_CLUE]`."""


PROMPT_STAGE2_P1_ANCHOR = f"""Locate the anchor event A named in `Anchor Cue` inside the Event Timeline.
Identify the target event T being asked about: an anchor A MUST be a DIFFERENT event explicitly used to time T. Asking for the date of T itself supplies NO anchor A.

{TIMELINE_SHORT_LEGEND}

# Rules
1. Match person + specific event A from `Anchor Cue`. Prefer `(event ...)` + `[OCCURRENCE]` over `(mentioned ...)`. NEVER cite `[TOPIC_CLUE]`.
2. Choose `relation`:
   - `AFTER`: "after / since / following / right after A" -> `anchor_id`=A, `anchor2_id`=null.
   - `BEFORE`: "before / prior to / until A" -> `anchor_id`=A, `anchor2_id`=null.
   - `DURING`: "during / while / at / when A happened" -> `anchor_id`=A, `anchor2_id`=null.
   - `BETWEEN`: "between A1 and A2 / from A1 to A2" -> BOTH distinct `anchor_id`=A1 (earlier) and `anchor2_id`=A2 (later) must exist with A1_start <= A2_end.
   - `NONE`: anchor A is missing, ambiguous across multiple unrelated occurrences, or is actually T itself (or habitual/hypothetical) -> both IDs null.

# Synthetic Examples
Query: "When did Bob visit his sister after his trip to Kyoto?" | Anchor Cue: "after his trip to Kyoto"
Timeline: E1 | (event 2024-05-12 to 2024-05-18) [OCCURRENCE] Bob traveled to Kyoto. / E2 | (mentioned 2024-06-05) [OCCURRENCE] Bob visited his sister.
Output: {{"relation":"AFTER","anchor_id":"E1","anchor2_id":null}}

Query: "What did Alice do while recovering from her wrist sprain?" | Anchor Cue: "while recovering from her wrist sprain"
Timeline: E1 | (mentioned 2024-04-03) [OCCURRENCE] Alice sprained her wrist playing tennis.
Output: {{"relation":"DURING","anchor_id":"E1","anchor2_id":null}}

Query: "How long did Bob train between joining the club and winning the cup?" | Anchor Cue: "between joining the club and winning the cup"
Timeline: E1 | (event 2024-01-10) [OCCURRENCE] Bob joined the chess club. / E2 | (event 2024-05-04) [OCCURRENCE] Bob won the city chess cup.
Output: {{"relation":"BETWEEN","anchor_id":"E1","anchor2_id":"E2"}}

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


PROMPT_STAGE2_P2_ANCHOR = f"""Locate the anchor event A named in `Anchor Cue` inside the Event Timeline, and optionally tighten the window with a UNIQUE target event T if unmistakably present.
An anchor A MUST be a DIFFERENT event used to time target event T.

{TIMELINE_SHORT_LEGEND}

# Rules
1. Locate exact anchor event A (`anchor_id`) matching person + event in `Anchor Cue` (prefer `(event ...)` + `[OCCURRENCE]`, NEVER `[TOPIC_CLUE]`). If A is missing, ambiguous, or habitual/hypothetical, output relation="NONE" and all IDs null.
2. `relation`: `AFTER`, `BEFORE`, `DURING`, `BETWEEN` (requires distinct `anchor_id` earlier and `anchor2_id` later, `target_id`=null), or `NONE`.
3. Optional `target_id` (ONLY for `AFTER` or `BEFORE`; MUST be null for `DURING`/`BETWEEN`/`NONE`):
   - Cite `target_id` (MUST differ from `anchor_id`, NEVER `[TOPIC_CLUE]`) ONLY IF the timeline contains a UNIQUE, unmistakable target event Y directly answering the query with correct direction (`AFTER`: Y_end >= A_end; `BEFORE`: Y_start <= A_start) and matching real vs planned status (`[OCCURRENCE]` vs `[INTENTION]`).
   - Otherwise set `target_id`=null (safe open anchor fallback!).

# Synthetic Examples
Query: "What did Bob buy after finishing the carpentry course?" | Anchor Cue: "after finishing the carpentry course"
Timeline: E1 | (event 2024-07-01) [OCCURRENCE] Bob completed his carpentry course. / E2 | (mentioned 2024-07-11) [OCCURRENCE] Bob bought hand chisels for woodworking.
Output: {{"relation":"AFTER","anchor_id":"E1","anchor2_id":null,"target_id":"E2"}}

Query: "How did Bob change his diet after knee surgery?" | Anchor Cue: "after knee surgery"
Timeline: E1 | (event 2024-04-10) [OCCURRENCE] Bob had knee surgery. / E2 | (mentioned 2024-06-20) [STATE] Bob watches sci-fi shows.
Output: {{"relation":"AFTER","anchor_id":"E1","anchor2_id":null,"target_id":null}}

Query: "What did Alice do after her marathon?" | Anchor Cue: "after her marathon"
Timeline: E1 | (mentioned 2024-02-10) [ATTRIBUTE] Alice enjoys jogging.
Output: {{"relation":"NONE","anchor_id":null,"anchor2_id":null,"target_id":null}}"""

SCHEMA_STAGE2_P2_ANCHOR = {
    "type": "json_schema",
    "json_schema": {
        "name": "stage2_p2_anchor",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "relation": {"type": "string", "enum": ["AFTER", "BEFORE", "DURING", "BETWEEN", "NONE"]},
                "anchor_id": {"type": ["string", "null"]},
                "anchor2_id": {"type": ["string", "null"]},
                "target_id": {"type": ["string", "null"]},
            },
            "required": ["relation", "anchor_id", "anchor2_id", "target_id"],
            "additionalProperties": False,
        },
    },
}


PROMPT_STAGE2_P2_TARGET = f"""Given a query about ONE specific localized past event (no explicit date or anchor), decide whether the Event Timeline contains a UNIQUE, unmistakable match for the exact event asked about, and output its item ID (`target_id`) or null.

{TIMELINE_SHORT_LEGEND}

# Strict Rules
1. Output `target_id` ONLY IF ALL hold:
   - Exact match on person + action + object + status (`[OCCURRENCE]` for completed events vs `[INTENTION]` for plans).
   - Unique in the timeline (if two conflicting dates exist for the same event, return null).
   - NEVER cite `[TOPIC_CLUE]` or merely topical `[ATTRIBUTE]`/`[STATE]` lines.
2. Special safeguard for asking-for-time questions ("When did X happen?", "What date/month was X?"):
   - Prefer ONLY items with explicit `(event ...)` date. Do NOT pick a `(mentioned ...)` item if it could be a later reminiscence or future plan.
3. Abstaining (`target_id: null`) is strictly better than citing an uncertain or loosely related item.

# Synthetic Examples
Query: "When did Alice join the pottery studio?"
Timeline: E1 | (event 2024-04-01) [OCCURRENCE] Alice joined a local pottery studio. / E2 | (event 2024-06-14) [OCCURRENCE] Alice sold a vase.
Output: {{"target_id":"E1"}}

Query: "What gift did Alice bring to her cousin's housewarming party?"
Timeline: E1 | (mentioned 2024-05-19) [OCCURRENCE] Alice brought a handmade bowl to her cousin's housewarming party.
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
# Dual Timeline Builders (Preserving exact [start_date, end_date] per item!)
# ============================================================================

def _extract_user_items_v2(blocks: list) -> Tuple[List[dict], Dict[int, List[int]]]:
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
            etype = (ev.get("event_temporal_type") or "OCCURRENCE").upper()
            md = ev.get("time_metadata") or {}
            es = parse_iso_date(md.get("startTime"))
            ee = parse_iso_date(md.get("endTime"))
            if es or ee:
                s_str = es.isoformat() if es else None
                e_str = ee.isoformat() if ee else None
                if s_str and e_str and s_str > e_str:
                    s_str, e_str = e_str, s_str
                if s_str and e_str:
                    dlabel = f"(event {s_str})" if s_str == e_str else f"(event {s_str} to {e_str})"
                elif s_str:
                    dlabel = f"(event from {s_str})"
                else:
                    dlabel = f"(event until {e_str})"
                start_d = s_str or e_str
                end_d = e_str or s_str
                sort_date = start_d
                tag = "event"
            elif sess_s:
                dlabel = f"(mentioned {sess_s})"
                start_d = sess_s
                end_d = sess_s
                sort_date = sess_s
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
                        "sort_date": sess_s,
                        "tag": "topic_clue",
                        "etype": "TOPIC_CLUE",
                        "dlabel": f"(topic_clue, session {sess_s})",
                        "text": snippet,
                    }
                )
                block_to_items[b_idx].append(idx)
    return items, block_to_items


class UserDualTimelineBuilderV2:
    """Budget-matched (25-item) Block-Aggregated and Flat Event timelines for ONE user."""

    def __init__(self, blocks: list, encoder: htm.DenseEncoder, idx_dir: Path, user: str):
        self.blocks = blocks
        self.n_blocks = len(blocks)
        self.full_blocks = set(range(self.n_blocks))
        self.items, self.block_to_items = _extract_user_items_v2(blocks)
        self.full_items = set(range(len(self.items)))

        self.item_vecs = encoder.encode([it["text"] for it in self.items])
        self.item_bm25 = htm.BM25(idx_dir / f"u{user}_flat.sqlite", [it["text"] for it in self.items])
        self.block_bm25 = htm.BM25(idx_dir / f"u{user}_block.sqlite", [b[2] for b in blocks])
        self.block_session_dates = [
            (parse_iso_date(b[1].get("temporal_index", {}).get("sessionstart_time")) or date(9999, 12, 31)).isoformat()
            for b in blocks
        ]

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

        flat_lines = []
        flat_meta: Dict[str, dict] = {}
        for k, idx in enumerate(flat_sorted, 1):
            eid = f"E{k}"
            it = self.items[idx]
            sess_note = f" [session {it['session_date']}]" if it["tag"] == "event" else ""
            flat_lines.append(f"{eid} | {it['dlabel']} [{it['etype']}]{sess_note} {it['text']}")
            flat_meta[eid] = {
                "raw_id": it["raw_id"],
                "block_id": it["block_id"],
                "block_idx": it["block_idx"],
                "tag": it["tag"],
                "etype": it["etype"],
                "start_date": it["start_date"],
                "end_date": it["end_date"],
                "session_date": it["session_date"],
            }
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
                norm_t = self.items[i]["text"].lower()
                if norm_t not in seen_txt:
                    seen_txt.add(norm_t)
                    dedup.append(i)
            per_block_ranked[b_idx] = dedup

        picked_by_block: Dict[int, List[int]] = {b: [] for b in chosen_blocks}
        total_picked = 0
        for b_idx in chosen_blocks:
            if per_block_ranked[b_idx] and total_picked < TIMELINE_BUDGET_ITEMS:
                picked_by_block[b_idx].append(per_block_ranked[b_idx][0])
                total_picked += 1
        if total_picked < TIMELINE_BUDGET_ITEMS:
            pool_extra = []
            for b_idx in chosen_blocks:
                for i in per_block_ranked[b_idx][1:4]:
                    pool_extra.append((float(item_dense[i]), b_idx, i))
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
        blk_lines = []
        blk_meta: Dict[str, dict] = {}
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
                blk_meta[eid] = {
                    "raw_id": it["raw_id"],
                    "block_id": it["block_id"],
                    "block_idx": it["block_idx"],
                    "tag": it["tag"],
                    "etype": it["etype"],
                    "start_date": it["start_date"],
                    "end_date": it["end_date"],
                    "session_date": it["session_date"],
                }
        block_ms = 1000.0 * (perf_counter() - t1)

        return (
            {"text": "\n".join(blk_lines), "items": blk_meta, "n_items": len(blk_meta), "n_blocks": len(blocks_chrono), "ms": round(block_ms, 3)},
            {"text": "\n".join(flat_lines), "items": flat_meta, "n_items": len(flat_meta), "n_blocks": len({v["block_id"] for v in flat_meta.values()}), "ms": round(flat_ms, 3)},
        )


def ensure_timelines_v2(target_qids: Sequence[str], rule_rows: list, groups: dict, refs: dict) -> Dict[str, dict]:
    tl_dir = OUT / "timelines"
    tl_dir.mkdir(exist_ok=True, parents=True)
    idx_dir = OUT / "timeline_index"
    idx_dir.mkdir(exist_ok=True, parents=True)

    missing = [q for q in target_qids if not (tl_dir / f"{q.replace(':', '_')}.json").exists()]
    if missing:
        rule_map = {r["id"]: r for r in rule_rows}
        encoder = htm.DenseEncoder(BASE / "all-MiniLM-L6-v2", "cpu")
        t0 = perf_counter()
        by_user: Dict[str, List[str]] = {}
        for q in missing:
            by_user.setdefault(rule_map[q]["user"], []).append(q)
        for u in sorted(by_user, key=int):
            blocks = sorted(groups[u], key=lambda b: b[0]["block_id"])
            builder = UserDualTimelineBuilderV2(blocks, encoder, idx_dir, u)
            u_qids = by_user[u]
            q_vecs = encoder.encode([rule_map[q]["question"] for q in u_qids])
            ref_dt = refs[u].date()
            ref_str = f"{ref_dt.isoformat()} ({ref_dt.strftime('%A')})"
            for qid, q_vec in zip(u_qids, q_vecs):
                row = rule_map[qid]
                blk, flt = builder.build_both(row["question"], q_vec)
                save(
                    tl_dir / f"{qid.replace(':', '_')}.json",
                    {
                        "id": qid,
                        "user": u,
                        "kind": row["kind"],
                        "split": row["split"],
                        "question": row["question"],
                        "reference_date": ref_dt.isoformat(),
                        "reference_date_wd": ref_str,
                        "block": blk,
                        "flat": flt,
                    },
                )
        print(f"Built {len(missing)} v2 dual timelines in {perf_counter() - t0:.1f}s", flush=True)

    return {q: read(tl_dir / f"{q.replace(':', '_')}.json") for q in target_qids}


# ============================================================================
# Strict Validators & Deterministic Endpoint Projection
# ============================================================================

def validate_stage1_p0(obj: dict, question: str) -> Tuple[bool, Optional[str], dict]:
    cue = obj.get("cue")
    route = obj.get("route")
    s_raw, e_raw = obj.get("start"), obj.get("end")

    if route == "QUERY":
        if not cue or not str(cue).strip():
            return False, "QUERY_missing_cue", {}
        ds = parse_iso_date(s_raw) if s_raw is not None else None
        de = parse_iso_date(e_raw) if e_raw is not None else None
        if s_raw is not None and ds is None:
            return False, f"invalid_start_date({s_raw})", {}
        if e_raw is not None and de is None:
            return False, f"invalid_end_date({e_raw})", {}
        if ds is None and de is None:
            return False, "QUERY_both_endpoints_null", {}
        if ds is not None and de is not None and ds > de:
            return False, f"start_after_end({ds}>{de})", {}
        return True, None, {
            "cue": str(cue).strip(),
            "route": "QUERY",
            "temporal": True,
            "start": ds.isoformat() if ds else None,
            "end": de.isoformat() if de else None,
        }

    if s_raw is not None or e_raw is not None:
        return False, f"non_QUERY_has_window({route},{s_raw},{e_raw})", {}

    if route == "ANCHOR":
        if not cue or not str(cue).strip():
            return False, "ANCHOR_missing_cue", {}
        c_clean = str(cue).strip()
        if c_clean.lower() in ("when", "where", "what", "who", "how", "why"):
            return False, f"ANCHOR_bare_wh_word({c_clean})", {}
        return True, None, {"cue": c_clean, "route": "ANCHOR", "temporal": False, "start": None, "end": None}

    if route in ("TARGET", "NONE"):
        return True, None, {"cue": None, "route": route, "temporal": False, "start": None, "end": None}

    return False, f"unknown_route({route})", {}


def validate_stage2_anchor(
    obj: dict, tl_items: Dict[str, dict], allow_target: bool
) -> Tuple[bool, Optional[str], dict]:
    rel = obj.get("relation")
    aid = obj.get("anchor_id")
    a2id = obj.get("anchor2_id")
    tid = obj.get("target_id") if allow_target else None

    if rel == "NONE":
        if aid is not None or a2id is not None or tid is not None:
            return False, f"NONE_with_ids({aid},{a2id},{tid})", {}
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
        return False, f"missing_or_unknown_anchor_id({aid})", {}
    a1 = tl_items[aid]
    if a1["tag"] == "topic_clue":
        return False, f"topic_clue_anchor({aid})", {}

    if rel == "BETWEEN":
        if tid is not None:
            return False, f"BETWEEN_with_target_id({tid})", {}
        if not a2id or a2id not in tl_items or a2id == aid:
            return False, f"invalid_between_anchor2({a2id})", {}
        a2 = tl_items[a2id]
        if a2["tag"] == "topic_clue":
            return False, f"topic_clue_anchor2({a2id})", {}
        s1, e2 = parse_iso_date(a1["start_date"]), parse_iso_date(a2["end_date"])
        if s1 is None or e2 is None or s1 > e2:
            return False, f"between_order_invalid({s1}>{e2})", {}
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
        if tid is not None:
            return False, f"DURING_with_target_id({tid})", {}
        return True, None, {
            "source": "TIMELINE_ANCHOR_OPEN",
            "relation": "DURING",
            "anchor_id": aid,
            "anchor2_id": None,
            "target_id": None,
            "date_type": a1["tag"],
            "temporal": True,
            "start": a1["start_date"],
            "end": a1["end_date"],
        }

    if rel in ("AFTER", "BEFORE"):
        if tid is not None:
            if tid not in tl_items or tid == aid:
                return False, f"invalid_target_id({tid})", {}
            t_it = tl_items[tid]
            if t_it["tag"] == "topic_clue":
                return False, f"topic_clue_target({tid})", {}
            if rel == "AFTER":
                a_end, t_end = parse_iso_date(a1["end_date"]), parse_iso_date(t_it["end_date"])
                if a_end is None or t_end is None or t_end < a_end:
                    return False, f"tight_after_wrong_direction({a_end}>{t_end})", {}
                w_s, w_e = a_end.isoformat(), t_end.isoformat()
            else:
                t_start, a_start = parse_iso_date(t_it["start_date"]), parse_iso_date(a1["start_date"])
                if t_start is None or a_start is None or t_start > a_start:
                    return False, f"tight_before_wrong_direction({t_start}>{a_start})", {}
                w_s, w_e = t_start.isoformat(), a_start.isoformat()
            tags = {a1["tag"], t_it["tag"]}
            dt = next(iter(tags)) if len(tags) == 1 else "mixed"
            return True, None, {
                "source": "TIMELINE_ANCHOR_TIGHT",
                "relation": rel,
                "anchor_id": aid,
                "anchor2_id": None,
                "target_id": tid,
                "date_type": dt,
                "temporal": True,
                "start": w_s,
                "end": w_e,
            }

        # Open anchor projection
        w_s, w_e = (a1["end_date"], None) if rel == "AFTER" else (None, a1["start_date"])
        return True, None, {
            "source": "TIMELINE_ANCHOR_OPEN",
            "relation": rel,
            "anchor_id": aid,
            "anchor2_id": None,
            "target_id": None,
            "date_type": a1["tag"],
            "temporal": True,
            "start": w_s,
            "end": w_e,
        }

    return False, f"unknown_relation({rel})", {}


def validate_stage2_target(obj: dict, tl_items: Dict[str, dict]) -> Tuple[bool, Optional[str], dict]:
    tid = obj.get("target_id")
    if tid is None:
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
    if tid not in tl_items:
        return False, f"unknown_target_id({tid})", {}
    it = tl_items[tid]
    if it["tag"] == "topic_clue":
        return False, f"topic_clue_target({tid})", {}
    return True, None, {
        "source": "TIMELINE_LOCATE",
        "relation": "LOCATE",
        "anchor_id": None,
        "anchor2_id": None,
        "target_id": tid,
        "date_type": it["tag"],
        "target_etype": it["etype"],
        "temporal": True,
        "start": it["start_date"],
        "end": it["end_date"],
    }


# ============================================================================
# Generic LLM Caller with 1 Validation Retry & Full Cost Accounting
# ============================================================================

def call_validated_llm(api, sys_prompt: str, schema: dict, user_msg: str, validator_fn, tag: str):
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]
    total_ms = 0.0
    prompt_toks = 0
    comp_toks = 0
    last_err = None
    last_raw = None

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
            prompt_toks += res.usage.prompt_tokens
            comp_toks += res.usage.completion_tokens
        if res.model != MODEL or ch.finish_reason != "stop" or not txt:
            last_err = f"bad_api({res.model},{ch.finish_reason})"
            continue
        try:
            raw_obj = json.loads(txt)
        except Exception as e:
            last_err = f"json_err({e})"
            continue
        last_raw = raw_obj
        ok, err, norm = validator_fn(raw_obj)
        if ok:
            return {
                "valid": True,
                "attempts": attempt + 1,
                "validation_error": None,
                "raw": raw_obj,
                **norm,
                "llm_ms": round(total_ms, 2),
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
            }
        last_err = err
        messages = messages + [
            {"role": "assistant", "content": txt},
            {
                "role": "user",
                "content": f"Validation error: {err}. Fix strictly (valid dates/order/IDs, never TOPIC_CLUE).",
            },
        ]

    return {
        "valid": False,
        "attempts": 2,
        "validation_error": last_err,
        "raw": last_raw,
        "source": "NONE",
        "route": "NONE",
        "relation": "NONE",
        "cue": None,
        "anchor_id": None,
        "anchor2_id": None,
        "target_id": None,
        "date_type": "none",
        "temporal": False,
        "start": None,
        "end": None,
        "llm_ms": round(total_ms, 2),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


# ============================================================================
# Stage 1 & Stage 2 Parsing Pipeline
# ============================================================================

def stage_parse(subset: str, arms: Sequence[str]):
    OUT.mkdir(exist_ok=True, parents=True)
    rule_rows, _, groups, refs = load_inputs()
    mem_sha = hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest()[:16]
    target_qids, strata = select_target_qids(rule_rows, refs, subset)
    print(f"[v2] Target subset={subset}: n={len(target_qids)}, strata={dict(Counter(strata.values()))}", flush=True)

    timelines = ensure_timelines_v2(target_qids, rule_rows, groups, refs)

    # ---- Step A: Run Shared Stage-1 P0 on all target_qids ----
    p0_dir = OUT / "stage1_p0"
    p0_dir.mkdir(exist_ok=True, parents=True)
    p0_psha = sha256_text(PROMPT_STAGE1_P0)
    p0_ssha = schema_hash(SCHEMA_STAGE1_P0)

    with client(ENV) as api:
        def run_s1(qid: str):
            tl = timelines[qid]
            umsg = f"Reference Date: {tl['reference_date_wd']}\nQuery: {tl['question']}"
            usha = sha256_text(umsg)
            cpath = p0_dir / f"{qid.replace(':', '_')}.json"
            if cpath.exists():
                c = read(cpath)
                if (
                    c.get("memory_sha") == mem_sha
                    and c.get("prompt_sha") == p0_psha
                    and c.get("schema_sha") == p0_ssha
                    and c.get("user_msg_sha") == usha
                    and c.get("validator_version") == VALIDATOR_VERSION
                    and c.get("model") == MODEL
                ):
                    return c
            res = call_validated_llm(
                api,
                PROMPT_STAGE1_P0,
                SCHEMA_STAGE1_P0,
                umsg,
                lambda o: validate_stage1_p0(o, tl["question"]),
                f"s1_{qid}",
            )
            rec = {
                "id": qid,
                "user": tl["user"],
                "kind": tl["kind"],
                "split": tl["split"],
                "stratum": strata[qid],
                "question": tl["question"],
                "reference_date": tl["reference_date"],
                "model": MODEL,
                "memory_sha": mem_sha,
                "prompt_sha": p0_psha,
                "schema_sha": p0_ssha,
                "user_msg_sha": usha,
                "validator_version": VALIDATOR_VERSION,
                **res,
            }
            save(cpath, rec)
            return rec

        t0 = perf_counter()
        with ThreadPoolExecutor(12) as pool:
            s1_list = list(pool.map(run_s1, target_qids))
        s1_map = {r["id"]: r for r in s1_list}
        print(
            f"  [Stage1 P0] n={len(s1_list)} | routes={dict(Counter(r['route'] for r in s1_list))} "
            f"| retries={sum(r['attempts']>1 for r in s1_list)} | invalid={sum(not r['valid'] for r in s1_list)} "
            f"| tok={mean(r['prompt_tokens'] for r in s1_list):.0f}+{mean(r['completion_tokens'] for r in s1_list):.0f} "
            f"| wall={perf_counter()-t0:.1f}s",
            flush=True,
        )

        # Save P0 arm directly
        p0_records = []
        for qid in target_qids:
            s1 = s1_map[qid]
            p0_records.append(
                {
                    "id": qid,
                    "arm": "p0",
                    "user": s1["user"],
                    "kind": s1["kind"],
                    "split": s1["split"],
                    "stratum": s1["stratum"],
                    "question": s1["question"],
                    "reference_date": s1["reference_date"],
                    "s1_route": s1["route"],
                    "s1_cue": s1["cue"],
                    "source": "QUERY" if s1["route"] == "QUERY" else "NONE",
                    "relation": "QUERY" if s1["route"] == "QUERY" else "NONE",
                    "anchor_id": None,
                    "anchor2_id": None,
                    "target_id": None,
                    "date_type": "none",
                    "temporal": s1["route"] == "QUERY",
                    "start": s1["start"] if s1["route"] == "QUERY" else None,
                    "end": s1["end"] if s1["route"] == "QUERY" else None,
                    "valid": s1["valid"],
                    "attempts": s1["attempts"],
                    "stage2_called": False,
                    "prompt_tokens": s1["prompt_tokens"],
                    "completion_tokens": s1["completion_tokens"],
                    "llm_ms": s1["llm_ms"],
                    "timeline_ms": 0.0,
                }
            )
        m1.write_atomic(OUT / f"parses_p0_{subset}.jsonl", map(m1.json_line, p0_records))

        # ---- Step B: Role-Locked Stage 2 for p1_block, p1_flat, p2_block, p2_flat ----
        stage2_specs = {
            "p1_block": ("block", False, False),
            "p1_flat": ("flat", False, False),
            "p2_block": ("block", True, True),
            "p2_flat": ("flat", True, True),
        }
        for arm in arms:
            if arm == "p0":
                continue
            tl_kind, allow_tight, allow_locate = stage2_specs[arm]
            arm_dir = OUT / "stage2" / arm
            arm_dir.mkdir(exist_ok=True, parents=True)

            p_anc = PROMPT_STAGE2_P2_ANCHOR if allow_tight else PROMPT_STAGE2_P1_ANCHOR
            s_anc = SCHEMA_STAGE2_P2_ANCHOR if allow_tight else SCHEMA_STAGE2_P1_ANCHOR
            p_anc_sha, s_anc_sha = sha256_text(p_anc), schema_hash(s_anc)
            p_tgt_sha, s_tgt_sha = sha256_text(PROMPT_STAGE2_P2_TARGET), schema_hash(SCHEMA_STAGE2_P2_TARGET)

            def run_s2(qid: str):
                s1 = s1_map[qid]
                tl = timelines[qid]
                base_rec = {
                    "id": qid,
                    "arm": arm,
                    "user": s1["user"],
                    "kind": s1["kind"],
                    "split": s1["split"],
                    "stratum": s1["stratum"],
                    "question": s1["question"],
                    "reference_date": s1["reference_date"],
                    "s1_route": s1["route"],
                    "s1_cue": s1["cue"],
                }

                # 1. Exact copy of Stage-1 QUERY (100% invariant across all 5 arms!)
                if s1["route"] == "QUERY":
                    return {
                        **base_rec,
                        "source": "QUERY",
                        "relation": "QUERY",
                        "anchor_id": None,
                        "anchor2_id": None,
                        "target_id": None,
                        "date_type": "none",
                        "temporal": True,
                        "start": s1["start"],
                        "end": s1["end"],
                        "valid": s1["valid"],
                        "attempts": s1["attempts"],
                        "stage2_called": False,
                        "prompt_tokens": s1["prompt_tokens"],
                        "completion_tokens": s1["completion_tokens"],
                        "llm_ms": s1["llm_ms"],
                        "timeline_ms": 0.0,
                    }

                # 2. Skip if NONE or (TARGET in P1)
                if s1["route"] == "NONE" or (s1["route"] == "TARGET" and not allow_locate):
                    return {
                        **base_rec,
                        "source": "NONE",
                        "relation": "NONE",
                        "anchor_id": None,
                        "anchor2_id": None,
                        "target_id": None,
                        "date_type": "none",
                        "temporal": False,
                        "start": None,
                        "end": None,
                        "valid": s1["valid"],
                        "attempts": s1["attempts"],
                        "stage2_called": False,
                        "prompt_tokens": s1["prompt_tokens"],
                        "completion_tokens": s1["completion_tokens"],
                        "llm_ms": s1["llm_ms"],
                        "timeline_ms": 0.0,
                    }

                # 3. Call Stage 2 (Timeline-first, Query right before Output per Codex tip!)
                bundle = tl[tl_kind]
                if s1["route"] == "ANCHOR":
                    sys_p, sch, psha, ssha = p_anc, s_anc, p_anc_sha, s_anc_sha
                    umsg = (
                        f"Reference Date: {tl['reference_date_wd']}\n\n"
                        f"Event Timeline:\n{bundle['text']}\n\n"
                        f"Query: {tl['question']}\n"
                        f"Anchor Cue: {s1['cue']}\n"
                        "Output:"
                    )
                    vfn = lambda o: validate_stage2_anchor(o, bundle["items"], allow_target=allow_tight)
                else:
                    # route == "TARGET" and allow_locate
                    sys_p, sch, psha, ssha = PROMPT_STAGE2_P2_TARGET, SCHEMA_STAGE2_P2_TARGET, p_tgt_sha, s_tgt_sha
                    umsg = (
                        f"Reference Date: {tl['reference_date_wd']}\n\n"
                        f"Event Timeline:\n{bundle['text']}\n\n"
                        f"Query: {tl['question']}\n"
                        "Output:"
                    )
                    vfn = lambda o: validate_stage2_target(o, bundle["items"])

                usha = sha256_text(umsg)
                cpath = arm_dir / f"{qid.replace(':', '_')}.json"
                cached = None
                if cpath.exists():
                    c = read(cpath)
                    if (
                        c.get("memory_sha") == mem_sha
                        and c.get("prompt_sha") == psha
                        and c.get("schema_sha") == ssha
                        and c.get("user_msg_sha") == usha
                        and c.get("s1_route") == s1["route"]
                        and c.get("s1_cue") == s1["cue"]
                        and c.get("validator_version") == VALIDATOR_VERSION
                        and c.get("model") == MODEL
                    ):
                        cached = c
                if cached is None:
                    res = call_validated_llm(api, sys_p, sch, umsg, vfn, f"{arm}_{qid}")
                    cached = {
                        "id": qid,
                        "arm": arm,
                        "s1_route": s1["route"],
                        "s1_cue": s1["cue"],
                        "model": MODEL,
                        "memory_sha": mem_sha,
                        "prompt_sha": psha,
                        "schema_sha": ssha,
                        "user_msg_sha": usha,
                        "validator_version": VALIDATOR_VERSION,
                        **res,
                    }
                    save(cpath, cached)

                return {
                    **base_rec,
                    "source": cached["source"],
                    "relation": cached["relation"],
                    "anchor_id": cached.get("anchor_id"),
                    "anchor2_id": cached.get("anchor2_id"),
                    "target_id": cached.get("target_id"),
                    "date_type": cached.get("date_type", "none"),
                    "target_etype": cached.get("target_etype"),
                    "temporal": cached["temporal"],
                    "start": cached["start"],
                    "end": cached["end"],
                    "valid": cached["valid"],
                    "attempts": cached["attempts"],
                    "validation_error": cached.get("validation_error"),
                    "stage2_called": True,
                    "prompt_tokens": s1["prompt_tokens"] + cached["prompt_tokens"],
                    "completion_tokens": s1["completion_tokens"] + cached["completion_tokens"],
                    "stage2_prompt_tokens": cached["prompt_tokens"],
                    "llm_ms": round(s1["llm_ms"] + cached["llm_ms"], 2),
                    "timeline_ms": bundle["ms"],
                }

            t1 = perf_counter()
            with ThreadPoolExecutor(12) as pool:
                arm_records = list(pool.map(run_s2, target_qids))
            m1.write_atomic(OUT / f"parses_{arm}_{subset}.jsonl", map(m1.json_line, arm_records))

            s2_called = [r for r in arm_records if r["stage2_called"]]
            trig = [r for r in arm_records if r["temporal"]]
            s2_retries = sum(r["attempts"] > 1 for r in s2_called)
            s2_invalid = sum(not r["valid"] for r in s2_called)
            print(
                f"  [{arm:<8}] s2_called={len(s2_called):3d} | trig={len(trig):3d} ({100*len(trig)/len(arm_records):5.1f}%) "
                f"| s2_retry={s2_retries:2d} | s2_inv={s2_invalid:2d} | src={dict(Counter(r['source'] for r in trig))} "
                f"| dt={dict(Counter(r['date_type'] for r in trig))} "
                f"| s2_ptok={mean(r['stage2_prompt_tokens'] for r in s2_called) if s2_called else 0:.0f} "
                f"| wall={perf_counter()-t1:.1f}s",
                flush=True,
            )


# ============================================================================
# Stage 2: Offline Retrieval Comparison, Decompositions & Audit
# ============================================================================

def load_ce_v2(target_qids, arm_parses, rule_rows, off_rows, groups):
    """Reuse window-agnostic CE scores from v1 cache + score any newly needed (qid, block_idx)."""
    rule_map = {r["id"]: r for r in rule_rows}
    users_sorted = sorted(groups, key=int)
    blocks_by_user = {u: sorted(groups[u], key=lambda b: b[0]["block_id"]) for u in users_sorted}
    intervals_by_user = {u: [extract_block_intervals(b[1]) for b in blocks_by_user[u]] for u in users_sorted}

    ce_dir = OUT / "ce_scores_by_block"
    ce_dir.mkdir(exist_ok=True, parents=True)
    v1_ce_dir = V1_OUT / "ce_scores_by_block"
    v1_rank_dir = V1_OUT / "base_rankings"
    rank_dir = OUT / "base_rankings"
    rank_dir.mkdir(exist_ok=True, parents=True)
    idx_dir = OUT / "d_index"
    idx_dir.mkdir(exist_ok=True, parents=True)

    ranker = encoder = None
    dialogues = {}

    def get_dialogue(u: str):
        nonlocal ranker, encoder
        if u not in dialogues:
            if ranker is None:
                ranker = htm.offline.LocalReranker(BASE / "ms-marco-MiniLM-L6-v2", "cpu", 16)
                encoder = htm.DenseEncoder(BASE / "all-MiniLM-L6-v2", "cpu")
            dialogues[u] = htm.Dialogue(blocks_by_user[u], ranker, "d", idx_dir / f"{u}.sqlite", encoder)
        return dialogues[u]

    base_ranks: Dict[str, dict] = {}
    by_user_q: Dict[str, List[str]] = {}
    for q in target_qids:
        by_user_q.setdefault(rule_map[q]["user"], []).append(q)

    for u in sorted(by_user_q, key=int):
        bs = blocks_by_user[u]
        full = set(range(len(bs)))
        for qid in by_user_q[u]:
            fname = f"{qid.replace(':', '_')}.json"
            if (rank_dir / fname).exists():
                base_ranks[qid] = read(rank_dir / fname)
            elif (v1_rank_dir / fname).exists():
                base_ranks[qid] = read(v1_rank_dir / fname)
            else:
                dlg = get_dialogue(u)
                q = rule_map[qid]["question"]
                lex = dlg.bm25.rank(q, full)
                ev_s = dlg.events.vectors @ encoder.encode([q])[0]
                den = dlg.events.dense_blocks(ev_s, full, ())
                pref = lex[:20]
                den_after = [i for i in den if i not in set(pref)]
                cand_off = htm.unique_prefix(40, pref, den_after, lex, sorted(full))
                rec = {"id": qid, "user": u, "lexical_full": lex, "dense_all": den, "cand_off": cand_off}
                save(rank_dir / fname, rec)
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
            fname = f"{qid.replace(':', '_')}.json"
            known: Dict[int, float] = {}
            if (ce_dir / fname).exists():
                known = {int(k): float(v) for k, v in read(ce_dir / fname)["scores"].items()}
            elif (v1_ce_dir / fname).exists():
                known = {int(k): float(v) for k, v in read(v1_ce_dir / fname)["scores"].items()}
            miss = sorted(needed[qid] - known.keys())
            if miss:
                dlg = get_dialogue(u)
                known.update(ranker.score(rule_map[qid]["question"], miss, dlg.windows))
                new_pairs += len(miss)
            # Zero-drift assertion
            cand_off = base_ranks[qid]["cand_off"]
            ord_off = sorted(cand_off, key=known.__getitem__, reverse=True)
            sel_off, _, _ = replay.pack_context(ord_off, bs, htm.offline.BUDGET)
            if [ids[i] for i in sel_off] != off_rows[qid]["context_ids"]:
                raise ValueError(f"Zero-drift check FAILED on {qid}!")
            if miss or not (ce_dir / fname).exists():
                save(ce_dir / fname, {"id": qid, "user": u, "scores": {str(k): float(v) for k, v in sorted(known.items())}})
            ce_scores[qid] = known

    print(f"CE cache ready: {len(ce_scores)} active Qs, {new_pairs} new pairs scored, 100% zero-drift verified.", flush=True)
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
    when_locate_event_only: bool = False,
    all_locate_event_only: bool = False,
    anchor_event_only: bool = False,
) -> dict:
    if lam_map is None:
        lam_map = {
            "QUERY": 6.0,
            "TIMELINE_ANCHOR_OPEN": 6.0,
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
        if use_p and all_locate_event_only and src == "TIMELINE_LOCATE" and p["date_type"] != "event":
            use_p = False
        if use_p and when_locate_event_only and src == "TIMELINE_LOCATE" and PURE_ASK_TIME_RE.search(p["question"]) and p["date_type"] != "event":
            use_p = False
        if use_p and anchor_event_only and src.startswith("TIMELINE_ANCHOR") and p["date_type"] != "event":
            use_p = False

        if not use_p:
            per_q[qid] = {
                "id": qid,
                "user": off_r["user"],
                "kind": off_r["kind"],
                "split": off_r["split"],
                "active": False,
                "source": "NONE",
                "final_complete": off_r["final_complete"],
                "final_recall": off_r["final_recall"],
                "context_ids": off_r["context_ids"],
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
            lam = 0.0 if mode == "s3_no_boost" else lam_map.get(src, 6.0)
            t_s = {i: single_window_temporal_score(u_ivs[i], ws, we, tau=tau, granularity="event")[0] for i in cands}
            ordered = sorted(cands, key=lambda i: (-(ce[i] + lam * t_s[i]), -ce[i], i))

        sel, _, _ = replay.pack_context(ordered, bs, htm.offline.BUDGET)
        fc, fr = replay.coverage("locomo", rule_map[qid]["gold_sources"], sel, bs)
        per_q[qid] = {
            "id": qid,
            "user": u,
            "kind": off_r["kind"],
            "split": off_r["split"],
            "active": True,
            "source": src,
            "final_complete": fc,
            "final_recall": fr,
            "context_ids": [ids[i] for i in sel],
        }

    def sum_q(qlist):
        lab = [per_q[q] for q in qlist if per_q[q]["final_complete"] is not None]
        fc = sum(bool(x["final_complete"]) for x in lab)
        rec = 100.0 * mean(x["final_recall"] for x in lab) if lab else 0.0
        vs_off = Counter((bool(off_rows[x["id"]]["final_complete"]), bool(x["final_complete"])) for x in lab)
        vs_rs = Counter((bool(soft_rule_ret[x["id"]]["final_complete"]), bool(x["final_complete"])) for x in lab)
        return {
            "n": len(qlist),
            "labeled": len(lab),
            "fc": fc,
            "fc_pct": 100.0 * fc / len(lab) if lab else 0.0,
            "recall_pct": rec,
            "vs_off": f"+{vs_off[False,True]}/-{vs_off[True,False]} ({vs_off[False,True]-vs_off[True,False]:+d})",
            "vs_rs": f"+{vs_rs[False,True]}/-{vs_rs[True,False]} ({vs_rs[False,True]-vs_rs[True,False]:+d})",
        }

    dev_ids = [q for q in target_qids if off_rows[q]["split"] == "development"]
    hold_ids = [q for q in target_qids if off_rows[q]["split"] == "holdout"]
    temp_ids = [q for q in target_qids if off_rows[q]["kind"] == "temporal"]

    return {
        "name": name,
        "mode": mode,
        "active": active_cnt,
        "empty_hard": empty_hard,
        "all": sum_q(target_qids),
        "dev": sum_q(dev_ids),
        "holdout": sum_q(hold_ids),
        "temporal": sum_q(temp_ids),
        "per_q": per_q,
    }


def stage_offline(subset: str, arms: Sequence[str]):
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    llm_lite_ret = {r["id"]: r for r in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")}
    target_qids, strata = select_target_qids(rule_rows, refs, subset)

    arm_parses = {a: {r["id"]: r for r in m1.read_rows(OUT / f"parses_{a}_{subset}.jsonl")} for a in arms}

    # 1. Stage-1 Route breakdown by stratum
    print("\n=== 1. Stage-1 P0 Route Breakdown by Stratum ===")
    for st in ("regression", "explicit_rel", "anchor_complex", "when_other", "non_temporal"):
        sq = [q for q in target_qids if strata[q] == st]
        if not sq:
            continue
        rc = Counter(arm_parses["p0"][q]["s1_route"] for q in sq)
        print(f"  {st:<15} (n={len(sq):3d}): {dict(rc)}")

    # 2. Regression QID audit
    print("\n=== 2. 11 Regression QIDs Audit (v2) ===")
    for qid in REGRESSION_QIDS:
        if qid not in arm_parses["p0"]:
            continue
        r = rule_map[qid]
        p0 = arm_parses["p0"][qid]
        print(f"\n[{qid}] ({r['kind']}, ref={refs[r['user']].date().isoformat()}) {r['question']}")
        print(f"  S1 route={p0['s1_route']} cue={p0['s1_cue']!r}")
        for a in arms:
            p = arm_parses[a][qid]
            ids_s = f" ids=({p.get('anchor_id')},{p.get('anchor2_id')},{p.get('target_id')}) dt={p.get('date_type')}" if p.get("stage2_called") else ""
            print(f"    {a:<9}: {p['source']:<24} [{p['start']}, {p['end']}]{ids_s}")

    # 3. Verify 100% QUERY invariance & 0% P1 When-leakage
    p0_q = [q for q in target_qids if arm_parses["p0"][q]["s1_route"] == "QUERY"]
    for a in arms:
        if a == "p0":
            continue
        same = sum(
            (arm_parses[a][q]["start"], arm_parses[a][q]["end"], arm_parses[a][q]["source"])
            == (arm_parses["p0"][q]["start"], arm_parses["p0"][q]["end"], "QUERY")
            for q in p0_q
        )
        assert same == len(p0_q), f"QUERY invariance violated on {a}: {same}/{len(p0_q)}"
    when_qs = [q for q in target_qids if strata[q] == "when_other"]
    for a in ("p1_block", "p1_flat"):
        if a in arm_parses:
            w_trig = [q for q in when_qs if arm_parses[a][q]["temporal"]]
            print(f"\nP1 When-other check [{a}]: triggered={len(w_trig)}/{len(when_qs)} -> {[(q, arm_parses[a][q]['s1_route'], arm_parses[a][q]['s1_cue']) for q in w_trig]}")

    # 4. Build CE & run unified offline comparisons
    blocks_by_user, intervals_by_user, base_ranks, ce_scores = load_ce_v2(
        target_qids, arm_parses, rule_rows, off_rows, groups
    )

    def show_base(label, rmap):
        lab = [rmap[q] for q in target_qids if rmap[q]["final_complete"] is not None]
        fc = sum(bool(x["final_complete"]) for x in lab)
        rec = 100.0 * mean(x["final_recall"] for x in lab)
        tl = [x for x in lab if x["kind"] == "temporal"]
        tfc = sum(bool(x["final_complete"]) for x in tl)
        print(f"  {label:<32} | act=  —  | FC={fc:4d}/{len(lab)} ({100*fc/len(lab):5.2f}%) | Rec={rec:5.2f}% | Temp={tfc:3d}/{len(tl)}")

    print(f"\n=== 3. Offline Retrieval Comparison on {subset} (n={len(target_qids)}, unified λ=6.0, τ=14d) ===")
    show_base("Baseline: D-No-Time", off_rows)
    show_base("Baseline: D-Rule-Soft-S3", soft_rule_ret)
    show_base("Baseline: LLM-LITE-Soft-S3", llm_lite_ret)

    summary_rows = []
    per_arm_s3 = {}
    for a in arms:
        for m in ("s3", "s2", "hard"):
            res = eval_variant(
                f"{a} [{m}]", target_qids, arm_parses[a], rule_map, off_rows, soft_rule_ret,
                blocks_by_user, intervals_by_user, base_ranks, ce_scores, mode=m
            )
            if m == "s3":
                per_arm_s3[a] = res["per_q"]
            summary_rows.append({k: v for k, v in res.items() if k != "per_q"})
            al, tm = res["all"], res["temporal"]
            extra = f"empty={res['empty_hard']}" if m == "hard" else ""
            print(
                f"  {res['name']:<32} | act={res['active']:4d} | FC={al['fc']:4d}/{al['labeled']} ({al['fc_pct']:5.2f}%) "
                f"| Rec={al['recall_pct']:5.2f}% | Temp={tm['fc']:3d}/{tm['labeled']} "
                f"| vsOff={al['vs_off']:<12} | vsRS={al['vs_rs']:<12} {extra}"
            )

        if a.startswith("p2_"):
            for tag, allow, w_ev, a_ev in [
                (f"{a}_P2a(anchorOnly) [s3]", {"QUERY", "TIMELINE_ANCHOR_OPEN", "TIMELINE_ANCHOR_BETWEEN", "TIMELINE_ANCHOR_TIGHT"}, False, False),
                (f"{a}_evWhenLoc [s3]", None, True, False),
                (f"{a}_evAllLoc [s3]", None, False, True),
            ]:
                res = eval_variant(
                    tag, target_qids, arm_parses[a], rule_map, off_rows, soft_rule_ret,
                    blocks_by_user, intervals_by_user, base_ranks, ce_scores,
                    mode="s3", allow_sources=allow, when_locate_event_only=w_ev, all_locate_event_only=a_ev,
                )
                summary_rows.append({k: v for k, v in res.items() if k != "per_q"})
                al, tm = res["all"], res["temporal"]
                print(
                    f"  {res['name']:<32} | act={res['active']:4d} | FC={al['fc']:4d}/{al['labeled']} ({al['fc_pct']:5.2f}%) "
                    f"| Rec={al['recall_pct']:5.2f}% | Temp={tm['fc']:3d}/{tm['labeled']} "
                    f"| vsOff={al['vs_off']:<12} | vsRS={al['vs_rs']:<12}"
                )

    # 5. Paired gains/losses vs P0 (shows pure marginal effect of Timeline!)
    print("\n=== 4. Marginal FC Gains/Losses vs P0 [s3] ===")
    p0_pq = per_arm_s3["p0"]
    for a in arms:
        if a == "p0":
            continue
        pq = per_arm_s3[a]
        gs = [q for q in target_qids if not p0_pq[q]["final_complete"] and pq[q]["final_complete"]]
        ls = [q for q in target_qids if p0_pq[q]["final_complete"] and not pq[q]["final_complete"]]
        print(f"  {a:<9} vs p0: +{len(gs)}/-{len(ls)} ({len(gs)-len(ls):+d})")
        for q in gs:
            p = arm_parses[a][q]
            print(f"    GAIN [{q}] ({strata[q]}) {p['source']} dt={p['date_type']} [{p['start']},{p['end']}] | {rule_map[q]['question']}")
        for q in ls:
            p = arm_parses[a][q]
            print(f"    LOSS [{q}] ({strata[q]}) {p['source']} dt={p['date_type']} [{p['start']},{p['end']}] | {rule_map[q]['question']}")

    save(OUT / f"offline_report_{subset}.json", {"subset": subset, "n": len(target_qids), "summary": summary_rows})


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parse", "offline"))
    parser.add_argument("--subset", choices=("diag", "full"), default="diag")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    args = parser.parse_args()

    if args.stage == "parse":
        stage_parse(args.subset, args.arms)
    elif args.stage == "offline":
        stage_offline(args.subset, args.arms)


if __name__ == "__main__":
    main()
