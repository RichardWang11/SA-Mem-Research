"""Single-window temporal query parsing comparison on LoCoMo D (new M1 memory, 1,540 Qs).

Clean, rule-free, head-to-head comparison of 5 arms under unified gpt-4o-mini-2024-07-18:
  - p0       : No-Timeline pure LLM single-window parser (Query + Reference Date only)
  - p1_block : Strategy 1 (Constraint-Based) + Block-aggregated Timeline (budget=25 items)
  - p1_flat  : Strategy 1 (Constraint-Based) + Flat Event Timeline (budget=25 items)
  - p2_block : Strategy 2 (Evidence-Target Localization) + Block-aggregated Timeline (same frozen input as p1_block)
  - p2_flat  : Strategy 2 (Evidence-Target Localization) + Flat Event Timeline (same frozen input as p1_flat)

Key methodological safeguards (incorporating GPT/Codex review):
  1. Zero FastParser pre-routing, zero DateResolver regex post-processing, zero leakage.
  2. Strict JSON Schema with verifiable timeline item IDs (E1..En) + date_type tracking;
     strict validation (no start/end swapping to hide bugs; invalid outputs retried once,
     then fallback to No-Time and counted as parse errors).
  3. Schema separates TIMELINE_ANCHOR_OPEN, TIMELINE_ANCHOR_TIGHT (P2a), and TIMELINE_LOCATE (P2b),
     enabling zero-cost offline decomposition of P2 into P2a / P2b-When / P2b-NonWhen / event-only.
  4. Unified RANGE interval overlap semantics across all arms and Hard/Soft-S3/Soft-S2.
  5. Clean window-agnostic CE cache keyed purely by (qid, block_idx) with zero-drift verification
     against D-No-Time; parse caches keyed by memory/prompt/timeline hashes.
  6. Supports --subset diag (211-Q stratified diagnostic set including all 11 regression cases)
     and --subset full (all 1,540 Qs), with 100% cache reuse from diag -> full.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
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
    OUT as SOFT_CACHE_ROOT,
    extract_block_intervals,
    interval_gap_days,
    load_inputs,
    parse_iso_date,
)
from experiments.locomo_d_tider import classify_tier

OUT = SOURCE.with_name("locomo_d_single_window")
SOFT_RULE_ROOT = SOURCE.with_name("locomo_d_soft_s3")
LLM_ONLY_ROOT = SOURCE.with_name("locomo_d_llm_only")
MODEL = qa.old.MODEL
replay = htm.replay

TIMELINE_BUDGET_ITEMS = 25
BLOCK_TOP_K = 15

ALL_ARMS = ("p0", "p1_block", "p1_flat", "p2_block", "p2_flat")

REGRESSION_QIDS = [
    "0:0",
    "0:11",
    "2:107",
    "2:143",
    "3:117",
    "3:136",
    "4:91",
    "5:59",
    "5:81",
    "5:115",
    "7:108",
]

WHEN_START_RE = re.compile(r"^\s*when\b", re.I)
PURE_ASK_TIME_RE = re.compile(
    r"^\s*(?:when\b|what\s+(?:year|month|day|date|time)\b|"
    r"which\s+(?:year|month|week|day|date)\b|in\s+which\s+(?:year|month|week)\b|"
    r"how\s+(?:long|many\s+(?:days?|weeks?|months?|years?))\b)",
    re.I,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ============================================================================
# Prompts & Strict JSON Schemas (All few-shot examples are 100% synthetic)
# ============================================================================

SHARED_CALENDAR_RULES = """# Calendar & Boundary Rules (Apply Consistently)
- Output AT MOST ONE inclusive window [start, end] with real valid ISO dates (YYYY-MM-DD) and start <= end.
- Use null for unbounded endpoints; NEVER invent fake bounds like 1900-01-01 or 2099-12-31.
- Exact day ("on May 3, 2023"): start="2023-05-03", end="2023-05-03".
- Whole month ("in June 2023"): start="2023-06-01", end="2023-06-30".
- Early / mid / late month (non-overlapping): early=01..10, mid=11..20, late=21..month_end.
- Weeks inside a named month: first week=01..07, second week=08..14, third week=15..21, fourth week=22..28, last week=last 7 days of that month.
- Whole year ("in 2022"): start="2022-01-01", end="2022-12-31".
- Seasons: spring=Mar-May, summer=Jun-Aug, fall/autumn=Sep-Nov, winter=Dec-Feb (cross-year, e.g., winter 2022-2023 = 2022-12-01..2023-02-28). "last <season>" means the most recent COMPLETED season before Reference Date.
- "last week" = previous full Monday..Sunday; "last month" = previous full calendar month; "last year" = previous full calendar year.
- "recently" / "lately" (when no more specific month/date is given): 30-day inclusive window [RefDate - 29 days, RefDate]. If combined with a specific month/date (e.g., "recently in May 2022"), prioritize the specific month/date.
- "N months ago": that calendar month; "N years ago" (approximate): calendar year (RefYear - N), i.e., [YYYY-01-01, YYYY-12-31].
- Relative offset from an explicit date: compute the TARGET date, NOT the anchor date!
  * "two weeks before 2024-08-11" -> ["2024-07-28", "2024-07-28"].
  * Strict weekday before/after a date: "the Saturday after 2024-10-26 (Saturday)" -> next Saturday "2024-11-02" (+7 days when anchor is already that weekday); "the Monday before 2024-07-22 (Monday)" -> "2024-07-15" (-7 days).
- Date scope & direction MUST be preserved (do NOT blindly collapse an anchored explicit date into a single day!):
  * "after <event> on 2024-02-09" -> start="2024-02-09", end=null (inclusive recall-friendly lower bound; preserves the "after" direction!).
  * "before <event> on 2024-02-09" -> start=null, end="2024-02-09" (preserves the "before" direction!).
  * "after <event> in August 2024" -> the August 2024 date modifies the anchor event, NOT the target event! Use start="2024-08-01", end=null (or if anchored via timeline to that event's end date Xe, [Xe, null]).
  * "as of <date/month>" or "by <date/month>": start=null, end=end_of_that_date_or_month (keeps earlier historical evidence eligible).
  * "as mentioned on <date>": refers to the conversation date -> [date, date].
- Incomplete date missing a year (e.g., "in July"): use the most recent occurrence on or before Reference Date, keeping the full period.
- Explicit span between two dates/months (e.g., "between August and November 2024"): single enclosing span ["2024-08-01", "2024-11-30"]."""

PROMPT_P0 = f"""You are a temporal query parser for a long-term conversational memory retrieval system.
Given a Reference Date and a User Query, determine whether the query contains a resolvable temporal constraint and output ONE inclusive ISO date window [start, end] (YYYY-MM-DD or null).

# Decision Rules

## 1. Resolvable Query-Self-Contained Time -> temporal=true
Set temporal=true when the query itself contains:
- An explicit date, month, year, week, or date range (including anchored explicit dates like "after her trip on 2024-02-09", "by July 10, 2024", "as of November 2024", "as mentioned on 3 June, 2024", "two weeks before August 11, 2024") -> source="QUERY_EXPLICIT".
- A relative time expression resolvable from Reference Date (e.g., "yesterday", "last week", "last month", "last year", "4 years ago", "last summer", "recently") -> source="QUERY_RELATIVE".
- Even if the query asks about a plan, intention, count, or state tied to a specific past date (e.g., "What did Sam plan to do on 7 July, 2024?", "How many races had Sam won by July 10, 2024?"), set temporal=true using that calendar constraint.
- Even if a question starts with "When", if it contains an independent explicit/relative constraint (e.g., "When did Sam go hiking in June?", "When did Sam meet his coach after his trip in August 2024?"), set temporal=true using ONLY that independent constraint.

## 2. Abstention -> temporal=false, source="NONE", start=null, end=null
Set temporal=false when:
- The query has NO temporal constraint.
- Pure asking-for-time question ("When did X happen?", "What date was X?", "How long...") WITHOUT an independent explicit/relative calendar constraint.
- Event-anchored constraints with NO calendar date in the query (e.g., "after the conference", "before adopting his cat", "during his trip to Japan"): since no event timeline is provided, set temporal=false.
- Habitual, recurring, general, or hypothetical clauses without a calendar date ("when she feels anxious", "while living in the city").

{SHARED_CALENDAR_RULES}

# Synthetic Examples

Example 1 (Explicit date)
Reference Date: 2024-09-10
Query: Who did Alice meet for lunch on April 4, 2024?
Output:
{{"source":"QUERY_EXPLICIT","temporal":true,"start":"2024-04-04","end":"2024-04-04"}}

Example 2 (Explicit date as an "after" anchor -> PRESERVE direction!)
Reference Date: 2024-09-10
Query: What new habit did Alice adopt after her workshop on March 12, 2024?
Output:
{{"source":"QUERY_EXPLICIT","temporal":true,"start":"2024-03-12","end":null}}

Example 3 (Relative offset from explicit date -> compute TARGET date)
Reference Date: 2024-09-10
Query: What book did Bob buy two weeks before June 15, 2024?
Output:
{{"source":"QUERY_EXPLICIT","temporal":true,"start":"2024-06-01","end":"2024-06-01"}}

Example 4 ("by / as of" historical cutoff -> [null, end])
Reference Date: 2024-09-10
Query: How many marathons had Bob finished by May 20, 2024?
Output:
{{"source":"QUERY_EXPLICIT","temporal":true,"start":null,"end":"2024-05-20"}}

Example 5 (Relative expression from Reference Date)
Reference Date: 2024-09-10
Query: Which city did Alice move from 3 years ago?
Output:
{{"source":"QUERY_RELATIVE","temporal":true,"start":"2021-01-01","end":"2021-12-31"}}

Example 6 (Undated event anchor -> temporal=false without timeline)
Reference Date: 2024-09-10
Query: What did Bob do after his trip to Kyoto?
Output:
{{"source":"NONE","temporal":false,"start":null,"end":null}}

Example 7 (Pure "When" question without independent calendar constraint -> temporal=false)
Reference Date: 2024-09-10
Query: When did Alice join the pottery studio?
Output:
{{"source":"NONE","temporal":false,"start":null,"end":null}}

Return ONLY the JSON object matching the required schema."""


TIMELINE_HEADER_EXPLANATION = """# Event Timeline Format & Date Meaning
The Event Timeline is a partial, noisy retrieved subset of ONE user's memory.
Entries are grouped/ordered by date for readability ONLY — session ordering does NOT guarantee real-world chronological occurrence order!
Each item has a verifiable ID (`E1`, `E2`, ...) and one of three tags:
- `(event YYYY-MM-DD)` or `(event YYYY-MM-DD to YYYY-MM-DD)`: explicit occurrence date extracted for that event.
- `(mentioned YYYY-MM-DD)`: the date of the conversation in which this item was mentioned (NO explicit occurrence date was extracted). IMPORTANT: A mentioned item may refer to a past memory (even years earlier), a current state, or a future plan (`[INTENTION]`) — do NOT assume `mentioned` equals the true occurrence date!
- `(topic_clue, session YYYY-MM-DD) [TOPIC_CLUE]`: coarse topic keywords for a block without extracted events; NEVER treat `[TOPIC_CLUE]` as a verified event occurrence.
Each event also carries its extracted type: `[OCCURRENCE]` (past/happened event), `[INTENTION]` (plan/goal/future intention), `[STATE]` (ongoing state), or `[ATTRIBUTE]` (static fact/trait).
CRITICAL: The timeline is INCOMPLETE. A missing event in the timeline NEVER invalidates an explicit or relative date stated in the query."""


PROMPT_P1 = f"""You are a temporal query parser for a long-term conversational memory retrieval system.
Given a Reference Date, a User Query, and a retrieved Event Timeline, determine whether the query contains a resolvable temporal constraint and output ONE inclusive ISO date window [start, end] (YYYY-MM-DD or null).

{TIMELINE_HEADER_EXPLANATION}

# Decision Priority (FOLLOW STRICTLY IN ORDER)

## Priority 1 — Query-Self-Contained Explicit or Relative Time (DO NOT require timeline match)
If the query itself contains an explicit date/month/year/week/range (including anchored explicit dates like "after her workshop on March 12, 2024", "by May 20, 2024", "as of November 2024", "as mentioned on June 3, 2024", "two weeks before June 15, 2024") OR a relative time resolvable from Reference Date ("last month", "4 years ago", "last summer", "recently"):
- ALWAYS set temporal=true, source="QUERY_EXPLICIT" (or "QUERY_RELATIVE"), anchor_id=null, date_type="none".
- Compute the full calendar window directly from the query and Reference Date (following the Calendar & Boundary Rules below, including preserving "after"/"before"/"by"/"as of" directions!).
- NEVER set temporal=false just because the queried event is missing from the timeline.
- NEVER narrow an explicit month/year/season to a single event date from the timeline (e.g., "in February 2024" MUST be ["2024-02-01", "2024-02-29"]).
- For an incomplete date missing a year (e.g., "in July"), use the most recent occurrence on or before Reference Date (same calendar rule as without timeline) and keep the full month.
- Exception: if the query has "after/before/during <event> in <month/year>" AND the timeline clearly locates that exact anchor event's `[Xs, Xe]` inside that month/year, you may EITHER keep the calendar anchor bound (`QUERY_EXPLICIT`, e.g. `[2024-08-01, null]`) OR cite that exact `anchor_id` (`TIMELINE_ANCHOR_OPEN`, `[Xe, null]`). NEVER collapse an "after <event> in August 2024" query into a closed August-only box!

## Priority 2 — Undated Event-Anchored Time (Use Event Timeline ONLY here)
If the query restricts time relative to a specific past event WITHOUT a calendar date in the query (e.g., "after his trip to Kyoto", "before adopting his cat", "during her summer camp", "while recovering from surgery", "between starting piano and winning the recital"):
1. Search the Event Timeline for the EXACT matching person, action/event, and context. Prefer `(event ...)` + `[OCCURRENCE]` over `(mentioned ...)` when both exist. NEVER use `[TOPIC_CLUE]` as an anchor.
2. Put the matched timeline item's exact ID (e.g. "E7") in `anchor_id`, and set `date_type` to `"event"` if the item has `(event ...)` or `"mentioned"` if it only has `(mentioned ...)`.
3. Convert the anchor [Xs, Xe] (or single date Xd where Xs=Xe=Xd) into ONE inclusive window:
   - "during X" / "while X" / "at X" / "when X happened": start=Xs, end=Xe
   - "after X" / "since X" / "following X" / "right after X": start=Xe, end=null
   - "before X" / "prior to X" / "until X": start=null, end=Xs
   - "from X to Y" / "between X and Y": start=Xs, end=Ye (must satisfy start <= end)
4. Set source="TIMELINE_ANCHOR_OPEN" and temporal=true.
5. If the referenced anchor event is absent from the timeline, only matches a `[TOPIC_CLUE]`, or is ambiguous across multiple distinct occurrences (e.g., two different trips with no disambiguating cue), abstain: source="NONE", anchor_id=null, date_type="none", temporal=false, start=null, end=null.

## Priority 3 — Strict Abstention (temporal=false, source="NONE", anchor_id=null, date_type="none", start=null, end=null)
Set temporal=false when:
1. The query has NO temporal constraint.
2. Pure asking-for-time question ("When did X happen?", "What date/month/year was X?", "How long...") WITHOUT an independent second time constraint or anchor event. NEVER copy target event X's own date from the timeline!
   - Counter-example (IS temporal=true): "When did Bob meet his coach after returning from Kyoto?" has an independent anchor ("returning from Kyoto") -> use ONLY [Xe, null] with the Kyoto item's `anchor_id`, NEVER narrow to the meeting date.
   - Counter-example (IS temporal=true): "When did Alice go camping in June?" has an independent explicit month ("in June") -> `QUERY_EXPLICIT`, full month ["2024-06-01", "2024-06-30"].
3. Habitual, recurring, general, or hypothetical clauses ("when she gets stressed", "while working in the city", "what career might Bob pursue after retiring").
4. An event anchor that cannot be reliably located in the timeline.

{SHARED_CALENDAR_RULES}

# Synthetic Examples

Example 1 (Explicit date NOT in timeline -> STILL temporal=true)
Reference Date: 2024-09-10
Query: Who did Alice meet for lunch on April 4, 2024?
Event Timeline:
[Session 2024-02-10]
  E1 | (event 2024-02-09) [OCCURRENCE] Alice volunteered at a food bank.
Output:
{{"source":"QUERY_EXPLICIT","anchor_id":null,"date_type":"none","temporal":true,"start":"2024-04-04","end":"2024-04-04"}}

Example 2 (Explicit date with "after" -> PRESERVE direction!)
Reference Date: 2024-09-10
Query: What new habit did Alice adopt after her workshop on March 12, 2024?
Event Timeline:
[Session 2024-03-14]
  E1 | (event 2024-03-12) [OCCURRENCE] Alice attended a mindfulness workshop.
Output:
{{"source":"QUERY_EXPLICIT","anchor_id":null,"date_type":"none","temporal":true,"start":"2024-03-12","end":null}}

Example 3 (Explicit month with single timeline event -> KEEP full month!)
Reference Date: 2024-09-10
Query: Why did Alice visit the library in February 2024?
Event Timeline:
[Session 2024-02-08]
  E1 | (event 2024-02-07) [OCCURRENCE] Alice borrowed an architecture book at the library.
Output:
{{"source":"QUERY_EXPLICIT","anchor_id":null,"date_type":"none","temporal":true,"start":"2024-02-01","end":"2024-02-29"}}

Example 4 (Relative expression from Reference Date)
Reference Date: 2024-09-10
Query: Which city did Alice move from 3 years ago?
Event Timeline:
[Session 2024-05-02]
  E1 | (mentioned 2024-05-02) [STATE] Alice talked about moving from her hometown years ago.
Output:
{{"source":"QUERY_RELATIVE","anchor_id":null,"date_type":"none","temporal":true,"start":"2021-01-01","end":"2021-12-31"}}

Example 5 (Undated event anchor -> TIMELINE_ANCHOR_OPEN with verifiable ID)
Reference Date: 2024-09-10
Query: When did Bob visit his sister after his trip to Kyoto?
Event Timeline:
[Session 2024-05-20]
  E1 | (event 2024-05-12 to 2024-05-18) [OCCURRENCE] Bob traveled to Kyoto for a week.
[Session 2024-06-05]
  E2 | (mentioned 2024-06-05) [OCCURRENCE] Bob visited his sister in Seattle.
Output:
{{"source":"TIMELINE_ANCHOR_OPEN","anchor_id":"E1","date_type":"event","temporal":true,"start":"2024-05-18","end":null}}

Example 6 (Undated event anchor using mentioned date -> date_type="mentioned")
Reference Date: 2024-09-10
Query: What did Bob buy after finishing the carpentry course?
Event Timeline:
[Session 2024-07-03]
  E1 | (mentioned 2024-07-03) [OCCURRENCE] Bob finished his weekend carpentry course.
Output:
{{"source":"TIMELINE_ANCHOR_OPEN","anchor_id":"E1","date_type":"mentioned","temporal":true,"start":"2024-07-03","end":null}}

Example 7 (Pure "When" question -> temporal=false, NEVER copy answer date!)
Reference Date: 2024-09-10
Query: When did Alice join the pottery studio?
Event Timeline:
[Session 2024-04-02]
  E1 | (event 2024-04-01) [OCCURRENCE] Alice joined a local pottery studio.
Output:
{{"source":"NONE","anchor_id":null,"date_type":"none","temporal":false,"start":null,"end":null}}

Example 8 (Habitual/hypothetical clause -> temporal=false)
Reference Date: 2024-09-10
Query: What does Alice do when she feels overwhelmed at work?
Event Timeline:
[Session 2024-06-11]
  E1 | (mentioned 2024-06-11) [STATE] Alice takes evening walks to decompress from work stress.
Output:
{{"source":"NONE","anchor_id":null,"date_type":"none","temporal":false,"start":null,"end":null}}

Return ONLY the JSON object matching the required schema."""


PROMPT_P2 = f"""You are a temporal localization parser for a soft-weighted conversational memory retrieval system.
Your output window will NOT hard-delete memories; it applies a soft proximity boost (with smooth decay outside the window) while semantic recall still protects other memories.

Given a Reference Date, a User Query, and a retrieved Event Timeline, output ONE compact, high-confidence inclusive ISO date window [start, end] (YYYY-MM-DD or null) where the answer evidence is most likely located, OR abstain (temporal=false).

{TIMELINE_HEADER_EXPLANATION}

# Decision Priority (FOLLOW STRICTLY IN ORDER)

## Priority 1 — Query-Self-Contained Explicit or Relative Time (HIGHEST PRIORITY — NEVER overridden by Priority 4!)
If the query itself contains an explicit date/month/year/week/range (including "after <event> on 2024-03-12", "by May 20, 2024", "as of November 2024", "as mentioned on June 3, 2024", "two weeks before June 15, 2024") OR a relative time resolvable from Reference Date ("last month", "4 years ago", "last summer", "recently"):
- ALWAYS set temporal=true, source="QUERY_EXPLICIT" (or "QUERY_RELATIVE"), anchor_id=null, target_id=null, date_type="none".
- Compute the full calendar window directly from the query and Reference Date (preserving "after"/"before"/"by"/"as of" directions; NEVER narrow an explicit month/year/season to a single day in the timeline; NEVER abstain because the event is missing from the timeline).
- Even if the query asks a count, plan, or state (e.g., "How many races had Bob won by May 20, 2024?"), Priority 1 ALWAYS applies.

## Priority 2 — Event-Anchored Localization (Tighten ONLY with Two Verifiable IDs, Else Fall Back to Open)
If the query constrains time relative to a specific undated past anchor event X ("after X", "before X", "during X", "while X", "between X and Y"):
1. Locate the exact anchor item X in the timeline (matching person + event; NEVER use `[TOPIC_CLUE]`). Put its ID in `anchor_id`.
2. Decide between open anchor (`TIMELINE_ANCHOR_OPEN`) and tightened anchor (`TIMELINE_ANCHOR_TIGHT`):
   - "during X" / "while X" / "at X": source="TIMELINE_ANCHOR_OPEN", target_id=null, window=[Xs, Xe].
   - "between X and Y" / "from X to Y": if both X and Y are uniquely located with Xs <= Ye, set source="TIMELINE_ANCHOR_TIGHT", anchor_id=X_id, target_id=Y_id, window=[Xs, Ye].
   - "after X" / "since X" / "following X":
     * Set source="TIMELINE_ANCHOR_TIGHT" ONLY IF the timeline contains a UNIQUE, unmistakable follow-up target event Y answering the question with date Yd >= Xe (matching person, action/object, and real vs planned status). Set anchor_id=X_id, target_id=Y_id, window=[Xe, Yd].
     * Otherwise (no clear unique follow-up, or broad "everything since X"), fall back to source="TIMELINE_ANCHOR_OPEN", target_id=null, window=[Xe, null].
   - "before X" / "prior to X" / "until X":
     * Set source="TIMELINE_ANCHOR_TIGHT" ONLY IF the timeline contains a UNIQUE prior target event Y answering the question with date Yd <= Xs. Set anchor_id=X_id, target_id=Y_id, window=[Yd, Xs].
     * Otherwise fall back to source="TIMELINE_ANCHOR_OPEN", target_id=null, window=[null, Xs].
3. Set `date_type` accurately: `"event"` if all cited item(s) have `(event ...)`, `"mentioned"` if all cited item(s) only have `(mentioned ...)`, `"mixed"` if one is `(event ...)` and the other is `(mentioned ...)`.
4. If anchor X cannot be uniquely located in the timeline, abstain (go to Priority 4).

## Priority 3 — Direct Single-Event Evidence Localization (`TIMELINE_LOCATE`, STRICT HIGH-CONFIDENCE ONLY!)
When the query has NO explicit/relative date and NO undated anchor event (including "When did X happen?" or specific single-episode "What/Where/Who/Why..." questions), you MAY set source="TIMELINE_LOCATE", anchor_id=null, target_id=<item_id>, temporal=true ONLY IF ALL conditions hold:
1. The query unambiguously asks about ONE localized historical episode/event (NOT a static trait/job/hobby, habit, general opinion, hypothetical, or multi-period count/list/evolution).
2. The Event Timeline contains a UNIQUE, exact match on person + action + object + reality status (`[OCCURRENCE]` vs `[INTENTION]`), NOT merely a loosely related topic or `[TOPIC_CLUE]`. If two or more conflicting dates exist for the same event or the match is uncertain, you MUST abstain!
3. Special safeguard for pure asking-for-time questions ("When did X happen?", "What date was X?"):
   - Prefer ONLY items with an explicit `(event ...)` date (`date_type="event"`).
   - If the only matching item has `(mentioned ...)` without an explicit event date, you MUST check whether the item itself states a present/same-session event vs a vague reminiscence/plan; if uncertain whether the mention date is close to the occurrence date, abstain!
4. Set window=[Ys, Ye] to the cited `target_id`'s date (or range), and set `date_type` to `"event"` or `"mentioned"`.

## Priority 4 — Mandatory Abstention for Direct Localization (temporal=false, source="NONE", anchor_id=null, target_id=null, date_type="none", start=null, end=null)
When Priority 1 and Priority 2 do NOT apply, you MUST abstain if ANY of the following holds:
1. Static/timeless facts, personality traits, ongoing hobbies, careers, preferences, or general beliefs (e.g., "What are Alice's hobbies?", "What is Bob's favorite novel?").
2. Aggregative, cumulative, counting, or multi-period questions whose evidence spans multiple sessions (e.g., "How many times has Alice gone camping?", "Which countries has Bob visited?").
3. Habitual, recurring, or hypothetical questions ("What does Alice do when she feels stressed?", "What career might Bob try next?").
4. Weak/topical match only, `[TOPIC_CLUE]` only, multiple conflicting candidate dates, or uncertain reality status (`[INTENTION]` plan vs `[OCCURRENCE]` completed event).
Abstaining (`temporal=false`) is strictly better than pointing the reranker at the wrong date!

{SHARED_CALENDAR_RULES}

# Synthetic Examples

Example 1 (Explicit date NOT in timeline -> Priority 1 STILL temporal=true)
Reference Date: 2024-09-10
Query: Who did Alice meet for lunch on April 4, 2024?
Event Timeline:
[Session 2024-02-10]
  E1 | (event 2024-02-09) [OCCURRENCE] Alice volunteered at a food bank.
Output:
{{"source":"QUERY_EXPLICIT","anchor_id":null,"target_id":null,"date_type":"none","temporal":true,"start":"2024-04-04","end":"2024-04-04"}}

Example 2 (Explicit "by <date>" count -> Priority 1 applies, NOT blocked by Priority 4!)
Reference Date: 2024-09-10
Query: How many marathons had Bob finished by May 20, 2024?
Event Timeline:
[Session 2024-05-22]
  E1 | (mentioned 2024-05-22) [OCCURRENCE] Bob celebrated finishing his third marathon.
Output:
{{"source":"QUERY_EXPLICIT","anchor_id":null,"target_id":null,"date_type":"none","temporal":true,"start":null,"end":"2024-05-20"}}

Example 3 (Event anchor tightened with TWO verifiable IDs -> TIMELINE_ANCHOR_TIGHT)
Reference Date: 2024-09-10
Query: What did Bob buy after finishing the carpentry course?
Event Timeline:
[Session 2024-07-03]
  E1 | (event 2024-07-01) [OCCURRENCE] Bob completed his carpentry course.
[Session 2024-07-11]
  E2 | (mentioned 2024-07-11) [OCCURRENCE] Bob bought a set of hand chisels for woodworking.
Output:
{{"source":"TIMELINE_ANCHOR_TIGHT","anchor_id":"E1","target_id":"E2","date_type":"mixed","temporal":true,"start":"2024-07-01","end":"2024-07-11"}}

Example 4 (Event anchor WITHOUT clear follow-up -> fall back to TIMELINE_ANCHOR_OPEN)
Reference Date: 2024-09-10
Query: How did Bob change his diet after his knee surgery?
Event Timeline:
[Session 2024-04-15]
  E1 | (event 2024-04-10) [OCCURRENCE] Bob underwent arthroscopic knee surgery.
[Session 2024-06-20]
  E2 | (mentioned 2024-06-20) [STATE] Bob enjoys watching sci-fi documentaries.
Output:
{{"source":"TIMELINE_ANCHOR_OPEN","anchor_id":"E1","target_id":null,"date_type":"event","temporal":true,"start":"2024-04-10","end":null}}

Example 5 (Single-event "When" question with exact (event ...) match -> TIMELINE_LOCATE)
Reference Date: 2024-09-10
Query: When did Alice join the pottery studio?
Event Timeline:
[Session 2024-04-02]
  E1 | (event 2024-04-01) [OCCURRENCE] Alice joined a local pottery studio.
[Session 2024-06-15]
  E2 | (event 2024-06-14) [OCCURRENCE] Alice displayed a ceramic vase at a craft fair.
Output:
{{"source":"TIMELINE_LOCATE","anchor_id":null,"target_id":"E1","date_type":"event","temporal":true,"start":"2024-04-01","end":"2024-04-01"}}

Example 6 (Single-event non-When question with exact match -> TIMELINE_LOCATE)
Reference Date: 2024-09-10
Query: What gift did Alice bring to her cousin's housewarming party?
Event Timeline:
[Session 2024-05-19]
  E1 | (mentioned 2024-05-19) [OCCURRENCE] Alice attended her cousin's housewarming party and brought a handmade ceramic bowl.
Output:
{{"source":"TIMELINE_LOCATE","anchor_id":null,"target_id":"E1","date_type":"mentioned","temporal":true,"start":"2024-05-19","end":"2024-05-19"}}

Example 7 (Aggregative / multi-period question -> MUST abstain)
Reference Date: 2024-09-10
Query: What outdoor activities has Bob done with his friends?
Event Timeline:
[Session 2024-03-10]
  E1 | (mentioned 2024-03-10) [OCCURRENCE] Bob went kayaking with friends.
[Session 2024-07-22]
  E2 | (event 2024-07-20) [OCCURRENCE] Bob went rock climbing with friends.
Output:
{{"source":"NONE","anchor_id":null,"target_id":null,"date_type":"none","temporal":false,"start":null,"end":null}}

Example 8 (Topical overlap only / no exact event match -> MUST abstain)
Reference Date: 2024-09-10
Query: What novel did Alice recommend to Bob?
Event Timeline:
[Session 2024-04-05]
  E1 | (mentioned 2024-04-05) [ATTRIBUTE] Alice loves reading historical fiction novels.
Output:
{{"source":"NONE","anchor_id":null,"target_id":null,"date_type":"none","temporal":false,"start":null,"end":null}}

Return ONLY the JSON object matching the required schema."""


SCHEMA_P0 = {
    "type": "json_schema",
    "json_schema": {
        "name": "single_window_p0",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": ["QUERY_EXPLICIT", "QUERY_RELATIVE", "NONE"]},
                "temporal": {"type": "boolean"},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]},
            },
            "required": ["source", "temporal", "start", "end"],
            "additionalProperties": False,
        },
    },
}

SCHEMA_P1 = {
    "type": "json_schema",
    "json_schema": {
        "name": "single_window_p1",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": ["QUERY_EXPLICIT", "QUERY_RELATIVE", "TIMELINE_ANCHOR_OPEN", "NONE"],
                },
                "anchor_id": {"type": ["string", "null"]},
                "date_type": {"type": "string", "enum": ["event", "mentioned", "none"]},
                "temporal": {"type": "boolean"},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]},
            },
            "required": ["source", "anchor_id", "date_type", "temporal", "start", "end"],
            "additionalProperties": False,
        },
    },
}

SCHEMA_P2 = {
    "type": "json_schema",
    "json_schema": {
        "name": "single_window_p2",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": [
                        "QUERY_EXPLICIT",
                        "QUERY_RELATIVE",
                        "TIMELINE_ANCHOR_OPEN",
                        "TIMELINE_ANCHOR_TIGHT",
                        "TIMELINE_LOCATE",
                        "NONE",
                    ],
                },
                "anchor_id": {"type": ["string", "null"]},
                "target_id": {"type": ["string", "null"]},
                "date_type": {"type": "string", "enum": ["event", "mentioned", "mixed", "none"]},
                "temporal": {"type": "boolean"},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]},
            },
            "required": ["source", "anchor_id", "target_id", "date_type", "temporal", "start", "end"],
            "additionalProperties": False,
        },
    },
}

ARM_META = {
    "p0": ("none", PROMPT_P0, SCHEMA_P0),
    "p1_block": ("block", PROMPT_P1, SCHEMA_P1),
    "p1_flat": ("flat", PROMPT_P1, SCHEMA_P1),
    "p2_block": ("block", PROMPT_P2, SCHEMA_P2),
    "p2_flat": ("flat", PROMPT_P2, SCHEMA_P2),
}


# ============================================================================
# Strict Programmatic Output Validator (NO silent endpoint swapping!)
# ============================================================================

def validate_parse(
    arm: str, obj: dict, timeline_items: Optional[Dict[str, dict]]
) -> Tuple[bool, Optional[str], dict]:
    """Validate model JSON output against strict semantic and referential invariants.

    Returns (is_valid, error_reason, normalized_record).
    """
    src = obj.get("source")
    temporal = bool(obj.get("temporal"))
    s_raw = obj.get("start")
    e_raw = obj.get("end")
    anchor_id = obj.get("anchor_id")
    target_id = obj.get("target_id")
    date_type = obj.get("date_type", "none")

    if not temporal:
        if src != "NONE" or s_raw is not None or e_raw is not None:
            return False, f"non_temporal_inconsistent(src={src},start={s_raw},end={e_raw})", {}
        return True, None, {
            "source": "NONE",
            "anchor_id": None,
            "target_id": None,
            "date_type": "none",
            "temporal": False,
            "start": None,
            "end": None,
        }

    # temporal == True checks
    if src == "NONE":
        return False, "temporal_true_with_source_NONE", {}
    ds = parse_iso_date(s_raw) if s_raw is not None else None
    de = parse_iso_date(e_raw) if e_raw is not None else None
    if s_raw is not None and ds is None:
        return False, f"invalid_start_date({s_raw})", {}
    if e_raw is not None and de is None:
        return False, f"invalid_end_date({e_raw})", {}
    if ds is None and de is None:
        return False, "both_endpoints_null", {}
    if ds is not None and de is not None and ds > de:
        return False, f"start_after_end({ds}>{de})", {}

    # Referential integrity against timeline items
    if arm != "p0":
        tl_map = timeline_items or {}
        if src in ("QUERY_EXPLICIT", "QUERY_RELATIVE"):
            if anchor_id is not None or target_id is not None:
                return False, f"query_source_with_ids({anchor_id},{target_id})", {}
            date_type = "none"
        elif src == "TIMELINE_ANCHOR_OPEN":
            if not anchor_id or anchor_id not in tl_map:
                return False, f"missing_or_unknown_anchor_id({anchor_id})", {}
            if tl_map[anchor_id]["tag"] == "topic_clue":
                return False, f"topic_clue_used_as_anchor({anchor_id})", {}
            actual_dt = tl_map[anchor_id]["tag"]  # "event" or "mentioned"
            date_type = actual_dt
            target_id = None
        elif src == "TIMELINE_ANCHOR_TIGHT":
            if not anchor_id or anchor_id not in tl_map or not target_id or target_id not in tl_map:
                return False, f"missing_or_unknown_tight_ids({anchor_id},{target_id})", {}
            if tl_map[anchor_id]["tag"] == "topic_clue" or tl_map[target_id]["tag"] == "topic_clue":
                return False, f"topic_clue_used_in_tight({anchor_id},{target_id})", {}
            if ds is None or de is None:
                return False, "tight_anchor_missing_closed_bound", {}
            tags = {tl_map[anchor_id]["tag"], tl_map[target_id]["tag"]}
            date_type = next(iter(tags)) if len(tags) == 1 else "mixed"
        elif src == "TIMELINE_LOCATE":
            if not target_id or target_id not in tl_map:
                return False, f"missing_or_unknown_target_id({target_id})", {}
            if tl_map[target_id]["tag"] == "topic_clue":
                return False, f"topic_clue_used_as_locate({target_id})", {}
            date_type = tl_map[target_id]["tag"]
            anchor_id = None

    return True, None, {
        "source": src,
        "anchor_id": anchor_id,
        "target_id": target_id,
        "date_type": date_type,
        "temporal": True,
        "start": ds.isoformat() if ds else None,
        "end": de.isoformat() if de else None,
    }


# ============================================================================
# Dual Timeline Builders (Per-User Isolated, Equal Budget = 25 items)
# ============================================================================

def _extract_user_items(blocks: list) -> Tuple[List[dict], Dict[int, List[int]]]:
    """Extract all event items (+ topic clues for zero-event blocks) for ONE user."""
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
                sort_date = s_str or e_str
                tag = "event"
            elif sess_s:
                dlabel = f"(mentioned {sess_s})"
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
                        "sort_date": sess_s,
                        "tag": "topic_clue",
                        "etype": "TOPIC_CLUE",
                        "dlabel": f"(topic_clue, session {sess_s})",
                        "text": snippet,
                    }
                )
                block_to_items[b_idx].append(idx)
    return items, block_to_items


class UserDualTimelineBuilder:
    """Builds budget-matched (25-item) Block-Aggregated and Flat Event timelines for ONE user."""

    def __init__(self, blocks: list, encoder: htm.DenseEncoder, idx_dir: Path, user: str):
        self.blocks = blocks
        self.n_blocks = len(blocks)
        self.full_blocks = set(range(self.n_blocks))
        self.items, self.block_to_items = _extract_user_items(blocks)
        self.full_items = set(range(len(self.items)))

        # Flat event-level indexes (Dense + BM25 on event descriptions)
        self.item_vecs = encoder.encode([it["text"] for it in self.items])
        self.item_bm25 = htm.BM25(idx_dir / f"u{user}_flat.sqlite", [it["text"] for it in self.items])

        # Block-level indexes (BM25 on raw block dialogue + Event Dense)
        self.block_bm25 = htm.BM25(idx_dir / f"u{user}_block.sqlite", [b[2] for b in blocks])
        self.block_session_dates = []
        for b in blocks:
            ss = parse_iso_date(b[1].get("temporal_index", {}).get("sessionstart_time"))
            self.block_session_dates.append(ss.isoformat() if ss else "9999-99-99")

    def build_both(self, question: str, q_vec: np.ndarray) -> Tuple[dict, dict]:
        t0 = perf_counter()
        item_dense = self.item_vecs @ q_vec

        # ---- Flat Event Timeline (RRF of Item Dense + Item BM25, Top-25) ----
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
                "sort_date": it["sort_date"],
                "session_date": it["session_date"],
            }
        flat_ms = 1000.0 * (perf_counter() - t0)

        # ---- Block-Aggregated Timeline (RRF of Block BM25 + Max Event Dense, Top-15 blocks, capped at 25 items) ----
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

        # Fair round-robin item selection across chosen blocks up to TIMELINE_BUDGET_ITEMS (25)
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
        # Pass 1: top-1 item per block (up to 15)
        for b_idx in chosen_blocks:
            if per_block_ranked[b_idx] and total_picked < TIMELINE_BUDGET_ITEMS:
                picked_by_block[b_idx].append(per_block_ranked[b_idx][0])
                total_picked += 1
        # Pass 2: fill remaining budget by highest relevance across chosen blocks (max 4 per block)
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

        # Sort chosen blocks by session date ascending, emit compact grouped text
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
            # Keep items inside block ordered by their original event_id / sort_date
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
                    "sort_date": it["sort_date"],
                    "session_date": it["session_date"],
                }
        block_ms = 1000.0 * (perf_counter() - t1)

        block_bundle = {
            "text": "\n".join(blk_lines),
            "items": blk_meta,
            "n_items": len(blk_meta),
            "n_blocks": len(blocks_chrono),
            "ms": round(block_ms, 3),
        }
        flat_bundle = {
            "text": "\n".join(flat_lines),
            "items": flat_meta,
            "n_items": len(flat_meta),
            "n_blocks": len({v["block_id"] for v in flat_meta.values()}),
            "ms": round(flat_ms, 3),
        }
        return block_bundle, flat_bundle


# ============================================================================
# Stratified Diagnostic Subset Selection (211 Qs, Deterministic)
# ============================================================================

def select_target_qids(rule_rows: list, refs: dict, subset: str) -> Tuple[List[str], Dict[str, str]]:
    """Return ordered list of target qids and their diagnostic stratum tags."""
    if subset == "full":
        strata = {}
        for r in rule_rows:
            tier, _, _ = classify_tier(r["question"], refs[r["user"]])
            if r["id"] in REGRESSION_QIDS:
                strata[r["id"]] = "regression"
            elif tier == "tier0":
                strata[r["id"]] = "explicit_rel"
            elif tier == "tier1":
                strata[r["id"]] = "anchor_complex"
            elif WHEN_START_RE.search(r["question"]):
                strata[r["id"]] = "when_other"
            else:
                strata[r["id"]] = "non_temporal"
        return [r["id"] for r in rule_rows], strata

    # Stratified 211-Q diagnostic set: 11 regression + 50 tier0 + 60 tier1 + 45 when + 45 non-temporal
    rng = random.Random(20261227)
    chosen: List[str] = []
    chosen_set = set()
    strata: Dict[str, str] = {}

    for qid in REGRESSION_QIDS:
        chosen.append(qid)
        chosen_set.add(qid)
        strata[qid] = "regression"

    buckets: Dict[str, List[str]] = {
        "explicit_rel": [],
        "anchor_complex": [],
        "when_other": [],
        "non_temporal": [],
    }
    for r in rule_rows:
        qid = r["id"]
        if qid in chosen_set:
            continue
        tier, _, _ = classify_tier(r["question"], refs[r["user"]])
        if tier == "tier0":
            buckets["explicit_rel"].append(qid)
        elif tier == "tier1":
            buckets["anchor_complex"].append(qid)
        elif WHEN_START_RE.search(r["question"]):
            buckets["when_other"].append(qid)
        else:
            buckets["non_temporal"].append(qid)

    quotas = {
        "explicit_rel": 50,
        "anchor_complex": 60,
        "when_other": 45,
        "non_temporal": 45,
    }
    for bname, qn in quotas.items():
        pool = list(buckets[bname])
        rng.shuffle(pool)
        for qid in pool[:qn]:
            chosen.append(qid)
            chosen_set.add(qid)
            strata[qid] = bname

    order_idx = {r["id"]: i for i, r in enumerate(rule_rows)}
    chosen.sort(key=lambda q: order_idx[q])
    return chosen, strata


# ============================================================================
# Unified Single-Window Temporal Scoring (Consistent RANGE overlap everywhere)
# ============================================================================

def single_window_temporal_score(
    intervals: dict,
    w_start: Optional[date],
    w_end: Optional[date],
    tau: float = 14.0,
    granularity: str = "event",
) -> Tuple[float, Optional[int]]:
    """Unified RANGE-overlap gap & exponential decay score in [0, 1] for [w_start, w_end]."""
    if w_start is None and w_end is None:
        return 0.0, None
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

    best_score = 0.0
    best_gap: Optional[int] = None
    for g in (e_gap, s_gap):
        if g is None:
            continue
        if best_gap is None or g < best_gap:
            best_gap = g
        sc = 1.0 if g <= 0 else (0.0 if tau <= 0.01 else math.exp(-g / tau))
        if sc > best_score:
            best_score = sc
    return best_score, best_gap


# ============================================================================
# Stage 1: Build Frozen Dual Timelines & Parse Selected Arms
# ============================================================================

def ensure_timelines(target_qids: Sequence[str], rule_rows: list, groups: dict, refs: dict) -> Dict[str, dict]:
    """Build & cache per-question frozen Block + Flat timelines (100% reusable diag -> full)."""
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
            builder = UserDualTimelineBuilder(blocks, encoder, idx_dir, u)
            u_qids = by_user[u]
            q_vecs = encoder.encode([rule_map[q]["question"] for q in u_qids])
            ref_date = refs[u].date().isoformat()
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
                        "reference_date": ref_date,
                        "block": blk,
                        "flat": flt,
                    },
                )
            print(f"Built timelines user {u}: {len(u_qids)} qs ({len(builder.items)} total items)", flush=True)
        print(f"Built {len(missing)} dual timelines in {perf_counter() - t0:.1f}s", flush=True)

    return {q: read(tl_dir / f"{q.replace(':', '_')}.json") for q in target_qids}


def call_llm_parse(api, sys_prompt: str, schema: dict, user_msg: str, qid: str, arm: str, timeline_items: Optional[dict]):
    """Call gpt-4o-mini with strict JSON Schema, strict validation, and 1 correction retry on violation."""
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
                    max_tokens=160,
                    response_format=schema,
                    messages=messages,
                )
                total_ms += 1000.0 * (perf_counter() - t0)
                break
            except Exception as e:
                if net_try == 4:
                    raise
                print(f"retry net {arm} {qid}: {type(e).__name__} {str(e)[:120]}", flush=True)
                sleep(2 ** min(net_try, 4))

        choice = res.choices[0]
        text = choice.message.content
        if res.usage:
            prompt_toks += res.usage.prompt_tokens
            comp_toks += res.usage.completion_tokens
        if res.model != MODEL or choice.finish_reason != "stop" or not text:
            last_err = f"bad_api_response({res.model},{choice.finish_reason})"
            continue
        try:
            raw_obj = json.loads(text)
        except Exception as e:
            last_err = f"json_decode_error({e})"
            continue
        last_raw = raw_obj
        ok, err, norm = validate_parse(arm, raw_obj, timeline_items)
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
        # Append concise correction turn and retry once
        messages = messages + [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": (
                    f"Validation error: {err}. Fix the JSON strictly: ensure valid calendar dates, "
                    "start <= end, valid timeline IDs (never TOPIC_CLUE), and consistent source/temporal fields."
                ),
            },
        ]

    # Fallback to No-Time and record validation error transparently
    return {
        "valid": False,
        "attempts": 2,
        "validation_error": last_err,
        "raw": last_raw,
        "source": "NONE",
        "anchor_id": None,
        "target_id": None,
        "date_type": "none",
        "temporal": False,
        "start": None,
        "end": None,
        "llm_ms": round(total_ms, 2),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


def stage_parse(subset: str, arms: Sequence[str]):
    OUT.mkdir(exist_ok=True, parents=True)
    rule_rows, _, groups, refs = load_inputs()
    mem_sha = hashlib.sha256((SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()).hexdigest()[:16]
    target_qids, strata = select_target_qids(rule_rows, refs, subset)
    print(f"Target subset={subset}: n={len(target_qids)}, strata={dict(Counter(strata.values()))}", flush=True)

    timelines = ensure_timelines(target_qids, rule_rows, groups, refs)

    with client(ENV) as api:
        for arm in arms:
            tl_kind, sys_prompt, schema = ARM_META[arm]
            p_hash = sha256_text(sys_prompt + json.dumps(schema, sort_keys=True))
            arm_dir = OUT / "parses" / arm
            arm_dir.mkdir(exist_ok=True, parents=True)

            def parse_one(qid: str):
                tl = timelines[qid]
                if tl_kind == "none":
                    user_msg = (
                        f"Reference Date: {tl['reference_date']}\n\n"
                        f"Query:\n{tl['question']}\n\n"
                        "Output:"
                    )
                    tl_items = None
                    tl_hash = "none"
                    tl_ms = 0.0
                else:
                    bundle = tl[tl_kind]
                    user_msg = (
                        f"Reference Date: {tl['reference_date']}\n\n"
                        f"Query:\n{tl['question']}\n\n"
                        f"Event Timeline:\n{bundle['text']}\n\n"
                        "Output:"
                    )
                    tl_items = bundle["items"]
                    tl_hash = sha256_text(bundle["text"])
                    tl_ms = bundle["ms"]

                cpath = arm_dir / f"{qid.replace(':', '_')}.json"
                if cpath.exists():
                    cached = read(cpath)
                    if (
                        cached.get("memory_sha") == mem_sha
                        and cached.get("prompt_sha") == p_hash
                        and cached.get("timeline_sha") == tl_hash
                        and cached.get("model") == MODEL
                    ):
                        return cached

                res = call_llm_parse(api, sys_prompt, schema, user_msg, qid, arm, tl_items)
                rec = {
                    "id": qid,
                    "arm": arm,
                    "user": tl["user"],
                    "kind": tl["kind"],
                    "split": tl["split"],
                    "stratum": strata[qid],
                    "question": tl["question"],
                    "reference_date": tl["reference_date"],
                    "model": MODEL,
                    "memory_sha": mem_sha,
                    "prompt_sha": p_hash,
                    "timeline_sha": tl_hash,
                    "timeline_ms": tl_ms,
                    **res,
                }
                save(cpath, rec)
                return rec

            t0 = perf_counter()
            with ThreadPoolExecutor(12) as pool:
                records = list(pool.map(parse_one, target_qids))
            m1.write_atomic(OUT / f"parses_{arm}_{subset}.jsonl", map(m1.json_line, records))

            trig = [r for r in records if r["temporal"]]
            errs = [r for r in records if not r["valid"]]
            srcs = Counter(r["source"] for r in records)
            dts = Counter(r["date_type"] for r in trig)
            avg_pt = mean(r["prompt_tokens"] for r in records)
            avg_ct = mean(r["completion_tokens"] for r in records)
            avg_ms = mean(r["llm_ms"] + r["timeline_ms"] for r in records)
            print(
                f"  [{arm:<8}] n={len(records)} | trig={len(trig):4d} ({100*len(trig)/len(records):5.1f}%) "
                f"| invalid={len(errs):2d} | src={dict(srcs)} | dt={dict(dts)} "
                f"| tok={avg_pt:.0f}+{avg_ct:.0f} | ms={avg_ms:.0f} | wall={perf_counter()-t0:.1f}s",
                flush=True,
            )


# ============================================================================
# Stage 2: Clean Window-Agnostic CE Cache & Offline Retrieval Analysis
# ============================================================================

def load_or_build_ce_and_pools(
    target_qids: Sequence[str],
    arm_parses: Dict[str, Dict[str, dict]],
    rule_rows: list,
    off_rows: dict,
    groups: dict,
):
    """Build window-agnostic (qid, block_idx) -> ce_score cache & per-user retrieval helpers."""
    rule_map = {r["id"]: r for r in rule_rows}
    users_sorted = sorted(groups, key=int)
    blocks_by_user = {u: sorted(groups[u], key=lambda b: b[0]["block_id"]) for u in users_sorted}
    intervals_by_user = {
        u: [extract_block_intervals(b[1]) for b in blocks_by_user[u]] for u in users_sorted
    }

    # Window-agnostic pure CE cache: {qid: {block_idx: float}}
    ce_dir = OUT / "ce_scores_by_block"
    ce_dir.mkdir(exist_ok=True, parents=True)
    # Seed from locomo_d_soft_offline cache (verified identical questions & blocks)
    seed_ce: Dict[str, Dict[int, float]] = {}
    for p in (SOFT_CACHE_ROOT / "cache").glob("*.json"):
        c = read(p)
        seed_ce[c["id"]] = {int(k): float(v) for k, v in c["ce_scores"].items()}

    # Pre-cache full lexical & dense rankings per target_qid (window-agnostic!)
    rank_dir = OUT / "base_rankings"
    rank_dir.mkdir(exist_ok=True, parents=True)
    idx_dir = OUT / "d_index"
    idx_dir.mkdir(exist_ok=True, parents=True)

    # First ensure base rankings exist for all target_qids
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
            rpath = rank_dir / f"{qid.replace(':', '_')}.json"
            if rpath.exists():
                base_ranks[qid] = read(rpath)
                continue
            dlg = get_dialogue(u)
            q = rule_map[qid]["question"]
            lex = dlg.bm25.rank(q, full)
            ev_s = dlg.events.vectors @ encoder.encode([q])[0]
            den = dlg.events.dense_blocks(ev_s, full, ())
            pref = lex[:20]
            den_after = [i for i in den if i not in set(pref)]
            cand_off = htm.unique_prefix(40, pref, den_after, lex, sorted(full))
            rec = {"id": qid, "user": u, "lexical_full": lex, "dense_all": den, "cand_off": cand_off}
            save(rpath, rec)
            base_ranks[qid] = rec

    # Collect every block_idx whose CE score is needed across all arms (Soft-S3, Soft-S2, Hard)
    needed_blocks: Dict[str, set] = {q: set() for q in target_qids}
    for qid in target_qids:
        u = rule_map[qid]["user"]
        u_ivs = intervals_by_user[u]
        br = base_ranks[qid]
        lex = br["lexical_full"]
        den = br["dense_all"]
        full_set = set(range(len(u_ivs)))

        any_active = False
        for arm, pmap in arm_parses.items():
            p = pmap.get(qid)
            if not p or not p["temporal"]:
                continue
            any_active = True
            ws, we = parse_iso_date(p["start"]), parse_iso_date(p["end"])
            exact_pool = set()
            near14_pool = set()
            for i, iv in enumerate(u_ivs):
                _, mg = single_window_temporal_score(iv, ws, we, tau=14.0, granularity="event")
                if mg is not None:
                    if mg == 0:
                        exact_pool.add(i)
                    if mg <= 14:
                        near14_pool.add(i)
            # S3 time channel (top 10 from near14)
            if near14_pool:
                lex_p = [i for i in lex if i in near14_pool]
                den_p = [i for i in den if i in near14_pool]
                t_cands = htm.unique_prefix(10, lex_p[:10], den_p, lex_p, sorted(near14_pool))
                needed_blocks[qid].update(t_cands)
            # Hard pool
            h_pool = exact_pool if exact_pool else full_set
            lex_h = [i for i in lex if i in h_pool]
            den_h = [i for i in den if i in h_pool and i not in set(lex_h[:20])]
            cand_hard = htm.unique_prefix(min(40, len(h_pool)), lex_h[:20], den_h, lex_h, sorted(h_pool))
            needed_blocks[qid].update(cand_hard)

        if any_active:
            needed_blocks[qid].update(br["cand_off"])

    # Score missing (qid, block_idx) pairs and verify zero-drift vs D-No-Time
    ce_scores: Dict[str, Dict[int, float]] = {}
    new_scored = 0
    for u in sorted(by_user_q, key=int):
        bs = blocks_by_user[u]
        ids = [b[0]["block_id"] for b in bs]
        for qid in by_user_q[u]:
            if not needed_blocks[qid]:
                continue
            cpath = ce_dir / f"{qid.replace(':', '_')}.json"
            known: Dict[int, float] = {}
            if cpath.exists():
                known = {int(k): float(v) for k, v in read(cpath)["scores"].items()}
            elif qid in seed_ce:
                known = dict(seed_ce[qid])

            miss = sorted(needed_blocks[qid] - known.keys())
            if miss:
                dlg = get_dialogue(u)
                known.update(ranker.score(rule_map[qid]["question"], miss, dlg.windows))
                new_scored += len(miss)

            # Zero-drift verification against D-No-Time
            cand_off = base_ranks[qid]["cand_off"]
            ord_off = sorted(cand_off, key=known.__getitem__, reverse=True)
            sel_off, _, _ = replay.pack_context(ord_off, bs, htm.offline.BUDGET)
            if [ids[i] for i in sel_off] != off_rows[qid]["context_ids"]:
                raise ValueError(f"Zero-drift check FAILED on {qid}!")

            if miss or not cpath.exists():
                save(cpath, {"id": qid, "user": u, "scores": {str(k): float(v) for k, v in sorted(known.items())}})
            ce_scores[qid] = known

    print(f"CE cache ready: {len(ce_scores)} active questions, {new_scored} newly scored (qid, block) pairs, 100% zero-drift verified.", flush=True)
    return blocks_by_user, intervals_by_user, base_ranks, ce_scores


def eval_arm_offline(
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
    mode: str = "s3",  # "s3", "s2", "hard", "s3_no_boost"
    tau: float = 14.0,
    lam_map: Optional[Dict[str, float]] = None,
    allow_sources: Optional[set] = None,
    locate_event_only: bool = False,
) -> dict:
    """Evaluate a single arm/variant offline with unified RANGE overlap semantics."""
    if lam_map is None:
        lam_map = {
            "QUERY_EXPLICIT": 6.0,
            "QUERY_RELATIVE": 6.0,
            "TIMELINE_ANCHOR_OPEN": 6.0,
            "TIMELINE_ANCHOR_TIGHT": 6.0,
            "TIMELINE_LOCATE": 6.0,
        }

    per_q = {}
    empty_hard_cnt = 0
    active_cnt = 0
    added_blocks_list = []
    full_score_frac_list = []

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

        exact_pool = set()
        near14_pool = set()
        for i, iv in enumerate(u_ivs):
            _, mg = single_window_temporal_score(iv, ws, we, tau=14.0, granularity="event")
            if mg is not None:
                if mg == 0:
                    exact_pool.add(i)
                if mg <= 14:
                    near14_pool.add(i)

        if mode == "hard":
            if not exact_pool:
                empty_hard_cnt += 1
            h_pool = exact_pool if exact_pool else set(range(len(bs)))
            lex_h = [i for i in br["lexical_full"] if i in h_pool]
            den_h = [i for i in br["dense_all"] if i in h_pool and i not in set(lex_h[:20])]
            cands = htm.unique_prefix(min(40, len(h_pool)), lex_h[:20], den_h, lex_h, sorted(h_pool))
            ordered = sorted(cands, key=lambda i: (-ce[i], i))
        elif mode == "s2":
            cands = list(br["cand_off"])
            lam = lam_map.get(src, 6.0)
            t_s = {i: single_window_temporal_score(u_ivs[i], ws, we, tau=tau, granularity="event")[0] for i in cands}
            full_score_frac_list.append(mean(1.0 if v >= 0.999 else 0.0 for v in t_s.values()))
            ordered = sorted(cands, key=lambda i: (-(ce[i] + lam * t_s[i]), -ce[i], i))
        else:
            # S3 dual-channel (30 semantic + 10 near14 time channel)
            t_cands = []
            if near14_pool:
                lex_p = [i for i in br["lexical_full"] if i in near14_pool]
                den_p = [i for i in br["dense_all"] if i in near14_pool]
                t_cands = htm.unique_prefix(10, lex_p[:10], den_p, lex_p, sorted(near14_pool))
            cands = htm.unique_prefix(40, br["cand_off"][:30], t_cands[:10], br["cand_off"])
            added_blocks_list.append(len(set(cands) - set(br["cand_off"])))
            lam = 0.0 if mode == "s3_no_boost" else lam_map.get(src, 6.0)
            t_s = {i: single_window_temporal_score(u_ivs[i], ws, we, tau=tau, granularity="event")[0] for i in cands}
            full_score_frac_list.append(mean(1.0 if v >= 0.999 else 0.0 for v in t_s.values()))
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

    def summarize_qids(qlist):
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
            "vs_rule_soft": f"+{vs_rs[False,True]}/-{vs_rs[True,False]} ({vs_rs[False,True]-vs_rs[True,False]:+d})",
        }

    dev_ids = [q for q in target_qids if off_rows[q]["split"] == "development"]
    hold_ids = [q for q in target_qids if off_rows[q]["split"] == "holdout"]
    temp_ids = [q for q in target_qids if off_rows[q]["kind"] == "temporal"]

    return {
        "name": name,
        "mode": mode,
        "active": active_cnt,
        "empty_hard": empty_hard_cnt,
        "avg_added_blocks": round(mean(added_blocks_list), 2) if added_blocks_list else 0.0,
        "avg_full_score_frac": round(mean(full_score_frac_list), 3) if full_score_frac_list else 0.0,
        "all": summarize_qids(target_qids),
        "dev": summarize_qids(dev_ids),
        "holdout": summarize_qids(hold_ids),
        "temporal": summarize_qids(temp_ids),
        "per_q": per_q,
    }


def stage_offline(subset: str, arms: Sequence[str]):
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    llm_lite_ret = {r["id"]: r for r in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")}
    target_qids, strata = select_target_qids(rule_rows, refs, subset)

    arm_parses: Dict[str, Dict[str, dict]] = {}
    for arm in arms:
        pfile = OUT / f"parses_{arm}_{subset}.jsonl"
        arm_parses[arm] = {r["id"]: r for r in m1.read_rows(pfile)}

    # ---- 1. Regression QID audit table ----
    print("\n=== 1. Codex Regression QIDs Parse Audit ===")
    for qid in REGRESSION_QIDS:
        if qid not in arm_parses[arms[0]]:
            continue
        r = rule_map[qid]
        print(f"\n[{qid}] ({r['kind']}, ref={refs[r['user']].date().isoformat()}) {r['question']}")
        for arm in arms:
            p = arm_parses[arm][qid]
            ids_str = ""
            if p.get("anchor_id") or p.get("target_id"):
                ids_str = f" ids=({p.get('anchor_id')},{p.get('target_id')}) dt={p.get('date_type')}"
            err_str = f" ERR={p['validation_error']}" if not p["valid"] else ""
            print(f"  {arm:<9}: temp={str(p['temporal']):<5} src={p['source']:<22} win=[{p['start']}, {p['end']}]{ids_str}{err_str}")

    # ---- 2. P0 vs P1 consistency on P0-active (explicit/relative) questions ----
    if "p0" in arm_parses:
        p0_active = [q for q in target_qids if arm_parses["p0"][q]["temporal"]]
        print(f"\n=== 2. P0 vs Timeline Arms Consistency on P0-Active Qs (n={len(p0_active)}) ===")
        for arm in arms:
            if arm == "p0":
                continue
            both_temp = sum(arm_parses[arm][q]["temporal"] for q in p0_active)
            exact_win = sum(
                (arm_parses[arm][q]["start"], arm_parses[arm][q]["end"])
                == (arm_parses["p0"][q]["start"], arm_parses["p0"][q]["end"])
                for q in p0_active
            )
            lost = [q for q in p0_active if not arm_parses[arm][q]["temporal"]]
            print(f"  {arm:<9}: temporal_retained={both_temp}/{len(p0_active)} ({100*both_temp/max(1,len(p0_active)):.1f}%), exact_window_match={exact_win}/{len(p0_active)}, dropped={lost[:8]}")

    # ---- 3. Build CE cache & evaluate all arms and decomposed variants ----
    blocks_by_user, intervals_by_user, base_ranks, ce_scores = load_or_build_ce_and_pools(
        target_qids, arm_parses, rule_rows, off_rows, groups
    )

    # Baselines on target_qids
    def base_stat(label: str, rmap: dict):
        lab = [rmap[q] for q in target_qids if rmap[q]["final_complete"] is not None]
        fc = sum(bool(x["final_complete"]) for x in lab)
        rec = 100.0 * mean(x["final_recall"] for x in lab)
        t_lab = [x for x in lab if x["kind"] == "temporal"]
        tfc = sum(bool(x["final_complete"]) for x in t_lab)
        print(f"  {label:<28} | act=  —  | FC={fc:4d}/{len(lab)} ({100*fc/len(lab):5.2f}%) | Rec={rec:5.2f}% | Temp={tfc:3d}/{len(t_lab)}")

    print(f"\n=== 3. Offline Retrieval Comparison on {subset} (n={len(target_qids)}, unified λ=6.0, τ=14d) ===")
    base_stat("Baseline: D-No-Time", off_rows)
    base_stat("Baseline: D-Rule-Soft-S3", soft_rule_ret)
    base_stat("Baseline: LLM-LITE-Soft-S3", llm_lite_ret)

    results_summary = []
    for arm in arms:
        for mode_name in ("s3", "s2", "s3_no_boost", "hard"):
            res = eval_arm_offline(
                f"{arm} [{mode_name}]",
                target_qids,
                arm_parses[arm],
                rule_map,
                off_rows,
                soft_rule_ret,
                blocks_by_user,
                intervals_by_user,
                base_ranks,
                ce_scores,
                mode=mode_name,
            )
            results_summary.append({k: v for k, v in res.items() if k != "per_q"})
            a = res["all"]
            t = res["temporal"]
            extra = f"empty={res['empty_hard']}" if mode_name == "hard" else f"add={res['avg_added_blocks']:.1f},full1={res['avg_full_score_frac']:.2f}"
            print(
                f"  {res['name']:<28} | act={res['active']:4d} | FC={a['fc']:4d}/{a['labeled']} ({a['fc_pct']:5.2f}%) "
                f"| Rec={a['recall_pct']:5.2f}% | Temp={t['fc']:3d}/{t['labeled']} "
                f"| vsOff={a['vs_off']:<12} | vsRS={a['vs_rule_soft']:<12} | {extra}"
            )

        # Decompose P2 into P2a (anchor tighten only) & P2-EventOnlyLocate
        if arm.startswith("p2_"):
            for tag, allow, ev_only in [
                (f"{arm}_P2a(noLocate) [s3]", {"QUERY_EXPLICIT", "QUERY_RELATIVE", "TIMELINE_ANCHOR_OPEN", "TIMELINE_ANCHOR_TIGHT"}, False),
                (f"{arm}_evOnlyLoc [s3]", None, True),
            ]:
                res = eval_arm_offline(
                    tag,
                    target_qids,
                    arm_parses[arm],
                    rule_map,
                    off_rows,
                    soft_rule_ret,
                    blocks_by_user,
                    intervals_by_user,
                    base_ranks,
                    ce_scores,
                    mode="s3",
                    allow_sources=allow,
                    locate_event_only=ev_only,
                )
                results_summary.append({k: v for k, v in res.items() if k != "per_q"})
                a = res["all"]
                t = res["temporal"]
                print(
                    f"  {res['name']:<28} | act={res['active']:4d} | FC={a['fc']:4d}/{a['labeled']} ({a['fc_pct']:5.2f}%) "
                    f"| Rec={a['recall_pct']:5.2f}% | Temp={t['fc']:3d}/{t['labeled']} "
                    f"| vsOff={a['vs_off']:<12} | vsRS={a['vs_rule_soft']:<12}"
                )

    # ---- 4. Stratified lambda sweep on DEV split for P1 & P2 (never tune on holdout!) ----
    print(f"\n=== 4. Source-Stratified Lambda Sweep on DEV split (S3, τ=14d) ===")
    sweep_out = {}
    for arm in arms:
        if arm == "p0":
            continue
        best_dev = None
        rows_s = []
        lams_anc = (1.5, 3.0, 4.5, 6.0)
        lams_loc = (0.0, 1.5, 3.0, 4.5, 6.0) if arm.startswith("p2_") else (0.0,)
        for la in lams_anc:
            for ll in lams_loc:
                lmap = {
                    "QUERY_EXPLICIT": 6.0,
                    "QUERY_RELATIVE": 6.0,
                    "TIMELINE_ANCHOR_OPEN": la,
                    "TIMELINE_ANCHOR_TIGHT": la,
                    "TIMELINE_LOCATE": ll,
                }
                res = eval_arm_offline(
                    f"{arm}|anc={la:g}|loc={ll:g}",
                    target_qids,
                    arm_parses[arm],
                    rule_map,
                    off_rows,
                    soft_rule_ret,
                    blocks_by_user,
                    intervals_by_user,
                    base_ranks,
                    ce_scores,
                    mode="s3",
                    lam_map=lmap,
                )
                entry = {
                    "name": res["name"],
                    "lam_anc": la,
                    "lam_loc": ll,
                    "dev": res["dev"],
                    "holdout": res["holdout"],
                    "all": res["all"],
                }
                rows_s.append(entry)
                if best_dev is None or (res["dev"]["fc"], res["dev"]["recall_pct"], -ll, -la) > (
                    best_dev["dev"]["fc"],
                    best_dev["dev"]["recall_pct"],
                    -best_dev["lam_loc"],
                    -best_dev["lam_anc"],
                ):
                    best_dev = entry
        sweep_out[arm] = {"best_on_dev": best_dev, "grid": rows_s}
        bd = best_dev
        print(
            f"  {arm:<9} best(dev): anc={bd['lam_anc']:g}, loc={bd['lam_loc']:g} "
            f"| DEV FC={bd['dev']['fc']}/{bd['dev']['labeled']} ({bd['dev']['fc_pct']:.2f}%) "
            f"| HOLD FC={bd['holdout']['fc']}/{bd['holdout']['labeled']} ({bd['holdout']['fc_pct']:.2f}%) "
            f"| ALL FC={bd['all']['fc']}/{bd['all']['labeled']} ({bd['all']['fc_pct']:.2f}%)"
        )

    save(
        OUT / f"offline_report_{subset}.json",
        {"subset": subset, "n": len(target_qids), "arms": list(arms), "summary": results_summary, "dev_sweep": sweep_out},
    )


# ============================================================================
# Stage 3: Full End-to-End Materialization, QA Scoring & Paired Reporting
# ============================================================================

def build_and_score_arm(
    arm: str,
    mode: str = "s3",
    lam_anc: float = 6.0,
    lam_loc: float = 6.0,
    tag_suffix: str = "",
):
    """Materialize full 1,540-row retrieval.jsonl and score via gpt-4o-mini Reader + Strict/Mem0 Judge."""
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    soft_rule_ret = {r["id"]: r for r in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    all_ids = [r["id"] for r in rule_rows]

    pfile = OUT / f"parses_{arm}_full.jsonl"
    pmap = {r["id"]: r for r in m1.read_rows(pfile)}
    assert len(pmap) == 1540, f"Run parse --subset full first for {arm}"

    blocks_by_user, intervals_by_user, base_ranks, ce_scores = load_or_build_ce_and_pools(
        all_ids, {arm: pmap}, rule_rows, off_rows, groups
    )
    lmap = {
        "QUERY_EXPLICIT": 6.0,
        "QUERY_RELATIVE": 6.0,
        "TIMELINE_ANCHOR_OPEN": lam_anc,
        "TIMELINE_ANCHOR_TIGHT": lam_anc,
        "TIMELINE_LOCATE": lam_loc,
    }
    res = eval_arm_offline(
        f"{arm}_{mode}{tag_suffix}",
        all_ids,
        pmap,
        rule_map,
        off_rows,
        soft_rule_ret,
        blocks_by_user,
        intervals_by_user,
        base_ranks,
        ce_scores,
        mode=mode,
        lam_map=lmap,
    )

    out_name = f"{arm}_{mode}{tag_suffix}"
    dest = OUT / "eval" / out_name
    dest.mkdir(exist_ok=True, parents=True)

    rows_ret = []
    for row in rule_rows:
        qid = row["id"]
        pq = res["per_q"][qid]
        p = pmap[qid]
        u = row["user"]
        bs = blocks_by_user[u]
        id_to_idx = {b[0]["block_id"]: i for i, b in enumerate(bs)}
        sel_idx = [id_to_idx[bid] for bid in pq["context_ids"]]
        _, ctx, toks = replay.pack_context(sel_idx, bs, htm.offline.BUDGET)
        out_r = dict(off_rows[qid])
        out_r.update(
            mode=out_name,
            parse_source=p["source"],
            parse_temporal=p["temporal"],
            parse_window=[p["start"], p["end"]],
            parse_date_type=p.get("date_type", "none"),
            context_ids=pq["context_ids"],
            final_complete=pq["final_complete"],
            final_recall=pq["final_recall"],
            context=ctx,
            memory_tokens=toks,
            context_changed_vs_off=ctx != off_rows[qid]["context"],
            context_changed_vs_rule_soft=ctx != soft_rule_ret[qid]["context"],
        )
        rows_ret.append(out_r)

    m1.write_atomic(dest / "retrieval.jsonl", map(m1.json_line, rows_ret))

    # Exact-context reuse from all verified runs (NEVER passes parsed dates to Reader!)
    ref_sets = [
        ("soft_rule", {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")}),
        ("off", {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")}),
        ("rule", {x["id"]: x for x in m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl")}, {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")}),
    ]
    if (LLM_ONLY_ROOT / "soft_s3/qa.jsonl").exists():
        ref_sets.append(("llm_soft", {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/qa.jsonl")}))
    for sib in sorted((OUT / "eval").glob("*")):
        if sib.name != out_name and (sib / "qa.jsonl").exists():
            ref_sets.append((sib.name, {x["id"]: x for x in m1.read_rows(sib / "retrieval.jsonl")}, {x["id"]: x for x in m1.read_rows(sib / "qa.jsonl")}))

    soft_base_qa = ref_sets[0][2]
    template = qa.old.PROMPT.read_text(encoding="utf8")
    prior_req_dirs = [OFF_ROOT / "requests", SOFT_RULE_ROOT / "requests", LLM_ONLY_ROOT / "requests", OUT / "requests"]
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
            ans = dict(soft_base_qa[qid])
            ans.update(
                mode=out_name,
                parse_source=row["parse_source"],
                parse_temporal=row["parse_temporal"],
                context_ids=row["context_ids"],
                final_complete=row["final_complete"],
                final_recall=row["final_recall"],
            )
            for rname, r_ret, r_qa in ref_sets:
                if row["context"] == r_ret[qid]["context"]:
                    ra = r_qa[qid]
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


def stage_report():
    arms = {
        "no_time": {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")},
        "rule_hard": {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")},
        "rule_soft": {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "qa.jsonl")},
        "llm_lite_soft": {x["id"]: x for x in m1.read_rows(LLM_ONLY_ROOT / "soft_s3/qa.jsonl")},
    }
    eval_dir = OUT / "eval"
    if eval_dir.exists():
        for d in sorted(eval_dir.iterdir()):
            if (d / "qa.jsonl").exists():
                arms[d.name] = {x["id"]: x for x in m1.read_rows(d / "qa.jsonl")}

    ret_meta = {x["id"]: x for x in m1.read_rows(SOFT_RULE_ROOT / "retrieval.jsonl")}
    all_ids = list(ret_meta.keys())
    dev_ids = [q for q in all_ids if ret_meta[q]["split"] == "development"]
    hold_ids = [q for q in all_ids if ret_meta[q]["split"] == "holdout"]
    temp_ids = [q for q in all_ids if ret_meta[q]["kind"] == "temporal"]

    def summarize(qids, qmap, ref_map):
        rows = [qmap[q] for q in qids]
        lab = [r for r in rows if r["final_complete"] is not None]
        fc = sum(bool(r["final_complete"]) for r in lab)
        rec = 100.0 * mean(r["final_recall"] for r in lab)
        st = sum(r["strict"] == "Correct" for r in rows)
        m0 = sum(r["mem0"] == "CORRECT" for r in rows)
        pairs = Counter((ref_map[r["id"]]["mem0"] == "CORRECT", r["mem0"] == "CORRECT") for r in rows)
        g, l = pairs[False, True], pairs[True, False]
        return {
            "fc": fc,
            "fc_pct": 100.0 * fc / len(lab),
            "rec_pct": rec,
            "strict": st,
            "strict_pct": 100.0 * st / len(rows),
            "mem0": m0,
            "mem0_pct": 100.0 * m0 / len(rows),
            "vs_ref_gain": g,
            "vs_ref_loss": l,
            "vs_ref_net": g - l,
            "mcnemar_p": mcnemar_p(g, l),
        }

    ref_key = "p0_s3" if "p0_s3" in arms else "rule_soft"
    print(f"\n=== FULL 1,540 End-to-End Report (paired vs {ref_key}) ===")
    report = {}
    for k, qmap in arms.items():
        s_all = summarize(all_ids, qmap, arms[ref_key])
        s_dev = summarize(dev_ids, qmap, arms[ref_key])
        s_hold = summarize(hold_ids, qmap, arms[ref_key])
        s_tmp = summarize(temp_ids, qmap, arms[ref_key])
        # Per-conversation Mem0 net vs ref_key
        by_u = {}
        for u in sorted({ret_meta[q]["user"] for q in all_ids}, key=int):
            u_qs = [q for q in all_ids if ret_meta[q]["user"] == u]
            by_u[u] = sum(qmap[q]["mem0"] == "CORRECT" for q in u_qs) - sum(arms[ref_key][q]["mem0"] == "CORRECT" for q in u_qs)
        report[k] = {"all": s_all, "dev": s_dev, "holdout": s_hold, "temporal": s_tmp, "by_user_mem0_net": by_u}
        print(
            f"  {k:<22} | FC={s_all['fc']:4d} ({s_all['fc_pct']:5.2f}%) | Rec={s_all['rec_pct']:5.2f}% "
            f"| Strict={s_all['strict_pct']:5.2f}% | Mem0={s_all['mem0']:4d} ({s_all['mem0_pct']:5.2f}%) "
            f"| Temp={s_tmp['mem0_pct']:5.2f}% | Hold={s_hold['mem0_pct']:5.2f}% "
            f"| vs{ref_key}={s_all['vs_ref_net']:+d} (+{s_all['vs_ref_gain']}/-{s_all['vs_ref_loss']}, p={s_all['mcnemar_p']:.3g})"
        )
    save(OUT / "full_summary.json", report)


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parse", "offline", "eval", "report"))
    parser.add_argument("--subset", choices=("diag", "full"), default="diag")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    parser.add_argument("--mode", choices=("s3", "s2", "hard"), default="s3")
    parser.add_argument("--lam-anc", type=float, default=6.0)
    parser.add_argument("--lam-loc", type=float, default=6.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    if args.stage == "parse":
        stage_parse(args.subset, args.arms)
    elif args.stage == "offline":
        stage_offline(args.subset, args.arms)
    elif args.stage == "eval":
        for a in args.arms:
            build_and_score_arm(a, args.mode, args.lam_anc, args.lam_loc, args.tag)
        stage_report()
    elif args.stage == "report":
        stage_report()


if __name__ == "__main__":
    main()
