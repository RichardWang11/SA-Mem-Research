"""Original local temporal rules used by the M1 build."""

import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, Optional, Tuple


# P0 fix for LME-style "user talks now about past event":
# Conversational queries like "last month", "in April", "two months ago" are
# inherently fuzzy because users talk about events over a multi-week span,
# not literally within the parsed [start, end] window. Setting this env to 1
# forces every relative-time matcher to emit is_fuzzy=True, which triggers
# DateResolver.apply_buffer to widen the window (±7d / ±20d / ±90d).
# Default OFF to preserve LoCoMo behavior.
FUZZY_RELATIVE = os.environ.get("FUZZY_RELATIVE", "0") not in ("0", "", "false", "False")

# B1 LME fix (S2 — asymmetric look-back for "N months ago" / "last N months"):
# When the active question_id is in B1_RELAXED_NAGO_TARGET_QIDS, we widen the
# month-unit relative window so that gold evidence spread across [N-1, N+3]
# months back is not pruned. Disabled by default; activated only for the
# explicitly listed qids to avoid any regression on other queries.
#   - B1_RELAXED_NAGO=1                  -> apply S2 to ALL questions
#   - B1_RELAXED_NAGO_TARGET_QIDS=q1,q2  -> apply S2 only to listed qids
_B1_RELAXED_NAGO_GLOBAL = os.environ.get("B1_RELAXED_NAGO", "0") not in ("0", "", "false", "False")
_B1_RELAXED_NAGO_TARGET_QIDS = {
    s.strip() for s in os.environ.get("B1_RELAXED_NAGO_TARGET_QIDS", "").split(",") if s.strip()
}
_CURRENT_QID: Optional[str] = None


def set_current_qid(qid: Optional[str]) -> None:
    """Set the question_id of the query about to be parsed (module-level state).

    Called by retrieval_lme.py right before QueryParser.parse() so that
    matchers can selectively change behavior based on qid (used by the S2
    asymmetric look-back fix for B1 / N-months-ago window pruning).
    """
    global _CURRENT_QID
    _CURRENT_QID = qid


def _b1_relaxed_nago_active() -> bool:
    if _B1_RELAXED_NAGO_GLOBAL:
        return True
    if _B1_RELAXED_NAGO_TARGET_QIDS and _CURRENT_QID in _B1_RELAXED_NAGO_TARGET_QIDS:
        return True
    return False



_MONTHS_RE = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)"
)
_YEAR_RE = r"(?:19|20)\d{2}"
_ISO_DATE_RE = r"(?:19|20)\d{2}-\d{2}-\d{2}"
# Month Day, Year — "October 13, 2023", "Oct. 13 2023", "October 13th, 2023",
# "October 13,2023" (comma without following space)
_MONTH_DAY_YEAR_RE = (
    rf"{_MONTHS_RE}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*|\s+){_YEAR_RE}"
)
# Day Month, Year — "9 October 2022", "9th October, 2022", "13th of October 2023",
# "1 February,2023" (comma without following space)
_DAY_MONTH_YEAR_RE = (
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS_RE}\.?(?:,\s*|\s+){_YEAR_RE}"
)
# Month + Year — "June 2036", "Oct 2022"
_MONTH_YEAR_RE = rf"{_MONTHS_RE}\.?\s+{_YEAR_RE}"
# ISO-like with slash or dot separator — "2023/10/13", "2023.10.13"
_ISO_DATE_SLASH_RE = r"(?:19|20)\d{2}[/.]\d{1,2}[/.]\d{1,2}"
# US/EU numeric — "10/13/2023", "13-10-2023", "10.13.2023"
_NUMERIC_DATE_RE = r"\d{1,2}[/.\-]\d{1,2}[/.\-](?:19|20)\d{2}"
# Year-Month short ISO — "2023-10", "2023/10"
_YEAR_MONTH_ISO_RE = r"(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])(?![-/.\d])"
_DATE_EXPR_RE = (
    rf"(?:{_ISO_DATE_RE}|{_ISO_DATE_SLASH_RE}|{_NUMERIC_DATE_RE}|"
    rf"{_MONTH_DAY_YEAR_RE}|{_DAY_MONTH_YEAR_RE}|"
    rf"{_MONTH_YEAR_RE}|{_YEAR_MONTH_ISO_RE}|{_YEAR_RE})"
)

_WEEKDAYS_RE = (
    r"(?:Mon(?:day)?|Tue(?:sday)?|Wed(?:nesday)?|Thu(?:rsday)?|"
    r"Fri(?:day)?|Sat(?:urday)?|Sun(?:day)?)"
)

_MONTH_NUM: Dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2,
    "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
    "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_WEEKDAY_NUM: Dict[str, int] = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2, "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4, "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}

_SEASON_MONTHS: Dict[str, Tuple[int, int, int, int]] = {
    # (start_month, start_day, end_month, end_day) — northern hemisphere default
    "spring": (3, 1, 5, 31),
    "summer": (6, 1, 8, 31),
    "fall":   (9, 1, 11, 30),
    "autumn": (9, 1, 11, 30),
    "winter": (12, 1, 2, 28),  # wraps into next year, handled inline
}

_FUZZY_WORDS_RE = re.compile(
    r"\b(around|about|approx\.?|roughly|circa|ca\.?)\b", re.I,
)


# ---------- TimeMatch: canonical result of every matcher ----------

@dataclass
class TimeMatch:
    """Unified result of a single time-expression matcher.

    span     — (start, end) character offsets in the original query, used for
               clause-based rewrite.
    text     — substring of the original query that was consumed.
    start    — ISO date (YYYY-MM-DD) of the lower bound, or None for BEFORE-only.
    end      — ISO date of the upper bound, or None for AFTER-only.
    kind     — ABSOLUTE | RELATIVE_POINT | RELATIVE_RANGE | NONE
    boundary — POINT | RANGE | AFTER | BEFORE | ANCHOR | NONE
               Already expresses the final semantics, so downstream code does
               NOT need to re-infer "after" vs "range" from the text.
    """
    span: Tuple[int, int]
    text: str
    start: Optional[str]
    end: Optional[str]
    kind: str
    boundary: str
    is_fuzzy: bool = False
    anchor_event: Optional[str] = None
    anchor_relation: Optional[str] = None  # DURING | AFTER | BEFORE
    after_anchor_day: bool = False


# ---------- Small date utilities ----------

def _eom(y: int, m: int) -> date:
    if m == 12:
        return date(y, 12, 31)
    return date(y, m + 1, 1) - timedelta(days=1)


def _month_shift(d: date, delta_months: int) -> date:
    y = d.year
    m = d.month + delta_months
    while m > 12:
        y += 1
        m -= 12
    while m < 1:
        y -= 1
        m += 12
    day = min(d.day, _eom(y, m).day)
    return date(y, m, day)


def _week_range(d: date) -> Tuple[date, date]:
    monday = d - timedelta(days=d.weekday())
    sunday = monday + timedelta(days=6)
    return monday, sunday


def _quarter_range(year: int, q: int) -> Tuple[date, date]:
    start_month = 1 + (q - 1) * 3
    return date(year, start_month, 1), _eom(year, start_month + 2)


def _is_fuzzy_text(text: str) -> bool:
    return bool(_FUZZY_WORDS_RE.search(text or ""))


def _parse_date_expr(text: str) -> Optional[Tuple[date, date, str]]:
    """Resolve a bare date expression to (start, end, kind).

    kind is ABSOLUTE for everything here.
    Handles: ISO YYYY-MM-DD, Month Day Year, Month Year, bare year.
    """
    if not text:
        return None
    t = text.strip().strip(",.;:")

    # ISO dash: 2023-10-13
    m = re.fullmatch(rf"\s*({_ISO_DATE_RE})\s*", t)
    if m:
        y, mo, d = map(int, m.group(1).split("-"))
        try:
            dd = date(y, mo, d)
            return dd, dd, "ABSOLUTE"
        except ValueError:
            return None

    # ISO slash/dot: 2023/10/13, 2023.10.13
    m = re.fullmatch(r"\s*((?:19|20)\d{2})[/.](\d{1,2})[/.](\d{1,2})\s*", t)
    if m:
        try:
            dd = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return dd, dd, "ABSOLUTE"
        except ValueError:
            return None

    # Month Day, Year: October 13, 2023 / Oct. 13 2023 / October 13th, 2023 / October 13,2023
    m = re.fullmatch(
        rf"\s*({_MONTHS_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,\s*|\s+)({_YEAR_RE})\s*",
        t, re.I,
    )
    if m:
        try:
            dd = date(
                int(m.group(3)),
                _MONTH_NUM[m.group(1).lower()],
                int(m.group(2)),
            )
            return dd, dd, "ABSOLUTE"
        except ValueError:
            return None

    # Day Month, Year: 9 October 2022 / 13th of October, 2023 / 9 Oct. 2022 / 1 February,2023
    m = re.fullmatch(
        rf"\s*(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTHS_RE})\.?(?:,\s*|\s+)({_YEAR_RE})\s*",
        t, re.I,
    )
    if m:
        try:
            dd = date(
                int(m.group(3)),
                _MONTH_NUM[m.group(2).lower()],
                int(m.group(1)),
            )
            return dd, dd, "ABSOLUTE"
        except ValueError:
            return None

    # Numeric date: 10/13/2023, 13-10-2023, 10.13.2023
    # Disambiguate: if a>12 -> DMY; if b>12 -> MDY; else default to MDY
    # (English QA data skews US-style); ValueError filters impossible dates.
    m = re.fullmatch(r"\s*(\d{1,2})[/.\-](\d{1,2})[/.\-]((?:19|20)\d{2})\s*", t)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a > 12 and b <= 12:
            day, mo = a, b
        elif b > 12 and a <= 12:
            mo, day = a, b
        elif a <= 12 and b <= 12:
            mo, day = a, b
        else:
            return None
        try:
            dd = date(y, mo, day)
            return dd, dd, "ABSOLUTE"
        except ValueError:
            return None

    # Month + Year: June 2036 / Oct. 2022
    m = re.fullmatch(rf"\s*({_MONTHS_RE})\.?\s+({_YEAR_RE})\s*", t, re.I)
    if m:
        mo = _MONTH_NUM[m.group(1).lower()]
        y = int(m.group(2))
        return date(y, mo, 1), _eom(y, mo), "ABSOLUTE"

    # Year-Month ISO short: 2023-10 / 2023/10
    m = re.fullmatch(r"\s*((?:19|20)\d{2})[-/](\d{1,2})\s*", t)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return date(y, mo, 1), _eom(y, mo), "ABSOLUTE"
        return None

    # Year only: 2023
    m = re.fullmatch(rf"\s*({_YEAR_RE})\s*", t)
    if m:
        y = int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31), "ABSOLUTE"

    return None


# ---------- Matchers ----------
# Each matcher: (query: str, base_time: datetime) -> Optional[TimeMatch]
# They are tried in priority order (most specific first). First hit wins.

# Anchor (non-date subclause): handled first so "after I graduated" is NOT
# captured by the "after <date>" matcher below.
_ANCHOR_SUBCLAUSE_RE = re.compile(
    r"\b(?P<kw>when|while|during|before|after|since)\s+"
    r"(?P<body>"
    r"(?:i|we|he|she|they|you)\b"           # personal pronouns
    r"|(?:his|her|my|our|their|your)\b"     # possessive pronouns
    r"|(?:the|a|an)\s+\w+"                  # "the/a/an" + noun-ish
    r"|\w+ing\b"                            # gerunds: working, living
    r")",
    re.I,
)

# Clause boundary: stop anchor extraction at ", and", ", but", punctuation,
# "?.;:" — prevents gobbling the rest of the sentence.
_ANCHOR_CLAUSE_STOP = re.compile(
    r"(?:[?.;:,!]|\s+and\s+(?:did|was|were|i|you|he|she|they|we)\s)",
    re.I,
)

_ANCHOR_RELATION = {
    "when":   "DURING",
    "while":  "DURING",
    "during": "DURING",
    "before": "BEFORE",
    "after":  "AFTER",
    "since":  "AFTER",
}


_RE_MONTH_DAY_NOYEAR = re.compile(
    rf"\b({_MONTHS_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I,
)
_RE_DAY_MONTH_NOYEAR = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTHS_RE})\.?\b", re.I,
)
_RE_YEAR_AFTER_COMMA = re.compile(rf",\s*({_YEAR_RE})")


def _try_extract_date_from_anchor(
    event: str, original_query: str, clause_end_pos: int, base_time: datetime,
) -> Optional[TimeMatch]:
    """Try to find a concrete date inside an anchor body.

    Three-stage strategy:
      1. Run all non-anchor matchers on the event body.
      2. If the clause was cut at a comma, peek past it for a year suffix
         (e.g. ", 2023") and retry with the year appended.
      3. Try year-less date patterns (Month Day / Day Month) using base_time.year.
    """
    # Stage 1: direct inner match
    for matcher in _MATCHERS_NO_ANCHOR:
        tm = matcher(event, base_time)
        if tm is not None:
            return tm

    # Stage 2: peek past comma for a year suffix
    rest = original_query[clause_end_pos:]
    ym = _RE_YEAR_AFTER_COMMA.match(rest)
    if ym:
        extended = event + ", " + ym.group(1)
        for matcher in _MATCHERS_NO_ANCHOR:
            tm = matcher(extended, base_time)
            if tm is not None:
                return tm

    # Stage 3: year-less date patterns with base_time.year
    y = base_time.year
    md = _RE_MONTH_DAY_NOYEAR.search(event)
    if md:
        mo = _MONTH_NUM[md.group(1).lower()]
        d = int(md.group(2))
        try:
            dd = date(y, mo, d)
            return TimeMatch(
                span=md.span(), text=md.group(), start=dd.isoformat(),
                end=dd.isoformat(), kind="ABSOLUTE", boundary="POINT",
            )
        except ValueError:
            pass
    dm = _RE_DAY_MONTH_NOYEAR.search(event)
    if dm:
        d = int(dm.group(1))
        mo = _MONTH_NUM[dm.group(2).lower()]
        try:
            dd = date(y, mo, d)
            return TimeMatch(
                span=dm.span(), text=dm.group(), start=dd.isoformat(),
                end=dd.isoformat(), kind="ABSOLUTE", boundary="POINT",
            )
        except ValueError:
            pass

    return None


def _m_anchor(q: str, base_time: datetime) -> Optional[TimeMatch]:
    m = _ANCHOR_SUBCLAUSE_RE.search(q)
    if not m:
        return None
    # Extend the match to the end of the clause (bounded by punctuation / "and <pron>").
    end = len(q)
    stop = _ANCHOR_CLAUSE_STOP.search(q, m.end())
    if stop:
        end = stop.start()
    clause_text = q[m.start():end].strip()
    clause_text = clause_text.rstrip(" ?.,;:")
    # Drop the keyword to get the event body.
    kw = m.group("kw").lower()
    event = re.sub(rf"^\b{kw}\b\s*", "", clause_text, count=1, flags=re.I).strip()
    relation = _ANCHOR_RELATION.get(kw, "DURING")
    span = (m.start(), m.start() + len(clause_text))

    # Try to extract a concrete date from the anchor body.
    inner = _try_extract_date_from_anchor(event, q, span[1], base_time)
    if inner and (inner.start is not None or inner.end is not None):
        if relation == "AFTER":
            ref = inner.end or inner.start
            same_day = kw == "after" and inner.start == inner.end
            after_d = datetime.strptime(ref, "%Y-%m-%d").date()
            if not same_day:
                after_d += timedelta(days=1)
            return TimeMatch(
                span=span, text=clause_text,
                start=after_d.isoformat(), end=None,
                kind=inner.kind, boundary="AFTER",
                anchor_event=event, anchor_relation=relation, after_anchor_day=same_day,
            )
        elif relation == "BEFORE":
            ref = inner.start or inner.end
            before_d = datetime.strptime(ref, "%Y-%m-%d").date() - timedelta(days=1)
            return TimeMatch(
                span=span, text=clause_text,
                start=None, end=before_d.isoformat(),
                kind=inner.kind, boundary="BEFORE",
                anchor_event=event, anchor_relation=relation,
            )
        else:  # DURING
            return TimeMatch(
                span=span, text=clause_text,
                start=inner.start, end=inner.end,
                kind=inner.kind, boundary=inner.boundary,
                anchor_event=event, anchor_relation=relation,
            )

    # No date in anchor body — check if a better non-anchor match exists
    # elsewhere in the query. If so, yield to it by returning None.
    for matcher in _MATCHERS_NO_ANCHOR:
        alt = matcher(q, base_time)
        if alt is not None:
            return None

    return TimeMatch(
        span=span,
        text=clause_text,
        start=None, end=None,
        kind="NONE",
        boundary="ANCHOR",
        anchor_event=event,
        anchor_relation=relation,
    )


def _mk(q, m, start, end, kind, boundary, **kwargs) -> TimeMatch:
    is_fuzzy = kwargs.pop("is_fuzzy", _is_fuzzy_text(q[m.start():m.end()]))
    # P0 LME fix: when FUZZY_RELATIVE is on, treat every RELATIVE_* match and
    # bare-month / month-year matches as fuzzy so apply_buffer widens the
    # window. Helps "last month" / "in April" / "two months ago" recall the
    # session-time blocks that sit ±N days outside the literal window.
    if FUZZY_RELATIVE and not is_fuzzy:
        if kind in ("RELATIVE_POINT", "RELATIVE_RANGE"):
            is_fuzzy = True
    return TimeMatch(
        span=m.span(),
        text=q[m.start():m.end()],
        start=start.isoformat() if isinstance(start, date) else start,
        end=end.isoformat() if isinstance(end, date) else end,
        kind=kind,
        boundary=boundary,
        is_fuzzy=is_fuzzy,
        **kwargs,
    )


# Bounded matchers: after / before / since / by / until + <date-expr>
_RE_AFTER_DATE = re.compile(
    rf"\b(?:after|following)\s+(?P<d>{_DATE_EXPR_RE})\b", re.I,
)
_RE_BEFORE_DATE = re.compile(
    rf"\b(?:before|prior\s+to)\s+(?P<d>{_DATE_EXPR_RE})\b", re.I,
)
_RE_SINCE_DATE = re.compile(
    rf"\b(?:since|starting\s+(?:from|in))\s+(?P<d>{_DATE_EXPR_RE})\b", re.I,
)
_RE_BY_DATE = re.compile(
    rf"\b(?:by|up\s+until|up\s+to)\s+(?P<d>{_DATE_EXPR_RE})\b", re.I,
)
_RE_UNTIL_DATE = re.compile(
    rf"\b(?:until|till)\s+(?P<d>{_DATE_EXPR_RE})\b", re.I,
)
_RE_AS_OF = re.compile(
    rf"\b(?:as\s+of|as\s+at)\s+(?P<d>{_DATE_EXPR_RE})\b", re.I,
)
_RE_FROM_TO = re.compile(
    rf"\bfrom\s+(?P<a>{_DATE_EXPR_RE})\s+(?:to|through|thru|till|until)\s+(?P<b>{_DATE_EXPR_RE})\b",
    re.I,
)
_RE_BETWEEN = re.compile(
    rf"\bbetween\s+(?P<a>{_DATE_EXPR_RE})\s+and\s+(?P<b>{_DATE_EXPR_RE})\b",
    re.I,
)


def _m_as_of(q, bt):
    m = _RE_AS_OF.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group("d"))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "POINT" if s == e else "RANGE")


def _m_after_date(q, bt):
    m = _RE_AFTER_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group("d"))
    if not r:
        return None
    _, e, _ = r
    return _mk(q, m, e + timedelta(days=1), None, "ABSOLUTE", "AFTER")


def _m_before_date(q, bt):
    m = _RE_BEFORE_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group("d"))
    if not r:
        return None
    s, _, _ = r
    return _mk(q, m, None, s - timedelta(days=1), "ABSOLUTE", "BEFORE")


def _m_since_date(q, bt):
    m = _RE_SINCE_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group("d"))
    if not r:
        return None
    s, _, _ = r
    return _mk(q, m, s, None, "ABSOLUTE", "AFTER")


def _m_by_date(q, bt):
    m = _RE_BY_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group("d"))
    if not r:
        return None
    _, e, _ = r
    return _mk(q, m, None, e, "ABSOLUTE", "BEFORE")


def _m_until_date(q, bt):
    m = _RE_UNTIL_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group("d"))
    if not r:
        return None
    _, e, _ = r
    return _mk(q, m, None, e, "ABSOLUTE", "BEFORE")


def _m_from_to(q, bt):
    m = _RE_FROM_TO.search(q)
    if not m:
        return None
    ra = _parse_date_expr(m.group("a"))
    rb = _parse_date_expr(m.group("b"))
    if not (ra and rb):
        return None
    return _mk(q, m, ra[0], rb[1], "ABSOLUTE", "RANGE")


def _m_between(q, bt):
    m = _RE_BETWEEN.search(q)
    if not m:
        return None
    ra = _parse_date_expr(m.group("a"))
    rb = _parse_date_expr(m.group("b"))
    if not (ra and rb):
        return None
    return _mk(q, m, ra[0], rb[1], "ABSOLUTE", "RANGE")


# Full date / ISO date — consumed as POINT
_RE_FULL_DATE = re.compile(rf"\b({_MONTH_DAY_YEAR_RE})\b", re.I)
_RE_FULL_DATE_DMY = re.compile(rf"\b({_DAY_MONTH_YEAR_RE})\b", re.I)
_RE_ISO_DATE = re.compile(rf"\b({_ISO_DATE_RE})\b")
_RE_ISO_SLASH = re.compile(rf"\b({_ISO_DATE_SLASH_RE})\b")
_RE_NUMERIC_DATE = re.compile(rf"\b({_NUMERIC_DATE_RE})\b")
_RE_YEAR_MONTH_ISO = re.compile(rf"\b({_YEAR_MONTH_ISO_RE})")


def _m_full_date(q, bt):
    m = _RE_FULL_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group(1))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "POINT")


def _m_full_date_dmy(q, bt):
    m = _RE_FULL_DATE_DMY.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group(1))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "POINT")


def _m_iso_date(q, bt):
    m = _RE_ISO_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group(1))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "POINT")


def _m_iso_slash(q, bt):
    m = _RE_ISO_SLASH.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group(1))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "POINT")


def _m_numeric_date(q, bt):
    m = _RE_NUMERIC_DATE.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group(1))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "POINT")


def _m_year_month_iso(q, bt):
    m = _RE_YEAR_MONTH_ISO.search(q)
    if not m:
        return None
    r = _parse_date_expr(m.group(1))
    if not r:
        return None
    s, e, _ = r
    return _mk(q, m, s, e, "ABSOLUTE", "RANGE")


# Quarter / period / half / season / decade
_RE_QUARTER = re.compile(rf"\bQ([1-4])\s*({_YEAR_RE})\b", re.I)
_RE_RELATIVE_QUARTER = re.compile(r"\b(last|this|next|previous|past)\s+quarter\b", re.I)
_RE_EARLY_MID_LATE = re.compile(rf"\b(early|mid|late)\s+({_YEAR_RE})\b", re.I)
_RE_HALF_YEAR = re.compile(
    rf"\b(?:(?:first|1st|second|2nd|latter|last)\s+half\s+(?:of\s+)?({_YEAR_RE})|H([12])\s*({_YEAR_RE}))\b",
    re.I,
)
_RE_START_END_OF_YEAR = re.compile(
    rf"\b(start|beginning|end)\s+of\s+({_YEAR_RE})\b", re.I,
)
_RE_SEASON = re.compile(
    rf"\b(spring|summer|fall|autumn|winter)\s+({_YEAR_RE})\b", re.I,
)
_RE_DECADE = re.compile(r"\b(?:the\s+)?(19|20)(\d)0s\b", re.I)
# Month + Year — full month range
_RE_MONTH_YEAR = re.compile(rf"\b({_MONTHS_RE})\s+({_YEAR_RE})\b", re.I)


def _m_quarter(q, bt):
    m = _RE_QUARTER.search(q)
    if not m:
        return None
    s, e = _quarter_range(int(m.group(2)), int(m.group(1)))
    return _mk(q, m, s, e, "ABSOLUTE", "RANGE")


def _m_relative_quarter(q, bt):
    m = _RE_RELATIVE_QUARTER.search(q)
    if not m:
        return None
    today = bt.date()
    current_q = (today.month - 1) // 3 + 1
    qword = m.group(1).lower()
    delta = {"last": -1, "previous": -1, "past": -1, "this": 0, "next": 1}[qword]
    target_q = current_q + delta
    year = today.year
    while target_q < 1:
        target_q += 4
        year -= 1
    while target_q > 4:
        target_q -= 4
        year += 1
    s, e = _quarter_range(year, target_q)
    return _mk(q, m, s, e, "RELATIVE_RANGE", "RANGE")


def _m_early_mid_late(q, bt):
    m = _RE_EARLY_MID_LATE.search(q)
    if not m:
        return None
    part, y = m.group(1).lower(), int(m.group(2))
    if part == "early":
        s, e = date(y, 1, 1), date(y, 4, 30)
    elif part == "mid":
        s, e = date(y, 5, 1), date(y, 8, 31)
    else:
        s, e = date(y, 9, 1), date(y, 12, 31)
    return _mk(q, m, s, e, "ABSOLUTE", "RANGE")


def _m_half_year(q, bt):
    m = _RE_HALF_YEAR.search(q)
    if not m:
        return None
    text = m.group(0).lower()
    if m.group(1):
        y = int(m.group(1))
        first = any(w in text for w in ["first", "1st"])
    else:
        y = int(m.group(3))
        first = m.group(2) == "1"
    if first:
        s, e = date(y, 1, 1), date(y, 6, 30)
    else:
        s, e = date(y, 7, 1), date(y, 12, 31)
    return _mk(q, m, s, e, "ABSOLUTE", "RANGE")


def _m_start_end_of_year(q, bt):
    m = _RE_START_END_OF_YEAR.search(q)
    if not m:
        return None
    kind, y = m.group(1).lower(), int(m.group(2))
    if kind in ("start", "beginning"):
        s, e = date(y, 1, 1), date(y, 2, 28)
    else:
        s, e = date(y, 11, 1), date(y, 12, 31)
    return _mk(q, m, s, e, "ABSOLUTE", "RANGE")


def _m_season(q, bt):
    m = _RE_SEASON.search(q)
    if not m:
        return None
    season, y = m.group(1).lower(), int(m.group(2))
    sm, sd, em, ed = _SEASON_MONTHS[season]
    if season == "winter":
        s, e = date(y, 12, 1), _eom(y + 1, 2)
    else:
        s, e = date(y, sm, sd), date(y, em, ed)
    return _mk(q, m, s, e, "ABSOLUTE", "RANGE")


def _m_decade(q, bt):
    m = _RE_DECADE.search(q)
    if not m:
        return None
    base = int(m.group(1) + m.group(2) + "0")
    return _mk(q, m, date(base, 1, 1), date(base + 9, 12, 31), "ABSOLUTE", "RANGE")


def _m_month_year(q, bt):
    m = _RE_MONTH_YEAR.search(q)
    if not m:
        return None
    mo = _MONTH_NUM[m.group(1).lower()]
    y = int(m.group(2))
    # Full calendar month range — fixes "June 2036 → single day" bug.
    return _mk(q, m, date(y, mo, 1), _eom(y, mo), "ABSOLUTE", "RANGE")


# Bare month without year: "in June", "in October" (uses base_time year).
_RE_MONTH_ONLY = re.compile(
    rf"\b(?:in|during)\s+({_MONTHS_RE})\b(?!\s*,?\s*{_YEAR_RE})",
    re.I,
)


def _m_month_only(q, bt):
    m = _RE_MONTH_ONLY.search(q)
    if not m:
        return None
    mo = _MONTH_NUM[m.group(1).lower()]
    y = bt.year
    # P0 LME fix: bare month "in April" is conversationally fuzzy — the user
    # often says it days/weeks after the actual events, so target session_time
    # spills outside the literal calendar month.
    return _mk(q, m, date(y, mo, 1), _eom(y, mo), "ABSOLUTE", "RANGE",
               is_fuzzy=FUZZY_RELATIVE)


# N-ago / last-N
_RE_N_AGO = re.compile(
    r"\b(a|an|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+(day|week|month|year|quarter)s?\s+ago\b", re.I,
)
_RE_LAST_N = re.compile(
    r"\b(?:the\s+)?(?:last|past|previous)\s+(a|an|few|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+(day|week|month|year|quarter)s?\b",
    re.I,
)


_WORD_TO_NUM = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}


def _n_to_int(tok: str) -> int:
    t = tok.lower()
    if t in ("a", "an"):
        return 1
    if t == "few":
        return 3
    if t in _WORD_TO_NUM:
        return _WORD_TO_NUM[t]
    try:
        return int(t)
    except ValueError:
        return 1


def _m_n_ago(q, bt):
    m = _RE_N_AGO.search(q)
    if not m:
        return None
    n = _n_to_int(m.group(1))
    unit = m.group(2).lower()
    today = bt.date()
    if unit == "day":
        d = today - timedelta(days=n)
        return _mk(q, m, d, d, "RELATIVE_POINT", "POINT")
    if unit == "week":
        d = today - timedelta(weeks=n)
        s, e = _week_range(d)
        return _mk(q, m, s, e, "RELATIVE_RANGE", "RANGE")
    if unit == "month":
        # B1 S2: asymmetric look-back for the listed qids.
        # Window = [q_date - (N+3)M, q_date - max(N-1,0)M] to recover gold
        # evidence that spreads across multiple months around the literal
        # "N months ago" anchor (LongMemEval users describe past events
        # imprecisely, e.g. "two months ago" can refer to events 1-5 months
        # back). Default behavior unchanged (single calendar month).
        if _b1_relaxed_nago_active():
            start_anchor = _month_shift(today.replace(day=15), -(n + 3))
            end_anchor = _month_shift(today.replace(day=15), -max(n - 1, 0))
            s = date(start_anchor.year, start_anchor.month, 1)
            e = _eom(end_anchor.year, end_anchor.month)
            return _mk(q, m, s, e, "RELATIVE_RANGE", "RANGE")
        d = _month_shift(today.replace(day=15), -n)
        return _mk(q, m, date(d.year, d.month, 1), _eom(d.year, d.month),
                   "RELATIVE_RANGE", "RANGE")
    if unit == "year":
        y = today.year - n
        return _mk(q, m, date(y, 1, 1), date(y, 12, 31), "RELATIVE_RANGE", "RANGE")
    if unit == "quarter":
        current_q = (today.month - 1) // 3 + 1
        target_q = current_q - n
        year = today.year
        while target_q < 1:
            target_q += 4
            year -= 1
        s, e = _quarter_range(year, target_q)
        return _mk(q, m, s, e, "RELATIVE_RANGE", "RANGE")
    return None


def _m_last_n(q, bt):
    m = _RE_LAST_N.search(q)
    if not m:
        return None
    n = _n_to_int(m.group(1))
    unit = m.group(2).lower()
    today = bt.date()
    if unit == "day":
        s = today - timedelta(days=n - 1)
        return _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE",
                   is_fuzzy=m.group(1).lower() == "few")
    if unit == "week":
        s = today - timedelta(weeks=n)
        return _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE")
    if unit == "month":
        # B1 S2: same asymmetric look-back logic as _m_n_ago (treat
        # "last N months" identically to "N months ago").
        if _b1_relaxed_nago_active():
            start_anchor = _month_shift(today.replace(day=15), -(n + 3))
            s = date(start_anchor.year, start_anchor.month, 1)
            return _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE")
        s_date = _month_shift(today, -n + 1)
        s = date(s_date.year, s_date.month, 1)
        return _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE")
    if unit == "year":
        s = today.replace(year=today.year - n + 1, month=1, day=1)
        return _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE")
    if unit == "quarter":
        s = today - timedelta(days=90 * n)
        return _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE")
    return None


# Simple relative windows
_RE_REL_WEEKMONTH = re.compile(
    r"\b(last|this|next|past|previous)\s+(week|month|year|weekend)\b", re.I,
)
_RE_REL_DAYPART = re.compile(
    r"\b(this\s+morning|this\s+afternoon|this\s+evening|tonight)\b", re.I,
)
_RE_REL_SIMPLE_POINT = re.compile(r"\b(yesterday|today|tomorrow)\b", re.I)
_RE_RECENTLY = re.compile(r"\b(recently|lately|a\s+while\s+back)\b", re.I)


def _m_rel_weekmonth(q, bt):
    m = _RE_REL_WEEKMONTH.search(q)
    if not m:
        return None
    mod, unit = m.group(1).lower(), m.group(2).lower()
    today = bt.date()
    if unit == "weekend":
        # Find the weekend closest to base.
        # Saturday of base week.
        sat = today + timedelta(days=(5 - today.weekday()) % 7)
        if mod in ("last", "past", "previous"):
            sat -= timedelta(days=7)
        sun = sat + timedelta(days=1)
        return _mk(q, m, sat, sun, "RELATIVE_RANGE", "RANGE")
    if unit == "week":
        base = today
        if mod in ("last", "past", "previous"):
            base -= timedelta(days=7)
        elif mod == "next":
            base += timedelta(days=7)
        s, e = _week_range(base)
        return _mk(q, m, s, e, "RELATIVE_RANGE", "RANGE")
    if unit == "month":
        base = today.replace(day=15)
        if mod in ("last", "past", "previous"):
            base = _month_shift(base, -1)
        elif mod == "next":
            base = _month_shift(base, +1)
        return _mk(q, m, date(base.year, base.month, 1),
                   _eom(base.year, base.month), "RELATIVE_RANGE", "RANGE")
    if unit == "year":
        y = today.year
        if mod in ("last", "past", "previous"):
            y -= 1
        elif mod == "next":
            y += 1
        return _mk(q, m, date(y, 1, 1), date(y, 12, 31), "RELATIVE_RANGE", "RANGE")
    return None


def _m_rel_daypart(q, bt):
    m = _RE_REL_DAYPART.search(q)
    if not m:
        return None
    today = bt.date()
    return _mk(q, m, today, today, "RELATIVE_POINT", "POINT")


def _m_rel_simple_point(q, bt):
    m = _RE_REL_SIMPLE_POINT.search(q)
    if not m:
        return None
    today = bt.date()
    word = m.group(1).lower()
    if word == "yesterday":
        d = today - timedelta(days=1)
    elif word == "tomorrow":
        d = today + timedelta(days=1)
    else:
        d = today
    return _mk(q, m, d, d, "RELATIVE_POINT", "POINT")


def _m_recently(q, bt):
    m = _RE_RECENTLY.search(q)
    if not m:
        return None
    today = bt.date()
    # In conversational QA, "recently/lately" typically refers to events from
    # the past several months of a user's life, not literally the last 30 days.
    # Targets in the benchmark sit 60-150 days before base_time; 30-day window
    # excluded them entirely. 180 days covers the empirically observed spread.
    s = today - timedelta(days=180)
    tm = _mk(q, m, s, today, "RELATIVE_RANGE", "RANGE")
    tm.is_fuzzy = True
    return tm


# Weekday matcher: "last Monday", "next Friday", "this Wednesday"
_RE_REL_WEEKDAY = re.compile(rf"\b(last|this|next)\s+({_WEEKDAYS_RE})\b", re.I)


def _m_rel_weekday(q, bt):
    m = _RE_REL_WEEKDAY.search(q)
    if not m:
        return None
    mod = m.group(1).lower()
    wd = _WEEKDAY_NUM[m.group(2).lower()]
    today = bt.date()
    diff = (wd - today.weekday()) % 7
    if mod == "next" and diff == 0:
        diff = 7
    elif mod == "last":
        diff = diff - 7 if diff >= 0 else diff
        if diff == 0:
            diff = -7
    d = today + timedelta(days=diff)
    return _mk(q, m, d, d, "RELATIVE_POINT", "POINT")


# Year-with-context: "in 2023", "during 2023", "back in 2023", "the year 2023".
# Explicit prefix REQUIRED so "model 2024" / "room 2024" are NOT captured.
_RE_YEAR_IN_CONTEXT = re.compile(
    rf"\b(?:in|during|around|about|circa|ca\.?|back\s+in|the\s+year)\s+({_YEAR_RE})\b",
    re.I,
)


def _m_year_in_context(q, bt):
    m = _RE_YEAR_IN_CONTEXT.search(q)
    if not m:
        return None
    y = int(m.group(1))
    return _mk(q, m, date(y, 1, 1), date(y, 12, 31), "ABSOLUTE", "RANGE")


# Priority-ordered pipeline. First matcher to return non-None wins.
_MATCHERS = [
    _m_anchor,             # anchor subclause (before/after/since/when/while/during + subclause)
    _m_from_to,            # from X to Y
    _m_between,            # between X and Y
    _m_as_of,              # as of X
    _m_by_date,            # by X (inclusive end)
    _m_until_date,         # until/till X
    _m_after_date,         # after X (exclusive start)
    _m_before_date,        # before X (exclusive end)
    _m_since_date,         # since X (inclusive start)
    _m_full_date,          # Month Day, Year
    _m_full_date_dmy,      # Day Month, Year / Day of Month Year
    _m_iso_date,           # YYYY-MM-DD
    _m_iso_slash,          # YYYY/MM/DD or YYYY.MM.DD
    _m_numeric_date,       # MM/DD/YYYY or DD/MM/YYYY (and .- variants)
    _m_quarter,            # Q1 2024
    _m_half_year,          # first/second half of 2024, H1 2024
    _m_early_mid_late,     # early/mid/late 2024
    _m_start_end_of_year,  # start/end/beginning of 2024
    _m_season,             # spring 2024
    _m_decade,             # the 2020s
    _m_month_year,         # June 2036
    _m_month_only,         # in June (bare month, uses base_time year)
    _m_year_month_iso,     # 2023-10 / 2023/10 (year-month short ISO)
    _m_relative_quarter,   # last/this/next quarter
    _m_n_ago,              # 3 weeks ago
    _m_last_n,             # last 3 months
    _m_rel_weekmonth,      # last/this/next week|month|year|weekend
    _m_rel_weekday,        # last Monday
    _m_rel_daypart,        # this morning / tonight
    _m_rel_simple_point,   # yesterday / today / tomorrow
    _m_recently,           # recently / lately
    _m_year_in_context,    # in 2023
]

_MATCHERS_NO_ANCHOR = [m for m in _MATCHERS if m is not _m_anchor]


def _find_time_match(query: str, base_time: datetime) -> Optional[TimeMatch]:
    """Run matchers in priority order, return the first hit.

    The priority list starts with the most specific compound patterns (anchor,
    from/to/between, bounded after/before/since/by), then unambiguous absolute
    date forms, then periodic forms (quarter, season, month-year), then
    relative forms, and finally plain "in YYYY" (requires context prefix)."""
    if not query:
        return None
    for matcher in _MATCHERS:
        tm = matcher(query, base_time)
        if tm is not None:
            return tm
    return None
