"""Original local normalization helpers used by the M1 build."""

from datetime import datetime, timezone
import os
import pathlib
import re
from typing import Any, List, Tuple


def _try_load_dotenv(dotenv_path: str = ".env") -> None:
    """Best-effort .env loader (no external dependency).

    Only fills keys that are missing from the current process environment.
    Supports simple KEY=VALUE lines with optional single/double quotes.
    """
    try:
        if not os.path.exists(dotenv_path):
            return
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if not key:
                    continue
                if key in os.environ and os.environ[key].strip():
                    continue
                if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                    val = val[1:-1]
                os.environ[key] = val
    except Exception:
        return


def to_iso8601_locomo(t: str) -> str | None:
    """Parse LoCoMo-style datetime strings into ISO8601.

    Examples:
    - "1:56 pm on 8 May, 2023" -> "2023-05-08T13:56:00"
    - "8 May, 2023" -> "2023-05-08"
    Returns None when input is not a recognized LoCoMo format.
    """
    s = (t or "").strip()
    if not s or s.lower() == "unknown":
        return None

    s_norm = re.sub(r"\s+", " ", s).strip()
    s_norm = re.sub(r"\b(am|pm)\b", lambda m: m.group(1).upper(), s_norm, flags=re.IGNORECASE)

    fmts = (
        "%I:%M %p on %d %B, %Y",  # 1:56 PM on 8 May, 2023
        "%I:%M %p on %d %b, %Y",  # 1:56 PM on 8 May, 2023 (abbr month)
        "%d %B, %Y",              # 8 May, 2023
        "%d %b, %Y",              # 8 May, 2023 (abbr month)
    )

    for fmt in fmts:
        try:
            dt = datetime.strptime(s_norm, fmt)
            has_time = ("%H" in fmt) or ("%I" in fmt)
            return dt.strftime("%Y-%m-%dT%H:%M:%S") if has_time else dt.strftime("%Y-%m-%d")
        except Exception:
            pass
    return None


def to_iso8601_if_possible(t: str) -> str:
    """Convert dataset time like 'Sep 04, 2025, 11:57:31' -> '2025-09-04T11:57:31'.
    Keep ISO-like strings as-is. Return 'Unknown' if empty.
    """
    s = (t or "").strip()
    if not s or s.lower() == "unknown":
        return "Unknown"

    # already ISO-ish (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS...)
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s

    # LoCoMo datetime/date format branch
    locomo_iso = to_iso8601_locomo(s)
    if locomo_iso is not None:
        return locomo_iso

    # LongMemEval-style format: "YYYY/MM/DD (Dow) HH:MM" or date-only
    try:
        s2 = re.sub(r"\s*\([^\)]*\)\s*", " ", s).strip()
        s2 = re.sub(r"\s+", " ", s2)
        for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d"):
            try:
                dt = datetime.strptime(s2, fmt)
                has_time = "%H" in fmt
                return dt.strftime("%Y-%m-%dT%H:%M:%S") if has_time else dt.strftime("%Y-%m-%d")
            except Exception:
                pass
    except Exception:
        pass

    # Try parse common dataset formats
    for fmt in ("%b %d, %Y, %H:%M:%S", "%b %d, %Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%dT%H:%M:%S") if ":%S" in fmt else dt.strftime("%Y-%m-%d")
        except Exception:
            pass

    # Fallback: try your existing parser (if present)
    try:
        dt, _ = _parse_event_time_range(f"[{s}, {s}] x")
        if dt is not None:
            return dt.strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        pass

    return s


def infer_event_type(description: str) -> str:
    """
    Heuristic event type classifier based on linguistic patterns.

    Rules:
    1. OCCURRENCE: One-time actions (happened/completed/changed)
    2. STATE: Ongoing changeable states (be/have + role/preference/habit)
    3. ATTRIBUTE: Stable identity facts (name/MBTI/nationality/birth date)
    4. INTENTION: Future-oriented plans/goals

    Priority: INTENTION > ATTRIBUTE > OCCURRENCE > STATE
    """
    s = (description or "").strip().lower()

    # 1. INTENTION: Future-oriented plans (highest priority)
    intention_markers = (
        "plans to ", "plan to ",
        "will ", "aims to ", "aim to ",
        "wants to ", "want to ",
        "hopes to ", "hope to ",
        "intends to ", "intend to ",
        "going to ", "preparing to ",
    )
    if any(m in s for m in intention_markers):
        return "INTENTION"

    # 2. ATTRIBUTE: Stable identity facts (check before OCCURRENCE)
    # These are timeless structural information
    attribute_markers = (
        "name is ", "name: ",
        "mbti is ", "mbti: ",
        "nationality is ", "nationality: ",
        "gender is ", "gender: ",
        "birth date is ", "birthday is ",
        "blood type is ", "blood type: ",
        "ethnicity is ", "ethnicity: ",
    )
    if any(m in s for m in attribute_markers):
        return "ATTRIBUTE"

    # 3. OCCURRENCE: One-time events (state changes, completed actions)
    # Priority: Any state change is OCCURRENCE
    occurrence_markers = (
        "was born ", "got married", "became ",
        "started ", "stopped ", "finished ",
        "moved to ", "graduated ", "died ",
        "divorced ", "quit ", "joined ",
        "bought ", "sold ", "visited ",
        "met ", "left ", "arrived ",
        "got ", "received ", "won ",
        "lost ", "broke up", "retired ",
    )
    if any(m in s for m in occurrence_markers):
        return "OCCURRENCE"

    # 4. STATE: Ongoing changeable states (lowest priority)
    # Uses be/have to describe roles, preferences, habits
    # Note: Age is always STATE (e.g., "is 30 years old")
    state_markers = (
        "is married", "is single", "is divorced",
        "works as ", "works at ",
        "lives in ", "lives at ",
        "likes ", "dislikes ", "prefers ",
        "doesn't like ", "does not like ",
        "has a ", "has been ",
        "is a ", "is an ",
        " years old", " year old",  # Age indicators
    )
    if any(m in s for m in state_markers):
        return "STATE"

    # Default: If uncertain, default to OCCURRENCE
    # (Rule 9: When hesitating between OCCURRENCE and ATTRIBUTE, prioritize OCCURRENCE)
    return "OCCURRENCE"


def _parse_event_time_range(event_line: str) -> Tuple[datetime | None, datetime | None]:
    """Parse event line format: "[start, end] event" into datetimes.

    Accepts ISO8601 (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS) and
    the dataset style (e.g., "Sep 04, 2025, 09:27:31").
    Returns (None, None) if not parseable.
    """

    def _extract_dt_candidates(text: str) -> List[str]:
        t = str(text or "")
        # Prefer ISO; else dataset format with commas.
        iso_dt = re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:?\d{2})?", t)
        if iso_dt:
            return iso_dt
        iso_date = re.findall(r"\d{4}-\d{2}-\d{2}", t)
        if iso_date:
            return iso_date
        ds_dt = re.findall(r"[A-Za-z]{3} \d{2}, \d{4}, \d{2}:\d{2}:\d{2}", t)
        if ds_dt:
            return ds_dt
        ds_date = re.findall(r"[A-Za-z]{3} \d{2}, \d{4}", t)
        return ds_date

    def _parse_datetime_fuzzy(s: str) -> datetime | None:
        s = (s or "").strip()
        s = s.strip('"').strip("'").strip("`")
        if not s or s.lower() == "unknown":
            return None

        # If the string contains an ISO/dataset substring, extract it.
        cands = _extract_dt_candidates(s)
        if cands:
            s = cands[0]

        # ISO datetime with optional timezone (normalize to naive UTC)
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:?\d{2})?", s):
                s2 = s
                if s2.endswith("Z"):
                    s2 = s2[:-1] + "+00:00"
                if re.fullmatch(r".*[+-]\d{4}$", s2):
                    s2 = s2[:-5] + s2[-5:-2] + ":" + s2[-2:]
                dt = datetime.fromisoformat(s2)
                if dt.tzinfo is not None:
                    dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
                return dt
        except Exception:
            pass

        # ISO date
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
                return datetime.strptime(s, "%Y-%m-%d")
        except Exception:
            pass

        # Dataset timestamp
        for fmt in ("%b %d, %Y, %H:%M:%S", "%b %d, %Y"):
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                continue
        return None

    s = str(event_line or "").strip()
    if not s:
        return None, None
    s = re.sub(r"^\s*[-*]\s+", "", s)

    # Extract up to 2 datetime/date candidates from inside brackets.
    m1 = re.match(r"^\s*\[\s*([^\]]+)\s*\]\s*(.*)$", s)
    if not m1:
        return None, None
    inner = m1.group(1)
    cands = _extract_dt_candidates(inner)
    if not cands:
        return None, None
    if len(cands) == 1:
        dt = _parse_datetime_fuzzy(cands[0])
        return dt, dt

    start_dt = _parse_datetime_fuzzy(cands[0])
    end_dt = _parse_datetime_fuzzy(cands[1])
    if start_dt is not None and end_dt is None:
        end_dt = start_dt
    if end_dt is not None and start_dt is None:
        start_dt = end_dt
    return start_dt, end_dt


def _coerce_temporal_type(t: Any) -> str:
    s = str(t or "").strip().upper()
    # tolerate legacy/alt names if any
    mapping = {
        "EVENT": "OCCURRENCE",
        "WINDOW": "OCCURRENCE",
        "AS_OF": "STATE",
        "PLAN": "INTENTION",
        "PLANNING": "INTENTION",
    }
    s = mapping.get(s, s)
    return s if s in {"OCCURRENCE", "STATE", "ATTRIBUTE", "INTENTION"} else ""
