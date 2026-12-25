"""B1 Pass1: preserve mentions, resolve mapped relative dates locally."""
import json
import re
from pathlib import Path

# Keep the relative-expression coverage gate from the reference B1 snapshot.
_RELATIVE_TEMPORAL_RE = re.compile(
    r"\b(?:today|yesterday|tomorrow|tonight|now|recently|lately|currently|"
    r"presently|previously|earlier|later|soon|the\s+other\s+day)\b"
    r"|\b(?:this|last|next|previous|prior|following|upcoming)\s+"
    r"(?:week|weekend|month|year|decade|century|morning|afternoon|evening|"
    r"night|day|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"quarter|season|summer|spring|fall|winter)\b"
    r"|\b(?:past|recent)\s+(?:days?|weeks?|months?|years?|decades?|centuries)\b"
    r"|\b(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"a\s+few|a\s+couple|several|\d+)\s+(?:days?|weeks?|months?|years?)\s+"
    r"(?:ago|from\s+now|before|later)\b"
    r"|\b(?:in|within|by)\s+(?:a|an|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|\d+)\s+(?:days?|weeks?|months?|years?)\b"
    r"|\b(?:earlier|later)\s+(?:today|this\s+week|this\s+month|this\s+year)\b",
    re.IGNORECASE,
)


def resolve_mentions(data, observation_time, normalize_date, resolver):
    """Return resolved mentions or raise to request the original B0 Pass1."""
    mentions = data["mentions"]
    specs = data["temporal_expressions"]
    if not isinstance(mentions, list) or not all(isinstance(m, str) for m in mentions):
        raise ValueError("invalid_mentions")
    if not isinstance(specs, list):
        raise ValueError("invalid_temporal_expressions")
    mapped = {}
    for spec in specs:
        index = spec["mention_index"]
        expression = spec["expression"]
        if type(index) is not int or not 0 <= index < len(mentions):
            raise ValueError("invalid_mention_index")
        if index in mapped or not isinstance(expression, str) or not expression.strip():
            raise ValueError("duplicate_index_or_empty_expression")
        mapped[index] = expression.strip()
    for index, mention in enumerate(mentions):
        for expression in _RELATIVE_TEMPORAL_RE.findall(mention):
            spec = mapped.get(index, "").lower()
            if not spec or not (expression.lower() in spec or spec in expression.lower()):
                raise ValueError("unmapped_relative_expression")
    if not specs:
        return mentions, 0
    date = normalize_date(str(observation_time or "Unknown"))
    if date == "Unknown":
        raise ValueError("invalid_observation_time")
    resolved = list(mentions)
    for index, expression in mapped.items():
        result = resolver(date[:10], expression)
        if result.get("warning") or not result.get("resolved_expression"):
            raise ValueError("resolver_warning_or_empty_result")
        annotation = result["resolved_expression"]
        if annotation not in resolved[index]:
            resolved[index] += f" ({annotation})"
    return resolved, len(mapped)


def extract_pass1(worker, content, observation_time, prefix):
    import memblock_extractor as mx

    raw = worker.chat_completion(
        mx.Config.PROMPT_DIALOG_EXTRACT_LOCAL_TEMPORAL.replace("{text}", content),
        note=f"{prefix}_NotePS1_Local", json_mode=True,
        extra={"stage": "build"}, enable_functions=False,
    )
    record = {"block": prefix, "fallback": False, "resolved_expressions": 0}
    try:
        data = json.loads(raw)
        data["mentions"], count = resolve_mentions(
            data, observation_time, mx.to_iso8601_if_possible, mx.resolve_temporal_expression
        )
        record["resolved_expressions"] = count
        raw = json.dumps(data, ensure_ascii=False)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        record.update(fallback=True, reason=str(error))
        raw = worker.chat_completion(
            mx.Config.PROMPT_DIALOG_EXTRACT.replace("{text}", content),
            note=f"{prefix}_NotePS1_Fallback", json_mode=True,
            extra={"stage": "build"}, enable_functions=True,
        )
    path = Path(mx.Config.OUTPUT_DIR) / "local_temporal.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    return raw
