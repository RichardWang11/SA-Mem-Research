"""Offline replay and source-level measurement for the HaluMem ablation."""

from datetime import date
import json
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from retrieval.interval_tree_index import TemporalIndex
from retrieval.query_pasing_byllm import dispatch_temporal_filter

METRIC = "content_event_topic_kw"
ARMS = ("none", "auto", "A", "B")
PENDING = {"time_pending", "coverage_pending", "both_pending"}
COMPARISONS = (("none", "auto"), ("auto", "A"), ("A", "B"))


def content_terms(text):
    # Retain negation and numbers, which can change the meaning of an event.
    stop = ENGLISH_STOP_WORDS - {"no", "not", "never", "without", "before", "after"}
    return set(re.findall(r"[\w]+(?:[-'][\w]+)*", text.casefold())) - stop


def assertion_terms(text, role):
    if role == "user":
        return content_terms(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    assertions = [sentence for sentence in sentences if not sentence.rstrip().endswith("?") and
                  not re.search(r"\b(?:could|might|may|would|can)\b", sentence, re.IGNORECASE)]
    return content_terms(" ".join(assertions))


def source_groups(local_ids, matching_terms, utterances, annotation_terms, frequency):
    """Rank assertions and adjacent turns that contribute different annotated terms."""
    candidates = []
    for i, sid in enumerate(local_ids):
        group = [sid]
        overlap = matching_terms[sid] & annotation_terms
        if not overlap:
            continue
        for j in range(i, min(i + 3, len(local_ids))):
            source_id = local_ids[j]
            if j > i:
                previous = local_ids[j - 1]
                if (previous.split(":")[0] != source_id.split(":")[0] or
                        int(source_id.split(":")[-1]) != int(previous.split(":")[-1]) + 1):
                    break
                additional = matching_terms[source_id] & annotation_terms
                if not additional - overlap:
                    # An intervening turn can connect two different assertions.
                    group.append(source_id)
                    continue
                if overlap <= additional:
                    break
                group.append(source_id)
                overlap = overlap | additional
            size = sum(len(matching_terms[key]) for key in group)
            score = sum(frequency[word] ** -0.5 for word in sorted(overlap))
            score /= max(1, size) ** 0.25
            score /= 1.06 ** (len(group) - 1)
            if any(utterances[key]["role"] == "user" for key in group):
                score *= 1.08
            candidates.append((score, tuple(group), overlap))
    candidates.sort(key=lambda item: (-item[0], len(item[1])))
    if not candidates:
        return []
    best, _, anchors = candidates[0]
    groups = []
    for score, group, terms in candidates:
        if score < best * 0.90 or not anchors <= terms:
            continue
        if any(set(existing) <= set(group) or set(group) <= set(existing) for existing in groups):
            continue
        groups.append(group)
    return groups


def automatic_coverage(blocks, block_sources, utterances):
    terms_by_source = {sid: content_terms(source["text"]) for sid, source in utterances.items()}
    rows = []
    for block in blocks:
        bid = block["block_id"]
        events = [content_terms(event["description"]) for event in block["events"]]
        event_terms = set().union(*events)
        assessed = [sid for sid in block_sources[bid] if len(terms_by_source[sid]) >= 3]
        unmatched = [
            sid for sid in assessed if (
                len(terms_by_source[sid] & event_terms) / len(terms_by_source[sid]) < 0.40 or
                not any(len(terms_by_source[sid] & event) >= 2 for event in events)
            )
        ]
        rows.append({"block_id": bid, "source_count": len(block_sources[bid]),
                     "assessed_source_count": len(assessed), "unmatched_source_ids": unmatched,
                     "coverage_verified": bool(assessed and events and not unmatched)})
    return rows


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_row(path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def historical_log(path):
    parsed = {}
    current = {}
    for line in path.read_text().splitlines():
        if match := re.search(r"Query parsed: intent=(\w+), time=(\w+), source=(\w+)", line):
            current.update(zip(("intent", "type", "source"), match.groups()))
        if match := re.search(r"use_interval_tree=(True|False), time_constraint.type=", line):
            current["enabled"] = match[1] == "True"
        if match := re.search(
            r"Temporal filter \(axis=(\w+), mode=(\w+), axis_mode=auto\): "
            r"(\w+) \[([^,]*), ([^\]]*)\] -> (\d+)/(\d+)", line
        ):
            axis, mode, kind, start, end, count, _ = match.groups()
            current.update(axis=axis, mode=mode, type=kind, start=start, end=end, envelope_count=int(count))
        if match := re.search(r"Timing: q_idx=(\d+) parse=([\d.]+)s, filter=([\d.]+)s, rank=([\d.]+)s, .*pool=(\d+)", line):
            qid, parse, filtering, ranking, pool = match.groups()
            parsed[int(qid)] = current
            current.update(parse_seconds=float(parse), filter_seconds=float(filtering),
                           rank_seconds=float(ranking), initial_count=int(pool))
        if match := re.search(r"pool_after=(\d+) D_loop=", line):
            current["rank_count"] = int(match[1])
            current = {}
    return parsed


def as_date(value):
    try:
        return date.fromisoformat(str(value).split("T", 1)[0])
    except ValueError:
        return None


def matches(start, end, query):
    lower = as_date(query["start"])
    kind = query["type"]
    if kind in {"AFTER", "SINCE"}:
        return end >= lower
    if kind in {"BEFORE", "UNTIL"}:
        return start <= lower
    upper = lower if kind == "POINT" else as_date(query["end"]) or date.max
    return start <= upper and end >= lower


def classify(block, query, coverage_verified, session_match, effective_axis):
    events = block["events"]
    event_ranges = [(as_date(e["time_metadata"].get("startTime")),
                     as_date(e["time_metadata"].get("endTime"))) for e in events]
    complete = [(start, end) for start, end in event_ranges if start and end and start <= end]
    event_match = any(matches(start, end, query) for start, end in complete)
    session = block["temporal_index"]
    session_known = as_date(session["sessionstart_time"]) and as_date(session["sessionend_time"])
    if effective_axis == "SESSION":
        return "match" if session_match else "conflict" if session_known else "time_pending"
    if effective_axis == "BOTH_INTERSECT" and session_known and not session_match:
        return "conflict"
    if effective_axis != "BOTH_INTERSECT" and effective_axis != "EVENT" and session_match:
        return "match"
    if event_match and (effective_axis != "BOTH_INTERSECT" or session_match):
        return "match"
    time_pending = len(complete) != len(events) or (
        effective_axis != "EVENT" and not session_known
    )
    coverage_pending = not coverage_verified or not events
    if time_pending and coverage_pending:
        return "both_pending"
    if time_pending:
        return "time_pending"
    return "coverage_pending" if coverage_pending else "conflict"


class TemporalReplay:
    def __init__(self, ordered_blocks):
        self.blocks = {b["block_id"]: b for b in ordered_blocks}
        self.ids = [b["block_id"] for b in ordered_blocks]
        self.index = TemporalIndex()
        self.index.build_from_blocks(ordered_blocks)

    def envelope(self, query):
        if "axis" not in query:
            if query.get("enabled") and query.get("type") not in {"NONE", "ANCHOR"}:
                return None, None, None
            return set(self.ids), "bypassed", set()

        def lookup(event_time):
            indices = self.index.query_temporal(
                query["start"], query["end"], query["type"], use_event_time=event_time
            )
            return {self.ids[i] for i in indices}

        session_matches = lookup(False)
        ids, mode = dispatch_temporal_filter(
            query["axis"], query_event=lambda: lookup(True), query_session=lambda: session_matches
        )
        return ids, mode, session_matches

    def verify_events(self, query, mode, session_matches, coverage):
        if mode in {None, "bypassed", "NONE"} or not as_date(query["start"]):
            return dict.fromkeys(self.ids, "not_evaluated")
        effective_axis = "BOTH_UNION" if mode == "BOTH_INTERSECT_DEGRADED_UNION" else mode
        return {
            bid: classify(block, query, coverage[bid], bid in session_matches, effective_axis)
            for bid, block in self.blocks.items()
        }


def rank_candidates(semantic, historical_auto, decisions):
    original = set(historical_auto)
    added = {bid: decisions[bid] for bid in semantic if bid not in original and decisions[bid] in PENDING}
    a = [bid for bid in semantic if bid in original or bid in added]
    b = sorted(a, key=lambda bid: decisions[bid] != "match")
    return a, b, added


def reader_context(top_five, block_sources, utterances, encoding, budget):
    parts = []
    seen = set()
    spans = []
    offset = 0
    visible = {}
    input_blocks = []
    cut = None
    for bid in top_five:
        for sid in block_sources[bid]:
            if sid in seen:
                continue
            source = utterances[sid]
            leading = "\n\n" if parts else ""
            header = f"[{source['timestamp']}] {source['role']}: "
            body = source["text"]
            seen.add(sid)
            if not body:
                continue
            start = offset + len(leading) + len(header)
            offset = start + len(body)
            spans.append((bid, sid, start, offset))
            parts.append(leading + header + body)

    context = "".join(parts)
    tokens = encoding.encode_ordinary(context)
    if len(tokens) > budget:
        # The last token can end in the middle of a UTF-8 character.
        context = encoding.decode_bytes(tokens[:budget]).decode("utf-8", errors="ignore")
        while len(encoding.encode_ordinary(context)) > budget:
            context = context[:-1]
    last_visible_end = 0
    for bid, sid, start, end in spans:
        limit = max(0, min(len(context), end) - start)
        if limit:
            visible[sid] = limit
            if bid not in input_blocks:
                input_blocks.append(bid)
        if limit < end - start:
            cut = {"block_id": bid, "source_id": sid, "visible_end": limit}
            if not limit:
                context = context[:last_visible_end]
            break
        last_visible_end = end
    return {"text": context, "visible": visible, "input_ids": input_blocks, "truncation": cut,
            "memory_tokens": len(encoding.encode_ordinary(context)), "memory_count": len(input_blocks),
            "utterance_count": len(visible)}


def source_ends(ids, block_sources, utterances):
    return {sid: len(utterances[sid]["text"]) for bid in ids for sid in block_sources[bid]}


def source_visible(span, visible):
    return visible.get(span["source_id"], 0) >= span["end"]


def evidence_groups(item):
    groups = [item["spans"]] if item["spans"] else []
    return groups + item.get("alternatives", [])


def evidence_state(ids, visible, review, block_sources):
    items = review["evidence"]
    item_groups = {item["evidence_id"]: evidence_groups(item) for item in items}
    mapped = {eid for eid, groups in item_groups.items() if groups}
    supported = sorted(item["evidence_id"] for item in items
                       if any(all(source_visible(span, visible) for span in group)
                              for group in item_groups[item["evidence_id"]]))
    spans = [span for groups in item_groups.values() for group in groups for span in group]
    evidence_sources = {span["source_id"] for span in spans}
    blocks = sorted(bid for bid in ids if evidence_sources.intersection(block_sources[bid]))
    utterances = sorted(sid for sid in evidence_sources if any(
        span["source_id"] == sid and source_visible(span, visible) for span in spans
    ))
    groups = review["support_groups"]
    complete = None if groups is None else [
        i for i, group in enumerate(groups) if all(source_visible(span, visible) for span in group)
    ]
    if review.get("all_evidence_required") and len(mapped) == len(items):
        complete = [0] if len(supported) == len(items) else []
    return {"mapped": sorted(mapped), "evidence": supported, "blocks": blocks,
            "utterances": utterances, "complete_groups": complete}


def transition(enter, leave):
    result = {}
    for field in ("blocks", "evidence", "utterances"):
        lost = sorted(set(enter[field]) - set(leave[field]))
        result[field] = {"numerator": len(lost), "denominator": len(enter[field]), "lost": lost}
    groups = enter["complete_groups"]
    eligible = bool(groups)
    result["complete_support"] = {"numerator": int(eligible and not leave["complete_groups"]),
                                  "denominator": int(eligible)}
    return result
