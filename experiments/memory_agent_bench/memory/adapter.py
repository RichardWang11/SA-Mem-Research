"""Lossless official input replay, independent of QA data."""

import hashlib
import itertools
import re
from pathlib import Path

import pyarrow.parquet as pq

from experiments import prepare_lme_buffer_expansion as pipeline
from experiments import rebuild_memblock as m1
from experiments.evaluate_lme100_boundaries import encode_size

from ..common import digest

SOURCES = {
    "factconsolidation_mh_262k": (
        "Conflict_Resolution",
        "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45",
    ),
    "factconsolidation_sh_262k": (
        "Conflict_Resolution",
        "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45",
    ),
    "ruler_qa2_421K": (
        "Accurate_Retrieval",
        "56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1",
    ),
    "ruler_qa1_197K": (
        "Accurate_Retrieval",
        "56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1",
    ),
}


def load(data, source, columns):
    split, checksum = SOURCES[source]
    path = Path(data) / (split + ".parquet")
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected revision of {path}")
    (row,) = (
        r
        for r in pq.read_table(path, columns=["metadata", *columns]).to_pylist()
        if r["metadata"]["source"] == source
    )
    return row


def deliveries(raw, chunks):
    """Align normalized NLTK spaces with original offsets; never change a non-space."""
    start = 0
    for number, chunk in enumerate(chunks, 1):
        end = start
        for char in chunk:
            if char.isspace():
                continue
            while end < len(raw) and raw[end].isspace():
                end += 1
            if end >= len(raw) or raw[end] != char:
                raise ValueError(f"Unaligned chunk {number} at {end}")
            end += 1
        if number == len(chunks) and not raw[end:].strip():
            end = len(raw)
        yield number, start, raw[start:end]
        start = end
    if start != len(raw):
        raise ValueError("Incomplete history")


def units(stream, fact):
    # Hold the last unit until the next header or end of stream. The first fact
    # includes the preamble. A partial number at the chunk boundary is retained.
    marker = re.compile(r"(?m)^(\d+)\. " if fact else r"(?m)^Document (\d+):")
    pending, offset, first = "", 0, 1
    expected = 0 if fact else 1
    ends = []
    for number, start, fragment in stream:
        pending += fragment
        ends.append(start + len(fragment))
        headers = list(marker.finditer(pending))
        cut = 0
        for current, following in itertools.pairwise(headers):
            if int(current[1]) != expected:
                raise ValueError("Source order changed")
            end = following.start()
            yield expected, offset + cut, first, number, pending[cut:end]
            expected += 1
            cut = end
            while ends[first - 1] <= offset + cut:
                first += 1
        pending = pending[cut:]
        offset += cut
    last = list(marker.finditer(pending))
    if len(last) != 1 or int(last[0][1]) != expected:
        raise ValueError("Missing final source")
    yield expected, offset, first, number, pending


def prepare(source, raw, chunks):
    # Append only complete sources. On each delivery re-evaluate solely the
    # unfinished tail, retaining a global id for every serialized user turn.
    rows, messages, spans, seal_times = [], [], [], []
    session = m1.Session(source, "history", "Unknown", "Unknown", messages)
    current = []
    for row in units(deliveries(raw, chunks), source.startswith("fact")):
        key, _, _, ready, text = row
        rows.append(row)
        messages.append({"role": "user", "text": text, "time": "Unknown", "dia_id": str(key)})
        i = len(rows)
        line = m1.json_line({"id": i, "role": "user", "text": text}).rstrip()
        current.append((i, encode_size(text), line))
        over_limit = sum(item[1] for item in current) > pipeline.boundaries.USER_LIMIT or (
            encode_size("\n".join(item[2] for item in current)) > pipeline.boundaries.DIALOGUE_LIMIT
        )
        if over_limit and len(current) > 1:
            spans.append((current[0][0], i - 1))
            seal_times.append(ready)
            current = current[-1:]
    spans.append((current[0][0], len(rows)))
    seal_times.append(len(chunks))
    if "".join(r[-1] for r in rows) != raw:
        raise ValueError("Lossy input mapping")
    # Verify every online boundary against the unmodified batch implementation.
    blocks = pipeline.length_blocks(session, 1)
    for block, span, ready_at in zip(blocks, spans, seal_times, strict=True):
        coverage = block["coverage"]
        if span != (coverage["start_idx"], coverage["end_idx"]):
            raise ValueError("Online boundary differs from frozen Buffer")
        block["sealed_by_chunk"] = ready_at
        selected = m1.block_messages(session, block)
        sources = []
        for i in selected:
            key, start, first, ready, text = rows[i - 1]
            sources.append(
                {
                    "order": i,
                    "source_id": key,
                    "start": start,
                    "end": start + len(text),
                    "first_chunk": first,
                    "ready_by_chunk": ready,
                }
            )
        block["sources"] = sources
    return session, blocks


def request(session, block):
    lines = [
        m1.json_line({"id": i, "role": m["role"], "text": m["text"]}).rstrip()
        for i, m in m1.block_messages(session, block).items()
    ]
    content = m1.PROMPT_MEMBLOCK_M1 + "\n".join(lines)
    return {
        "model": m1.MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }


def materialize(data, source, directory):
    from utils.eval_other_utils import chunk_text_into_sentences

    raw = load(data, source, ["context"])["context"]
    chunks = chunk_text_into_sentences(raw, chunk_size=4096)
    session, blocks = prepare(source, raw, chunks)
    directory.mkdir(parents=True, exist_ok=True)
    total = 0
    with (directory / "build_inputs.jsonl").open("w") as out:
        for block in blocks:
            payload = request(session, block)
            total += encode_size(payload["messages"][0]["content"])
            out.write(m1.json_line({"block": block, "request": payload, "key": digest(payload)}))
    stats = {
        "chunks": len(chunks),
        "turns": len(session.messages),
        "blocks": len(blocks),
        "content_tokens": total,
        "context_sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }
    return session, blocks, stats
