"""Frozen 2x2 presentation experiment on the five selected blocks from E."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re

from openai import OpenAI

from .baseline import cached, save
from .diagnose_subject import receipt
from .run_joint import (CONFIG, HERE, ROOT, VERSION as E_VERSION, digest, history_for,
                        htm, questions, reader, rows)

SOURCE = "factconsolidation_mh_262k"
VERSION = "time_f_v1"
DOC = "ruler_qa2_421K"
DOCUMENT = re.compile(r"^Document (\d+):", re.M)
DOC_TIME = re.compile(r" \[Observation Time: T(\d{5})\]")
ARMS = ("E", "F1", "F2", "F12")
NUMBER = re.compile(r"^(\d+)\. ", re.M)
TIME = re.compile(r"^\[Observation Time: T(\d{5})\] ", re.M)


def render(blocks, selected, arm, source=SOURCE):
    if arm not in ARMS or len(selected) != CONFIG["reader_k"] or len(set(selected)) != len(selected):
        raise ValueError("Invalid experiment arm or block selection")
    marker = DOCUMENT if source == DOC else NUMBER
    ids = {i: list(map(int, marker.findall(blocks[i]))) for i in selected}
    if not all(ids.values()):
        raise ValueError("Missing source header")
    order = list(selected)
    if arm in ("F1", "F12"):
        order.sort(key=lambda i: ids[i][0])
    seq = [n for i in order for n in ids[i]]
    if len(set(seq)) != len(seq) or (arm in ("F1", "F12") and seq != sorted(seq)):
        raise ValueError("Duplicate or unordered source")
    context = "\n\n".join(blocks[i] for i in order)
    if arm in ("F2", "F12"):
        raw = context
        if source == DOC:
            context = DOCUMENT.sub(lambda m: f"{m[0]} [Observation Time: T{int(m[1]):05d}]", raw)
            restored, tags = DOC_TIME.sub("", context), DOC_TIME.findall(context)
        else:
            context = NUMBER.sub(lambda m: f"[Observation Time: T{int(m[1]):05d}] ", raw)
            restored = TIME.sub(lambda m: f"{int(m[1])}. ", context)
            tags = TIME.findall(context)
        if restored != raw or list(map(int, tags)) != seq:
            raise ValueError("Annotation changed content")
    tokens = len(htm.replay.ENCODING.encode_ordinary(context))
    if tokens > CONFIG["memory_budget"]:
        raise ValueError("Refuse truncation")
    unit = "documents" if source == DOC else "facts"
    return context, {"blocks": order, unit: len(seq), "memory_tokens": tokens}


def prepare(data, full, source=SOURCE):
    history, _ = history_for(data, source)
    archive = HERE / E_VERSION / "full" / source
    blocks = {b["block_id"]: text for b, _, text, _, _ in history}
    stream = "".join(blocks.values())
    if source == DOC:
        ids = [ref["source_id"] for _, _, _, refs, _ in history for ref in refs]
        if ids != list(range(1, len(ids)+1)):
            raise ValueError("Unexpected observation order")
        for _, _, text, refs, _ in history:
            if list(map(int, DOCUMENT.findall(text))) != [ref["source_id"] for ref in refs]:
                raise ValueError("Document boundaries changed")
    elif (list(map(int, NUMBER.findall(stream))) != list(range(len(stream.splitlines())-1))
            or not stream.startswith("Here is a list of facts:\n")):
        raise ValueError("Unexpected FactCon source numbering")
    cases, _ = questions(data, source, full=True)
    count = 0
    for n, ((key, q), t) in enumerate(zip(cases, rows(archive / "retrieval_traces.jsonl"), strict=True)):
        if key != t["qa_pair_id"]:
            raise ValueError("E question mismatch")
        if not full and n not in CONFIG["smoke_indices"]:
            continue
        for arm in ARMS:
            text, info = render(blocks, t["E"]["selected"], arm, source)
            payload = reader(source, q, text)
            info["key"] = digest(payload)
            if arm == "E" and (info["key"] != t["E"]["request_key"]
                               or info["memory_tokens"] != t["E"]["memory_tokens"]):
                raise ValueError("Changed baseline")
            yield key, arm, payload, info
        count += 1
    if count != (100 if full else len(CONFIG["smoke_indices"])):
        raise ValueError("Incomplete question set")


def previous(key, source=SOURCE):
    try:
        return receipt(source, key)
    except FileNotFoundError:
        return json.loads((ROOT / source / E_VERSION / "reader_cache" / (key+".json")).read_text())


def validate(result, key):
    if (result["key"] != key or result["response_model"] != CONFIG["reader"]
            or result["finish"] not in ("stop", "length") or not result["text"] or not result["usage"]):
        raise ValueError(f"Invalid response for {key}")
    return result


def run(data, full, live=False, check=False, workers=4, source=SOURCE):
    folder = ROOT / source / VERSION
    cache = folder / "reader_cache"
    cache.mkdir(exist_ok=True, parents=True)
    jobs, control, seen = {}, {}, set()
    for question, arm, payload, info in prepare(data, full, source):
        k = info["key"]
        if arm == "E":
            control[k] = validate(previous(k, source), k)
        if k not in control:
            jobs[k] = payload
        seen.add((question, arm))
    print("Cases", len(seen), "distinct non-E requests", len(jobs), flush=True)
    if check:
        return
    client = None
    if live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected memory-agent")
        client = OpenAI(timeout=180, max_retries=2)

    def call(k):
        path = folder / "requests" / (k+".json")
        save(path, jobs[k])
        result = validate(cached(client, cache, jobs[k]), k)
        print(k[:12], result["finish"], result["usage"]["prompt_tokens"], flush=True)

    (folder / "requests").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(call, jobs):
            pass
    print("Verified", len(jobs), "requests", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", choices=[SOURCE, DOC], default=SOURCE)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
