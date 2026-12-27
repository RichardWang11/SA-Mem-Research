"""Answer A with the same F12 presentation as E, checking both original requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from openai import OpenAI

from .baseline import cached, save
from .run_subject import archive
from .run_time import (CONFIG, DOC, E_VERSION, HERE, ROOT, SOURCE, VERSION, digest,
                       history_for, questions, reader, render, rows, validate)
from .score_subject import request

CONTROL = "control_f12_v1"


def time_results(source):
    return HERE / VERSION / (source if source == DOC else "") / "full"


def stored(folder, payload):
    key = digest(payload)
    if json.loads((folder / "requests" / (key+".json")).read_text()) != payload:
        raise ValueError("Archived payload mismatch")
    return validate(cached(None, folder / "reader_cache", payload), key)


def prepare(data, source, full):
    history, _ = history_for(data, source)
    blocks = {b["block_id"]: text for b, _, text, _, _ in history}
    cases, _ = questions(data, source, full=True)
    original = rows(archive(source) / "retrieval_traces.jsonl")
    joint = rows(HERE / E_VERSION / "full" / source / "retrieval_traces.jsonl")
    timed = rows(time_results(source) / "requests.jsonl")
    for i, ((key, q), a, t, f) in enumerate(zip(cases, original, joint, timed, strict=True)):
        if not full and i not in CONFIG["smoke_indices"]:
            continue
        if not (key == a["qa_pair_id"] == t["qa_pair_id"] == f["id"] and a["A"] == t["A"]):
            raise ValueError("Baseline alignment changed")
        if a["A"]["graph"] or a["A"]["paths"] or a["A"]["seeds"]:
            raise ValueError("Graph in baseline")
        request(source, q, blocks, a["A"])
        inputs, meta = {}, dict(id=key)
        for name in ("A", "E"):
            text, info = render(blocks, t[name]["selected"], "F12", source)
            inputs[name] = reader(source, q, text)
            meta[name] = dict(info, key=digest(inputs[name]))
        if any(f["F12"][k] != v for k, v in meta["E"].items()):
            raise ValueError("E+F12 was not reproduced")
        control = stored(ROOT / source / VERSION, inputs["E"])
        meta["shared"] = inputs["A"] == inputs["E"]
        if meta["shared"] != (meta["A"]["blocks"] == meta["E"]["blocks"]):
            raise ValueError("Inconsistent block sets")
        yield meta, inputs["A"], control


def run(data, full=False, live=False, check=False, workers=4):
    jobs = []
    for source in (DOC, SOURCE):
        cases = list(prepare(data, source, full))
        if len(cases) != (100 if full else len(CONFIG["smoke_indices"])):
            raise ValueError("Missing questions")
        shared = sum(m["shared"] for m, _, _ in cases)
        print(source, len(cases), "shared", shared, "distinct", len(cases)-shared, flush=True)
        folder = ROOT / source / CONTROL
        for meta, payload, _ in cases:
            if not meta["shared"]:
                jobs.append((folder, meta["id"], payload))
    if check:
        return
    client = None
    if live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected memory-agent")
        client = OpenAI(timeout=180, max_retries=2)

    def call(job):
        folder, key, payload = job
        k = digest(payload)
        if live:
            for d in ("requests", "reader_cache"):
                (folder / d).mkdir(exist_ok=True, parents=True)
            save(folder / "requests" / (k+".json"), payload)
            cached(client, folder / "reader_cache", payload)
        result = stored(folder, payload)
        print(key, result["finish"], result["usage"]["prompt_tokens"], flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(call, jobs))
    print("Verified", len(jobs), "distinct controls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
