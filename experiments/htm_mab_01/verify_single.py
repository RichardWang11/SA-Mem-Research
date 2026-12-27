"""Independent check of source order, untampered content, cached usage and scores."""
import argparse
import csv
import json
from pathlib import Path
import re

from .baseline import cached
from .diagnose import rows
from .run_single import (CONFIG, DOCUMENT, HERE, ROOT, TASKS, VERSION, digest, history_for_single,
                         load, reader)
from .score_subject import accuracy


def verify(data, source):
    folder = ROOT/source/VERSION
    dest = HERE/VERSION/"full"/source
    history, _ = history_for_single(data, source)
    blocks = {b["block_id"]: (raw, refs) for b, _, raw, refs, _ in history}
    qa = load(data, source, ["questions", "answers"])
    with (dest/"paired_results.csv").open() as fp:
        preds = list(csv.DictReader(fp))
    keys = set()
    wins, losses, changed = [], [], 0
    for key, q, gold, pred, t in zip(qa["metadata"]["qa_pair_ids"], qa["questions"], qa["answers"],
                                     preds, rows(dest/"retrieval_traces.jsonl"), strict=True):
        if key != pred["id"] or t["id"] != key:
            raise ValueError("Order mismatch")
        record = json.loads((folder/(key+".json")).read_text())
        correct = {}
        for a in ("A", "E"):
            info = t[a]["F12"]
            selected = info["blocks"]
            if (len(selected) != 5 or len(set(selected)) != 5 or selected != sorted(t[a]["selected"])
                    or info["memory_tokens"] > CONFIG["memory_budget"]):
                raise ValueError("Invalid final blocks")
            numbers = [r["source_id"] for i in selected for r in blocks[i][1]]
            raw = "\n\n".join(blocks[i][0] for i in selected)
            payload = record["payloads"][a]["request"]
            plain = reader(source, q, raw)
            content = payload["messages"][1]["content"]
            tags = list(map(int, re.findall(r"\[Observation Time: T(\d{5})\]", content)))
            if source == DOCUMENT:
                restored = re.sub(r" \[Observation Time: T\d{5}\]", "", content)
            else:
                restored = re.sub(r"(?m)^\[Observation Time: T(\d{5})\] ", lambda m: f"{int(m[1])}. ", content)
            if tags != numbers or tags != sorted(set(tags)) or digest(payload) != info["key"]:
                raise ValueError("Observation labels changed")
            keys.add(info["key"])
            reply = cached(None, folder/"reader_cache", payload)
            payload["messages"][1]["content"] = restored
            if payload != plain or reply["text"] != pred[a]:
                raise ValueError("Reader payload or response mismatch")
            correct[a] = accuracy(source, reply["text"], gold)
            if str(correct[a]) != pred["correct_"+a]:
                raise ValueError("Scoring mismatch")
        changed += t["A"]["F12"]["key"] != t["E"]["F12"]["key"]
        if correct["A"] != correct["E"]:
            (wins if correct["E"] else losses).append(key)
    metrics = json.loads((dest/"metrics.json").read_text())
    if (len(preds) != 100 or metrics["paired"]["wins_ids"] != wins
            or metrics["paired"]["losses_ids"] != losses or metrics["changed_inputs"] != changed
            or metrics["reader_usage"]["responses"] != len(keys)):
        raise ValueError("Aggregate mismatch")
    for name in ["retrieval_traces.jsonl", "paired_results.csv"]:
        sample = HERE/VERSION/"smoke"/source/name
        if sample.exists() and not (dest/name).read_bytes().startswith(sample.read_bytes()):
            raise ValueError("Smoke records changed")
    print(source, len(preds)*2, "requests verified,", len(keys), "unique responses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("source", choices=TASKS)
    args = parser.parse_args()
    verify(args.data, args.source)
