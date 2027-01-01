"""Build three M1 histories once. No query, answer or graph information is used."""

import argparse
import json
from pathlib import Path

from ..common import FACT, HISTORIES, WORK, digest, load, save, write_rows
from . import adapter


def complete(cache, req, client):
    key = digest(req)
    path = cache / (key + ".json")
    if not path.exists():
        if client is None:
            raise FileNotFoundError(f"Missing {path}. Use --live only for a paid model run.")
        from openai import BadRequestError

        try:
            res = client.chat.completions.create(**req)
            choice = res.choices[0]
            result = {
                "key": key,
                "text": choice.message.content,
                "finish": choice.finish_reason,
                "response_model": res.model,
                "usage": res.usage.model_dump(),
            }
        except BadRequestError as err:
            if err.code != "content_filter":
                raise
            result = {"key": key, "text": None, "finish": "content_filter"}
        save(path, result)
    result = load(path)
    if result["key"] != key or result["finish"] not in ("stop", "content_filter", "length"):
        raise ValueError(f"Invalid receipt at {path}")
    return result


def materialize(data, source, cache, client):
    folder = WORK / source
    session, blocks, stats = adapter.materialize(data, source, folder)

    def records():
        for block in blocks:
            req = adapter.request(session, block)
            messages = adapter.m1.block_messages(session, block)
            for attempt in range(3):
                receipt = complete(cache, req, client)
                try:
                    if receipt["finish"] == "content_filter":
                        obj = {"topic": "", "keywords": [], "events": []}
                    elif receipt["finish"] == "stop":
                        obj = json.loads(receipt["text"])
                    else:
                        raise ValueError("Incomplete M1 extraction")
                    if source == FACT:
                        # Preserve all raw descriptions. Fact numbers can disagree with turn IDs.
                        events = [
                            (f"{block['block_id']:04d}.{j:03d}", e["description"].strip())
                            for j, e in enumerate(obj["events"])
                        ]
                        topic = (obj["topic"] + " " + ", ".join(obj["keywords"])).strip()
                    else:
                        mem = adapter.m1.format_block(session, block, messages, obj)
                        events = [(e["event_id"], e["description"].strip()) for e in mem["events"]]
                        topic = mem["features"]["topic_kw_text"]
                    break
                except (ValueError, KeyError, TypeError):
                    if client is None or attempt == 2:
                        raise
                    (cache / (digest(req) + ".json")).replace(
                        cache / (digest(req) + f".rejected{attempt}")
                    )
            yield {
                "block": block["block_id"],
                "topic": topic,
                "events": events,
                "sources": [m["text"] for m in messages.values()],
                "finish": receipt["finish"],
            }

    write_rows(folder / "memory.jsonl", records())
    save(folder / "build.json", stats)
    print(source, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--source", choices=HISTORIES)
    p.add_argument(
        "--cache", type=Path, help="Directory of exact M1 receipts, keyed by request digest"
    )
    p.add_argument("--live", action="store_true", help="Allow billable model calls on cache misses")
    args = p.parse_args()
    client = None
    if args.live:
        from openai import OpenAI

        client = OpenAI(timeout=90, max_retries=2)
    for source in [args.source] if args.source else HISTORIES:
        materialize(args.data, source, args.cache or WORK / "extractions", client)
