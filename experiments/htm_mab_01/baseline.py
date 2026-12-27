"""MAB-A. Keep response caches and original passages under ignored out/."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from openai import OpenAI, BadRequestError

from . import adapter
from .preflight import CONFIG, questions
from .paired import Paired, htm, rerank


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def cached(client, directory, payload):
    key = adapter.digest(payload)
    path = directory / (key + ".json")
    if path.exists():
        return json.loads(path.read_text())
    if client is None:
        raise ValueError(f"Missing response for {key}")
    start = perf_counter()
    try:
        result = client.chat.completions.create(**payload)
    except BadRequestError as exc:
        # Mirror rebuild_memblock.extract_block: preserve the original input
        # and emit zero events only for a provider-filtered build request.
        if exc.code == "content_filter" and payload.get("response_format") == {"type": "json_object"}:
            receipt = dict(key=key, text=None, response_model=None,
                           finish="content_filter", seconds=perf_counter()-start, usage=None)
            save(path, receipt)
            return receipt
        raise RuntimeError(f"API bad request {exc.status_code} {exc.code}") from None
    except Exception as exc:
        raise RuntimeError(f"API {type(exc).__name__} {getattr(exc, 'status_code', None)} {getattr(exc, 'code', None)}") from None
    choice = result.choices[0]
    receipt = dict(key=key, text=choice.message.content, response_model=result.model,
                   finish=choice.finish_reason, seconds=perf_counter()-start,
                   usage=result.usage.model_dump() if result.usage else None)
    save(path, receipt)
    return receipt


def build(client, directory, session, blocks, workers):
    def one(block):
        payload = adapter.request(session, block)
        messages = adapter.m1.block_messages(session, block)
        # Never reinterpret malformed outputs. Keep each rejected completion
        # for billing and repeat the identical request at most twice.
        key = adapter.digest(payload)
        rejected = directory.parent / "rejected"
        rejected.mkdir(exist_ok=True)
        attempt = len(list(rejected.glob(key + ".*.json")))
        while True:
            reply = cached(client, directory, payload)
            try:
                if reply["finish"] == "content_filter":
                    response = dict(topic="", keywords=[], events=[])
                elif reply["finish"] == "stop":
                    response = json.loads(reply["text"])
                else:
                    raise ValueError(f"Block {block['block_id']}: {reply['finish']}")
                memory = adapter.m1.format_block(session, block, messages, response)
                break
            except (TypeError, ValueError, KeyError):
                if client is None or attempt >= 2:
                    raise
                attempt += 1
                print("invalid M1 JSON, retry", block["block_id"], attempt, flush=True)
                (directory / (key + ".json")).replace(rejected / f"{key}.{attempt}.json")
        if reply["finish"] == "content_filter":
            memory["extraction_status"] = "content_filtered"
        text = "".join(m["text"] for m in messages.values())
        print("block", block["block_id"], "events", len(memory["events"]), reply["finish"], flush=True)
        return (block, memory, text, block["sources"], session), reply

    first = one(blocks[0])
    if not first[0][1]["events"]:
        raise ValueError("Empty first block")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = [first, *executor.map(one, blocks[1:])]
    history, receipts = zip(*records)
    with (directory.parent / "final_boxes_content.jsonl").open("w") as out:
        for row in history:
            out.write(adapter.m1.json_line(row[1]))
    return history, receipts


def aggregate(records):
    usages = [r["usage"] for r in records if r["usage"]]
    return dict(responses=len(records), missing_usage=len(records) - len(usages),
                models=sorted({r["response_model"] for r in records if r["response_model"]}),
                filtered=sum(r["finish"] == "content_filter" for r in records),
                prompt_tokens=sum(u["prompt_tokens"] for u in usages),
                completion_tokens=sum(u["completion_tokens"] for u in usages),
                cached_tokens=sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                                  for u in usages))


def evaluate(args, directory, client, history, receipts, stats):
    import numpy as np
    from utils.eval_other_utils import post_process

    if htm.DENSE_REVISION != CONFIG["dense"] or rerank.REVISION != CONFIG["rerank"]:
        raise ValueError("Model revision mismatch")
    source = args.source
    encoder = htm.DenseEncoder(args.data / "models" / CONFIG["dense"], "cpu")
    model = rerank.LocalReranker(args.data / "models" / CONFIG["rerank"], "cpu", 8)
    index = Paired(history, encoder, model, graph=False, vector_dir=directory)
    output = directory / "full" if args.full else directory
    output.mkdir(exist_ok=True)
    frozen = adapter.digest([CONFIG, stats, [item[1] for item in history]])
    if not index.events.events or any(index.events.edges):
        raise ValueError("Invalid event index for MAB-A")
    cases, audit_ids = questions(args.data, source, full=args.full)
    save(output / "audit_ids.json", audit_ids)
    # There is no observation date. Never anchor relative expressions at run time.
    pool = range(len(history))
    responses = []
    try:
        for key, question in cases:
            checkpoint = output / (key + ".json")
            signature = adapter.digest([frozen, key, question])
            if checkpoint.exists():
                previous = json.loads(checkpoint.read_text())
                if (previous.get("signature") == signature
                        and adapter.digest(previous["request"]) == previous["result"]["key"]
                        and previous["result"]["key"] == previous["trace"]["A"]["request_key"]):
                    responses.append((previous["trace"], previous["result"]))
                    continue
            trace, request, unused = index.query(source, question, pool)
            if unused is not None or trace["A"]["graph"] or "B" in trace:
                raise ValueError("Graph enabled")
            trace.update(qa_pair_id=key, time_filter="no_observation_anchor",
                         pool_size=len(history))
            result = cached(client, directory / "cache", request)
            if result["finish"] not in ("stop", "length") or not result["text"]:
                raise ValueError(f"Invalid Reader response for {key}")
            responses.append((trace, result))
            save(checkpoint, dict(signature=signature, trace=trace, request=request, result=result))
            print("Reader", key, result["finish"], result["response_model"], flush=True)
    finally:
        index.close()
    row = adapter.load(args.data, source, ["answers"])
    gold = dict(zip(row["metadata"]["qa_pair_ids"], row["answers"], strict=True))
    predictions = []
    with (output / "retrieval_traces.jsonl").open("w") as traces, (
            output / "predictions.jsonl").open("w") as out:
        for trace, response in responses:
            key = trace["qa_pair_id"]
            scores, _ = post_process({"output": response["text"]}, gold[key], {"sub_dataset": source})
            prediction = dict(qa_pair_id=key, prediction=response["text"], gold=gold[key],
                              correct=bool(scores["substring_exact_match"]), finish=response["finish"],
                              usage=response["usage"])
            predictions.append(prediction)
            out.write(adapter.m1.json_line(prediction))
            traces.write(adapter.m1.json_line(trace))
    latency = [trace["A"]["retrieval_ms"] for trace, _ in responses]
    correct = sum(p["correct"] for p in predictions)
    report = dict(arm="MAB-A", source=source, stage="all_questions" if args.full else "smoke", graph=False,
                  questions=len(cases), correct=correct, substring_exact_match=correct / len(cases),
                  build=stats, events=len(index.events.events),
                  blocks_without_events=sum(not r[1]["events"] for r in history),
                  build_usage=aggregate(receipts),
                  rejected_build_usage=aggregate([json.loads(p.read_text()) for p in
                                                  (directory / "rejected").glob("*.json")]),
                  reader_usage=aggregate([r for _, r in responses]),
                  retrieval_ms_p50=float(np.percentile(latency, 50)),
                  retrieval_ms_p95=float(np.percentile(latency, 95)),
                  mean_memory_tokens=float(np.mean([t["A"]["memory_tokens"] for t, _ in responses])),
                  reader_length_stops=sum(p["finish"] == "length" for p in predictions))
    save(output / "metrics.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", choices=adapter.SOURCES, default="factconsolidation_mh_32k")
    parser.add_argument("--stage", choices=["prepare", "build", "qa"], default="prepare")
    parser.add_argument("--full", action="store_true", help="Run all 100 questions for the chosen history")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    directory = Path("out/htm_mab_01") / args.source / "mab_a" / "memory-agent"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "cache"
    cache.mkdir(exist_ok=True)
    session, blocks, stats = adapter.materialize(args.data, args.source, directory)
    print(stats, flush=True)
    if args.stage == "prepare":
        return
    client = None
    if args.live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected the memory-agent profile")
        client = OpenAI(timeout=180, max_retries=2)
    history, receipts = build(client, cache, session, blocks, args.workers)
    if args.stage == "qa":
        evaluate(args, directory, client, history, receipts, stats)


if __name__ == "__main__":
    main()
