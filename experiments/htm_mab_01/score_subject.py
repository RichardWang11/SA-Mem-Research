"""Rebuild A/C or A/D requests, reuse exact matches and apply the official scorer."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from openai import OpenAI
from utils.eval_other_utils import post_process

from .bridge_graph import VERSION as BRIDGE_VERSION
from .baseline import aggregate, cached, save
from .run_subject import (CONFIG, ROOT, HERE, REVISION, SOURCES, VERSION, archive, digest, fuse,
                          history_for, load, reader, rows)


def request(source, question, blocks, arm):
    chosen = arm["selected"]
    if (len(chosen) > CONFIG["reader_k"] or len(chosen) != len(set(chosen))
            or not set(chosen) <= set(arm["candidates"]) or arm["memory_tokens"] > CONFIG["memory_budget"]):
        raise ValueError("Invalid packing")
    payload = reader(source, question, "\n\n".join(blocks[i] for i in chosen))
    if digest(payload) != arm["request_key"]:
        raise ValueError("Reader request mismatch")
    return payload


def accuracy(source, text, gold):
    scores, _ = post_process({"output": text}, gold, {"sub_dataset": source})
    return bool(scores["substring_exact_match"])


def latency(values):
    return dict(mean=float(np.mean(values)), p50=float(np.median(values)), p95=float(np.percentile(values, 95)))


def original_receipt(base, key, payload):
    """A C request may exactly match a pre-repair Reader request on this question."""
    old = json.loads((base / "full" / (key + ".json")).read_text())
    if old["request"] != payload:
        return None
    receipt = cached(None, base / "cache", payload)
    if receipt != old["result"] or old["trace"]["qa_pair_id"] != key:
        raise ValueError(f"Original Reader receipt mismatch {key}")
    return receipt


VERSIONS = {"C": VERSION, "D": BRIDGE_VERSION}


def export(data, source, full, client, arm="C"):
    version = VERSIONS[arm]
    folder = ROOT / source / version
    cache = folder / "reader_cache"
    cache.mkdir(exist_ok=True)
    precheck = json.loads((folder / "precheck.json").read_text())
    summary = precheck["summary"]
    history, _ = history_for(data, source)
    blocks = {b["block_id"]: text for b, _, text, _, _ in history}
    row = load(data, source, ["questions", "answers"])
    old_traces = rows(archive(source) / "retrieval_traces.jsonl")
    previous = rows(archive(source) / "predictions.jsonl")
    results, preds, traces, extra = [], [], [], []
    original_hits, c_hits, incremental = [], [], []
    for n, (key, q, gold, old, pred, targets) in enumerate(zip(
            row["metadata"]["qa_pair_ids"], row["questions"], row["answers"], old_traces,
            previous, precheck["all_prefix_targets"], strict=True)):
        if not full and n not in CONFIG["smoke_indices"]:
            continue
        record = json.loads((folder / (key + ".json")).read_text())
        t = record["trace"]
        a, variant = t["A"], t[arm]
        if (key != pred["qa_pair_id"] or key != old["qa_pair_id"] or key != targets["id"]
                or record["signature"] != digest([version, CONFIG, summary["graph_sha256"], key, q, old])
                or any(t[k] != v for k, v in old.items())
                or variant["candidates"] != fuse(t["lexical"], t["dense"], variant["graph"])
                or not set(variant["graph"]) <= set(targets[arm])
                or [p["target"] for p in variant["paths"]] != variant["graph"]
                or len(variant["seeds"]) != CONFIG["seeds"]
                or not set(variant["seeds"]) <= set(t["lexical"][:CONFIG["prefix"]])
                or t["added"] != sorted(set(variant["candidates"]) - set(a["candidates"]))
                or t["displaced"] != sorted(set(a["candidates"]) - set(variant["candidates"]))):
            raise ValueError(f"Invalid trace {key}")
        before = request(source, q, blocks, a)
        after = request(source, q, blocks, variant)
        if record["request"] != after or pred["gold"] != gold or (
                not variant["graph"] and before != after):
            raise ValueError(f"Invalid request {key}")
        prior_cache = ROOT / source / "mab_a/memory-agent/cache"
        if source.startswith("fact") and not pred["reused"]:
            prior_cache = ROOT / source / REVISION / "reader_cache"
        prior = cached(None, prior_cache, before)
        if prior["key"] != a["request_key"] or prior["text"] != pred["prediction"]:
            raise ValueError(f"Baseline cache mismatch {key}")
        if before == after:
            answer, usage, finish = prior["text"], prior["usage"], prior["finish"]
        else:
            result = original_receipt(ROOT / source / "mab_a/memory-agent", key, after)
            if result is not None:
                original_hits.append(key)
            elif arm == "D" and (ROOT / source / VERSION / "reader_cache" / (digest(after)+".json")).exists():
                checkpoint = json.loads((ROOT / source / VERSION / (key+".json")).read_text())
                if checkpoint["request"] != after or checkpoint["trace"]["qa_pair_id"] != key:
                    raise ValueError(f"C cache payload mismatch {key}")
                result = cached(None, ROOT / source / VERSION / "reader_cache", after)
                c_hits.append(key)
            else:
                result = cached(client, cache, after)
                incremental.append(result)
            if (result["key"] != variant["request_key"] or result["response_model"] != CONFIG["reader"]
                    or not result["text"] or result["finish"] not in ("stop", "length")):
                raise ValueError(f"Invalid response {key}")
            extra.append(result)
            answer, usage, finish = result["text"], result["usage"], result["finish"]
        correct_a = accuracy(source, pred["prediction"], gold)
        correct_variant = accuracy(source, answer, gold)
        if correct_a != pred["correct"]:
            raise ValueError("Archived A score changed")
        results.append(dict(id=key, expanded=len(variant["graph"]), added=len(t["added"]),
                            order_changed=a["candidates"] != variant["candidates"],
                            selected_changed=a["selected"] != variant["selected"], reused=before == after,
                            A=int(correct_a), **{arm: int(correct_variant)}, delta=int(correct_variant)-int(correct_a),
                            prompt_A=prior["usage"]["prompt_tokens"], **{"prompt_"+arm: usage["prompt_tokens"]}))
        preds.append(dict(qa_pair_id=key, gold=gold, A=pred["prediction"], **{arm: answer},
                          correct_A=correct_a, **{"correct_"+arm: correct_variant}, finish=finish, usage=usage))
        traces.append(t)
    expected = 100 if full else len(CONFIG["smoke_indices"])
    if len(results) != expected:
        raise ValueError("Missing questions")
    metrics = dict(source=source, stage="full" if full else "smoke", questions=expected,
                   graph=summary, expanded=sum(bool(r["expanded"]) for r in results),
                   changed_top40_set=sum(bool(r["added"]) for r in results),
                   changed_top40_order_or_set=sum(r["order_changed"] for r in results),
                   changed_final=sum(r["selected_changed"] for r in results),
                   changed_reader_usage=aggregate(extra), reused=expected-len(extra),
                   correct_A=sum(r["A"] for r in results), **{"correct_"+arm: sum(r[arm] for r in results)},
                   wins=sum(r["delta"] > 0 for r in results), losses=sum(r["delta"] < 0 for r in results),
                   **{arm+"_ms": {k: latency([t[arm][k] for t in traces]) for k in
                         ("common_ms", "seed_ms", "expand_rrf_ms", "rerank_pack_ms", "retrieval_ms")}})
    if arm == "D":
        metrics["subject_c_hits"] = c_hits
    if full or arm == "D":
        metrics.update(pre_repair_hits=original_hits, incremental_reader_usage=aggregate(incremental))
    dest = HERE / version / metrics["stage"] / source
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "metrics.json", metrics)
    save(dest / "precheck.json", precheck["all_prefix_targets"])
    for name, lines in [("predictions", preds), ("retrieval_traces", traces)]:
        (dest / (name + ".jsonl")).write_text("".join(json.dumps(t, ensure_ascii=False)+"\n" for t in lines))
    with (dest / "paired_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--arm", choices=VERSIONS, default="C")
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    client = None
    if args.live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected the memory-agent profile")
        client = OpenAI(timeout=180, max_retries=2)
    for src in [args.source] if args.source else SOURCES:
        export(args.data, src, args.full, client, args.arm)
