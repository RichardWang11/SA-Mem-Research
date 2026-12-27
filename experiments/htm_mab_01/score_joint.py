"""Verify and score E against the archived A and D. No Reader calls for G."""
import argparse
import csv
import json
import os
from pathlib import Path

from openai import OpenAI

from .baseline import aggregate, cached, save
from .diagnose_subject import paired, price, receipt
from .run_joint import (ANCHORS, CONFIG, D_VERSION, HERE, ROOT, SOURCES, VERSION, digest,
                        eligible, history_for, pack, reader, rows, signature)
from .run_subject import load
from .score_subject import accuracy, latency, request


def comparison(pairs, baseline):
    stats = paired(pairs, "E")
    if baseline != "A":
        stats[baseline] = stats.pop("A")
    return stats


def verify(history, lookup, t, rec, q, source):
    """Derive both selections from the stored logits, before opening any Reader cache."""
    if signature(t, q) != rec["signature"]:
        raise ValueError("Stale E checkpoint")
    d, e = t["D"], rec["E"]
    paths = eligible(d)
    scores = {p["target"]: p["logit"] for p in e["ranked"]}
    ranked = sorted(paths, key=lambda p: (-scores[p["target"]], -p["score"], p["target"]))
    if [(p["seed"], p["target"]) for p in e["ranked"]] != [(p["seed"], p["target"]) for p in ranked]:
        raise ValueError("Inconsistent ranking")
    g, _ = pack(d, sorted(paths, key=lambda p: (-p["score"], p["target"])), history, lookup)
    result, text = pack(d, ranked, history, lookup)
    if (rec["G"] != g or any(e[k] != v for k, v in result.items())
            or rec["request"] != reader(source, q, text) or digest(rec["request"]) != e["request_key"]
            or e["selected"][:ANCHORS] != d["selected"][:ANCHORS]
            or (not paths and e["request_key"] != d["request_key"])):
        raise ValueError("Invalid pack")


def evaluate(data, source, full, client):
    history, _ = history_for(data, source)
    lookup = {h[0]["block_id"]: i for i, h in enumerate(history)}
    blocks = {h[0]["block_id"]: h[2] for h in history}
    folder = ROOT / source / VERSION
    cache = folder / "reader_cache"
    cache.mkdir(exist_ok=True)
    directory = HERE / D_VERSION / "full" / source
    qa = load(data, source, ["questions", "answers"])
    items, traces, preds, extra, replies = [], [], [], [], []
    for n, (key, q, gold, t, old) in enumerate(zip(
            qa["metadata"]["qa_pair_ids"], qa["questions"], qa["answers"],
            rows(directory / "retrieval_traces.jsonl"), rows(directory / "predictions.jsonl"), strict=True)):
        if not full and n not in CONFIG["smoke_indices"]:
            continue
        if key != t["qa_pair_id"] or key != old["qa_pair_id"] or gold != old["gold"]:
            raise ValueError("QA order changed")
        rec = json.loads((folder / (key+".json")).read_text())
        verify(history, lookup, t, rec, q, source)
        d, e = t["D"], rec["E"]
        before = request(source, q, blocks, d)
        prior = receipt(source, d["request_key"])
        if prior["text"] != old["D"] or prior["key"] != digest(before):
            raise ValueError("Reader control changed")
        if before == rec["request"]:
            answer, origin = prior, "D"
        else:
            try:
                answer = receipt(source, e["request_key"])
                origin = "earlier"
            except FileNotFoundError:
                answer = cached(client, cache, rec["request"])
                origin = "E"
                extra.append(answer)
        if (answer["key"] != e["request_key"] or answer["response_model"] != CONFIG["reader"]
                or answer["finish"] not in ("stop", "length") or not answer["text"] or not answer["usage"]):
            raise ValueError(f"Invalid response {key}")
        replies.append(answer)
        correct_a, correct_d, correct_e = [accuracy(source, x, gold) for x in [old["A"], old["D"], answer["text"]]]
        if correct_a != old["correct_A"] or correct_d != old["correct_D"]:
            raise ValueError("Baseline score changed")
        preds.append(dict(qa_pair_id=key, gold=gold, A=old["A"], D=old["D"], E=answer["text"],
                          correct_A=correct_a, correct_D=correct_d, correct_E=correct_e,
                          origin=origin, usage=answer["usage"], finish=answer["finish"]))
        traces.append(dict(t, E=e, G=rec["G"]))
        items.append(dict(id=key, paths=len(e["ranked"]), D=d["selected"], G=rec["G"]["selected"],
                          E=e["selected"], added=sorted(set(e["selected"])-set(d["selected"])),
                          lost=sorted(set(d["selected"])-set(e["selected"])),
                          origin=origin, correct_A=int(correct_a), correct_D=int(correct_d),
                          correct_E=int(correct_e), delta=int(correct_e)-int(correct_d),
                          prompt_D=prior["usage"]["prompt_tokens"], prompt_E=answer["usage"]["prompt_tokens"],
                          answer_changed=answer["text"] != old["D"]))
        print(key, origin, items[-1]["delta"], flush=True)
    if len(items) != (100 if full else len(CONFIG["smoke_indices"])):
        raise ValueError("Incomplete results")
    rates = json.loads((HERE / "cost_report.json").read_text())["per_million_usd"]
    summary = dict(source=source, questions=len(items), stage="full" if full else "smoke",
                   eligible=sum(bool(r["paths"]) for r in items),
                   changed_sets=sum(bool(r["added"]) for r in items),
                   changed_answers=sum(r["answer_changed"] for r in items),
                   changed_vs_G=sum(set(r["E"]) != set(r["G"]) for r in items),
                   wins=[r["id"] for r in items if r["delta"] == 1],
                   losses=[r["id"] for r in items if r["delta"] == -1],
                   extra_usage=aggregate(extra), extra_reference_usd=price(aggregate(extra), rates),
                   prompt_D=sum(r["prompt_D"] for r in items), reader_usage=aggregate(replies),
                   added_ms=latency([t["E"]["extra_ms"] for t in traces]),
                   estimated_total_ms=latency([t["E"]["extra_ms"]+t["D"]["retrieval_ms"] for t in traces]))
    for arm in ["A", "D"]:
        summary[arm+"_to_E"] = comparison([(p["correct_"+arm], p["correct_E"]) for p in preds], arm)
    dest = HERE / VERSION / summary["stage"] / source
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "metrics.json", summary)
    for name, values in [("predictions", preds), ("retrieval_traces", traces)]:
        (dest / (name+".jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in values))
    with (dest / "paired_results.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=items[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    client = None
    if args.live:
        if os.getenv("OPENAI_API_KEY_PROFILE") != "memory-agent":
            raise ValueError("Expected memory-agent")
        client = OpenAI(timeout=180, max_retries=2)
    for name in [args.source] if args.source else SOURCES:
        evaluate(args.data, name, args.full, client)
