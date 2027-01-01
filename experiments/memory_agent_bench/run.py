"""Run a new evaluation. Only --live permits billable Reader requests."""

import argparse
import sys
from pathlib import Path

from .common import HISTORIES, HISTORY, TASKS, WORK, digest, write_rows
from .evaluation.replay import queries
from .evaluation.verify import official
from .memory.adapter import load as dataset
from .memory.build import complete
from .retrieval.gating import BridgeGate, annotate, conditional
from .retrieval.reader import request
from .retrieval.search import Index


def task_rows(args, source, idx, client):
    truth = dataset(args.data, source, ["answers"])["answers"]
    items = list(queries(args.data, source))
    if "conditional" in args.mode:
        gate = BridgeGate.from_index(idx, HISTORY[source])
        names = annotate([q for _, q in items[: args.limit]], args.nlp_python)
    for i, ((key, question), gold) in enumerate(zip(items, truth, strict=True)):
        if i >= args.limit:
            break
        query = idx.query(question)
        for arm in args.mode:
            if arm == "conditional":
                result = conditional(query, gate, names[i], args.threshold)
            elif arm == "flat":
                result = {"candidates": query.base, "selected": query.flat()}
            else:
                result = query.expand()
            req, tokens = request(source, question, idx.blocks, result["selected"])
            result.update(
                id=key,
                mode=arm,
                key=digest(req),
                tokens=tokens,
                selected=sorted(result["selected"]),
            )
            if args.live or args.cached:
                answer = complete(WORK / "reader", req, client)
                text = None if answer["finish"] == "content_filter" else answer["text"]
                result.update(
                    output=text, finish=answer["finish"], correct=official(source, text, gold)
                )
            yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument(
        "--mode", nargs="+", choices=["flat", "entity", "conditional"], default=["flat", "entity"]
    )
    p.add_argument("--source", choices=TASKS)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument(
        "--threshold", type=float, default=0.0, help="Expand strictly above this fixed gate score"
    )
    p.add_argument(
        "--nlp-python", default=sys.executable, help="Python with the pinned English spaCy pipeline"
    )
    p.add_argument("--device", default="cpu")
    billing = p.add_mutually_exclusive_group()
    billing.add_argument("--live", action="store_true")
    billing.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if not 0 <= args.threshold <= 1 or not 1 <= args.limit <= 100:
        p.error("threshold must be in [0,1] and limit in [1,100]")
    client = None
    if args.live:
        from openai import OpenAI

        client = OpenAI(timeout=90, max_retries=2)
    for history in HISTORIES:
        tasks = [s for s, h in HISTORY.items() if h == history and args.source in (None, s)]
        if tasks:
            idx = Index(history, args.data, args.device)
            try:
                for src in tasks:
                    dest = WORK / src / ("run-" + "-".join(args.mode) + ".jsonl")
                    write_rows(dest, task_rows(args, src, idx, client))
                    print(dest, flush=True)
            finally:
                idx.close()


if __name__ == "__main__":
    main()
