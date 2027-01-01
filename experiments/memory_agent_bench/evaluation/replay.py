"""Recompute hybrid recall, graph paths and Reader payloads for the published inputs."""

import argparse
from pathlib import Path

from ..common import HERE, HISTORIES, HISTORY, TASKS, WORK, digest, load, rows
from ..memory.adapter import load as dataset
from ..retrieval.reader import request
from ..retrieval.search import Index


def queries(data, source):
    record = dataset(data, source, ["questions", "context"])
    if digest(record["context"]) != digest(
        "".join(s for row in rows(WORK / HISTORY[source] / "memory.jsonl") for s in row["sources"])
    ):
        raise ValueError("Memory history mismatch")
    return zip(record["metadata"]["qa_pair_ids"], record["questions"], strict=True)


def check(query, t, full):
    assert query.lex == t["lexical"] and query.dense == t["dense"], t["id"]
    assert query.base == t["flat"]["candidates"]
    if full:
        assert query.flat() == t["flat"]["head"]
        actual = query.expand()
        assert actual["seeds"] == t["seeds"] and actual["head"] == t["entity"]["head"]
        assert sorted(actual["selected"]) == t["entity"]["selected"]
        assert [p["target_block"] for p in actual["paths"]] == [
            p["target_block"] for p in t["paths"]
        ]
    neighbors = query.neighbors(t["seeds"])
    candidates, extra = query.candidates(neighbors)
    assert extra == t["expanded"] and candidates == t["entity"]["candidates"], t["id"]
    paths = query.paths(neighbors, t["entity"]["head"], candidates)
    saved = {p["target_block"]: p for p in t["paths"]}
    assert set(saved) == {p["target_block"] for p in paths}
    for p in paths:
        old = saved[p["target_block"]]
        assert all(old[k] == v for k, v in p.items() if k != "score")
        assert abs(old["score"] - p["score"]) < 1e-5
    for arm in ("flat", "entity"):
        req, tokens = request(t["source"], query.question, query.index.blocks, t[arm]["selected"])
        assert digest(req) == t[arm]["key"] and tokens == t[arm]["tokens"]


def main(args):
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    frozen = {t["id"]: t for t in rows(HERE / "results/paired.jsonl")}
    for history in HISTORIES:
        idx = Index(history, args.data, args.device, replay=not args.rerank)
        assert (
            digest(idx.graph["edges"]) == load(HERE / "results/histories.json")[history]["sha256"]
        )
        for src, title in TASKS.items():
            if HISTORY[src] != history:
                continue
            verified = set()
            for i, (key, q) in enumerate(queries(args.data, src)):
                check(idx.query(q), frozen[key], i < args.rerank)
                verified.add(key)
            assert len(verified) == 100
            print(title, len(verified), "verified", flush=True)
        idx.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--rerank", type=int, default=0, help="Also run MiniLM on the first N questions per task"
    )
    main(parser.parse_args())
