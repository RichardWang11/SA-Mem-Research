"""Recompute bridge decisions with frozen flat selections. No outcome is scored here."""

import sys
from pathlib import Path

from ..common import HERE, HISTORIES, HISTORY, TASKS, WORK, rows, write_rows
from ..retrieval.gating import BridgeGate, annotate
from ..retrieval.search import Index
from .replay import queries


def run(data, python):
    visible = {r["id"]: r["flat"]["selected"] for r in rows(HERE / "results/paired.jsonl")}
    items = {s: list(queries(data, s)) for s in TASKS}
    questions = {k: q for values in items.values() for k, q in values}
    annotations = dict(zip(questions, annotate(list(questions.values()), python), strict=True))
    for history in HISTORIES:
        idx = Index(history, data, replay=True)
        gate = BridgeGate.from_index(idx, history)
        for src in TASKS:
            if HISTORY[src] != history:
                continue
            for k, q in items[src]:
                sim = idx.matrix @ idx.encoder.encode([q])[0]
                yield dict(id=k, **gate.score(q, annotations[k], visible[k], sim))
            print(TASKS[src], len(items[src]), flush=True)
        idx.close()


if __name__ == "__main__":
    write_rows(WORK / "scores.jsonl", run(Path(sys.argv[1]), sys.argv[2]))
