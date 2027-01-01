"""Local, label-free index construction from M1 and spaCy outputs."""

import sys
from pathlib import Path

import numpy as np

from experiments.evaluate_locomo_htm import DENSE_REVISION, DenseEncoder

from ..common import CONFIG, HISTORIES, WORK, digest, load, rows, save
from .construction import construct
from .enrichment import enrich
from .entities import event_rows


def vectors(folder, texts, enc=None, *, distinct=False):
    path = folder / (digest([DENSE_REVISION, texts]) + ".npy")
    if not path.exists():
        if enc is None:
            raise FileNotFoundError("Build the event index first")
        if distinct:
            unique = sorted(set(texts), key=lambda x: (len(x), x))
            idx = {s: i for i, s in enumerate(unique)}
            value = enc.encode(unique)[[idx[t] for t in texts]]
        else:
            value = enc.encode(texts)
        np.save(path, value)
    result = np.load(path, allow_pickle=False)
    if result.shape != (len(texts), 384) or not np.allclose(np.linalg.norm(result, axis=1), 1):
        raise ValueError("Invalid dense vectors")
    return result


def inputs(src):
    folder = WORK / src
    memory = list(rows(folder / "memory.jsonl"))
    raw = load(folder / "entities.json")
    if digest(memory) != raw["memory"]:
        raise ValueError("Stale entity index")
    return memory, raw, event_rows(memory)


def build(src, enc):
    folder = WORK / src
    memory, raw, events = inputs(src)
    sent = raw["sentences"]
    matrix = vectors(folder, [e[2] for e in events], enc)
    sentences = vectors(folder, [s[1] for s in sent], enc, distinct=True)
    mentions = enrich(events, raw["terms"], sent, matrix, sentences)
    graph = construct(events, raw["keys"], mentions, matrix)
    graph["input"] = digest(raw)
    save(folder / "graph.json", graph)
    print(
        src,
        len(memory),
        len(events),
        sum(map(len, graph["edges"])),
        digest(graph["edges"]),
        flush=True,
    )


if __name__ == "__main__":
    if CONFIG["dense"] != DENSE_REVISION:
        raise ValueError("Dense model revision changed")
    enc = DenseEncoder(Path(sys.argv[1]) / "models" / DENSE_REVISION, "cpu")
    for src in HISTORIES:
        build(src, enc)
