"""Shared hybrid retrieval, optional one-hop expansion and MiniLM path reranking."""

from experiments import evaluate_locomo_htm as htm
from experiments import evaluate_locomo_rerank as rerank

from ..common import CONFIG, WORK, digest, load
from ..graph.build import inputs, vectors
from .ranking import choose, fuse, propagate


class Index:
    def __init__(self, src, data, device="cpu", *, replay=False):
        memory, self.raw, self.events = inputs(src)
        self.graph = load(WORK / src / "graph.json")
        if self.graph["input"] != digest(self.raw):
            raise ValueError("Rebuild stale graph")
        self.blocks = {r["block"]: "".join(r["sources"]) for r in memory}
        self.by_block = {b: [] for b in self.blocks}
        self.names = []
        self.text = {}
        for i, (name, b, text) in enumerate(self.events):
            self.by_block[b].append(i)
            self.names.append(name)
            self.text[name] = text
        self.matrix = vectors(WORK / src, [t for _, _, t in self.events])
        self.lexical = htm.BM25(
            ":memory:",
            [
                " ".join(
                    (
                        self.blocks[r["block"]],
                        r["topic"],
                        " | ".join(t for _, t in r["events"][:20]),
                    )
                )
                for r in memory
            ],
        )
        if CONFIG["dense"] != htm.DENSE_REVISION or CONFIG["rerank"] != rerank.REVISION:
            raise ValueError("Model revision mismatch")
        self.encoder = htm.DenseEncoder(data / "models" / CONFIG["dense"], device)
        self.cross = (
            None if replay else rerank.LocalReranker(data / "models" / CONFIG["rerank"], device, 8)
        )
        self.windows = {}

    def close(self):
        self.lexical.connection.close()

    def query(self, question):
        return Query(self, question)


class Query:
    def __init__(self, index, question):
        self.index = index
        self.question = question
        self.logits = {}
        self.sim = index.matrix @ index.encoder.encode([question])[0]
        pool = set(range(len(index.blocks)))
        self.lex = [
            i + 1 for i in htm.unique_prefix(40, index.lexical.rank(question, pool), sorted(pool))
        ]
        best = {b: max(self.sim[i] for i in group) for b, group in index.by_block.items() if group}
        self.dense = sorted(best, key=lambda b: (-best[b], b))[:40]
        self.base = fuse(self.lex, self.dense)

    def rank(self, ids, k):
        idx = self.index
        missing = [b for b in ids if b not in self.logits]
        for b in missing:
            if b not in idx.windows:
                idx.windows[b] = rerank.passage_windows(idx.blocks[b], idx.cross.tokenizer)
        if missing:
            self.logits.update(idx.cross.score(self.question, missing, idx.windows))
        return sorted(ids, key=lambda b: (-self.logits[b], b))[:k]

    def flat(self):
        return self.rank(self.base, 5)

    def neighbors(self, seeds):
        idx = self.index
        return propagate(self.sim, idx.graph, idx.by_block, idx.names, seeds, set())

    def candidates(self, neighbors):
        extra = sorted(
            set(neighbors) - set(self.lex[:20]), key=lambda b: (-neighbors[b]["score"], b)
        )
        return fuse(self.lex, self.dense, extra), extra

    def paths(self, neighbors, head, candidates):
        return [
            p
            for j, p in neighbors.items()
            if j not in head[:3] and j in candidates and p["seed_block"] in head[:3]
        ]

    def expand(self):
        idx = self.index
        seeds = self.rank(self.lex[:20], 3)
        neighbors = self.neighbors(seeds)
        candidates, extra = self.candidates(neighbors)
        head = self.rank(candidates, 5)
        paths = self.paths(neighbors, head, candidates)
        texts = {
            p["target_block"]: [idx.text[p["seed_event"]] + "\n" + idx.text[p["target_event"]]]
            for p in paths
        }
        values = idx.cross.score(self.question, list(texts), texts) if texts else {}
        order, ranked = choose(head, [dict(p, rerank=values[p["target_block"]]) for p in paths])
        return {
            "candidates": candidates,
            "expanded": extra,
            "seeds": seeds,
            "head": head,
            "paths": ranked,
            "selected": order,
        }
