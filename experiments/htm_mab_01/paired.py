"""Shared initial recall and separate A/B packing. No model API calls."""
from time import perf_counter

import numpy as np

from experiments import evaluate_locomo_htm as htm
from experiments import evaluate_locomo_rerank as rerank
from .adapter import digest
from .preflight import CONFIG, reader


def fuse(*routes):
    scores = {}
    for route in routes:
        for rank, i in enumerate(route, 1):
            scores[i] = scores.get(i, 0.) + 1 / (CONFIG["rrf"] + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:CONFIG["top_k"]]


class CachedEventEncoder:
    """Cache the ordered event matrix only. Query vectors use the normal encoder."""

    def __init__(self, encoder, directory):
        self.encoder = encoder
        self.directory = directory

    def encode(self, descriptions):
        key = digest([CONFIG["dense"], descriptions])
        path = self.directory / f"event-vectors-{key}.npy"
        if path.exists():
            matrix = np.load(path, allow_pickle=False)
            if matrix.shape != (len(descriptions), 384) or not np.isfinite(matrix).all():
                raise ValueError("Bad event matrix")
            return matrix
        matrix = self.encoder.encode(descriptions)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, matrix, allow_pickle=False)
        tmp.replace(path)
        return matrix


class Paired:
    """History tuples follow evaluate_m0_m1. Only native speaker lines enter HTM."""
    def __init__(self, history, encoder, cross, *, native_speakers=False, graph=True, vector_dir=None):
        self.history = sorted(history, key=lambda b: b[0]["block_id"])
        self.ids = [b[0]["block_id"] for b in self.history]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate block IDs")
        self.encoder = encoder
        self.cross = cross
        self.windows = {}
        self.lexical = htm.BM25(":memory:", [htm.replay.vector_text(b[2], b[1]) for b in self.history])
        # The names parser reads b[2] only. Hide arbitrary colons and synthetic
        # roles from the parser without altering BM25, the events or the Reader.
        graph_input = self.history if native_speakers else [
            (b[0], b[1], "", b[3], b[4]) for b in self.history]
        self.graph_enabled = graph
        event_encoder = CachedEventEncoder(encoder, vector_dir) if vector_dir else encoder
        self.events = htm.Events(graph_input, event_encoder, graph=graph)

    def close(self):
        self.lexical.connection.close()

    def query(self, source, question, eligible):
        # The two MAB sources have no date anchor. Do not let FastParser
        # silently substitute datetime.now(). Caller supplies the shared pool.
        pool = set(eligible)
        started = perf_counter()
        limit = min(CONFIG["top_k"], len(pool))
        lexical = htm.unique_prefix(limit, self.lexical.rank(question, pool), sorted(pool))
        scores = self.events.vectors @ self.encoder.encode([question])[0]
        dense = self.events.dense_blocks(scores, pool, [])[:limit]
        common_ms = (perf_counter() - started) * 1000
        for i in set(lexical + dense):
            self.window(i)

        def ids(indices):
            return [self.ids[i] for i in indices]

        def arm(expand):
            start = perf_counter()
            seeds, graph, paths, logits = [], [], [], {}
            if expand:
                prefix = lexical[:CONFIG["prefix"]]
                logits = self.cross.score(question, prefix, self.windows)
                seeds = sorted(prefix, key=lambda i: (-logits[i], i))[:CONFIG["seeds"]]
                graph, paths = self.events.expand(scores, seeds, pool, prefix)
            candidates = fuse(lexical, dense, graph)
            missing = [i for i in candidates if i not in logits]
            for i in missing:
                self.window(i)
            logits.update(self.cross.score(question, missing, self.windows))
            order = sorted(candidates, key=lambda i: (-logits[i], i))
            selected, context, tokens = htm.replay.pack_context(order, self.history, CONFIG["memory_budget"])
            elapsed = common_ms + (perf_counter() - start) * 1000
            request = reader(source, question, context)
            trace = dict(seeds=ids(seeds), graph=ids(graph), paths=[
                dict(seed=self.ids[p["seed_block"]], target=self.ids[p["target_block"]],
                     seed_event=p["seed_event"], target_event=p["target_event"],
                     edge="same_speaker_cross_session", score=float(p["score"])) for p in paths],
                candidates=ids(candidates), selected=ids(selected), memory_tokens=tokens,
                request_key=digest(request), retrieval_ms=elapsed)
            return trace, request

        a, req_a = arm(False)
        if not self.graph_enabled:
            return dict(lexical=ids(lexical), dense=ids(dense), A=a), req_a, None
        b, req_b = arm(True)
        if not b["graph"] and (a["candidates"] != b["candidates"] or req_a != req_b):
            raise ValueError("Empty expansion changed the control")
        trace = dict(lexical=ids(lexical), dense=ids(dense), A=a, B=b,
                     added=sorted(set(b["candidates"]) - set(a["candidates"])),
                     displaced=sorted(set(a["candidates"]) - set(b["candidates"])))
        return trace, req_a, req_b

    def window(self, i):
        if i not in self.windows:
            self.windows[i] = rerank.passage_windows(self.history[i][2], self.cross.tokenizer)
