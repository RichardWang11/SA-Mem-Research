"""One-hop retrieval over block identifiers (1-based) and event offsets (0-based)."""

from collections import defaultdict


def fuse(*routes):
    score = defaultdict(float)
    for ids in routes:
        for rank, b in enumerate(ids, 1):
            score[b] += 1 / (60 + rank)
    return sorted(score, key=lambda b: (-score[b], b))[:40]


def propagate(sim, graph, by_block, names, seeds, exclude):
    """Keep the strongest incoming path per destination, before checking seed survival."""
    best = {}
    for b in seeds:
        if not by_block[b]:
            continue
        i = min(by_block[b], key=lambda n: (-sim[n], names[n]))
        for j, w in graph["edges"][i]:
            dest = graph["blocks"][j]
            if dest in exclude:
                continue
            score = float(0.5 * (max(0.0, sim[j]) + max(0.0, sim[i]) * w))
            if dest in best and best[dest]["score"] >= score:
                continue
            roles = graph["roles"]
            obj = roles[j][0]
            direct = obj and obj in roles[i][1]
            terms = graph["terms"]
            word = obj if direct else next(k for k in terms[i] if k in terms[j])
            best[dest] = {
                "seed_block": b,
                "target_block": dest,
                "seed_event": names[i],
                "target_event": names[j],
                "score": score,
                "kw": word,
                "kind": "directed" if direct else "shared",
            }
    return best


def choose(head, paths):
    ranked = sorted(paths, key=lambda p: (-p["rerank"], -p["score"], p["target_block"]))
    order = list(dict.fromkeys(head[:3] + [p["target_block"] for p in ranked] + head))
    return order[:5], ranked
