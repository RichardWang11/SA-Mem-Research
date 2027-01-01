"""Cross-block shared spans, independent of questions, labels, and term positions."""

from collections import Counter, defaultdict
from math import log


def shared_edges(terms, blocks, vectors):
    n = len(terms)
    assert n == len(blocks) == len(vectors)
    counts = Counter(k for row in terms for k in set(row))
    idf = {
        k: log((n + 1) / (f + 1)) / log((n + 1) / 3)
        for k, f in counts.items()
        if 2 <= f and 100 * f <= n
    }
    index = defaultdict(list)
    usable = [sorted({k for k in row if k in idf}, key=lambda k: (-idf[k], k)) for row in terms]
    for i, row in enumerate(usable):
        for term in row:
            index[term].append(i)
    edges = []
    for i, row in enumerate(usable):
        shared = {}
        for term in row:
            for j in index[term]:
                if blocks[i] != blocks[j]:
                    shared.setdefault(j, term)
        ids = list(shared)
        scores = vectors[ids] @ vectors[i]
        pairs = [
            (j, (float(w) + idf[shared[j]]) / 2) for j, w in zip(ids, scores, strict=True) if w > 0
        ]
        top = sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:5]
        edges.append(top)
    return usable, edges


def construct(events, keys, mentions, vectors):
    """Prefer mention-to-subject edges. Fill unused positions with shared entities."""
    names, blocks, _ = zip(*events)
    terms, shared = shared_edges(mentions, blocks, vectors)
    subjects = defaultdict(list)
    roles = []
    for i, ks in enumerate(keys):
        subject = ks[0] if len(ks) == 1 else None
        if subject:
            subjects[subject].append(i)
        roles.append([subject, []])
    edges = []
    for i, (subject, _) in enumerate(roles):
        objects = set(terms[i]) - set(keys[i]) if subject else set()
        if not objects:
            # Ambiguous or missing roles use subject frequency, without choosing
            # one of several candidate subjects as an object.
            objects = {
                x
                for x in set(mentions[i]) - set(keys[i])
                if 0 < 100 * len(subjects.get(x, ())) <= len(events)
            }
        roles[i][1] = sorted(objects)
        candidates = [
            j for name in sorted(objects) for j in subjects[name] if blocks[i] != blocks[j]
        ]
        similarities = vectors[candidates] @ vectors[i]
        direct = sorted(
            ((j, float(w)) for j, w in zip(candidates, similarities, strict=True) if w > 0),
            key=lambda pair: (-pair[1], names[pair[0]]),
        )[:5]
        used = {j for j, _ in direct}
        edges.append((direct + [(j, w) for j, w in shared[i] if j not in used])[:5])
    return {"roles": roles, "terms": terms, "edges": edges, "blocks": blocks}
