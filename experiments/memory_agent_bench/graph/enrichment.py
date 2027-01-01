"""Match each event to one source sentence in its own block."""

from collections import defaultdict


def enrich(events, terms, sentences, matrix, sentence_vectors):
    by_block = defaultdict(list)
    for i, (block, _, _) in enumerate(sentences):
        by_block[block].append(i)
    result = []
    for (_, b, _), base, vec in zip(events, terms, matrix, strict=True):
        ids = by_block[b]
        names = set(base)
        if ids:
            scores = sentence_vectors[ids] @ vec
            i = int(scores.argmax())
            if float(scores[i]) >= 0.5:
                names.update(sentences[ids[i]][2])
        result.append(sorted(names))
    return result
