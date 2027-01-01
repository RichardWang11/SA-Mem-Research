"""Additional nominal subjects for conditional expansion."""

from ..common import HISTORIES, WORK, digest, rows, save
from ..graph.entities import event_rows, normalize, parser

NOMINAL = {"compound", "poss", "prep", "pobj", "nmod", "amod", "appos", "conj", "flat", "name"}
SUBJECT = {"nsubj", "nsubjpass"}


def nominal_role(token):
    while token.dep_ in NOMINAL and token.head != token:
        token = token.head
    return token.dep_ in SUBJECT


def names_in_subject(doc):
    names = set()
    spans = [
        e
        for e in doc.ents
        if e.label_ not in {"DATE", "TIME", "QUANTITY", "CARDINAL", "ORDINAL", "MONEY", "PERCENT"}
    ]
    spans.extend(c for c in doc.noun_chunks if c.root.pos_ == "PROPN")
    for span in spans:
        if not nominal_role(span.root):
            continue
        while len(span) and span[0].pos_ in {"DET", "PUNCT", "PRON"}:
            span = span[1:]
        key = normalize(span.text)
        if len(key) >= 2 and not key.isnumeric():
            names.add(key)
    return sorted(names)


def extract(doc):
    spans = [
        e
        for e in doc.ents
        if e.label_ not in {"DATE", "TIME", "QUANTITY", "CARDINAL", "ORDINAL", "MONEY", "PERCENT"}
    ]
    spans.extend(c for c in doc.noun_chunks if c.root.pos_ == "PROPN")
    names = set()
    for span in spans:
        while span and span[0].pos_ in {"DET", "PUNCT", "PRON"}:
            span = span[1:]
        if len(span):
            key = normalize(span.text)
            if len(key) >= 2 and not key.isnumeric():
                names.add(key)
    return sorted(names)


if __name__ == "__main__":
    nlp = parser()
    for src in HISTORIES:
        folder = WORK / src
        memory = list(rows(folder / "memory.jsonl"))
        events = event_rows(memory)
        names = [names_in_subject(d) for d in nlp.pipe((e[2] for e in events), batch_size=128)]
        save(folder / "nominal.json", {"memory": digest(memory), "names": names})
        print(src, len(names), flush=True)
