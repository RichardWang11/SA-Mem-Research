"""Parse each history locally. Source matching always spans one complete MemBlock."""

import re
import unicodedata

from ..common import HISTORIES, WORK, digest, rows, save


def normalize(text):
    parts = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(parts)


def phrases(doc):
    spans = [
        ent
        for ent in doc.ents
        if ent.label_ not in {"DATE", "TIME", "QUANTITY", "CARDINAL", "ORDINAL", "MONEY", "PERCENT"}
    ]
    spans.extend(chunk for chunk in doc.noun_chunks if chunk.root.pos_ in {"PROPN", "NOUN"})
    seen = set()
    for span in spans:
        while len(span) and span[0].pos_ in {"DET", "PUNCT", "PRON"}:
            span = span[1:]
        if not span or all(t.is_stop or t.is_punct or t.like_num for t in span):
            continue
        key = normalize(span.text)
        if len(key) >= 2 and not key.isnumeric():
            seen.add(key)
    return sorted(seen)


def subjects(doc):
    subjects = set()
    spans = [
        e
        for e in doc.ents
        if e.label_
        in {
            "PERSON",
            "ORG",
            "GPE",
            "LOC",
            "FAC",
            "PRODUCT",
            "EVENT",
            "WORK_OF_ART",
            "LAW",
            "NORP",
            "LANGUAGE",
        }
    ]
    spans.extend(x for x in doc.noun_chunks if x.root.pos_ == "PROPN")
    for span in spans:
        if span.root.dep_ not in {"nsubj", "nsubjpass"}:
            continue
        while len(span) and span[0].pos_ in {"DET", "PUNCT", "PRON"}:
            span = span[1:]
        if span:
            subjects.add(normalize(span.text))
    return sorted(subjects)


def event_rows(memory):
    return [
        (name, row["block"], text) for row in memory for name, text in sorted(row["events"]) if text
    ]


def sentences(memory, nlp):
    lines = [
        (r["block"], line)
        for r in memory
        for s in r["sources"]
        for line in s.splitlines(keepends=True)
        if line.strip()
    ]
    for (block, _), doc in zip(lines, nlp.pipe((s for _, s in lines), batch_size=96), strict=True):
        for sent in doc.sents:
            if not sent.text.strip():
                continue
            names = set()
            for e in sent.ents:
                if e.label_ in {
                    "DATE",
                    "TIME",
                    "QUANTITY",
                    "CARDINAL",
                    "ORDINAL",
                    "MONEY",
                    "PERCENT",
                }:
                    continue
                key = normalize(e.text)
                if len(key) >= 2 and not key.isnumeric():
                    names.add(key)
            yield (block, sent.text, sorted(names))


def parser():
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    if (spacy.__version__, nlp.meta["version"]) != ("3.8.16", "3.8.0"):
        raise ValueError("Use the pinned spaCy pipeline")
    return nlp


if __name__ == "__main__":
    nlp = parser()
    for src in HISTORIES:
        folder = WORK / src
        memory = list(rows(folder / "memory.jsonl"))
        events = event_rows(memory)
        terms, keys = zip(
            *[(phrases(d), subjects(d)) for d in nlp.pipe((e[2] for e in events), batch_size=128)]
        )
        print(src, "events", len(events), flush=True)
        sents = list(sentences(memory, nlp))
        save(
            folder / "entities.json",
            {"memory": digest(memory), "terms": terms, "keys": keys, "sentences": sents},
        )
        print(src, "sentences", len(sents), flush=True)
