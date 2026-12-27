"""D: directed entity bridges from frozen M1 provenance, without QA inputs."""
from collections import defaultdict
import re
from time import perf_counter
import unicodedata

from .subject_graph import FACT_PATTERNS, normalize

VERSION = "bridge_d_v1"

# Only the observed fact syntax is used. Retain all versions, including conflicts.
SLOTS = (re.compile(r"^The name of the current head of state in (.+?) is "),
         *FACT_PATTERNS[:-1])
RELATION = re.compile(
    r"^(.+?) (?:is a citizen of|is associated with the sport of|is affiliated with the religion of|"
    r"plays the position of|speaks the language of|is married to|was (?:developed|created|founded|performed) by|"
    r"was (?:born|created|founded) in the (?:country|city) of|is employed by|(?:died|worked) in the city of|"
    r"is located in the (?:city|continent|country) of|works in the field of|is famous for|"
    r"was written in the language of) (.+)$")


def fact_pair(text):
    text = text.strip().removesuffix(".")
    for pattern in SLOTS:
        m = pattern.match(text)
        if m:
            obj = text[m.end():]
            if text.startswith("The headquarters of "):
                obj = obj.removeprefix("located in the city of ")
            return normalize(m[1]), normalize(obj)
    m = RELATION.fullmatch(text)
    if not m:
        m = re.fullmatch(r"The (.+?) is (.+)", text)
    return (normalize(m[1]), normalize(m[2])) if m else (None, None)


def fact_entities(history):
    result = {}
    for _, memory, text, _, _ in history:
        facts = {n: fact_pair(sentence) for n, sentence in re.findall(r"(?m)^(\d+)\. (.+)$", text)}
        for event in memory["events"]:
            number, = event["source_dia_ids"]
            subject, obj = facts[number]
            result[event["event_id"]] = (subject, [obj] if obj and obj != subject else [], number)
    return result


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def doc_entities(history):
    # Match the source document's own text, never other documents in its block.
    docs = {}
    aliases = defaultdict(set)
    for _, _, text, _, _ in history:
        for num, title, body in re.findall(
                r"(?ms)^Document (\d+):[ \t]*\n([^\n]+)\n(.*?)(?=^Document \d+:|\Z)", text):
            title = clean(title)
            docs[num] = (title, clean(body))
            for alias in (title, re.sub(r" \([^()]+\)$", "", title)):
                if len(alias) >= 3 and not alias.isnumeric():
                    aliases[alias].add(num)
    unique = {name: next(iter(ids)) for name, ids in aliases.items() if len(ids) == 1}
    # Exact case and word boundaries avoid treating e.g. "It" as a link to a film.
    by_first = defaultdict(list)
    for alias in unique:
        by_first[alias[0]].append(alias)
    expressions = {ch: re.compile(r"(?<!\w)(?:" + "|".join(
        re.escape(s) for s in sorted(names, key=lambda x: (-len(x), x))) + r")(?!\w)")
        for ch, names in by_first.items()}
    links = {}
    for num, (title, body) in docs.items():
        matches = [m for ch in set(body) & expressions.keys() for m in expressions[ch].finditer(body)]
        end = 0
        targets = set()
        for m in sorted(matches, key=lambda m: (m.start(), -m.end())):
            if m.start() < end:
                continue
            end = m.end()
            target = unique[m[0]]
            if target != num and docs[target][0] != title:
                targets.add(docs[target][0])
        links[num] = (title, sorted(targets), num)
    result = {}
    for _, memory, _, refs, _ in history:
        valid = {str(ref["source_id"]) for ref in refs}
        for e in memory["events"]:
            num, = e["source_dia_ids"]
            if num not in valid:
                raise ValueError("Document outside source block")
            result[e["event_id"]] = links[num]
    return result


def connect(index, source):
    start = perf_counter()
    entities = (fact_entities if source.startswith("fact") else doc_entities)(index.history)
    graph = index.events
    details = [entities[e[0]] for e in graph.events]
    targets = defaultdict(list)
    for i, (subject, _, _) in enumerate(details):
        if subject:
            targets[subject].append(i)
    graph.edges = [[] for _ in details]
    for i, (subject, objects, _) in enumerate(details):
        if not subject:
            continue
        candidates = [j for obj in objects for j in targets.get(obj, ())
                      if graph.events[j][1] != graph.events[i][1]]
        if not candidates:
            continue
        similarity = graph.vectors[candidates] @ graph.vectors[i]
        ranked = [(j, float(w)) for j, w in zip(candidates, similarity, strict=True) if w > 0]
        graph.edges[i] = sorted(ranked, key=lambda x: (-x[1], graph.events[x[0]][0]))[:5]
    graph.graph_seconds = perf_counter() - start
    return entities
