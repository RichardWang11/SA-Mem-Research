"""C v1. One exact subject per event, derived only from the frozen history."""
from collections import defaultdict
from time import perf_counter
import re
import unicodedata


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


# Slots are taken from the serialized source, including its spelling variants.
FACT_PATTERNS = [
    re.compile(r"^The (?:university|univeristy) where (.+?) was educated is "),
    re.compile(r"^The type of music that (.+?) plays is "),
    re.compile(r"^The company that produced (.+?) is "),
    re.compile(r"^The name of the current head of the (.+?) government is "),
    re.compile(r"^The (?:author|origianl broadcaster|original broadcaster|chairperson|headquarters|"
               r"Governor|Mayor|capital|official language|original language|head coach|"
               r"chief executive officer|director|Prime Minister|President) of (.+?) is "),
    re.compile(r"^(.+?)'s child is "),
    re.compile(r"^(.+?) (?:is|was|plays|speaks|died|worked|works) "),
]


def fact_subject(sentence):
    for pattern in FACT_PATTERNS:
        m = pattern.match(sentence)
        if m:
            return normalize(m[1])
    return None


def fact_keys(history):
    keys = {}
    for _, memory, text, _, _ in history:
        subjects = {n: fact_subject(sentence) for n, sentence in
                    re.findall(r"(?m)^(\d+)\. (.+)$", text)}
        for event in memory["events"]:
            fact, = event["source_dia_ids"]
            keys[event["event_id"]] = subjects[fact]
    return keys


def title_keys(history):
    # Longest complete title at the start of the description. Ignore ambiguous
    # prefixes like 'New York' in 'New York Times' and possessive modifiers.
    names = defaultdict(set)
    for _, _, text, _, _ in history:
        for title in re.findall(r"(?m)^Document \d+:\s*([^\n]+)", text):
            title = normalize(title)
            if title and not title.isnumeric():
                names[title.split()[0]].add(title)
    ordered = {k: sorted(values, key=lambda t: (-len(t), t)) for k, values in names.items()}
    keys = {}
    for _, memory, _, _, _ in history:
        for event in memory["events"]:
            desc = " ".join(unicodedata.normalize("NFKC", event["description"]).split())
            words = desc.split()
            key = None
            if words:
                for title in ordered.get(words[0].casefold(), ()):
                    n = len(title.split())
                    if normalize(" ".join(words[:n])) == title and (
                            n == len(words) or words[n][0].islower() or words[n].startswith("(")):
                        key = title
                        break
            keys[event["event_id"]] = key
    return keys


def connect(index, source):
    started = perf_counter()
    keys = fact_keys(index.history) if source.startswith("fact") else title_keys(index.history)
    graph = index.events
    subjects = [keys[e[0]] for e in graph.events]
    blocks = [e[1] for e in graph.events]
    graph.edges = graph.group_edges(subjects, blocks)
    graph.graph_seconds = perf_counter() - started
    return subjects
