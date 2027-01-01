"""Entity Bridge Gating. Uses the first five blocks and aggregate subject counts."""

import json
import math
import subprocess
from collections import Counter

from ..common import WORK, load
from ..graph.entities import normalize


def annotate(questions, python):
    # Keep the parser in its own optional environment. One JSON batch, no shell.
    result = subprocess.run(
        [python, "-m", "experiments.memory_agent_bench.graph.questions"],
        input=json.dumps(questions),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def contains(text, term):
    return " " + term + " " in " " + text + " "


def longest(names):
    return sorted(n for n in set(names) if n and not any(n != m and contains(m, n) for m in names))


def counts(table):
    return Counter(name for items in table.values() for name in items)


class BridgeGate:
    def __init__(self, by_block, events, terms, keys, nominal):
        self.by_block = by_block
        self.events = [(e[0], normalize(e[2]), t) for e, t in zip(events, terms, strict=True)]
        self.strict = {b: set() for b in by_block}
        self.broad = {b: set() for b in by_block}
        for (_, block, _), ks, ns in zip(events, keys, nominal, strict=True):
            if len(ks) == 1:
                self.strict[block].add(ks[0])
            self.broad[block].update(ks)
            self.broad[block].update(ns)
        self.strict_df = counts(self.strict)
        self.broad_df = counts(self.broad)

    @classmethod
    def from_index(cls, index, history):
        extra = load(WORK / history / "nominal.json")
        if extra["memory"] != index.raw["memory"]:
            raise ValueError("Stale nominal subject index")
        return cls(
            index.by_block, index.events, index.raw["terms"], index.raw["keys"], extra["names"]
        )

    def score(self, question, names, visible, sim):
        text = normalize(question)
        names = longest(names)
        strict_seen = set().union(*(self.strict[b] for b in visible))
        seen = counts({b: self.broad[b] for b in visible})
        total = len(self.by_block)
        options = []
        for b in visible:
            if not self.by_block[b]:
                continue
            i = min(self.by_block[b], key=lambda j: (-sim[j], self.events[j][0]))
            eid, anchor, terms = self.events[i]
            grounded = [n for n in names if contains(anchor, n)]
            if not grounded or sim[i] <= 0:
                continue
            for term in terms:
                if term in strict_seen or contains(text, term):
                    continue
                freq = self.strict_df[term]
                role = "subject"
                if not freq:
                    freq = self.broad_df[term]
                    if freq <= seen[term] or seen[term] > int(term in self.broad[b]):
                        continue
                    role = "nominal"
                rarity = math.log((total + 1) / freq) / math.log(total + 1)
                options.append(
                    {
                        "event": eid,
                        "block": b,
                        "name": term,
                        "role": role,
                        "grounded": grounded,
                        "df": freq,
                        "score": float(sim[i]) * rarity,
                    }
                )
        options.sort(key=lambda x: (-x["score"], x["event"], x["name"]))
        return {"score": options[0]["score"] if options else 0.0, "options": options}


def conditional(query, gate, names, threshold):
    first = query.flat()
    decision = gate.score(query.question, names, first, query.sim)
    if decision["score"] > threshold:
        result = query.expand()
        action = "expand"
    else:
        result = {"candidates": query.base, "selected": first}
        action = "direct"
    return dict(result, action=action, gate=decision)
