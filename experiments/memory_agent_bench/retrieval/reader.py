"""Reversible observation order tags, followed by the official RAG prompt."""

import re

from ..common import CONFIG, FACT, HISTORY


def request(source, question, blocks, selected):
    from utils.templates import get_template

    from experiments.evaluate_m0_m1 import ENCODING

    order = sorted(selected)
    if len(set(order)) != 5 or len(order) != 5:
        raise ValueError("Expect five distinct blocks")
    context = "\n\n".join(blocks[i] for i in order)
    facts = HISTORY[source] == FACT
    marker = r"^(\d+)\. " if facts else r"^Document (\d+):"

    def label(m):
        tag = f"[Observation Time: T{int(m[1]):05d}]"
        return tag + " " if facts else m[0] + " " + tag

    context = re.sub(marker, label, context, flags=re.MULTILINE)
    tokens = len(ENCODING.encode_ordinary(context))
    if tokens > CONFIG["memory_budget"]:
        raise ValueError("Memory exceeds frozen token budget")
    prompt = get_template(source, "query", "rag").format(question=question)
    req = {
        "model": CONFIG["reader"],
        "temperature": 0,
        "max_tokens": 10 if facts else 50,
        "messages": [
            {"role": "system", "content": get_template(source, "system", "rag")},
            {"role": "user", "content": context + "\n\n" + prompt},
        ],
    }
    return req, tokens
