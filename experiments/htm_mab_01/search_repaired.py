"""Replay MAB-A retrieval on repaired FactCon memory without calling any API."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from .adapter import digest
from .paired import Paired, htm, rerank
from .preflight import CONFIG, questions
from .repair_sources import checksum, read_repaired

SOURCE = "factconsolidation_mh_262k"


def search(data):
    if htm.DENSE_REVISION != CONFIG["dense"] or rerank.REVISION != CONFIG["rerank"]:
        raise ValueError("Unexpected MiniLM revision")
    history, dest = read_repaired(SOURCE)
    cases, _ = questions(data, SOURCE, full=True)
    out = dest / "search_a"
    out.mkdir(exist_ok=True)
    enc = htm.DenseEncoder(data / "models" / CONFIG["dense"], "cpu")
    cross = rerank.LocalReranker(data / "models" / CONFIG["rerank"], "cpu", 8)
    signature = digest([CONFIG, checksum(dest / "manifest.json"), checksum(Path(__file__)),
                        checksum(Path(__file__).with_name("paired.py"))])
    with closing(Paired(history, enc, cross, graph=False, vector_dir=dest)) as index:
        if any(index.events.edges):
            raise ValueError("Expected graph disabled")
        for n, (key, question) in enumerate(cases, 1):
            path = out / (key + ".json")
            version = digest([signature, key, question])
            if path.exists():
                previous = json.loads(path.read_text())
                if (previous["signature"] == version and
                        digest(previous["request"]) == previous["trace"]["A"]["request_key"]):
                    continue
            trace, request, unused = index.query(SOURCE, question, range(len(history)))
            trace.update(qa_pair_id=key, time_filter="no_observation_anchor", pool_size=len(history))
            if unused is not None or trace["A"]["graph"] or "B" in trace:
                raise ValueError("Unexpected expansion")
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(trace=trace, request=request, signature=version),
                                       ensure_ascii=False) + "\n")
            temp.replace(path)
            print(n, key, trace["A"]["selected"], trace["A"]["memory_tokens"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    search(parser.parse_args().data)
