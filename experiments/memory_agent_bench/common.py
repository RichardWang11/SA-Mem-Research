"""Shared paths, historical stream identifiers, and immutable experiment settings."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "configs/benchmark.json").read_text())
TASKS = {
    "ruler_qa1_197K": "SH-Doc",
    "ruler_qa2_421K": "MH-Doc",
    "factconsolidation_sh_262k": "FactCon-SH",
    "factconsolidation_mh_262k": "FactCon-MH",
}
FACT = "factconsolidation_mh_262k"
HISTORY = {s: FACT if s.startswith("fact") else s for s in TASKS}
HISTORIES = tuple(dict.fromkeys(HISTORY.values()))
WORK = Path("out/memory_agent_bench")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read(path):
    return path.read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_rows(path, items):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in items:
            print(json.dumps(row, ensure_ascii=False), file=f)
    temp.replace(path)
