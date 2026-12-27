"""Join completed lexical control traces to audit clues only AFTER retrieval."""
import argparse
import json
from pathlib import Path

# Source clues from dataset_audit.md. These are not exhaustive gold labels.
DOCS = [[1781, 1349], [339, 2891], [2423, 1408], [630, 584], [2319, 1052],
        [672, 2005], [1601, 2110], [1997, 487], [2526, 2564], [1754, 2215]]


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def summarize(folder, audit, *, partial=False):
    summary = json.loads((folder / "build_summary.json").read_text())
    mapping = {}
    for row in rows(folder / "build_inputs.jsonl"):
        block = row["block"]
        for item in block["sources"]:
            mapping[item["source_id"]] = block["block_id"]
    if len(mapping) != summary["turns"]:
        raise ValueError("Source map incomplete")
    traces = list(rows(folder / "lexical_diagnostics.jsonl"))
    if not partial and [t["qa_pair_id"] for t in traces] != [folder.name + "_no" + str(i) for i in range(10)]:
        raise ValueError("Incomplete preflight set")
    for trace in traces:
        key = trace["qa_pair_id"]
        if trace["mode"] != "raw_bm25_minilm_only" or len(trace["candidates"]) != 40:
            raise ValueError(key)
        if len(trace["selected"]) > 5 or trace["memory_tokens"] > 4000:
            raise ValueError(key)
        clue = audit[key]["fact_ids"] if key in audit else DOCS[int(key.split("_no")[-1])]
        trace["clue_map"] = {str(i): mapping[i] for i in clue}
        trace["missing_top40"] = [i for i in clue if mapping[i] not in trace["candidates"]]
        trace["dropped_after_top40"] = [i for i in clue if mapping[i] in trace["candidates"]
                                        and mapping[i] not in trace["selected"]]
    return dict(summary, traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("--out", default=Path("out/htm_mab_01"), type=Path)
    args = parser.parse_args()
    audit = {x["qa_pair_id"]: x for x in rows(args.audit)}
    report = {src: summarize(args.out / src, audit) for src in
              ("factconsolidation_mh_32k", "ruler_qa2_421K")}
    # Keep one line per question so a rerun yields a readable Git diff.
    sections = []
    for source, summary in report.items():
        traces = summary.pop("traces")
        header = json.dumps(summary)[:-1]
        lines = ",\n".join("    " + json.dumps(t) for t in traces)
        sections.append(f'  {json.dumps(source)}: {header}, "traces": [\n{lines}\n  ]}}')
    text = "{\n" + ",\n".join(sections) + "\n}\n"
    Path(__file__).with_name("offline_diagnostics.json").write_text(text)
