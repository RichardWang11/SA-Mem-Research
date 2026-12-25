"""Prepare the LoCoMo cohort and frozen block spans for an M1 build."""

import argparse
from pathlib import Path

from experiments.expand_m1_validation import HOLDOUT
from experiments.halumem_topic_fixed10.runtime import read_json, read_jsonl, write_json, write_jsonl
from experiments.rebuild_memblock import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    data = args.data.resolve()
    rows = read_json(data)
    order = (*HOLDOUT, *(i for i in range(len(rows)) if i not in HOLDOUT))
    conversations = [
        {
            "user_id": i,
            "sample_id": rows[i]["sample_id"],
            "qa_indices": [j for j, qa in enumerate(rows[i]["qa"]) if qa["category"] in (1, 2, 3, 4)],
        }
        for i in order
    ]
    run = ROOT / "out/locomo-all-user"
    cohort = {"LoCoMo": {"path": str(data), "conversations": conversations}}
    spans = read_jsonl(ROOT / "configs/locomo_block_spans.jsonl")
    for destination, value, read, write in (
        (run / "cohort.json", cohort, read_json, write_json),
        (run / "final_boxes_content.jsonl", spans, read_jsonl, write_jsonl),
    ):
        if not destination.exists():
            write(destination, value)
        elif read(destination) != value:
            parser.error(f"Existing benchmark input differs at {destination}")
    print(f"Prepared {len(conversations)} LoCoMo conversations and {len(spans)} frozen block spans")


if __name__ == "__main__":
    main()
