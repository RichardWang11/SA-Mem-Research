"""Post-build source ID audit. Never edits the memory or reads benchmark answers."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def normalize(text):
    return re.sub(r"\W+", "", text.casefold())


def audit(directory):
    counts = Counter()
    for line in (directory / "build_inputs.jsonl").read_text().splitlines():
        entry = json.loads(line)
        response = json.loads((directory / "cache" / (entry["key"] + ".json")).read_text())
        if response["finish"] == "content_filter":
            counts["filtered_blocks"] += 1
            continue
        content = entry["request"]["messages"][0]["content"]
        turns = [json.loads(s) for s in content.splitlines() if s.startswith('{"id": ')]
        by_text = defaultdict(list)
        if len(turns) != len(entry["block"]["sources"]):
            raise ValueError("Unexpected dialogue serialization")
        for turn in turns:
            match = re.search(r"(?m)^(\d+)\. (.+)", turn["text"])
            if not match or int(match[1]) != turn["id"] - 1:
                raise ValueError("Expected consecutive fact IDs starting at 0")
            by_text[normalize(match[2])].append(turn["id"])
        for event in json.loads(response["text"])["events"]:
            counts["raw_events"] += 1
            matches = by_text[normalize(event.get("description") or "")]
            refs = event.get("source_ids")
            if len(matches) != 1 or not isinstance(refs, list) or len(refs) != 1:
                counts["unclassified"] += 1
            elif str(refs[0]) == str(matches[0]):
                counts["exact_turn_id"] += 1
            elif str(refs[0]) == str(matches[0] - 1):
                counts["fact_id_instead_of_turn_id"] += 1
            else:
                counts["other_mismatch"] += 1
    return dict(counts)


if __name__ == "__main__":
    folder = Path("out/htm_mab_01/factconsolidation_mh_32k/mab_a/memory-agent")
    print(json.dumps(audit(folder), indent=2))
