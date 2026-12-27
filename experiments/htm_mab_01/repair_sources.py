"""Repair only FactCon event provenance from frozen raw responses. No model API."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import tempfile
import json
from pathlib import Path
import re

import numpy as np

from .adapter import digest, m1, request
from .audit_fact_sources import normalize
from .diagnose import rows
from .paired import CONFIG, htm

SOURCES = ("factconsolidation_mh_262k",)
ROOT = Path("out/htm_mab_01")
REVISION = "source_repair_v1"


# Canonicalization is for comparison only. Preserve original model descriptions
# and numbered facts, including intentional counterfactuals.
def canonical(text):
    text = text.casefold().replace("univeristy", "university").replace("origianl", "original")
    text = text.replace("comunications", "communications")
    text = re.sub(r"\bceo\b", "chief executive officer", text)
    text = " ".join(re.findall(r"\w+", text))
    text = re.sub(r"^the name of the current head ", "the current head ", text)
    text = re.sub(r"^the university where (.+) was educated is ", r"\1 was educated at ", text)
    text = re.sub(r"^the type of music that (.+) plays is ", r"\1 plays ", text)
    text = re.sub(r"^the company that produced (.+) is (.+)$", r"\2 produced \1", text)
    text = re.sub(r"^(.+) (?:was|is) produced by (.+)$", r"\2 produced \1", text)
    text = re.sub(r"^(.+) was originally broadcast by (.+)$", r"the original broadcaster of \1 is \2", text)
    text = re.sub(r"^(.+) (?:is|was) the (author|chairperson|current head|original broadcaster|head coach|capital|official language|chief executive officer|director) of (.+)$", r"the \2 of \3 is \1", text)
    text = re.sub(r"^(.+?) (?:s )?headquarters (?:is|are) ", r"the headquarters of \1 is ", text)
    text = text.replace("works as a ", "works in the field of ")
    if text.startswith("the headquarters of "):
        text = text.replace(" is in ", " is located in ")
    text = text.replace("was written in the language of ", "was written in ")
    text = text.replace("are affiliated", "is affiliated").replace("speak the language", "speaks the language")
    text = re.sub(r"^(.+) was authored by (.+)$", r"the author of \1 is \2", text)
    text = re.sub(r"^(.+) originally broadcasted (.+)$", r"the original broadcaster of \2 is \1", text)
    text = re.sub(r"\b(the |a |an )", "", text)
    text = re.sub(r"(located in|born in|created in|worked in|died in|founded in) (city|continent|country) of ", r"\1 ", text)
    text = text.replace("associated with sport of ", "associated with ").replace("affiliated with religion of ", "affiliated with ")
    text = text.replace("speaks language of ", "speaks ").replace("plays position of ", "plays ")
    text = re.sub(r"\bplay ", "plays ", text)
    if " plays " in text:
        text = text.removesuffix(" music")
    return text


def corrected_spelling(text):
    return normalize(text.casefold().replace("univeristy", "university").replace("origianl", "original"))


def align(facts, events, reviewed):
    """Find a unique supporting turn in the same block; never apply an ID offset."""
    indices = {}
    for method, transform in [("normalized", normalize), ("spelling", corrected_spelling),
                              ("template", canonical)]:
        table = defaultdict(list)
        for i, text in facts.items():
            table[transform(text)].append(i)
        indices[method] = (transform, table)
    for event in events:
        desc = event["description"]
        if len(event.get("source_ids", [])) != 1:
            raise ValueError("Expected single-source event")
        for method, (transform, table) in indices.items():
            matches = table.get(transform(desc), [])
            if matches:
                break
        if len(matches) == 1:
            yield matches[0], method
        else:
            # Only accept a reviewed pair if both texts and the source number agree.
            choices = [i for i, text in facts.items() if digest([i, text, desc]) in reviewed]
            if len(choices) != 1:
                raise ValueError(f"Unresolved event in turns {min(facts)}–{max(facts)}: {desc}")
            yield choices[0], "reviewed"


def read_block(folder, entry):
    block = entry["block"]
    payload = entry["request"]
    raw = json.loads((folder / "cache" / (entry["key"] + ".json")).read_text())
    if not (raw["key"] == entry["key"] == digest(payload) and raw["finish"] == "stop"):
        raise ValueError("Invalid M1 response cache")
    dialogue = payload["messages"][0]["content"].removeprefix(m1.PROMPT_MEMBLOCK_M1)
    messages, facts = {}, {}
    for turn, ref in zip(map(json.loads, dialogue.splitlines()), block["sources"], strict=True):
        i = turn["id"]
        match = re.fullmatch(r"(?:Here is a list of facts:\n)?(\d+)\. ([^\n]+)\s*", turn["text"])
        if not match or int(match[1]) != ref["source_id"] or i != ref["order"] or i in messages:
            raise ValueError(f"Fact serialization mismatch in {block['block_id']}")
        messages[i] = dict(role=turn["role"], text=turn["text"], dia_id=match[1], time="Unknown")
        facts[i] = match[2]
    return messages, facts, json.loads(raw["text"])


def repair_block(session, block, messages, facts, response, original, reviewed, counts):
    if m1.format_block(session, block, messages, response) != original:
        raise ValueError("Baseline cannot be reproduced")
    repaired = deepcopy(response)
    previous = iter(original["events"])
    history = []
    matches = align(facts, response["events"], reviewed)
    for n, (event, (i, method)) in enumerate(zip(repaired["events"], matches, strict=True)):
        # Replay original validation per event, including block-relative repairs.
        before = m1.format_block(session, block, messages, dict(response, events=[event]))["events"]
        old = next(previous) if before else None
        if old and (before[0]["description"], before[0]["source_ids"]) != (old["description"], old["source_ids"]):
            raise ValueError("Baseline event order mismatch")
        raw_ids = event["source_ids"]
        event["source_ids"] = [i]
        if event.get("time_source_id") is not None:
            expression = event.get("time_expression")
            event["time_source_id"] = i if expression and expression.casefold() in facts[i].casefold() else None
        action = "restored" if not old else "unchanged" if old["source_ids"] == [i] else "relinked"
        counts[method] += 1
        counts[action] += 1
        # Keep every surviving identifier stable; use a disjoint namespace for additions.
        eid = old["event_id"] if old else f"{session.user_id}_{block['block_id']}_restored_{n}"
        history.append(dict(block=block["block_id"], raw_index=n, event_id=eid, method=method,
                            action=action, raw=raw_ids, prior=old["source_ids"] if old else None,
                            turn=i, fact=int(messages[i]["dia_id"])))
    result = m1.format_block(session, block, messages, repaired)
    if next(previous, None) is not None or result["features"] != original["features"]:
        raise ValueError("Memory content changed")
    for event, row, raw in zip(result["events"], history, response["events"], strict=True):
        event["event_id"] = row["event_id"]
        if (event["source_ids"] != [row["turn"]] or event["source_dia_ids"] != [str(row["fact"])]
                or event["description"] != raw["description"].strip()):
            raise ValueError("Incorrect mapping after serialization")
    return result, history


def ordered(blocks):
    return [event for block in blocks for event in sorted(block["events"], key=lambda e: e["event_id"])]


def vector_key(texts):
    return "event-vectors-" + digest([CONFIG["dense"], texts]) + ".npy"


def index_vectors(folder, dest, old, new, model_dir):
    prior = ordered(old)
    current = ordered(new)
    original = folder / vector_key([e["description"] for e in prior])
    texts = [e["description"] for e in current]
    by_description, by_id = {}, {}
    if original.exists():
        matrix = np.load(original, allow_pickle=False)
        for event, vector in zip(prior, matrix, strict=True):
            by_description[event["description"]] = vector
            by_id[event["event_id"]] = vector
    missing = list(dict.fromkeys(t for t in texts if t not in by_description))
    if missing:
        if htm.DENSE_REVISION != CONFIG["dense"]:
            raise ValueError("Dense encoder revision changed")
        encoder = htm.DenseEncoder(model_dir / CONFIG["dense"], "cpu")
        by_description.update(zip(missing, encoder.encode(missing), strict=True))
    matrix = np.stack([by_id.get(e["event_id"], by_description[e["description"]]) for e in current])
    if matrix.shape != (len(texts), 384) or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid vector cache")
    np.save(dest / vector_key(texts), matrix, allow_pickle=False)
    return len(missing)


def repair(source, reviewed):
    folder = ROOT / source / "mab_a/memory-agent"
    old = list(rows(folder / "final_boxes_content.jsonl"))
    session = m1.Session(source, "history", "Unknown", "Unknown", [])
    counts = Counter()
    new, ledger, entries = [], [], []
    for entry, original in zip(rows(folder / "build_inputs.jsonl"), old, strict=True):
        block = entry["block"]
        messages, facts, response = read_block(folder, entry)
        session.messages.extend(messages.values())
        if request(session, block) != entry["request"]:
            raise ValueError("Input does not reserialize")
        fixed, edits = repair_block(session, block, messages, facts, response, original, reviewed, counts)
        new.append(fixed)
        ledger.extend(edits)
        entries.append(block)
    if len({e["event_id"] for e in ordered(new)}) != len(ledger):
        raise ValueError("Duplicate event IDs")
    print(source, counts, flush=True)
    return folder, session, entries, old, new, ledger, counts


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_repaired(source):
    """Load the same repaired history and vector_dir for Paired(graph=False/True)."""
    dest = ROOT / source / REVISION
    manifest = json.loads((dest / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if checksum(dest / name) != sha:
            raise ValueError(f"Corrupt repair file {name}")
    folder = ROOT / source / "mab_a/memory-agent"
    if checksum(folder / "build_inputs.jsonl") != manifest["input_sha256"]:
        raise ValueError("Changed baseline inputs")
    session = m1.Session(source, "history", "Unknown", "Unknown", [])
    history = []
    for entry, memory in zip(rows(folder / "build_inputs.jsonl"),
                             rows(dest / "final_boxes_content.jsonl"), strict=True):
        block = entry["block"]
        messages, _, _ = read_block(folder, entry)
        session.messages.extend(messages.values())
        if memory["block_id"] != block["block_id"] or memory["coverage"] != block["coverage"]:
            raise ValueError("Mismatched block")
        history.append((block, memory, "".join(m["text"] for m in messages.values()), block["sources"], session))
    return history, dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    reviewed = {r["fingerprint"] for r in json.loads(Path(__file__).with_name("reviewed_sources.json").read_text())}
    summaries = {}
    for source in SOURCES:
        folder, session, entries, old, new, ledger, counts = repair(source, reviewed)
        dest = ROOT / source / REVISION
        # Stage all files before publishing; never overwrite a previous repair.
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            temp = Path(tmp)
            for name, records in [("final_boxes_content", new), ("source_changes", ledger)]:
                with (temp / f"{name}.jsonl").open("w") as f:
                    f.writelines(m1.json_line(r) for r in records)
            encoded = index_vectors(folder, temp, old, new, args.model_dir)
            manifest = dict(source=source, revision=REVISION, blocks=len(new), turns=len(session.messages),
                            prior_events=len(ordered(old)), events=len(ledger), counts=dict(counts),
                            unique_turns_referenced=len({r["turn"] for r in ledger}),
                            local_encodings=encoded, api_calls=0,
                            input_sha256=checksum(folder / "build_inputs.jsonl"),
                            original_sha256=checksum(folder / "final_boxes_content.jsonl"),
                            files={f.name: checksum(f) for f in sorted(temp.iterdir())})
            (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            temp.rename(dest)
            summaries[source] = manifest
        history, _ = read_repaired(source)
        if [b[1] for b in history] != new:
            raise ValueError("Round trip failed")
        print(source, "saved", dest, "encoded", encoded, flush=True)
    Path(__file__).with_name("source_repair_report.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
