"""Compare archived M1 order with local cross-encoder reranking on fixed LoCoMo candidates."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from numpy import percentile

from experiments import evaluate_m0_m1 as replay
from experiments.expand_m1_validation import HOLDOUT

INPUT = replay.ROUND / "expanded_validation"
ARCHIVE = INPUT / "qa/paired_questions.jsonl"
OUTPUT = replay.ROUND / "locomo_m1_rerank"
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
BUDGET = 4000
WINDOW_TOKENS = 256
PAIR_TOKENS = 320
OVERLAP_TOKENS = 48


def passage_window_lines(text, tokenizer):
    """Keep speaker turns together and carry the previous turn into the next window."""
    header, *turns = text.splitlines()
    current = []
    windows = []
    for index, turn in enumerate(turns):
        combined = "\n".join([header, *(turns[i] for i in current), turn])
        if current and len(tokenizer.encode(combined, add_special_tokens=False, verbose=False)) > WINDOW_TOKENS:
            windows.append(current)
            overlap = "\n".join([header, turns[current[-1]], turn])
            current = [current[-1]] if len(tokenizer.encode(overlap, add_special_tokens=False, verbose=False)) <= WINDOW_TOKENS else []
        current.append(index)
    windows.append(current)
    return [("\n".join([header, *(turns[i] for i in lines)]), lines) for lines in windows]


def passage_windows(text, tokenizer):
    return [window for window, _ in passage_window_lines(text, tokenizer)]


class LocalReranker:
    def __init__(self, model_dir, device, batch_size):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        source = str(model_dir.resolve()) if model_dir else MODEL
        options = {"local_files_only": True} if model_dir else {"revision": REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, use_safetensors=True, **options,
        ).to(self.device).eval()
        self.metadata = {
            "model": source, "revision": None if model_dir else REVISION, "device": self.device,
            "batch_size": batch_size, "window_tokens": WINDOW_TOKENS, "pair_tokens": PAIR_TOKENS,
            "overflow_overlap_tokens": OVERLAP_TOKENS, "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        }

    def score(self, question, candidates, windows, *, spans=None):
        if not candidates:
            return {}
        passages = [passage for index in candidates for passage in windows[index]]
        owners = [(index, number) for index in candidates for number, _ in enumerate(windows[index])]
        encoded = self.tokenizer(
            [question] * len(passages), passages, truncation="only_second",
            max_length=PAIR_TOKENS, stride=OVERLAP_TOKENS,
            return_overflowing_tokens=True, return_offsets_mapping=spans is not None,
            padding=True, return_tensors="pt",
        )
        mapping = encoded.pop("overflow_to_sample_mapping").tolist()
        offsets = encoded.pop("offset_mapping").tolist() if spans is not None else None
        scores = {}
        with self.torch.inference_mode():
            for first in range(0, len(mapping), self.batch_size):
                end = first + self.batch_size
                batch = {key: value[first:end].to(self.device) for key, value in encoded.items()}
                logits = self.model(**batch).logits.squeeze(dim=-1).tolist()
                for offset, score in enumerate(logits, first):
                    owner, window = owners[mapping[offset]]
                    if owner in scores and score <= scores[owner]:
                        continue
                    scores[owner] = score
                    if spans is not None:
                        ranges = [pair for pair, source in zip(offsets[offset], encoded.sequence_ids(offset))
                                  if source == 1 and pair[0] < pair[1]]
                        spans[owner] = (window, ranges[0][0], ranges[-1][1]) if ranges else (window, 0, 0)
        return scores


def load_inputs():
    settings = replay.read_json(INPUT / "qa/summary.json")["config"]
    if settings["memory_budget"] != BUDGET or settings["reader_k"] != replay.READER_K:
        raise ValueError("The archived reader budget differs from the experiment")
    cohort = replay.read_json(INPUT / "cohort.json")
    questions = {qa["id"]: qa for qa in replay.question_cases(cohort, "locomo")}
    rows = [row for row in replay.read_rows(ARCHIVE) if row["dataset"] == "locomo"]
    if len(rows) != len(questions) or {row["id"] for row in rows} != questions.keys():
        raise ValueError("The archive and LoCoMo cohort must contain the same distinct questions")
    blocks = replay.shared_blocks(cohort, INPUT / "m1", "locomo", {row["user"] for row in rows})
    return rows, questions, blocks


def load_rebuilt_inputs(cohort_path, m1_root, *, lexical=False):
    cohort = replay.read_json(cohort_path)
    questions = {qa["id"]: qa for qa in replay.question_cases(cohort, "locomo")}
    blocks = replay.shared_blocks(cohort, m1_root, "locomo", {qa["user"] for qa in questions.values()})
    if not lexical:
        return list(questions.values()), questions, blocks
    per_user = {}
    for user, history in blocks.items():
        index = replay.TemporalIndex()
        index.build_from_blocks([item[1] for item in history])
        matrix = replay.VECTORIZER.transform([replay.vector_text(item[2], item[1]) for item in history])
        per_user[user] = (index, matrix)
    rows = []
    for question in questions.values():
        user = question["user"]
        index, matrix = per_user[user]
        # The M1 arm is identical to the historical lexical candidate calculation.
        rows.append(replay.evaluate_question("locomo", question, blocks[user],
                                             (index, index), (matrix, matrix), BUDGET))
    return rows, questions, blocks


def pack(ordered, blocks, targets):
    start = perf_counter()
    selected, context, tokens = replay.pack_context(ordered, blocks, BUDGET)
    elapsed = (perf_counter() - start) * 1000
    complete, recall = replay.coverage("locomo", targets, selected, blocks)
    return {
        "context_ids": [blocks[index][0]["block_id"] for index in selected],
        "context": context, "memory_tokens": tokens, "memory_count": len(selected),
        "complete": complete, "recall": recall, "pack_ms": elapsed,
    }


def evaluate(rows, questions, by_user, reranker=None):
    id_maps = {user: {block[0]["block_id"]: index for index, block in enumerate(blocks)}
               for user, blocks in by_user.items()}
    windows_by_user = {}
    if reranker:
        windows_by_user = {
            user: [passage_windows(block[2], reranker.tokenizer) for block in blocks]
            for user, blocks in by_user.items()
        }
        first = rows[0]
        user = first["user"]
        candidates = [id_maps[user][bid] for bid in first["m1"]["candidate_ids"]]
        reranker.score(first["question"], candidates, windows_by_user[user])

    for number, row in enumerate(rows, 1):
        user = row["user"]
        blocks = by_user[user]
        ids = id_maps[user]
        archived = row["m1"]
        candidates = [ids[bid] for bid in archived["candidate_ids"]]
        targets = questions[row["id"]]["targets"]
        baseline = pack(candidates, blocks, targets)
        if (baseline["context_ids"] != archived["context_ids"] or
                baseline["context"] != archived["context"] or
                baseline["memory_tokens"] != archived["memory_tokens"] or
                baseline["complete"] != archived["context_complete"] or
                baseline["recall"] != archived["context_recall"]):
            raise ValueError(f"Arm A did not reproduce the archived context for {row['id']}")
        baseline["selection_ms"] = baseline["pack_ms"]
        complete, recall = replay.coverage("locomo", targets, candidates, blocks)
        result = {
            "id": row["id"], "user": user, "kind": row["kind"], "question": row["question"],
            "split": "holdout" if int(user) in HOLDOUT else "development",
            "gold_answer": row["answer"], "gold_sources": targets,
            "candidate_ids": archived["candidate_ids"], "candidate_complete": complete,
            "candidate_recall": recall, "a": baseline,
        }
        if reranker:
            start = perf_counter()
            scores = reranker.score(row["question"], candidates, windows_by_user[user])
            # Python's stable sort preserves archived ordering for equal scores.
            ranked = sorted(candidates, key=scores.__getitem__, reverse=True)
            rank_ms = (perf_counter() - start) * 1000
            reranked = pack(ranked, blocks, targets)
            reranked.update(
                ranked_ids=[blocks[index][0]["block_id"] for index in ranked],
                scores=[scores[index] for index in ranked], rerank_ms=rank_ms,
                selection_ms=rank_ms + reranked["pack_ms"],
            )
            result["b"] = reranked
            result["context_changed"] = baseline["context"] != reranked["context"]
        if number % 100 == 0 or number == len(rows):
            print(f"Evaluated {number}/{len(rows)} LoCoMo questions", flush=True)
        yield result


def metrics(rows, arm):
    data = [row[arm] for row in rows]
    labeled = [row for row in data if row["complete"] is not None]
    return {
        "complete_count": sum(row["complete"] for row in labeled),
        "complete_pct": 100 * mean(row["complete"] for row in labeled) if labeled else None,
        "recall_pct": 100 * mean(row["recall"] for row in labeled) if labeled else None,
        "memory_tokens_mean": mean(row["memory_tokens"] for row in data),
        "selection_p50_ms": float(percentile([row["selection_ms"] for row in data], 50)),
        "selection_p95_ms": float(percentile([row["selection_ms"] for row in data], 95)),
        "rerank_p95_ms": float(percentile([row["rerank_ms"] for row in data], 95)) if arm == "b" else None,
    }


def summarize(rows, has_b):
    groups = defaultdict(list)
    for row in rows:
        for split in ("all", row["split"]):
            for kind in ("all", row["kind"]):
                groups[split, kind].append(row)
    summary = []
    for (split, kind), group in groups.items():
        labeled = [row for row in group if row["candidate_complete"] is not None]
        stats = {"split": split, "kind": kind, "questions": len(group), "labeled": len(labeled),
                 "candidate_complete": sum(row["candidate_complete"] for row in labeled)}
        for arm in ("a", "b") if has_b else ("a",):
            stats.update({f"{arm}_{key}": value for key, value in metrics(group, arm).items()})
        if has_b:
            gained = sum(not row["a"]["complete"] and row["b"]["complete"] for row in labeled)
            lost = sum(row["a"]["complete"] and not row["b"]["complete"] for row in labeled)
            stats.update(complete_gained=gained, complete_lost=lost,
                         complete_delta_pp=100 * (gained - lost) / len(labeled) if labeled else None,
                         contexts_changed=sum(row["context_changed"] for row in group))
        summary.append(stats)
    return sorted(summary, key=lambda row: (row["split"], row["kind"] != "all", row["kind"]))


def publish(output, rows, reranker):
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, reranker is not None)
    replay.write_atomic(output / "per_question.jsonl", map(replay.json_line, rows))
    replay.write_atomic(output / "changed_contexts.jsonl",
                        (replay.json_line(row) for row in rows if row.get("context_changed")))
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    config = {
        "source": str(ARCHIVE), "candidate_k": replay.CANDIDATE_K, "reader_k": replay.READER_K,
        "memory_budget": BUDGET, "holdout_users": list(HOLDOUT),
        "arms": ["a", "b"] if reranker else ["a"],
        "reranker": reranker.metadata if reranker else None,
        "timing_scope": "selection from saved candidates, with passage windows prepared before timing",
        "results": summary,
    }
    replay.write_atomic(output / "summary.json", [json.dumps(config, ensure_ascii=False, indent=2) + "\n"])
    print(f"Comparison: {output / 'comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Use an existing local MiniLM model directory")
    parser.add_argument("--device", help="Torch device, defaults to CUDA when available")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--baseline-only", action="store_true", help="Verify arm A without loading the reranker")
    parser.add_argument("--cohort", type=Path, help="LoCoMo cohort JSON for a fresh replay")
    parser.add_argument("--m1-root", type=Path, help="Parent of locomo_m1/final_boxes_content.jsonl")
    args = parser.parse_args()
    if bool(args.cohort) != bool(args.m1_root):
        parser.error("--cohort and --m1-root must be supplied together")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    reranker = None
    if not args.baseline_only:
        try:
            reranker = LocalReranker(args.model_dir, args.device, args.batch_size)
        except OSError as error:
            parser.exit(1, f"Could not load the MiniLM checkpoint: {error}\n")
    output = args.output_dir or (OUTPUT.with_name(f"{OUTPUT.name}_a") if args.baseline_only else OUTPUT)
    rows, questions, by_user = (load_rebuilt_inputs(args.cohort, args.m1_root, lexical=True)
                                if args.cohort else load_inputs())
    publish(output, list(evaluate(rows, questions, by_user, reranker)), reranker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
