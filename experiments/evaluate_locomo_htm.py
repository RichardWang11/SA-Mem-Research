"""Offline LoCoMo comparison of historical lexical, BM25, dense and HTM retrieval."""

import argparse
import csv
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from experiments import evaluate_locomo_rerank as offline
from experiments import judge_locomo_rerank_gpt41 as historical_judge
from experiments.halumem_topic_fixed10.runtime import read_jsonl, write_json

replay = offline.replay
OUTPUT = offline.OUTPUT.with_name("locomo_htm_lite")
ARMS = ("historical-c", "bm25-top20", "c", "d", "e")
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DENSE_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt")
TOKENIZER = "porter unicode61"


def lexical_terms(question):
    return list(dict.fromkeys(word for word in re.findall(r"[^\W_]+", question.lower())
                              if word not in ENGLISH_STOP_WORDS))


class BM25:
    def __init__(self, path, texts):
        self.connection = sqlite3.connect(path)
        with self.connection:
            self.connection.execute("DROP TABLE IF EXISTS memblocks")
            self.connection.execute(f"CREATE VIRTUAL TABLE memblocks USING fts5(body, tokenize='{TOKENIZER}')")
        self.add(enumerate(texts, 1))

    def add(self, rows):
        with self.connection:
            self.connection.executemany("INSERT INTO memblocks(rowid, body) VALUES (?, ?)", rows)

    def rank(self, question, pool):
        terms = lexical_terms(question)
        if not terms:
            return []
        expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        rows = self.connection.execute(
            "SELECT rowid FROM memblocks WHERE memblocks MATCH ? ORDER BY bm25(memblocks) ASC, rowid ASC",
            (expression,),
        )
        return [rowid - 1 for (rowid,) in rows if rowid - 1 in pool]


class DenseEncoder:
    def __init__(self, path, device, download=False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        if path is not None and not path.is_dir():
            raise SystemExit(f"Dense model directory does not exist: {path}. "
                             "Omit --dense-model-dir and use --download-dense-model to populate the cache.")
        model = str(path.resolve()) if path else DENSE_MODEL
        options = {"local_files_only": True}
        if path is None:
            options["revision"] = DENSE_REVISION
        if download:
            from huggingface_hub import snapshot_download

            try:
                snapshot_download(DENSE_MODEL, revision=DENSE_REVISION,
                                  allow_patterns=DENSE_FILES, token=False)
            except (OSError, RuntimeError, ValueError) as error:
                raise SystemExit(f"Could not download {DENSE_MODEL}: {error}") from error
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model, **options)
            self.model = AutoModel.from_pretrained(model, use_safetensors=True, **options).to(device).eval()
        except (OSError, ValueError) as error:
            raise SystemExit(f"Missing local encoder {model}. Supply a complete all-MiniLM-L6-v2 snapshot "
                             "with --dense-model-dir or use --download-dense-model.") from error
        self.version = model if path else DENSE_REVISION

    def encode(self, texts):
        vectors = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 32):
                batch = self.tokenizer(texts[start:start + 32], padding=True, truncation=True,
                                       max_length=256, return_tensors="pt").to(self.device)
                tokens = self.model(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)
                vectors.append(self.torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(vectors) if vectors else np.empty((0, self.model.config.hidden_size), np.float32)


class Events:
    def __init__(self, blocks, encoder, graph):
        names = set()
        for block in blocks:
            for line in block[2].splitlines()[1:]:
                _, _, utterance = line.partition(" ")
                name, separator, _ = utterance.partition(": ")
                if separator:
                    names.add(name.strip())
        alternatives = "|".join(re.escape(name) for name in sorted(filter(None, names), key=lambda n: (-len(n), n)))
        subject = re.compile(rf"^(?:{alternatives})(?=\W|$)", re.I) if alternatives else None
        self.events = []
        self.by_block = [[] for _ in blocks]
        for block_index, block in enumerate(blocks):
            for event in sorted(block[1]["events"], key=lambda item: item["event_id"]):
                description = (event.get("description") or "").strip()
                if description:
                    match = subject.match(description) if subject else None
                    self.by_block[block_index].append(len(self.events))
                    self.events.append((event["event_id"], block_index, block[4].session_id,
                                        match.group().casefold() if match else None, description))
        started = perf_counter()
        self.vectors = encoder.encode([event[4] for event in self.events])
        self.encode_seconds = perf_counter() - started
        started = perf_counter()
        if graph:
            self.edges = self.group_edges([e[3] for e in self.events], [e[2] for e in self.events])
        else:
            self.edges = [[] for _ in self.events]
        self.graph_seconds = perf_counter() - started

    def group_edges(self, subjects, partitions):
        """Link same-subject events across partitions, preserving LoCoMo ranking."""
        if len(subjects) != len(self.events) or len(partitions) != len(self.events):
            raise ValueError("Expected one subject and partition per event")
        edges = [[] for _ in self.events]
        by_subject = {}
        for i, subject in enumerate(subjects):
            if subject:
                by_subject.setdefault(subject, []).append(i)
        for members in by_subject.values():
            if len(members) < 2:
                continue
            similarities = self.vectors[members] @ self.vectors[members].T
            for row, source in enumerate(members):
                ranked = sorted(((-float(similarities[row, column]), target)
                                 for column, target in enumerate(members)
                                 if partitions[source] != partitions[target]
                                 and similarities[row, column] > 0),
                                key=lambda pair: (pair[0], self.events[pair[1]][0]))
                edges[source] = [(target, -negative) for negative, target in ranked[:5]]
        return edges

    def dense_blocks(self, scores, pool, prefix):
        best = {i: max(scores[j] for j in self.by_block[i]) for i in pool - set(prefix)
                if self.by_block[i]}
        return sorted(best, key=lambda i: (-best[i], i))

    def expand(self, scores, seeds, pool, prefix):
        paths = {}
        for block in seeds:
            if not self.by_block[block]:
                continue
            seed = min(self.by_block[block], key=lambda i: (-scores[i], self.events[i][0]))
            for target, weight in self.edges[seed]:
                destination = self.events[target][1]
                if destination not in pool or destination in prefix:
                    continue
                propagation = max(0.0, scores[seed]) * weight
                score = float(0.5 * (max(0.0, scores[target]) + propagation))
                path = {"score": score, "seed_event": self.events[seed][0], "seed_block": block,
                        "target_event": self.events[target][0], "target_block": destination}
                if destination not in paths or score > paths[destination]["score"]:
                    paths[destination] = path
        ordered = sorted(paths, key=lambda i: (-paths[i]["score"], i))
        return ordered, [paths[i] for i in ordered]


def fuse(dense, graph):
    scores = {}
    for route in (dense, graph):
        for rank, block in enumerate(route, 1):
            scores[block] = scores.get(block, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def unique_prefix(limit, *routes):
    return list(dict.fromkeys(block for route in routes for block in route))[:limit]


class Dialogue:
    def __init__(self, blocks, reranker, arm, directory, encoder, *, incremental_lexical=False):
        self.blocks = sorted(blocks, key=lambda block: block[0]["block_id"])
        self.ids = [b[0]["block_id"] for b in self.blocks]
        self.windows = [offline.passage_windows(b[2], reranker.tokenizer) for b in self.blocks]
        self.index = replay.TemporalIndex()
        self.index.build_from_blocks([b[1] for b in self.blocks])
        self.reference = max(datetime.fromisoformat(b[4].end).replace(tzinfo=None)
                             for b in self.blocks if b[4].end != "Unknown")
        self.texts = [replay.vector_text(b[2], b[1]) for b in self.blocks]
        started = perf_counter()
        if arm == "historical-c":
            self.matrix = replay.VECTORIZER.transform(self.texts)
        else:
            self.bm25 = BM25(directory, () if incremental_lexical else self.texts)
        self.lexical_build_seconds = perf_counter() - started
        self.events = Events(self.blocks, encoder, arm == "e") if encoder else None
        if self.events:
            np.save(directory.with_suffix(".npy"), self.events.vectors)
            if arm == "e":
                write_json(directory.with_suffix(".edges.json"), {
                    "events": [{"id": event[0], "block_id": self.ids[event[1]], "session": event[2],
                                "subject": event[3]} for event in self.events.events],
                    "adjacency": self.events.edges,
                })

    def retrieve(self, question, arm, reranker, encoder, *, eligible=None, reference=None):
        started = perf_counter()
        directive = replay.FastParser.try_parse(question, reference or self.reference)
        if eligible is None:
            eligible = set(range(len(self.blocks)))
        pool, _, _ = replay.candidate_pool(eligible, self.index, directive)
        limit = min(20 if arm == "bm25-top20" else 40, len(pool))
        if arm == "historical-c":
            lexical_scores = (self.matrix @ replay.VECTORIZER.transform([question]).T).toarray().ravel()
            lexical = sorted(pool, key=lambda i: (-lexical_scores[i], i))
        else:
            lexical = self.bm25.rank(question, pool)
        prefix, paths, dense, graph = lexical[:20], [], [], []
        scores = {}
        fallback = sorted(pool)
        if self.events:
            event_scores = self.events.vectors @ encoder.encode([question])[0]
            dense = self.events.dense_blocks(event_scores, pool, prefix)
            if arm == "e" and prefix:
                scores = reranker.score(question, prefix, self.windows)
                seeds = sorted(prefix, key=scores.__getitem__, reverse=True)[:3]
                graph, paths = self.events.expand(event_scores, seeds, pool, prefix)
            additions = fuse(dense, graph) if graph else dense
            candidates = unique_prefix(limit, prefix, additions, lexical, fallback)
        else:
            candidates = unique_prefix(limit, lexical, fallback)
        scores.update(reranker.score(question, [i for i in candidates if i not in scores], self.windows))
        ordered = sorted(candidates, key=scores.__getitem__, reverse=True)
        selected, context, tokens = replay.pack_context(ordered, self.blocks, offline.BUDGET)
        elapsed = (perf_counter() - started) * 1000
        return pool, prefix, candidates, selected, context, tokens, elapsed, dense, graph, paths, scores, lexical


def cross_session(row):
    return len({source.split(":", 1)[0] for source in row["gold_sources"]}) >= 2


def summarize(arm, rows):
    groups = {"all": rows, "cross-session": [row for row in rows if row["cross_session"]],
              "cross-session-holdout": [row for row in rows if row["cross_session"] and row["split"] == "holdout"],
              "multi-hop": [row for row in rows if row["kind"] == "multi-hop"],
              "cross-session-development": [row for row in rows if row["cross_session"] and row["split"] == "development"]}
    output = []
    for group, items in groups.items():
        labeled = [r for r in items if r["candidate_complete"] is not None]
        if not items or not labeled:
            continue
        record = {"arm": arm, "group": group, "questions": len(items), "labeled": len(labeled)}
        for stage in ("candidate", "final"):
            count = sum(r[f"{stage}_complete"] for r in labeled)
            record.update({f"{stage}_complete": count, f"{stage}_complete_pct": 100 * count / len(labeled),
                           f"{stage}_recall_pct": 100 * mean(r[f"{stage}_recall"] for r in labeled)})
        record.update(memory_tokens_mean=mean(r["memory_tokens"] for r in items),
                      retrieval_p50_ms=float(np.percentile([r["retrieval_ms"] for r in items], 50)),
                      retrieval_p95_ms=float(np.percentile([r["retrieval_ms"] for r in items], 95)))
        output.append(record)
    return output


def publish(output):
    aggregate, runs = [], {}
    for arm in ARMS:
        directory = output / arm
        if not (directory / "summary.json").exists():
            continue
        rows = read_jsonl(directory / "per_question.jsonl")
        if len(rows) == 1540:
            runs[arm] = {r["id"]: r for r in rows}
        aggregate.extend(summarize(arm, rows))
    if aggregate:
        with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
            writer.writeheader()
            writer.writerows(aggregate)
    if not {"bm25-top20", "c", "d", "e"} <= runs.keys():
        return
    c, d, e = (runs[arm] for arm in ("c", "d", "e"))
    wrong = {r["job_id"] for r in read_jsonl(historical_judge.OUTPUT / "per_answer.jsonl")
             if r["label"] == "WRONG"}
    comparisons = {}
    for left, right in (("bm25-top20", "c"), ("c", "d"), ("d", "e")):
        changes = []
        for qid, old in runs[left].items():
            new = runs[right][qid]
            if old["final_complete"] != new["final_complete"]:
                changes.append({"question_id": qid, "cross_session": new["cross_session"],
                                "split": new["split"], "gained": new["final_complete"],
                                "old_ids": old["context_ids"], "new_ids": new["context_ids"]})
        comparisons[f"{right}-{left}"] = changes
    by_arm = {r["arm"]: r for r in aggregate if r["group"] == "all"}
    cross_holdout = [qid for qid, row in e.items() if row["cross_session"] and row["split"] == "holdout"]
    gain = sum(int(e[q]["final_complete"]) - int(d[q]["final_complete"]) for q in cross_holdout)
    latency_delta = by_arm["e"]["retrieval_p95_ms"] - by_arm["d"]["retrieval_p95_ms"]
    coverage_delta = by_arm["e"]["final_complete_pct"] - by_arm["d"]["final_complete_pct"]
    promote = gain >= 4 and coverage_delta >= -0.5 and latency_delta <= 50
    selected = "e" if promote else min(
        ("bm25-top20", "c", "d"),
        key=lambda arm: (-by_arm[arm]["final_complete"], by_arm[arm]["retrieval_p95_ms"]),
    )
    historical = runs.get("historical-c", {})
    hard = [qid for qid in wrong if qid in historical and historical[qid]["cross_session"]
            and historical[qid]["historical_prefix_recall"] < 1
            and not historical[qid]["candidate_complete"] and historical[qid]["pool_complete"]]
    write_json(output / "summary.json", {
        "completed_arms": list(runs), "selected": selected, "qa_arms": list(dict.fromkeys(
            ("c", "d", "e") if promote else ("c", selected))),
        "e_minus_d_holdout_cross_session_net": gain, "e_minus_d_all_coverage_pp": coverage_delta,
        "e_minus_d_p95_ms": latency_delta, "historical_hard_cases": {
            "count": len(hard), "candidate_complete": {arm: sum(runs[arm][q]["candidate_complete"]
                                                                  for q in hard) for arm in ("c", "d", "e")}},
        "bm25_prefix_zero_cross_session": sum(r["prefix_recall"] == 0 and r["cross_session"] for r in e.values()),
        "paired_final_changes": comparisons,
    })


def evaluate(args):
    if args.cohort:
        archive, questions, blocks = offline.load_rebuilt_inputs(args.cohort, args.m1_root)
        archived_b = {q["id"]: {
            **q, "split": "holdout" if int(q["user"]) in offline.HOLDOUT else "development",
            "gold_answer": q["answer"], "gold_sources": q["targets"], "candidate_recall": None,
        } for q in archive}
    else:
        archive, questions, blocks = offline.load_inputs()
        archived_b = {r["id"]: r for r in replay.read_rows(offline.OUTPUT / "per_question.jsonl")}
    if args.limit:
        archive = archive[:args.limit]
    encoder = (DenseEncoder(args.dense_model_dir, args.device, args.download_dense_model)
               if args.arm in {"d", "e"} else None)
    reranker = offline.LocalReranker(args.reranker_model_dir, args.device, args.batch_size)
    directory = args.output_dir / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    index_dir = directory / "index"
    index_dir.mkdir(exist_ok=True)
    settings = {"arm": args.arm, "reranker": reranker.metadata, "dense_encoder": encoder.version if encoder else None,
                "sqlite": sqlite3.sqlite_version, "tokenizer": TOKENIZER, "lexical_schema": "one body column",
                "memory_budget": offline.BUDGET, "reader_k": replay.READER_K, "limit": args.limit}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise SystemExit("Output directory contains a run with different settings")
    write_json(manifest, settings)
    indexes = {user: Dialogue(group, reranker, args.arm, index_dir / f"{user}.sqlite", encoder)
               for user, group in blocks.items()}
    first = archive[0]
    indexes[first["user"]].retrieve(first["question"], args.arm, reranker, encoder)
    path = directory / "per_question.jsonl"
    rows = read_jsonl(path)
    completed = {r["id"] for r in rows}
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        for archived in archive:
            qid = archived["id"]
            if qid in completed:
                continue
            old = archived_b[qid]
            dialogue = indexes[archived["user"]]
            targets = questions[qid]["targets"]
            pool, prefix, candidates, selected, context, tokens, elapsed, dense, graph, paths, scores, lexical = (
                dialogue.retrieve(archived["question"], args.arm, reranker, encoder))
            ids = dialogue.ids
            if args.arm == "historical-c":
                if [ids[i] for i in prefix] != old["candidate_ids"]:
                    raise ValueError(f"Historical Top-20 differs on {qid}")
                ordered = sorted(prefix, key=scores.__getitem__, reverse=True)
                old_context = replay.pack_context(ordered, dialogue.blocks, offline.BUDGET)[1]
                if old_context != old["b"]["context"]:
                    raise ValueError(f"Historical B context differs on {qid}")
            cover = lambda selected: replay.coverage("locomo", targets, selected, dialogue.blocks)
            candidate_complete, candidate_recall = cover(candidates)
            final_complete, final_recall = cover(selected)
            for path_item in paths:
                for field in ("seed_block", "target_block"):
                    path_item[field] = ids[path_item[field]]
            row = {key: old[key] for key in ("id", "user", "kind", "split", "question", "gold_answer", "gold_sources")}
            row.update(cross_session=cross_session(old), pool_complete=cover(pool)[0], prefix_recall=cover(prefix)[1],
                       historical_prefix_recall=old["candidate_recall"], candidate_complete=candidate_complete,
                       candidate_recall=candidate_recall, final_complete=final_complete, final_recall=final_recall,
                       prefix_ids=[ids[i] for i in prefix], candidate_ids=[ids[i] for i in candidates],
                       context_ids=[ids[i] for i in selected], dense_ids=[ids[i] for i in dense[:40]],
                       graph_ids=[ids[i] for i in graph], graph_paths=paths,
                       unmatched_padding=sum(i not in set(lexical) | set(dense) | set(graph) for i in candidates),
                       context=context, memory_tokens=tokens, retrieval_ms=elapsed)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(archive):
                print(f"{args.arm}: {len(rows)}/{len(archive)}", flush=True)
    if args.arm == "historical-c" and not args.limit:
        if sum(r["candidate_complete"] for r in rows if r["cross_session"]) != 232:
            raise ValueError("Historical Top-40 did not reproduce 232 complete cross-session candidates")
    write_json(directory / "build_stats.json", {
        "api_requests": 0, "lexical_build_seconds": sum(d.lexical_build_seconds for d in indexes.values()),
        "encode_seconds": sum(d.events.encode_seconds for d in indexes.values() if d.events),
        "graph_seconds": sum(d.events.graph_seconds for d in indexes.values() if d.events),
        "edges": sum(len(edges) for d in indexes.values() if d.events for edges in d.events.edges),
        "index_bytes": sum(p.stat().st_size for p in index_dir.iterdir() if p.is_file()),
    })
    write_json(directory / "summary.json", {"groups": summarize(args.arm, rows), "questions": len(rows)})
    publish(args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, "all"), required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    dense_source = parser.add_mutually_exclusive_group()
    dense_source.add_argument("--dense-model-dir", type=Path)
    dense_source.add_argument("--download-dense-model", action="store_true",
                              help="Cache the official encoder before running D or E")
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--m1-root", type=Path)
    args = parser.parse_args()
    if bool(args.cohort) != bool(args.m1_root):
        parser.error("--cohort and --m1-root must be supplied together")
    if args.cohort and args.arm == "historical-c":
        parser.error("historical-c requires the archived comparison inputs")
    if args.arm == "all":
        for arm in (ARMS[1:] if args.cohort else ARMS):
            args.arm = arm
            evaluate(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
