"""End-to-end LoCoMo D Soft-Constraint (S3-30+10) QA evaluation (1,540 Qs).

Fixed 859 MemBlocks, current FastParser active trigger set, fixed
40-block MiniLM rerank budget, and fixed gpt-4o-mini-2024-07-18 Reader +
Strict/Mem0 Judges. Reuses exact verified responses whenever prompt payloads
are identical to D-Rule or D-No-Time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import sleep

from experiments import evaluate_locomo_htm as htm, evaluate_locomo_htm_qa as qa
from experiments.locomo_d_full import ENV, OUT as SOURCE, client, m1, read, save
from experiments.locomo_d_llm_only import is_active_constraint
from experiments.locomo_d_soft_offline import (
    OFF_ROOT,
    OUT as CACHE_ROOT,
    block_temporal_score,
    extract_block_intervals,
    load_inputs,
    matches_directive,
    parse_iso_date,
)

OUT = SOURCE.with_name("locomo_d_soft_s3")
MODEL = qa.old.MODEL
replay = htm.replay

CONFIG = {
    "channel": "S3-30+10",
    "rerank_budget": 40,
    "norm": "raw",
    "granularity": "event",
    "axis_mode": "uniform",
    "tau_days": 14.0,
    "lambda": 6.0,
    "trigger_set": "fastparser_active",
    "model": MODEL,
}


def checkpoint(path: Path, fn):
    if path.exists():
        return read(path)
    for n in range(6):
        try:
            result = fn()
            save(path, result)
            return result
        except Exception as e:
            if n == 5:
                raise
            print("retry", path.name, type(e).__name__, str(e)[:120], flush=True)
            sleep(2 ** min(n, 4))


def build_retrieval():
    OUT.mkdir(exist_ok=True, parents=True)
    rule_rows, off_rows, groups, refs = load_inputs()
    rule_map = {r["id"]: r for r in rule_rows}
    users_sorted = sorted(groups, key=int)
    blocks_by_user = {
        u: sorted(groups[u], key=lambda b: b[0]["block_id"]) for u in users_sorted
    }
    intervals_by_user = {
        u: [extract_block_intervals(b[1]) for b in blocks_by_user[u]]
        for u in users_sorted
    }
    cached = {
        r["id"]: r
        for r in (
            read(p) for p in sorted((CACHE_ROOT / "cache").glob("*.json"))
        )
    }
    active_ids = {q for q, r in cached.items() if r["is_active"]}
    results = []
    for row in rule_rows:
        qid = row["id"]
        off_r = off_rows[qid]
        directive = replay.FastParser.try_parse(row["question"], refs[row["user"]])
        active = is_active_constraint(directive)
        if active != (qid in active_ids) or (active and not matches_directive(cached[qid], row, directive)):
            raise ValueError(f"Stale temporal cache for {qid}. Run locomo_d_soft_offline cache first.")
        if qid not in active_ids:
            out_r = dict(off_r)
            out_r.update(
                mode="soft_s3",
                soft_applied=False,
                context_changed_vs_off=False,
                context_changed_vs_rule=out_r["context"] != row["context"],
            )
            results.append(out_r)
            continue

        rec = cached[qid]
        u = rec["user"]
        bs = blocks_by_user[u]
        ids = [b[0]["block_id"] for b in bs]
        ce_all = {int(k): v for k, v in rec["ce_scores"].items()}
        cands = htm.unique_prefix(
            CONFIG["rerank_budget"],
            rec["cand_off"][:30],
            rec["time_cand_near14"][:10],
            rec["cand_off"],
        )
        qs, qe = parse_iso_date(rec["start"]), parse_iso_date(rec["end"])
        combined = {}
        t_scores = {}
        for i in cands:
            ts, _ = block_temporal_score(
                intervals_by_user[u][i],
                rec["boundary"],
                qs,
                qe,
                rec["axis"],
                tau=CONFIG["tau_days"],
                granularity=CONFIG["granularity"],
                axis_mode=CONFIG["axis_mode"],
            )
            t_scores[i] = ts
            combined[i] = ce_all[i] + CONFIG["lambda"] * ts
        ordered = sorted(cands, key=lambda i: (-combined[i], -ce_all[i], i))
        selected, context, tokens = replay.pack_context(ordered, bs, htm.offline.BUDGET)
        targets = row["gold_sources"]
        cand_complete, cand_recall = replay.coverage("locomo", targets, cands, bs)
        final_complete, final_recall = replay.coverage("locomo", targets, selected, bs)

        out_r = dict(off_r)
        out_r.update(
            mode="soft_s3",
            soft_applied=True,
            candidate_ids=[ids[i] for i in cands],
            context_ids=[ids[i] for i in selected],
            candidate_complete=cand_complete,
            candidate_recall=cand_recall,
            final_complete=final_complete,
            final_recall=final_recall,
            context=context,
            memory_tokens=tokens,
            context_changed_vs_off=context != off_r["context"],
            context_changed_vs_rule=context != row["context"],
            temporal_matched_in_top5=sum(t_scores[i] > 0.01 for i in selected),
        )
        results.append(out_r)

    assert len(results) == 1540
    m1.write_atomic(OUT / "retrieval.jsonl", map(m1.json_line, results))
    save(OUT / "config.json", dict(CONFIG, active_count=len(active_ids)))
    labeled = [r for r in results if r["final_complete"] is not None]
    fc = sum(bool(r["final_complete"]) for r in labeled)
    chg_off = sum(r["context_changed_vs_off"] for r in results)
    chg_both = sum(
        r["context_changed_vs_off"] and r["context_changed_vs_rule"] for r in results
    )
    print(
        f"Built retrieval.jsonl: FC={fc}/{len(labeled)} ({100*fc/len(labeled):.2f}%), "
        f"Rec={100*mean(r['final_recall'] for r in labeled):.2f}%, "
        f"ctx_changed_vs_off={chg_off}, new_vs_both={chg_both}",
        flush=True,
    )


def score_qa():
    rows = list(m1.read_rows(OUT / "retrieval.jsonl"))
    rule_qa = {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")}
    rule_ret = {
        x["id"]: x for x in m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl")
    }
    off_qa = {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")}
    off_ret = {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")}
    template = qa.old.PROMPT.read_text(encoding="utf8")

    reused_counts = Counter()

    with client(ENV) as api:
        def evaluate(row):
            qid = row["id"]
            off_base = off_qa[qid]
            rule_base = rule_qa[qid]
            answer = dict(off_base)
            answer.update(
                mode="soft_s3",
                soft_applied=row["soft_applied"],
                context_changed_vs_off=row["context_changed_vs_off"],
                context_changed_vs_rule=row["context_changed_vs_rule"],
                context_ids=row["context_ids"],
                final_complete=row["final_complete"],
                final_recall=row["final_recall"],
            )

            # Reuse exact verified QA record if context is byte-identical
            if row["context"] == off_ret[qid]["context"]:
                assert row["context_ids"] == off_base["context_ids"]
                reused_counts["exact_off"] += 1
                return answer
            if row["context"] == rule_ret[qid]["context"]:
                assert row["context_ids"] == rule_base["context_ids"]
                answer.update(
                    answer=rule_base["answer"],
                    prompt_tokens=rule_base.get("prompt_tokens"),
                    strict=rule_base["strict"],
                    mem0=rule_base["mem0"],
                )
                reused_counts["exact_rule"] += 1
                return answer

            def request(phase, payload):
                key = hashlib.sha256(qa.request_key(payload).encode()).hexdigest()
                # Check prior ablation cache first (read-only)
                prior_path = OFF_ROOT / "requests" / phase / f"{key}.json"
                if prior_path.exists():
                    resp = read(prior_path)
                    if resp["request"] == payload and resp["model"] == MODEL:
                        return resp
                folder = OUT / "requests" / phase
                folder.mkdir(exist_ok=True, parents=True)

                def call():
                    res = api.chat.completions.create(**payload)
                    choice = res.choices[0]
                    text = choice.message.content
                    if (
                        res.model != MODEL
                        or choice.finish_reason != "stop"
                        or not text
                        or not text.strip()
                    ):
                        raise ValueError(f"{phase}: {res.model}, {choice.finish_reason}")
                    if phase == "strict":
                        replay.parse_verdict(text)
                    if phase == "mem0" and qa.parse_json(text)["label"] not in (
                        "CORRECT",
                        "WRONG",
                    ):
                        raise ValueError("Unexpected Mem0 verdict")
                    return dict(
                        request=payload,
                        content=text,
                        model=res.model,
                        tokens=res.usage.prompt_tokens if res.usage else None,
                    )

                resp = checkpoint(folder / f"{key}.json", call)
                assert resp["request"] == payload and resp["model"] == MODEL
                return resp

            reader = request(
                "reader",
                qa.request(
                    replay.PROMPT_QA_ANSWER.format(
                        question=row["question"], memories=row["context"]
                    ),
                    MODEL,
                ),
            )
            gen_text = reader["content"]
            answer.update(answer=gen_text, prompt_tokens=reader["tokens"])

            if gen_text == off_base["answer"]:
                reused_counts["answer_match_off"] += 1
                return answer
            if gen_text == rule_base["answer"]:
                answer.update(strict=rule_base["strict"], mem0=rule_base["mem0"])
                reused_counts["answer_match_rule"] += 1
                return answer

            reused_counts["fresh_judged"] += 1
            jobs = qa.judge_requests(row, gen_text, template)
            answer.update(
                strict=replay.parse_verdict(request("strict", jobs["strict"])["content"]),
                mem0=qa.parse_json(request("mem0", jobs["mem0"])["content"])["label"],
            )
            return answer

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(evaluate, rows))

    assert len(results) == 1540
    m1.write_atomic(OUT / "qa.jsonl", map(m1.json_line, results))
    print("QA scoring done:", dict(reused_counts), flush=True)


def report():
    rule_qa = {x["id"]: x for x in m1.read_rows(SOURCE / "qa/per_question.jsonl")}
    rule_ret = {
        x["id"]: x for x in m1.read_rows(SOURCE / "retrieval/d/per_question.jsonl")
    }
    off_qa = {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/qa.jsonl")}
    off_ret = {x["id"]: x for x in m1.read_rows(OFF_ROOT / "off/retrieval.jsonl")}
    soft_qa = {x["id"]: x for x in m1.read_rows(OUT / "qa.jsonl")}
    soft_ret = {x["id"]: x for x in m1.read_rows(OUT / "retrieval.jsonl")}

    assert len(soft_qa) == len(soft_ret) == 1540
    assert soft_qa.keys() == soft_ret.keys() == rule_qa.keys() == off_qa.keys()
    for qid, r in soft_qa.items():
        assert r["question"] == rule_qa[qid]["question"]
        assert r["answer"].strip()
        assert r["context_ids"] == soft_ret[qid]["context_ids"]
        assert r["strict"] in replay.VERDICTS
        assert r["mem0"] in ("CORRECT", "WRONG")

    def metrics(qids, target_qa, ref_qa):
        rows = [target_qa[q] for q in qids]
        labeled = [r for r in rows if r["final_complete"] is not None]
        s = dict(
            n=len(rows),
            labeled=len(labeled),
            recall_pct=100.0 * mean(r["final_recall"] for r in labeled),
        )
        for key, truth in [
            ("strict", "Correct"),
            ("mem0", "CORRECT"),
            ("final_complete", True),
        ]:
            grp = labeled if key == "final_complete" else rows
            pairs = Counter(
                (ref_qa[r["id"]][key] == truth, r[key] == truth) for r in grp
            )
            cnt = pairs[True, True] + pairs[False, True]
            s[key] = dict(
                correct=cnt,
                pct=100.0 * cnt / len(grp),
                gain=pairs[False, True],
                loss=pairs[True, False],
                net=pairs[False, True] - pairs[True, False],
            )
        return s

    all_ids = list(rule_qa.keys())
    affected_ids = [q for q in all_ids if off_ret[q]["pool_changed"]]
    cats = sorted({r["kind"] for r in rule_qa.values()})
    convs = sorted({r["sample_id"] for r in rule_qa.values()})

    summary = {
        "config": read(OUT / "config.json"),
        "memory_sha256": hashlib.sha256(
            (SOURCE / "locomo_m1/final_boxes_content.jsonl").read_bytes()
        ).hexdigest(),
        "vs_rule": {
            "overall": metrics(all_ids, soft_qa, rule_qa),
            "affected221": metrics(affected_ids, soft_qa, rule_qa),
            "categories": {
                k: metrics([q for q in all_ids if rule_qa[q]["kind"] == k], soft_qa, rule_qa)
                for k in cats
            },
            "conversations": {
                c: metrics([q for q in all_ids if rule_qa[q]["sample_id"] == c], soft_qa, rule_qa)
                for c in convs
            },
        },
        "vs_off": {
            "overall": metrics(all_ids, soft_qa, off_qa),
            "affected221": metrics(affected_ids, soft_qa, off_qa),
            "categories": {
                k: metrics([q for q in all_ids if rule_qa[q]["kind"] == k], soft_qa, off_qa)
                for k in cats
            },
            "conversations": {
                c: metrics([q for q in all_ids if rule_qa[q]["sample_id"] == c], soft_qa, off_qa)
                for c in convs
            },
        },
        "baselines": {
            "rule_overall": metrics(all_ids, rule_qa, rule_qa),
            "off_overall": metrics(all_ids, off_qa, rule_qa),
            "rule_affected221": metrics(affected_ids, rule_qa, rule_qa),
            "off_affected221": metrics(affected_ids, off_qa, rule_qa),
            "rule_categories": {
                k: metrics([q for q in all_ids if rule_qa[q]["kind"] == k], rule_qa, rule_qa)
                for k in cats
            },
            "off_categories": {
                k: metrics([q for q in all_ids if rule_qa[q]["kind"] == k], off_qa, rule_qa)
                for k in cats
            },
        },
    }
    save(OUT / "summary.json", summary)

    print("\n=== FULL 1,540 LoCoMo Comparison (D-Rule vs D-No-Time vs D-Soft-S3) ===")
    for label, m in [
        ("D-Rule    ", summary["baselines"]["rule_overall"]),
        ("D-No-Time ", summary["baselines"]["off_overall"]),
        ("D-Soft-S3 ", summary["vs_off"]["overall"]),
    ]:
        print(
            f"{label} | FC={m['final_complete']['correct']:4d} ({m['final_complete']['pct']:5.2f}%) "
            f"| Rec={m['recall_pct']:5.2f}% "
            f"| Strict={m['strict']['correct']:4d} ({m['strict']['pct']:5.2f}%) "
            f"| Mem0={m['mem0']['correct']:4d} ({m['mem0']['pct']:5.2f}%)"
        )

    print("\n=== Paired Gains/Losses of D-Soft-S3 ===")
    for ref_name, block in [("vs D-Rule   ", summary["vs_rule"]["overall"]), ("vs D-No-Time", summary["vs_off"]["overall"])]:
        print(
            f"  {ref_name}: FC +{block['final_complete']['gain']}/-{block['final_complete']['loss']} ({block['final_complete']['net']:+d}) "
            f"| Strict +{block['strict']['gain']}/-{block['strict']['loss']} ({block['strict']['net']:+d}) "
            f"| Mem0 +{block['mem0']['gain']}/-{block['mem0']['loss']} ({block['mem0']['net']:+d})"
        )

    print("\n=== By Category (Mem0 / Strict / FC%) ===")
    for k in cats:
        r_m = summary["baselines"]["rule_categories"][k]
        o_m = summary["baselines"]["off_categories"][k]
        s_m = summary["vs_off"]["categories"][k]
        print(
            f"  {k:<12} (n={s_m['n']:3d}) | "
            f"Mem0: Rule {r_m['mem0']['pct']:5.2f}% -> Off {o_m['mem0']['pct']:5.2f}% -> Soft {s_m['mem0']['pct']:5.2f}% (+{s_m['mem0']['gain']}/-{s_m['mem0']['loss']} vsOff) | "
            f"Strict: {r_m['strict']['pct']:5.2f}% -> {o_m['strict']['pct']:5.2f}% -> {s_m['strict']['pct']:5.2f}% | "
            f"FC: {r_m['final_complete']['pct']:5.2f}% -> {o_m['final_complete']['pct']:5.2f}% -> {s_m['final_complete']['pct']:5.2f}%"
        )

    print("\n=== Affected 221 Questions ===")
    for label, m in [
        ("D-Rule    ", summary["baselines"]["rule_affected221"]),
        ("D-No-Time ", summary["baselines"]["off_affected221"]),
        ("D-Soft-S3 ", summary["vs_off"]["affected221"]),
    ]:
        print(
            f"  {label} | FC={m['final_complete']['correct']:3d} ({m['final_complete']['pct']:5.2f}%) "
            f"| Strict={m['strict']['correct']:3d} ({m['strict']['pct']:5.2f}%) "
            f"| Mem0={m['mem0']['correct']:3d} ({m['mem0']['pct']:5.2f}%)"
        )


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "score", "report", "all"))
    args = parser.parse_args()
    if args.stage in ("retrieve", "all"):
        build_retrieval()
    if args.stage in ("score", "all"):
        score_qa()
    if args.stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
