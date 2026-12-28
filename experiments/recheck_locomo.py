"""Replay the frozen LoCoMo experiment after the calendar and trace fixes.

All results go in a separate directory. Never call the API without --score.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import hashlib
import logging
from statistics import mean

from experiments import locomo_d_single_window_v21 as sw, locomo_d_llm_only as llm
from experiments import locomo_d_soft_offline as soft, locomo_d_tider as tider
from experiments.locomo_d_full import BASE, OUT as SOURCE, ENV, client, m1, read, save
from retrieval.query_pasing_byllm import FastParser, QueryParser

OUT = SOURCE.with_name("locomo_recheck")
MEM = SOURCE / "locomo_m1/final_boxes_content.jsonl"
QA = sw.qa
ROOTS = {
    "rule_hard": SOURCE, "off": soft.OFF_ROOT / "off", "hybrid": soft.OFF_ROOT / "llm",
    "rule_soft": sw.SOFT_RULE_ROOT, "llm_hard": llm.OUT / "hard",
    "llm_soft": llm.OUT / "soft_s3", "routed": SOURCE.with_name("locomo_d_tider") / "routed",
    "all_temporal": SOURCE.with_name("locomo_d_tider") / "all_temporal",
    **{a: sw.OUT / "eval" / (a + "_s3") for a in sw.ALL_ARMS},
}


def indexed(path):
    rows = list(m1.read_rows(path))
    result = {x["id"]: x for x in rows}
    assert len(rows) == len(result) == 1540, path
    return result


def original(arm, kind):
    filename = kind + ".jsonl"
    if arm == "rule_hard":
        filename = ("retrieval/d" if kind == "retrieval" else "qa") + "/per_question.jsonl"
    return indexed(ROOTS[arm] / filename)


def write_rows(arm, kind, rows):
    folder = OUT / arm
    folder.mkdir(exist_ok=True, parents=True)
    m1.write_atomic(folder / (kind + ".jsonl"), map(m1.json_line, rows))


def timeline():
    rules, off, groups, _ = soft.load_inputs()
    sha = hashlib.sha256(MEM.read_bytes()).hexdigest()[:16]
    rm = {r["id"]: r for r in rules}
    rs = original("rule_soft", "retrieval")
    parses = {a: indexed(sw.OUT / f"parses_{a}_full.jsonl") for a in sw.ALL_ARMS}
    inputs = sw.load_ce_v21(list(rm), parses, rules, off, groups, sha, read_only=True)
    report = {}
    for arm, p in parses.items():
        res = sw.eval_variant(arm, list(rm), p, rm, off, rs, *inputs)
        rows = sw.materialize_retrieval(arm + "_s3", rules, off, rs, p, inputs[0], res, sha)
        old = original(arm, "retrieval")
        questions = tasks = attempts = 0
        for r in rows:
            k = r["id"]
            assert all(r[key] == old[k][key] for key in ("context_ids", "context", "final_complete", "final_recall"))
            rec = p[k]
            if rec["stage2_called"]:
                questions += 1
                tighten = rec["route"] == "ANCHOR" and rec["relation"] in ("BEFORE", "AFTER") and arm.startswith("p2")
                tasks += 1 + int(tighten)
                if tighten and not rec.get("tighten_called"):
                    extra = read(sw.OUT / "stage2" / ("tighten_" + arm.split("_")[1]) / (k.replace(":", "_") + ".json"))
                    rec["attempts_s2"] += extra["attempts"]
                    rec["tighten_called"] = True
                attempts += rec["attempts_s2"]
        write_rows(arm, "retrieval", rows)
        write_rows(arm, "parses", p.values())
        report[arm] = dict(stage2_questions=questions, stage2_tasks=tasks, stage2_attempts=attempts,
                           candidate_changes=sum(set(r["candidate_ids"]) != set(old[r["id"]]["candidate_ids"]) for r in rows),
                           candidate_complete=sum(bool(r["candidate_complete"]) for r in rows),
                           final_complete=res["all"]["fc"], context_changes=0)
        print(arm, report[arm])
    save(OUT / "timeline.json", report)


def update_dates(groups):
    changes = []
    for blocks in groups.values():
        for block, data, _, _, session in blocks:
            messages = m1.block_messages(session, block)
            bounds = []
            for event in data["events"]:
                md = event["time_metadata"]
                if "time_source_id" in event:
                    anchor = messages[event["time_source_id"]]["time"]
                    old = md.get("startTime"), md.get("endTime")
                    new = m1.event_bounds(md["originalExpression"], md["observedTime"] if anchor == "Unknown" else anchor)
                    if new != old:
                        changes.append(dict(event=event["event_id"], old=old, new=new))
                        for field, value in zip(("startTime", "endTime"), new):
                            if value:
                                md[field] = value
                            else:
                                md.pop(field, None)
                if md.get("startTime") and md.get("endTime"):
                    bounds.append((md["startTime"], md["endTime"]))
            data["temporal_index"].update(
                block_event_start_time=min((s for s, _ in bounds), default="Unknown"),
                block_event_end_time=max((e for _, e in bounds), default="Unknown"))
    save(OUT / "event_changes.json", changes)
    write_rows("memory", "final_boxes_content", (b[1] for bs in groups.values() for b in bs))
    print("Changed events", changes)


class Ranks:
    """Only score missing pairs. Both MiniLM inputs are independent of event timestamps."""
    def __init__(self):
        self.ranker = None
        self.windows = {}
        self.cache = {}

    def get(self, row, bs, candidates):
        k, u = row["id"], row["user"]
        name = k.replace(":", "_") + ".json"
        if k not in self.cache:
            br = read(sw.OUT / "base_rankings" / name)
            assert br["id"] == k and [bs[i][0]["block_id"] for i in br["cand_off"]] == row["candidate_ids"]
            scores = {}
            for folder, field in [(sw.OUT / "ce_scores_by_block", "scores"), (soft.OUT / "cache", "ce_scores")]:
                if (folder / name).exists():
                    entry = read(folder / name)
                    assert entry["id"] == k
                    scores.update({int(i): v for i, v in entry[field].items()})
            self.cache[k] = br, scores
        br, scores = self.cache[k]
        missing = sorted((set(candidates) | set(br["cand_off"])) - scores.keys())
        if missing:
            if self.ranker is None:
                self.ranker = sw.htm.offline.LocalReranker(BASE / sw.RERANKER_ID, "cpu", 16)
            if u not in self.windows:
                self.windows[u] = [sw.htm.offline.passage_windows(b[2], self.ranker.tokenizer) for b in bs]
            scores.update(self.ranker.score(row["question"], missing, self.windows[u]))
        if candidates:
            ordered = sorted(br["cand_off"], key=scores.get, reverse=True)
            assert sw.replay.pack_context(ordered, bs, 4000)[1] == row["context"], k
        return br, scores


def retrieve(row, bs, index, intervals, directive, ranks, mode):
    full = set(range(len(bs)))
    ids = [b[0]["block_id"] for b in bs]
    tm = directive["_time_match"]
    br, scores = ranks.get(row, bs, [])
    pool, axis, fallback = full, "BOTH_UNION", False
    if mode == "hard":
        pool, axis, fallback = sw.replay.candidate_pool(full, index, directive)
    lex = [i for i in br["lexical_full"] if i in pool]
    prefix = lex[:20]
    dense = [i for i in br["dense_all"] if i in pool and i not in prefix]
    extra = {}
    if mode == "hard":
        cand = sw.htm.unique_prefix(40, prefix, dense, lex, sorted(pool))
    else:
        start, end = soft.parse_iso_date(tm.start), soft.parse_iso_date(tm.end)
        time = [soft.block_temporal_score(iv, tm.boundary, start, end, axis, 14, "event", "uniform")
                for iv in intervals]
        near = {i for i, (_, gap) in enumerate(time) if gap is not None and gap <= 14}
        near_lex = [i for i in lex if i in near]
        near_dense = [i for i in br["dense_all"] if i in near]
        tc = sw.htm.unique_prefix(10, near_lex[:10], near_dense, sorted(near))
        cand = sw.htm.unique_prefix(40, br["cand_off"][:30], tc, br["cand_off"])
        extra = dict(time_channel_ids=[ids[i] for i in tc], soft_applied=True)
    _, scores = ranks.get(row, bs, cand)
    if mode == "hard":
        ordered = sorted(cand, key=scores.get, reverse=True)
    else:
        ordered = sorted(cand, key=lambda i: (-(scores[i] + 6 * time[i][0]), -scores[i], i))
    sel, ctx, tokens = sw.replay.pack_context(ordered, bs, 4000)
    def cov(seq):
        return sw.replay.coverage("locomo", row["gold_sources"], seq, bs)
    cc, cr = cov(cand)
    fc, fr = cov(sel)
    assert set(sel) <= set(cand) <= pool
    return dict(row, **extra, source="calendar", mode=mode, axis=axis, fallback=fallback,
                boundary=tm.boundary, start=tm.start, end=tm.end, retrieval_ms=None,
                pool_ids=[ids[i] for i in sorted(pool)], pool_complete=cov(pool)[0],
                pool_changed=pool != full, prefix_ids=[ids[i] for i in prefix], prefix_recall=cov(prefix)[1],
                dense_ids=[ids[i] for i in dense[:40]], unmatched_padding=len(set(cand)-set(lex)-set(dense)),
                candidate_ids=[ids[i] for i in cand], candidate_complete=cc, candidate_recall=cr,
                context_ids=[ids[i] for i in sel], context=ctx, memory_tokens=tokens,
                final_complete=fc, final_recall=fr, context_changed=ctx != row["context"])


def calendar():
    _, off, groups, refs = soft.load_inputs()
    parsed = indexed(llm.OUT / "parses.jsonl")
    parser = QueryParser(client=object(), model=sw.MODEL)
    directives = {}
    changes = {}
    for k, row in off.items():
        q, base = row["question"], refs[row["user"]]
        fast = FastParser.try_parse(q, base)
        old = parsed[k]
        assert old["question"] == q and old["base"] == base.isoformat()
        new = asdict(parser._construct_directive(q.strip(), old["raw"], "LLM", base))
        if old["fast_summary"] != llm.summarize_fast(fast) or old["directive"]["time_constraint"] != new["time_constraint"]:
            changes[k] = dict(question=q, old_rule=old["fast_summary"], new_rule=llm.summarize_fast(fast),
                              old_llm=old["directive"]["time_constraint"], new_llm=new["time_constraint"])
        directives[k] = dict(rule=fast, llm=llm.directive_from_llm_record(dict(directive=new)))
    save(OUT / "query_changes.json", changes)
    print("Changed parses", list(changes))
    ranks = Ranks()
    for memory in ("", "memory_"):
        if memory:
            update_dates(groups)
        by_user = {}
        for u, blocks in groups.items():
            bs = sorted(blocks, key=lambda b: b[0]["block_id"])
            index = sw.replay.TemporalIndex()
            index.build_from_blocks([b[1] for b in bs])
            by_user[u] = (bs, index, [soft.extract_block_intervals(b[1]) for b in bs])
        for source in ("rule", "llm"):
            for mode in ("hard", "soft"):
                arm = source + "_" + mode
                old = original(arm, "retrieval")
                result = {}
                for k, row in off.items():
                    direct = directives[k][source]
                    if llm.is_active_constraint(direct):
                        r = retrieve(row, *by_user[row["user"]], direct, ranks, mode)
                    else:
                        r = dict(row, context_changed=False, pool_changed=False, retrieval_ms=None)
                    r.update(arm=memory+arm, mode=memory+arm, context_changed_vs_old=r["context"] != old[k]["context"])
                    if not memory and k not in changes:
                        assert r["context"] == old[k]["context"], (arm, k)
                    result[k] = r
                print(memory+arm, sum(bool(r["final_complete"]) for r in result.values()),
                      [r["id"] for r in result.values() if r["context_changed_vs_old"]])
                write_rows(memory+arm, "retrieval", result.values())
                if arm == "rule_soft" and not memory:
                    routed = []
                    for k, r in original("routed", "retrieval").items():
                        tier, _, _ = tider.classify_tier(r["question"], refs[r["user"]])
                        if tier == "tier1" and r["tider_applied"]:
                            routed.append(r)
                        else:
                            routed.append(dict(result[k], arm="routed", mode="routed", tider_tier=tier,
                                               tider_applied=False, tider_type="NONE", tider_windows=[]))
                    write_rows("routed", "retrieval", routed)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def reader_payload(r):
    return QA.request(sw.replay.PROMPT_QA_ANSWER.format(question=r["question"], memories=r["context"]), sw.MODEL)


def complete(allow_api):
    from contextlib import ExitStack
    from time import sleep

    template = QA.old.PROMPT.read_text(encoding="utf8")
    request_dirs = [p / "requests" for p in (soft.OFF_ROOT, sw.SOFT_RULE_ROOT, llm.OUT,
                    SOURCE.with_name("locomo_d_tider"), sw.OUT, OUT)]
    readers, judges, changed = {}, {}, {}
    for arm in ROOTS:
        ret, qa = original(arm, "retrieval"), original(arm, "qa")
        for k, r in ret.items():
            x = qa[k]
            assert all(x[f] == r[f] for f in ("question", "gold_answer", "context_ids"))
            readers.setdefault((k, digest(r["context"])), x)
            judges.setdefault((k, x["answer"]), x)
        if arm in sw.ALL_ARMS or arm in ("off", "all_temporal", "hybrid"):
            continue
        for name in (arm, "memory_" + arm) if arm != "routed" else (arm,):
            for k, r in indexed(OUT / name / "retrieval.jsonl").items():
                if r["context"] != ret[k]["context"]:
                    assert (r["question"], r["gold_answer"]) == (ret[k]["question"], ret[k]["gold_answer"])
                    changed[k, digest(r["context"])] = r

    api = None
    counts = Counter()
    def request(phase, payload):
        nonlocal api
        key = digest(QA.request_key(payload)) + ".json"
        for folder in request_dirs:
            path = folder / phase / key
            if path.exists():
                rec = read(path)
                if rec["request"] == payload and rec["model"] == sw.MODEL:
                    return rec
        if not allow_api:
            raise RuntimeError(f"Missing {phase} cache. Only use --score for authorized changed contexts.")
        if api is None:
            api = stack.enter_context(client(ENV))
        assert payload["model"] == sw.MODEL
        for attempt in range(3):
            try:
                res = api.chat.completions.create(**payload)
                break
            except Exception as exc:
                if attempt == 2 or getattr(exc, "status_code", None) in (400, 401, 403):
                    raise RuntimeError(f"{phase}: {type(exc).__name__}, status {getattr(exc, 'status_code', None)}") from None
                sleep(2 ** attempt)
        ch = res.choices[0]
        text = ch.message.content
        if res.model != sw.MODEL or ch.finish_reason != "stop" or not text or not text.strip():
            raise ValueError(f"Invalid {phase} response from {res.model}, {ch.finish_reason}")
        if phase == "strict":
            sw.replay.parse_verdict(text)
        if phase == "mem0" and QA.parse_json(text)["label"] not in ("CORRECT", "WRONG"):
            raise ValueError("Invalid Mem0 verdict")
        data = dict(model=res.model, content=text, request=payload, tokens=res.usage.prompt_tokens if res.usage else None)
        path.parent.mkdir(exist_ok=True, parents=True)
        save(path, data)
        counts[phase] += 1
        return data

    print("Changed contexts", len(changed), "new readers at most", len(changed.keys() - readers.keys()))
    with ExitStack() as stack:
        for key, r in changed.items():
            if key in readers:
                continue
            resp = request("reader", reader_payload(r))
            answer = resp["content"]
            jkey = (r["id"], answer)
            if jkey not in judges:
                jobs = QA.judge_requests(r, answer, template)
                judges[jkey] = dict(strict=sw.replay.parse_verdict(request("strict", jobs["strict"])["content"]),
                                    mem0=QA.parse_json(request("mem0", jobs["mem0"])["content"])["label"])
            verdict = judges[jkey]
            readers[key] = dict(answer=answer, prompt_tokens=resp["tokens"],
                                strict=verdict["strict"], mem0=verdict["mem0"])
            print(r["id"], "fresh calls so far", dict(counts))

    report = {}
    for name in [*ROOTS, "memory_rule_hard", "memory_rule_soft", "memory_llm_hard", "memory_llm_soft"]:
        arm = name.removeprefix("memory_")
        old, prev = original(arm, "retrieval"), original(arm, "qa")
        if arm == "hybrid":
            assert all(old[k]["context"] == x["context"] for k, x in original("rule_hard", "retrieval").items())
            # A change from LLM fallback to FAST is valid. Reuse the rule arm
            # only if all current fallbacks still leave the pool unconstrained.
            parser = QueryParser(client=object(), model=sw.MODEL)
            for p in m1.read_rows(llm.OUT / "parses.jsonl"):
                q, base = p["question"], datetime.fromisoformat(p["base"])
                fast = FastParser.try_parse(q, base)
                if not parser._accepts_fast(fast):
                    d = asdict(parser._construct_directive(q.strip(), p["raw"], "LLM", base))
                    if llm.is_active_constraint(llm.directive_from_llm_record(dict(directive=d))):
                        raise ValueError(f"Hybrid requires separate retrieval for {p['id']}")
            cur = indexed(OUT / "rule_hard/retrieval.jsonl")
        elif name in ("off", "all_temporal"):
            cur = old
        else:
            cur = indexed(OUT / name / "retrieval.jsonl")
        results, diff = [], {}
        for k, r in cur.items():
            before = prev[k]
            same = r["context"] == old[k]["context"]
            ans = before if same else readers[k, digest(r["context"])]
            x = {field: r[field] for field in ("id", "kind", "question", "gold_answer", "context_ids",
                                                "final_complete", "final_recall", "cross_session")}
            x.update(arm=name, context_changed_vs_old=not same, **{f: ans[f] for f in ("answer", "strict", "mem0", "prompt_tokens")})
            if not same:
                diff[k] = {f: [before[f], x[f]] for f in ("context_ids", "final_complete", "answer", "strict", "mem0")}
            results.append(x)
        write_rows(name, "qa", results)
        def stats(rows):
            return dict(fc=sum(bool(x["final_complete"]) for x in rows),
                        recall=mean(x["final_recall"] for x in rows if x["final_recall"] is not None),
                        strict=sum(x["strict"] == "Correct" for x in rows),
                        mem0=sum(x["mem0"] == "CORRECT" for x in rows))
        report[name] = dict(before=stats(prev.values()), after=stats(results), changed=len(diff), details=diff)
        print(name, report[name]["after"], "changed", len(diff))
    save(OUT / "summary.json", report)


def sweep():
    from shutil import copyfile
    folder = OUT / "sweep"
    (folder / "cache").mkdir(exist_ok=True, parents=True)
    for src in (soft.OUT / "cache").glob("*.json"):
        dst = folder / "cache" / src.name
        if not dst.exists():
            copyfile(src, dst)
    soft.build_cache(folder)
    soft.run_sweep(folder, OUT / "rule_hard/retrieval.jsonl")


def audit():
    """Verify raw metrics and report an independent, fully mappable evidence denominator."""
    _, off, groups, _ = soft.load_inputs()
    ids = {u: {b[0]["block_id"]: b[3] for b in bs} for u, bs in groups.items()}
    available = {u: set().union(*blocks.values()) for u, blocks in ids.items()}
    audit_gold, invalid = {}, {}
    for k, row in off.items():
        raw = row["gold_sources"]
        normalized = sw.replay.audit_locomo_sources(raw, available[row["user"]])
        if raw and set(raw) != normalized:
            invalid[k] = dict(raw=raw, normalized=sorted(normalized) if normalized else None)
        if normalized:
            audit_gold[k] = normalized
    report = {}
    for name in [*ROOTS, "memory_rule_hard", "memory_rule_soft", "memory_llm_hard", "memory_llm_soft"]:
        if name in ("off", "all_temporal"):
            ret = original(name, "retrieval")
        else:
            ret = indexed(OUT / ("rule_hard" if name == "hybrid" else name) / "retrieval.jsonl")
        qa = indexed(OUT / name / "qa.jsonl")
        raw_fc = clean_fc = 0
        for k, row in ret.items():
            assert all(row[f] == qa[k][f] for f in ("question", "gold_answer", "context_ids", "final_complete", "final_recall"))
            assert row["gold_sources"] == off[k]["gold_sources"]
            assert set(row["context_ids"]) <= set(row["candidate_ids"])
            for field, stage in (("candidate_ids", "candidate"), ("context_ids", "final")):
                found = set().union(*(ids[row["user"]][i] for i in row[field]))
                gold = set(row["gold_sources"])
                assert row[stage + "_complete"] == (gold <= found if gold else None)
                assert row[stage + "_recall"] == (len(gold & found) / len(gold) if gold else None)
            raw_fc += bool(row["final_complete"])
            clean_fc += k in audit_gold and audit_gold[k] <= found
        report[name] = dict(raw=raw_fc, audited=clean_fc)
    save(OUT / "evidence_audit.json", dict(issues=invalid, raw_n=sum(bool(x["gold_sources"]) for x in off.values()),
                                           audited_n=len(audit_gold), by_arm=report))
    print("Evidence audit", len(invalid), "issues,", len(audit_gold), "mappable", report)


if __name__ == "__main__":
    logging.disable(logging.INFO)
    OUT.mkdir(exist_ok=True)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("timeline", "calendar", "qa", "sweep", "audit"))
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.stage == "timeline":
        timeline()
    if args.stage == "calendar":
        calendar()
    if args.stage == "qa":
        complete(args.score)
    if args.stage == "sweep":
        sweep()
    if args.stage == "audit":
        audit()
