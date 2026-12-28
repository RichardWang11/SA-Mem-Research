"""LoCoMo D, dynamic M1 per conversation, including the completed conv-26 pilot."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
from time import sleep
from concurrent.futures import ThreadPoolExecutor
import openai
from experiments.locomo_d_first import build, client, m1, qa_run, save

BASE = m1.ROOT / 'out/conv26_fresh_9bef2a2'
OUT = m1.ROOT / 'out/locomo_d_full_9bef2a2'
ENV = Path('E:/.env')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def setup():
    original = read(BASE/'cohort.json')
    data = Path(original['LoCoMo']['path'])
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if digest != original['sha256']:
        raise ValueError('Raw input changed since pilot')
    cases = [dict(user_id=i, sample_id=row['sample_id'],
                  qa_indices=[j for j,q in enumerate(row['qa']) if q['category'] in (1,2,3,4)])
             for i,row in enumerate(read(data))]
    if len(cases)!=10 or sum(len(c['qa_indices']) for c in cases)!=1540 or cases[:1]!=original['LoCoMo']['conversations']:
        raise ValueError('Unexpected LoCoMo sample')
    OUT.mkdir(exist_ok=True)
    for case in cases[1:]:
        root = OUT/case['sample_id']
        for sub in ['spans','locomo_m1']:
            (root/sub).mkdir(exist_ok=True, parents=True)
        cohort = dict(LoCoMo=dict(path=str(data), conversations=[case]), sha256=digest)
        path = root/'cohort.json'
        if path.exists() and read(path)!=cohort:
            raise ValueError('Cohort changed')
        if not path.exists():
            save(path,cohort)
    save(OUT/'cohort.json',dict(LoCoMo=dict(path=str(data),conversations=cases),sha256=digest))
    return cases


def retry(fn):
    for i in range(6):
        try:
            return fn()
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError, RuntimeError, ValueError) as exc:
            if i==5:
                raise
            print('retry', i+1, type(exc).__name__, flush=True)
            sleep(5*(i+1))


def build_all(cases):
    with client(ENV) as api:
        for case in cases[1:]:
            root = OUT/case['sample_id']
            if (root/'locomo_m1/build_stats.json').exists():
                continue
            print('building',root.name,flush=True)
            m1.ARCHIVES['locomo']=(str(root/'spans'),)
            retry(lambda: build(root,read(root/'cohort.json'),api,12))


def evaluate(cases):
    from experiments import evaluate_locomo_htm as htm
    def score(root):
        with client(ENV) as api:
            retry(lambda: qa_run(root,api,6,False,arms=('d',)))
    with ThreadPoolExecutor(1) as pool:
        pending = []
        for case in cases[1:]:
            root = OUT/case['sample_id']
            while not (root/'locomo_m1/build_stats.json').exists():
                sleep(10)
            for task in pending:
                if task.done():
                    task.result()
            m1.ARCHIVES['locomo']=(str(root/'spans'),)
            if not (root/'retrieval/d/summary.json').exists():
                print('retrieving',root.name,flush=True)
                htm.evaluate(argparse.Namespace(arm='d',output_dir=root/'retrieval',
                    dense_model_dir=BASE/'all-MiniLM-L6-v2', download_dense_model=False,
                    reranker_model_dir=BASE/'ms-marco-MiniLM-L6-v2', device='cpu',
                    batch_size=16,limit=None,cohort=root/'cohort.json',m1_root=root))
            pending.append(pool.submit(score,root))
        for task in pending:
            task.result()
    report(cases)


def report(cases):
    from statistics import mean
    from experiments import evaluate_locomo_htm as htm
    from experiments.evaluate_locomo_htm_qa import MEM0_MODEL, old
    def metrics(group):
        labeled=[r for r in group if r['final_complete'] is not None]
        strict=sum(r['strict']=='Correct' for r in group)
        mem0=sum(r['mem0']=='CORRECT' for r in group)
        return dict(n=len(group), strict=strict, mem0=mem0, strict_pct=100*strict/len(group),
                    mem0_pct=100*mem0/len(group), labeled=len(labeled),
                    complete=sum(r['final_complete'] for r in labeled),
                    complete_pct=100*mean(r['final_complete'] for r in labeled),
                    recall_pct=100*mean(r['final_recall'] for r in labeled))
    answers, retrieved, stats, blocks, spans = [], [], {}, [], []
    for case in cases:
        uid=case['user_id']
        root=OUT/case['sample_id'] if uid else BASE
        cohort=read(root/'cohort.json')
        m1.ARCHIVES['locomo']=(str(root/'spans'),)
        pairs=list(m1.prepare_sessions(cohort,'locomo'))
        memory=list(m1.read_rows(root/'locomo_m1/final_boxes_content.jsonl'))
        bounds=[b for _,chunk in pairs for b in chunk]
        assert [(r['block_id'],r['coverage']) for r in memory]==[(b['block_id'],b['coverage']) for b in bounds]
        assert all(str(r['user_id'])==str(uid) for r in memory)
        blocks.extend(memory)
        spans.extend(bounds)
        rows=[r for r in m1.read_rows(root/'qa/per_question.jsonl') if r['arm']=='d']
        retrieval=list(m1.read_rows(root/'retrieval/d/per_question.jsonl'))
        expected={q['id']:q for q in htm.replay.question_cases(cohort,'locomo')}
        assert len(rows)==len(expected)==len(retrieval)
        assert set(expected)=={r['id'] for r in rows}=={r['id'] for r in retrieval}
        lookup={r['id']:r for r in retrieval}
        for r in rows:
            q=expected[r['id']]
            assert r['question']==q['question'] and r['gold_answer']==q['answer']
            assert r['context_ids']==lookup[r['id']]['context_ids'] and r['answer'].strip()
            assert r['strict'] in htm.replay.VERDICTS and r['mem0'] in ('CORRECT','WRONG')
            r['sample_id']=case['sample_id']
        answers.extend(rows)
        retrieved.extend(retrieval)
        stats[case['sample_id']]=dict(**metrics(rows), sessions=len(pairs),
            messages=sum(len(s.messages) for s,_ in pairs), blocks=len(memory),
            events=sum(len(r['events']) for r in memory),
            filtered=sum(r.get('extraction_status')=='content_filtered' for r in memory),
            split_calls=sum(len(list(m1.read_rows(p))) for p in root.glob('session_*.jsonl')))
    assert len(answers)==len({r['id'] for r in answers})==1540
    for name, rows in [('qa/per_question',answers),('retrieval/d/per_question',retrieved),
                       ('locomo_m1/final_boxes_content',blocks),('spans/final_boxes_content',spans)]:
        path=OUT/(name+'.jsonl')
        path.parent.mkdir(exist_ok=True,parents=True)
        m1.write_atomic(path,map(m1.json_line,rows))
    summary=dict(arm='d',pilot=str(BASE),reader=old.MODEL,strict_judge=old.MODEL,mem0_judge=MEM0_MODEL,
        build={k:sum(s[k] for s in stats.values()) for k in ('sessions','messages','blocks','events','filtered','split_calls')},
        overall=metrics(answers),conversations=stats,
        categories={k:metrics([r for r in answers if r['kind']==k]) for k in sorted({r['kind'] for r in answers})},
        retrieval=htm.summarize('d',retrieved))
    save(OUT/'summary.json',summary)
    print('COMPLETE',summary['overall'],flush=True)


if __name__=='__main__':
    logging.disable(logging.INFO)
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['build','evaluate','report'],default='build',nargs='?')
    stage=parser.parse_args().stage
    dict(build=build_all,evaluate=evaluate,report=report)[stage](setup())
