"""Paired LoCoMo D ablation. Use the original rule path unchanged on a fast hit."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace
from collections import Counter
import argparse
import hashlib
import json
import logging
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

from experiments.locomo_d_full import BASE, OUT as SOURCE, ENV, client, m1, read, save
from experiments import evaluate_locomo_htm as htm, evaluate_locomo_htm_qa as qa
from retrieval.query_pasing_byllm import QueryParser, FastParser, PROMPT_LITE

OUT = SOURCE.with_name('locomo_d_time_ablation')
MODEL = qa.old.MODEL
replay = htm.replay


def inputs():
    OUT.mkdir(exist_ok=True)
    cohort = read(SOURCE/'cohort.json')
    assert hashlib.sha256(Path(cohort['LoCoMo']['path']).read_bytes()).hexdigest()==cohort['sha256']
    m1.ARCHIVES['locomo']=(str(SOURCE/'spans'),)
    rows = list(m1.read_rows(SOURCE/'retrieval/d/per_question.jsonl'))
    answers = {x['id']:x for x in m1.read_rows(SOURCE/'qa/per_question.jsonl')}
    assert len(rows)==len(answers)==1540 and {x['id'] for x in rows}==answers.keys()
    groups=replay.shared_blocks(cohort,SOURCE,'locomo',{x['user'] for x in rows})
    refs={u:max(datetime.fromisoformat(b[4].end).replace(tzinfo=None) for b in bs if b[4].end!='Unknown')
          for u,bs in groups.items()}
    return rows,answers,groups,refs


def checkpoint(path, fn):
    if path.exists():
        return read(path)
    for n in range(5):
        try:
            result=fn()
            save(path,result)
            return result
        except Exception as e:
            if n==4:
                raise
            print('retry',path.name,type(e).__name__,flush=True)
            sleep(2**n)


def parse_all():
    rows,_,_,refs=inputs()
    dest=OUT/'parses'
    dest.mkdir(exist_ok=True)
    with client(ENV) as api:
        parser=QueryParser(client=api,model=MODEL)
        def parse(row):
            q=row['question']
            base=refs[row['user']]
            def run():
                start=perf_counter()
                fast=FastParser.try_parse(q,base)
                data=None
                if parser._accepts_fast(fast):
                    source='FAST'
                    result=None
                else:
                    source='LLM'
                    data=parser._request_json(PROMPT_LITE.replace('{query}',q.strip()))
                    result=asdict(parser._construct_directive(q.strip(),data,source,base))
                return dict(id=row['id'],question=q,base=base.isoformat(),source=source,
                            model=MODEL if data is not None else None,raw=data,directive=result,
                            elapsed_ms=1000*(perf_counter()-start))
            p=checkpoint(dest/(row['id'].replace(':','_')+'.json'),run)
            assert (p['question'],p['base'])==(q,base.isoformat())
            # Preserve the old model response on disk for the LLM-only arm.
            # A new rule can now answer what used to be an LLM fallback.
            if p['source']=='LLM' and parser._accepts_fast(FastParser.try_parse(q,base)):
                return run()
            if p['source']=='LLM':
                p['directive']=asdict(parser._construct_directive(q.strip(),p['raw'],'LLM',base))
            return p
        with ThreadPoolExecutor(10) as pool:
            parsed=list(pool.map(parse,rows))
    m1.write_atomic(OUT/'parses.jsonl',map(m1.json_line,parsed))
    print(Counter(x['source'] for x in parsed),flush=True)


def get_directive(record,fast):
    if QueryParser._accepts_fast(fast):
        return fast
    if record['source']!='LLM':
        raise ValueError("Missing fallback response. Run the parse stage again.")
    d=record['directive']
    tc=d['time_constraint']
    match=SimpleNamespace(start=tc['start'],end=tc['end'],boundary=tc['type'])
    return dict(intent=d['intent'],time_axis=d['time_axis'],_time_match=match)


def retrieve(mode):
    rows,_,groups,refs=inputs()
    dest=OUT/mode
    cache=dest/'retrieval_cache'
    cache.mkdir(exist_ok=True,parents=True)
    parsed={r['id']:r for r in m1.read_rows(OUT/'parses.jsonl')} if mode=='llm' else {}
    ranker=encoder=None
    results=[]
    for user,blocks in groups.items():
        blocks=sorted(blocks,key=lambda b:b[0]['block_id'])
        ids=[b[0]['block_id'] for b in blocks]
        index=replay.TemporalIndex()
        index.build_from_blocks([b[1] for b in blocks])
        full=set(range(len(ids)))
        dialogue=None
        for row in rows:
            if row['user']!=user:
                continue
            qid,q=row['id'],row['question']
            fast=FastParser.try_parse(q,refs[user])
            original,_,_=replay.candidate_pool(full,index,fast)
            gold=row['gold_sources']
            def coverage(indices):
                return replay.coverage('locomo',gold,indices,blocks)
            # Previously saved hard results can predate a parser correction.
            # Never reuse those candidates if the current window excludes them.
            stale=(coverage(original)[0]!=row['pool_complete'] or
                   not set(row['candidate_ids'])<={ids[i] for i in original})
            if mode=='llm':
                record=parsed[qid]
                assert record['question']==q and record['base']==refs[user].isoformat()
                pool,axis,fallback=replay.candidate_pool(full,index,get_directive(record,fast))
                source='FAST' if QueryParser._accepts_fast(fast) else 'LLM'
            else:
                pool,axis,fallback,source=full,None,False,'OFF'
            changed=pool!=original
            result=dict(row)
            if changed or stale:
                def compute():
                    nonlocal ranker,encoder,dialogue
                    if ranker is None:
                        ranker=htm.offline.LocalReranker(BASE/'ms-marco-MiniLM-L6-v2','cpu',16)
                        encoder=htm.DenseEncoder(BASE/'all-MiniLM-L6-v2','cpu')
                    if dialogue is None:
                        dialogue=htm.Dialogue(blocks,ranker,'d',dest/f'{user}.sqlite',encoder)
                    _,prefix,cand,selected,ctx,tokens,elapsed,dense,graph,paths,scores,lexical=dialogue.retrieve(
                        q,'d',ranker,encoder,prefiltered_pool=pool)
                    def bids(seq):
                        return [ids[i] for i in seq]
                    complete,recall=coverage(cand)
                    final,final_recall=coverage(selected)
                    return dict(id=qid,question=q,pool_ids=bids(sorted(pool)),pool_complete=coverage(pool)[0],
                        prefix_recall=coverage(prefix)[1],candidate_complete=complete,candidate_recall=recall,
                        final_complete=final,final_recall=final_recall,prefix_ids=bids(prefix),candidate_ids=bids(cand),
                        context_ids=bids(selected),dense_ids=bids(dense[:40]),graph_ids=[],graph_paths=[],
                        unmatched_padding=sum(i not in set(lexical)|set(dense) for i in cand),
                        context=ctx,memory_tokens=tokens,retrieval_ms=elapsed)
                cache_path=cache/(qid.replace(':','_')+'.json')
                delta=read(cache_path) if cache_path.exists() else {}
                if delta.get('question')!=q or delta.get('pool_ids')!=[ids[i] for i in sorted(pool)]:
                    signature=hashlib.sha256(json.dumps([q,sorted(pool)]).encode()).hexdigest()[:16]
                    if cache_path.exists():
                        cache_path=cache_path.with_name(cache_path.stem+'_'+signature+'.json')
                    delta=checkpoint(cache_path,compute)
                assert delta['question']==q and delta['pool_ids']==[ids[i] for i in sorted(pool)]
                result.update(delta)
            else:
                result['retrieval_ms']=None
            result.update(mode=mode,source=source,axis=axis,fallback=fallback,original_pool=len(original),
                          pool_ids=[ids[i] for i in sorted(pool)],full_size=len(full),pool_changed=changed,
                          context_changed=result['context']!=row['context'])
            results.append(result)
        print(mode,user,len(results),sum(r['pool_changed'] for r in results),flush=True)
    assert len(results)==1540
    m1.write_atomic(dest/'retrieval.jsonl',map(m1.json_line,results))


def score(mode):
    dest=OUT/mode
    rows=list(m1.read_rows(dest/'retrieval.jsonl'))
    old={x['id']:x for x in m1.read_rows(SOURCE/'qa/per_question.jsonl')}
    template=qa.old.PROMPT.read_text(encoding='utf8')
    with client(ENV) as api:
        def evaluate(row):
            baseline=old[row['id']]
            answer=dict(baseline)
            answer.update({k:row[k] for k in ('mode','source','context_changed','pool_changed',
                                             'context_ids','final_complete','final_recall')})
            if not row['context_changed']:
                assert row['context_ids']==baseline['context_ids']
                return answer
            def request(phase,payload):
                key=hashlib.sha256(qa.request_key(payload).encode()).hexdigest()
                folder=OUT/'requests'/phase
                folder.mkdir(exist_ok=True,parents=True)
                def call():
                    res=api.chat.completions.create(**payload)
                    choice=res.choices[0]
                    text=choice.message.content
                    if res.model!=MODEL or choice.finish_reason!='stop' or not text or not text.strip():
                        raise ValueError(f'{phase}: {res.model}, {choice.finish_reason}')
                    if phase=='strict':
                        replay.parse_verdict(text)
                    if phase=='mem0' and qa.parse_json(text)['label'] not in ('CORRECT','WRONG'):
                        raise ValueError('Unexpected Mem0 verdict')
                    return dict(request=payload,content=text,model=res.model,
                                tokens=res.usage.prompt_tokens if res.usage else None)
                response=checkpoint(folder/(key+'.json'),call)
                assert response['request']==payload and response['model']==MODEL
                return response
            reader=request('reader',qa.request(replay.PROMPT_QA_ANSWER.format(
                           question=row['question'],memories=row['context']),MODEL))
            answer.update(answer=reader['content'],prompt_tokens=reader['tokens'])
            if reader['content']!=baseline['answer']:
                jobs=qa.judge_requests(row,reader['content'],template)
                answer.update(strict=replay.parse_verdict(request('strict',jobs['strict'])['content']),
                              mem0=qa.parse_json(request('mem0',jobs['mem0'])['content'])['label'])
            return answer
        with ThreadPoolExecutor(8) as pool:
            results=list(pool.map(evaluate,rows))
    assert len(results)==len(old)==1540
    m1.write_atomic(dest/'qa.jsonl',map(m1.json_line,results))


def report():
    baseline={x['id']:x for x in m1.read_rows(SOURCE/'qa/per_question.jsonl')}
    original={x['id']:x for x in m1.read_rows(SOURCE/'retrieval/d/per_question.jsonl')}
    def metrics(rows):
        labeled=[r for r in rows if r['final_complete'] is not None]
        s=dict(n=len(rows),labeled=len(labeled),recall_pct=100*mean(r['final_recall'] for r in labeled))
        for key,truth in [('strict','Correct'),('mem0','CORRECT'),('final_complete',True)]:
            group=labeled if key=='final_complete' else rows
            pairs=Counter((baseline[r['id']][key]==truth,r[key]==truth) for r in group)
            count=pairs[True,True]+pairs[False,True]
            s[key]=dict(correct=count,pct=100*count/len(group),gain=pairs[False,True],loss=pairs[True,False])
        return s
    out=dict(model=MODEL,source=str(SOURCE),memory_sha256=hashlib.sha256(
        (SOURCE/'locomo_m1/final_boxes_content.jsonl').read_bytes()).hexdigest())
    for mode in ['rule','llm','off']:
        rows=list(baseline.values()) if mode=='rule' else list(m1.read_rows(OUT/mode/'qa.jsonl'))
        ret=original if mode=='rule' else {r['id']:r for r in m1.read_rows(OUT/mode/'retrieval.jsonl')}
        assert {r['id'] for r in rows}==ret.keys()==baseline.keys() and len(rows)==1540
        assert all(r['question']==baseline[r['id']]['question'] and r['answer'].strip()
                   and r['context_ids']==ret[r['id']]['context_ids'] and r['strict'] in replay.VERDICTS
                   and r['mem0'] in ('CORRECT','WRONG') for r in rows)
        s=dict(overall=metrics(rows),categories={k:metrics([r for r in rows if r['kind']==k])
               for k in sorted({r['kind'] for r in rows})},
               conversations={k:metrics([r for r in rows if r['sample_id']==k])
               for k in sorted({r['sample_id'] for r in rows})},
               pool_complete=sum(bool(r['pool_complete']) for r in ret.values()),
               candidate_complete=sum(bool(r['candidate_complete']) for r in ret.values()))
        if mode!='rule':
            s.update(sources=Counter(r['source'] for r in rows),
                     filtered=sum(len(r['pool_ids'])<r['full_size'] for r in ret.values()),
                     pool_changed=sum(r['pool_changed'] for r in rows),
                     context_changed=sum(r['context_changed'] for r in rows),
                     answer_changed=sum(r['answer']!=baseline[r['id']]['answer'] for r in rows))
        out[mode]=s
        print(mode,s['overall'],s['categories']['temporal'],flush=True)
    parsed=list(m1.read_rows(OUT/'parses.jsonl'))
    llm=[x for x in parsed if x['source']=='LLM']
    assert {r['id'] for r in parsed}==baseline.keys() and len(parsed)==1540
    out['parser']=dict(sources=Counter(x['source'] for x in parsed),
        llm_raw_kind=Counter((x['raw'].get('time') or {}).get('kind') for x in llm),
        llm_resolved_type=Counter(x['directive']['time_constraint']['type'] for x in llm))
    off={r['id']:r for r in m1.read_rows(OUT/'off/qa.jsonl')}
    affected=[i for i in off if off[i]['pool_changed']]
    out['rule']['filtered']=len(affected)
    out['affected']={'rule':metrics([baseline[i] for i in affected]),
                     'off':metrics([off[i] for i in affected])}
    save(OUT/'summary.json',out)


if __name__=='__main__':
    logging.disable(logging.INFO)
    stage=argparse.ArgumentParser()
    stage.add_argument('mode',choices=['off','llm','parse','score-off','score-llm','report'])
    mode=stage.parse_args().mode
    if mode=='parse':
        parse_all()
    elif mode.startswith('score-'):
        score(mode.split('-')[1])
    elif mode=='report':
        report()
    else:
        retrieve(mode)
