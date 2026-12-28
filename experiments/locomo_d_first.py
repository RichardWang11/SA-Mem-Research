"""Fresh LoCoMo conversation 0. Only resume files inside this experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter, sleep
from dotenv import dotenv_values
from openai import OpenAI

from experiments import rebuild_memblock as m1
import memblock_extractor as mx


def save(path, value):
    m1.write_atomic(path, [m1.json_line(value)])


def client(env):
    cfg = dotenv_values(env, interpolate=False)
    if cfg['OPENAI_BASE_URL'].rstrip('/') != 'https://api.relayrouter.ai/v1':
        raise ValueError("Unexpected API route")
    return OpenAI(api_key=cfg['OPENAI_API_KEY'], base_url=cfg['OPENAI_BASE_URL'],
                  timeout=100, max_retries=3)


class Splitter(mx.MemoryBuilder):
    def __init__(self, api, path):
        self.msgs, self.spans, self.worker = [], [], self
        self.api, self.path = api, path
        self.saved = list(m1.read_rows(path)) if path.exists() else []
        self.index = 0

    check_relation = mx.LLMWorker.check_relation

    def count_tokens(self, prompt):
        return len(mx.tiktoken.get_encoding("o200k_base").encode(prompt))

    def chat_completion(self, prompt, **kwargs):
        self.index += 1
        if self.index <= len(self.saved):
            row = self.saved[self.index-1]
            if row['prompt'] != prompt:
                raise ValueError('Split checkpoint differs')
            return row['answer']
        response = self.api.chat.completions.create(model=m1.MODEL, temperature=0,
            messages=[dict(role='user', content=prompt)])
        answer = response.choices[0].message.content
        if not answer or response.choices[0].finish_reason != 'stop':
            raise ValueError('Incomplete split decision')
        with self.path.open('a', encoding='utf8') as f:
            f.write(m1.json_line(dict(prompt=prompt, answer=answer, model=response.model,
                                      usage=response.usage.model_dump() if response.usage else None)))
        return answer

    def _seal(self, meta, user_id, session_id):
        self.spans.append(dict(session_id=session_id, start_idx=self.msgs[0]['_temp_idx'],
                               end_idx=self.msgs[-1]['_temp_idx']))
        self.msgs.clear()


def build(root, cohort, api, workers):
    start = perf_counter()
    case, = cohort['LoCoMo']['conversations']
    sessions = list(m1.load_sessions(cohort, 'locomo'))
    mx.Config.BUILD_TRACE_FILE = str(root/'split_trace.jsonl')
    def split(s):
        builder = Splitter(api, root/(s.session_id+'.jsonl'))
        for i, msg in enumerate(s.messages, 1):
            builder._process(msg.copy(), {}, s.user_id, s.session_id, i)
        builder._seal({}, s.user_id, s.session_id)
        print(s.session_id, len(builder.spans), flush=True)
        return builder.spans
    with ThreadPoolExecutor(workers) as pool:
        spans = [dict(user_id=str(case['user_id']), coverage=c) for group in pool.map(split, sessions) for c in group]
    for i, block in enumerate(spans, 1):
        block['block_id'] = i
    m1.write_atomic(root/'spans'/'final_boxes_content.jsonl', map(m1.json_line, spans))
    pairs = list(m1.prepare_sessions(cohort, 'locomo'))
    dest = root/'locomo_m1'
    def extract(pair):
        s, blocks = pair
        for b in blocks:
            path = dest/f"block_{b['block_id']}.json"
            if not path.exists():
                save(path, m1.extract_block(api, m1.MODEL, s, b, dest/'token_stream.jsonl'))
            if json.loads(path.read_text('utf8'))['coverage'] != b['coverage']:
                raise ValueError('Unexpected checkpoint')
        print('extracted', s.session_id, flush=True)
        return dest/(s.session_id+'.jsonl')
    with ThreadPoolExecutor(workers) as pool:
        checkpoints = list(pool.map(extract, pairs))
    for path, (_, blocks) in zip(checkpoints, pairs):
        m1.write_atomic(path, ((dest/f"block_{b['block_id']}.json").read_text('utf8') for b in blocks))
    print(m1.publish(dest, checkpoints, perf_counter()-start))


def retrieve(root):
    from experiments import evaluate_locomo_htm as htm
    model = root/'ms-marco-MiniLM-L6-v2'
    cohort = root/'cohort.json'
    output = root/'retrieval'
    for arm in ('d',):
        if not (output/arm/'summary.json').exists():
            htm.evaluate(argparse.Namespace(arm=arm, output_dir=output,
                dense_model_dir=root/'all-MiniLM-L6-v2', download_dense_model=False,
                reranker_model_dir=model, device='cpu', batch_size=16,
                limit=None, cohort=cohort, m1_root=root))


def qa_run(root, api, workers, wait, arms=('d',)):
    from experiments import evaluate_locomo_htm_qa as qa
    from statistics import mean
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    output = root/'qa'
    output.mkdir(exist_ok=True)
    template = qa.old.PROMPT.read_text(encoding='utf8')
    case, = json.loads((root/'cohort.json').read_text('utf8'))['LoCoMo']['conversations']
    expected = {f"{case['user_id']}:{i}" for i in case['qa_indices']}
    results, metrics = [], {}
    for arm in arms:
        folder = 'ab' if arm in ('a','b') else arm
        while wait and not (root/'retrieval'/folder/'summary.json').exists():
            sleep(5)
        rows = list(m1.read_rows(root/'retrieval'/folder/'per_question.jsonl'))
        if len(rows) != len(expected) or {r['id'] for r in rows} != expected:
            raise ValueError(f'Incomplete arm {arm}')
        for row in rows:
            if arm in ('a','b'):
                selection = row[arm]
                row.update(context=selection['context'], context_ids=selection['context_ids'],
                           final_complete=selection['complete'], final_recall=selection['recall'],
                           cross_session=qa.retrieval.cross_session(row))
            row.update(arm=arm, job_id=arm+'-'+row['id'])
        def run_phase(phase, payloads):
            cache = output/phase
            cache.mkdir(exist_ok=True)
            ids, jobs = qa.exact_jobs(payloads, {})
            def process(job):
                payload = job['request']
                key = qa.request_key(payload)
                file = cache/(hashlib.sha256(key.encode()).hexdigest()+'.json')
                if file.exists():
                    return key, json.loads(file.read_text('utf8'))
                response = api.chat.completions.create(**payload)
                choice = response.choices[0]
                content = choice.message.content
                if response.model != payload['model']:
                    raise RuntimeError(f"Expected {payload['model']}, got {response.model}")
                if choice.finish_reason != 'stop' or not content or not content.strip():
                    raise ValueError(f"Incomplete {phase}: {choice.finish_reason}")
                if phase == 'strict':
                    qa.retrieval.replay.parse_verdict(content)
                if phase == 'mem0' and qa.parse_json(content)['label'] not in ('CORRECT','WRONG'):
                    raise ValueError('Invalid label')
                record = dict(content=content, request=payload, model=response.model,
                              usage=response.usage.model_dump() if response.usage else {})
                save(file, record)
                return key, record
            with ThreadPoolExecutor(workers) as pool:
                records = dict(pool.map(process, jobs))
            print(arm, phase, len(ids), flush=True)
            return {name:records[key] for name,key in ids.items()}

        readers = run_phase('reader', [(r['id'], qa.request(qa.retrieval.replay.PROMPT_QA_ANSWER.format(
            question=r['question'], memories=r['context']), qa.old.MODEL)) for r in rows])
        judges = {r['id']:qa.judge_requests(r, readers[r['id']]['content'], template) for r in rows}
        strict, mem0 = [run_phase(name, [(k,v[name]) for k,v in judges.items()]) for name in ('strict','mem0')]
        group = []
        for r in rows:
            i = r['id']
            item = {k:r[k] for k in ('id','arm','kind','question','gold_answer','context_ids',
                                      'cross_session','final_complete','final_recall')}
            item.update(answer=readers[i]['content'], prompt_tokens=readers[i]['usage'].get('prompt_tokens'),
                        strict=qa.retrieval.replay.parse_verdict(strict[i]['content']),
                        mem0=qa.parse_json(mem0[i]['content'])['label'])
            group.append(item)
        results.extend(group)
        metrics[arm] = dict(n=len(group), strict=sum(r['strict']=='Correct' for r in group),
            mem0=sum(r['mem0']=='CORRECT' for r in group),
            labeled=sum(r['final_complete'] is not None for r in group),
            complete=sum(bool(r['final_complete']) for r in group),
            recall=mean(r['final_recall'] for r in group if r['final_recall'] is not None))
        m1.write_atomic(output/'per_question.jsonl', map(m1.json_line, results))
        save(output/'metrics.json', metrics)
    if 'c' in arms:
        save(output/'summary.json', qa.summarize(results))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['build','retrieve','qa'])
    p.add_argument('root', type=Path)
    p.add_argument('--data', type=Path)
    p.add_argument('--env', type=Path, default=Path('E:/.env'))
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--wait', action='store_true', help='Wait for each retrieval arm before QA')
    args = p.parse_args()
    root = args.root.resolve()
    path = root/'cohort.json'
    if args.data:
        if args.stage != 'build' or path.exists():
            p.error('Choose a new root for a fresh build')
        raw = json.loads(args.data.read_text('utf8'))[0]
        assert raw['sample_id'] == 'conv-26'
        indices = [i for i,q in enumerate(raw['qa']) if q['category'] in (1,2,3,4)]
        assert len(indices) == 152
        for d in ['spans','locomo_m1']:
            (root/d).mkdir(parents=True)
        save(path, {'LoCoMo':dict(path=str(args.data.resolve()), conversations=[
            dict(user_id=0,sample_id=raw['sample_id'],qa_indices=indices)]),
            'sha256':hashlib.sha256(args.data.read_bytes()).hexdigest()})
    cohort = json.loads(path.read_text('utf8'))
    if hashlib.sha256(Path(cohort['LoCoMo']['path']).read_bytes()).hexdigest() != cohort['sha256']:
        raise ValueError('Dataset changed')
    m1.ARCHIVES['locomo'] = (str(root/'spans'),)
    if args.stage == 'build':
        build(root, cohort, client(args.env), args.workers)
    elif args.stage == 'retrieve':
        retrieve(root)
    else:
        qa_run(root, client(args.env), args.workers, args.wait)


if __name__ == '__main__':
    main()
