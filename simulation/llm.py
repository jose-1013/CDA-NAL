import json, urllib.request
from concurrent.futures import ThreadPoolExecutor

import os
URL, MODEL = os.environ.get('OLLAMA_URL', 'http://localhost:11434/api/chat'), 'qwen2.5:32b'
STATS = dict(calls=0, in_tok=0, out_tok=0, sec=0.0, errors=0)

def chat(system, user, temperature=0.2, retries=2):
    """JSON으로 답을 받아 dict로 반환. 실패하면 {'_error': ...}"""
    body = dict(model=MODEL, stream=False, format='json',
                options=dict(temperature=temperature, num_ctx=8192),
                messages=[dict(role='system', content=system), dict(role='user', content=user)])
    err = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
            r = json.load(urllib.request.urlopen(req, timeout=300))
            STATS['calls'] += 1; STATS['in_tok'] += r.get('prompt_eval_count', 0)
            STATS['out_tok'] += r.get('eval_count', 0); STATS['sec'] += r.get('total_duration', 0) / 1e9
            return json.loads(r['message']['content'])
        except Exception as e:
            err = e; STATS['errors'] += 1
    return {'_error': str(err)}

def chat_many(jobs):
    """jobs: [(system, user), ...] 를 동시에 호출"""
    with ThreadPoolExecutor(max(1, len(jobs))) as ex:
        return list(ex.map(lambda j: chat(*j), jobs))
