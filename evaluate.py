"""Ask a running Coursebook server every question in a dataset and store raw answers.

    python evaluate.py heldout after            # writes evaluation/runs/after-heldout.jsonl
    python evaluate.py dev after --url http://127.0.0.1:8765

Works over plain HTTP, so the same script measures the old and new versions.
Resumable: questions already answered in the output file are skipped. API failures
are recorded as failures; they are never counted as answers.
"""
import argparse, hashlib, json, time, urllib.error, urllib.request, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent/'evaluation'
ap = argparse.ArgumentParser()
ap.add_argument('dataset', choices=['heldout', 'dev'])
ap.add_argument('run')
ap.add_argument('--url', default='http://127.0.0.1:8765')
ap.add_argument('--pause', type=float, default=0, help='seconds between questions (free-tier pacing)')
ap.add_argument('--retries', type=int, default=6)
ap.add_argument('--only', default='')
args = ap.parse_args()

path = HERE/'dataset'/(args.dataset+'.jsonl')
if args.dataset == 'heldout':
    frozen = (HERE/'dataset'/'heldout.sha256').read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen, 'Held-out set was modified after freezing'
rows = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
if args.only:
    rows = [r for r in rows if r['id'] in args.only.split(',')]
(HERE/'runs').mkdir(exist_ok=True)
out = HERE/'runs'/f'{args.run}-{args.dataset}.jsonl'
done = {}
if out.exists():
    done = {r['id']: r for r in map(json.loads, out.read_text(encoding='utf-8').splitlines())}

def post(payload):
    req = urllib.request.Request(args.url+'/ask', json.dumps(payload).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except ValueError:
            return e.code, {'error': 'HTTP %d' % e.code}

for r in rows:
    if r['id'] in done and not done[r['id']].get('error'):
        continue
    sid = uuid.uuid4().hex
    turns, failures = [], 0
    for q in r['turns']:
        for attempt in range(args.retries):
            t = time.perf_counter()
            status, d = post({'question': q, 'session': sid})
            seconds = time.perf_counter()-t
            degraded = d.get('kind') == 'degraded'          # evidence shown because the API failed: not an answer
            if status < 500 and status != 429 and not degraded:
                break
            failures += 1
            if attempt+1 < args.retries:
                time.sleep(min(90, 15*(attempt+1)))
        if degraded:
            d['error'] = d.get('reason') or 'degraded'
        turns.append(dict(question=q, status=status, seconds=round(seconds, 3), answer=d.get('answer'), error=d.get('error'),
                          cached=d.get('cached'), interpreted=d.get('interpreted'), kind=d.get('kind'), tokens=d.get('tokens'),
                          retrieved=d.get('retrieved'),
                          sources=[{k: s.get(k) for k in ('id', 'page', 'course', 'text')} for s in d.get('sources') or []]))
    done[r['id']] = dict(id=r['id'], turns=turns, api_failures=failures, error=turns[-1]['error'])
    out.write_text('\n'.join(json.dumps(v, ensure_ascii=False) for v in done.values())+'\n', encoding='utf-8')
    print(r['id'], turns[-1]['status'], turns[-1]['seconds'], 'failures', failures, flush=True)
    time.sleep(args.pause)
