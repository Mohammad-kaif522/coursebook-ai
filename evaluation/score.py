"""Turn raw runs plus human-readable reviews into results CSVs and a before/after summary.

    python evaluation/score.py            # scores every run that has a review file

Metrics
  accuracy            mean correctness score (1 correct, 0.5 partly correct, 0 wrong) over questions the API answered
  pass rate           share with correctness 1, groundedness 1 and no hallucination
  completeness        share of the pre-registered fact patterns found in the answer (automatic; supports the review, never replaces it)
  groundedness        mean reviewer score: every claim is supported by the PDF (1), minor slip (0.5), unsupported (0)
  hallucination rate  share of answers containing an invented or contradictory claim
  false refusal rate  share of in-document questions answered with "not found"
  OOD rejection       share of out-of-document questions correctly declined
  citation accuracy   share of answered in-document questions citing at least one page from every required page group
  API failure rate    failed attempts / all attempts. Questions never answered are reported as unanswered, not as passes
"""
import csv, json, re, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent
gold = {n: [json.loads(l) for l in (HERE/'dataset'/f'{n}.jsonl').read_text(encoding='utf-8').splitlines()] for n in ('heldout', 'dev')}
FIELDS = ['Question ID', 'Category', 'Question', 'Expected answer', 'Actual answer', 'Expected PDF pages', 'Retrieved PDF pages', 'Cited PDF pages',
          'Correctness', 'Groundedness', 'Completeness (auto)', 'Latency s', 'Hallucination', 'Pass/Fail', 'Explanation']
REFUSAL = re.compile(r"couldn.t find|doesn't contain enough|does not contain enough", re.I)
summary = []
for path in sorted((HERE/'runs').glob('*-*.jsonl')):
    run, dataset = path.stem.rsplit('-', 1)
    got = {r['id']: r for r in map(json.loads, path.read_text(encoding='utf-8').splitlines())}
    review_path = HERE/'reviews'/(path.stem+'.json')
    review = json.loads(review_path.read_text(encoding='utf-8')) if review_path.exists() else {}
    rows, scored, lat, warm = [], [], [], []
    attempts = failures = tokens = 0
    for g in gold[dataset]:
        r = got.get(g['id'])
        turn = r['turns'][-1] if r else None
        base = [g['id'], g['category'], ' -> '.join(g['turns']), g['expected']]
        pages = ' + '.join('/'.join(map(str, p)) for p in g['pages']) or 'none'
        if r:
            attempts += r['api_failures']+len(r['turns']); failures += r['api_failures']
            tokens += sum(t.get('tokens') or 0 for t in r['turns'])
        if not r or r.get('error') or turn['answer'] is None:
            rows.append(base+['(no answer: API unavailable)', pages, '', '', '', '', '', '', '', 'UNANSWERED', 'Not counted as a pass'])
            continue
        a, cited = turn['answer'], [s['page'] for s in turn['sources']]
        done = sum(bool(re.search(f, a, re.I)) for f in g['facts'])/len(g['facts']) if g['facts'] else None
        lat.append(turn['seconds'])
        rv = review.get(g['id'])
        correct, ground, hall, why = rv if rv else ('', '', '', 'Awaiting review')
        ok = rv and correct == 1 and ground == 1 and not hall
        rows.append(base+[a, pages, ', '.join(map(str, turn.get('retrieved') or [])), ', '.join(map(str, cited)), correct, ground, '' if done is None else round(done, 2),
                          turn['seconds'], '' if not rv else 'Yes' if hall else 'No', 'Pass' if ok else 'Fail' if rv else 'REVIEW', why])
        if rv:
            scored.append(dict(g=g, correct=correct, ground=ground, hall=hall, ok=ok, done=done, refused=bool(REFUSAL.search(a)),
                               cite=all(set(p) & set(cited) for p in g['pages']) if g['pages'] else None))
    with (HERE/f'results-{path.stem}.csv').open('w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerows([FIELDS]+rows)
    mean = lambda x: round(statistics.mean(x), 3) if x else None
    ind = [s for s in scored if s['g']['pages']]
    ood = [s for s in scored if not s['g']['pages']]
    summary.append({'run': run, 'dataset': dataset, 'questions': len(gold[dataset]), 'answered': len(lat), 'reviewed': len(scored),
                    'accuracy': mean([s['correct'] for s in scored]), 'pass rate': mean([bool(s['ok']) for s in scored]),
                    'completeness': mean([s['done'] for s in scored if s['done'] is not None]), 'groundedness': mean([s['ground'] for s in scored]),
                    'hallucination rate': mean([bool(s['hall']) for s in scored]), 'false refusal rate': mean([s['refused'] for s in ind]),
                    'OOD rejection': mean([s['correct'] == 1 for s in ood]), 'citation accuracy': mean([s['cite'] for s in ind if not s['refused']]),
                    'latency mean': mean(lat), 'latency median': round(statistics.median(lat), 3) if lat else None,
                    'latency p95': round(sorted(lat)[max(0, int(.95*len(lat)+.999)-1)], 3) if lat else None,
                    'API failure rate': round(failures/attempts, 3) if attempts else None, 'tokens reported': tokens or None})
(HERE/'summary.json').write_text(json.dumps(summary, indent=1))
if summary:
    for k in summary[0]:
        print(f'{k:22}', *(f'{str(s[k]):>16}' for s in summary))
