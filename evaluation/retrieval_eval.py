"""Retrieval quality without any language model or API quota.

    python evaluation/retrieval_eval.py new heldout
    python evaluation/retrieval_eval.py old heldout --app /path/to/copy/of/original

Recall@k   mean share of a question's required page groups found among the first k evidence passages
MRR        mean of 1/rank of the first passage from any required page group
Out-of-document questions have no gold page and are left out. Follow-ups are scored on their last turn.
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('system', choices=['new', 'old'])
ap.add_argument('dataset', choices=['heldout', 'dev'])
ap.add_argument('--app', default=str(ROOT))
ap.add_argument('--verbose', action='store_true')
args = ap.parse_args()
os.environ['GROQ_API_KEY'] = ''
sys.path.insert(0, args.app)
rows = [json.loads(l) for l in (ROOT/'evaluation/dataset'/(args.dataset+'.jsonl')).read_text(encoding='utf-8').splitlines()]
if args.system == 'new':
    import answering
    from lookups import lookup
    engine = answering.create(Path(args.app)/'curriculum.pdf')
    def evidence(turns, sid):
        for q in turns:
            st, _, bare = engine.contextualise(engine.ret.normalise(q), engine.sessions.history(sid))
            hit = lookup(engine.cur, st, engine.ret.entities(st), engine.ret.group_refs(st))
            found = hit['sources'] if hit else [] if bare else engine.evidence(st)[0]
            engine.sessions.add(sid, dict(question=st, subjects=engine.subjects(st, dict(sources=found))))
        return [set(p['pages']) for p in found]
else:
    os.chdir(args.app)
    import app as old
    def evidence(turns, sid):
        q = turns[-1]                       # the original app had no conversation memory
        hit = old.course_comparison(q, old.rows) or old.semester_totals(q, old.catalog) or old.course_credits(q, old.catalog) or old.lookup_code(q, old.catalog) or old.labs_by_credit(q, old.catalog)
        return [{p['page']} for p in (hit['sources'] if hit else old.retrieve(q))]
out, by_cat, times = [], {}, []
for r in rows:
    if not r['pages']:
        continue
    t = time.perf_counter(); got = evidence(r['turns'], 'eval-'+r['id']+'-xxxx'); times.append(time.perf_counter()-t)
    rec = {k: sum(any(set(g) & p for p in got[:k]) for g in r['pages'])/len(r['pages']) for k in (1, 3, 5, 99)}
    rank = next((i for i, p in enumerate(got, 1) if any(set(g) & p for g in r['pages'])), None)
    out.append((rec, 1/rank if rank else 0)); by_cat.setdefault(r['category'], []).append(rec[5])
    if args.verbose and rec[99] < 1:
        print('  incomplete', r['id'], r['turns'][-1], r['pages'], [sorted(p) for p in got])
s = dict(system=args.system, dataset=args.dataset, questions=len(out), **{f'recall@{k}': round(statistics.mean(o[0][k] for o in out), 3) for k in (1, 3, 5)},
         recall_all_evidence=round(statistics.mean(o[0][99] for o in out), 3), mrr=round(statistics.mean(o[1] for o in out), 3),
         mean_ms=round(1000*statistics.mean(times), 1), recall5_by_category={k: round(statistics.mean(v), 3) for k, v in by_cat.items()})
print(json.dumps(s, indent=1))
(ROOT/'evaluation/runs'/f'retrieval-{args.system}-{args.dataset}.json').write_text(json.dumps(s, indent=1))
