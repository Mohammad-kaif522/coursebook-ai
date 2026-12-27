"""Compile reviewed scores without asking a model to grade itself."""
import csv,json,statistics
from pathlib import Path
root=Path(__file__).parent/'evaluation'
out=[]
for mode in ['baseline','updated','credit-parser','release']:
    rows=json.loads((root/(mode+'.json')).read_text())
    assert len(rows)==25
    notes=json.loads((root/(mode+'-review.json')).read_text())
    scores=[]
    for row in rows:
        n=row['id']
        category='Easy' if n<=10 else 'Hard' if n<=20 else 'Absent'
        pages=', '.join(str(h['page']) for h in row['sources'])
        score,unsupported,reason=notes[str(n)]
        scores.append(score)
        out.append([mode,n,category,row['question'],row['expected'],row['page'],row['answer'],pages,score,unsupported,reason,row['seconds'],row['peakMiB']])
    times=[r['seconds'] for r in rows]
    print(mode,sum(scores),sum(scores[:10]),sum(scores[10:20]),sum(scores[20:]),'unsupported',sum(r[1] for r in notes.values()),'mean',round(statistics.mean(times),3),'median',statistics.median(times),'peak',rows[-1]['peakMiB'])
with (root/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['Run','ID','Difficulty','Question','Reference','Reference PDF page','Actual answer','Cited PDF pages','Pass','Unsupported claim','Review','Seconds incl retries','Peak RSS so far (MiB)'])
    w.writerows(out)
