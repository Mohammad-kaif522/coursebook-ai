import os,sys,time,json,resource,getpass,types
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
mode=sys.argv[1]
assert mode in ('baseline','release')
app=types.ModuleType('candidate')
app.__file__=str(Path('app.py').resolve())
exec(Path('evaluation/baseline.txt' if mode=='baseline' else 'app.py').read_text(),app.__dict__)
if not os.getenv('GROQ_API_KEY'):
    os.environ['GROQ_API_KEY']=getpass.getpass('Groq API key: ')
assert os.getenv('GROQ_API_KEY')
client=app.app.test_client()
out=Path('evaluation/'+mode+'.json')
data=[]
for n,line in enumerate(Path('evaluation/questions.txt').read_text().splitlines(),1):
    q,gold,p=line.split('|')
    start=time.perf_counter()
    for attempt in range(4):
        d=client.post('/ask',json={'question':q}).get_json()
        if '429' not in d.get('error',''):break
        time.sleep(15)
    elapsed=time.perf_counter()-start
    assert not d.get('cached')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)
    data.append(dict(id=n,question=q,expected=gold,page=p,seconds=round(elapsed,3),peakMiB=round(rss,1),**d))
    out.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print(n,d.get('error','ok'),flush=True)
