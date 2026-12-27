"""Development-only comparison of embedding models (course-level Recall@k on retrieval_dev.tsv)."""
import hashlib, sys, time
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import semantic
from curriculum import Curriculum
def add(name, repo, pooling, prefix):
    files = {}
    rev = requests.get(f'https://huggingface.co/api/models/{repo}', timeout=60).json()['sha']
    folder = semantic.CACHE/name; folder.mkdir(parents=True, exist_ok=True)
    for f in ('tokenizer.json', 'onnx/model_quantized.onnx'):
        p = folder/Path(f).name
        if not p.exists():
            p.write_bytes(requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{f}', timeout=600).content)
        files[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    semantic.MODELS[name] = dict(repo=repo, revision=rev, pooling=pooling, prefix=prefix, files=files)
    print(name, rev, files, sum((folder/Path(f).name).stat().st_size for f in files)//10**6, 'MB')
add('bge-small', 'Xenova/bge-small-en-v1.5', 'cls', 'Represent this sentence for searching relevant passages: ')
add('e5-small', 'Xenova/e5-small-v2', 'mean', 'query: ')
add('gte-small', 'Xenova/gte-small', 'mean', '')
passages = Curriculum(ROOT/'curriculum.pdf').passages()
qs = [l.split('\t') for l in (ROOT/'evaluation/dataset/retrieval_dev.tsv').read_text().splitlines()]
for name in ('minilm', 'bge-small', 'e5-small', 'gte-small'):
    enc = semantic.Encoder(name); t = time.time()
    children, parents, vec, _ = semantic.build(ROOT/'curriculum.pdf', passages, enc); built = time.time()-t
    t = time.time(); ranks = []
    for q, gold in qs:
        seen = []
        for i in np.argsort(-(vec @ enc.query(q))):
            c = passages[parents[i]]['code']
            if c and c not in seen: seen.append(c)
            if len(seen) >= 20: break
        ranks.append(next((k for k, c in enumerate(seen, 1) if c in gold.split(',')), 99))
    r = np.array(ranks)
    print(f"{name:10} R@1 {np.mean(r<=1):.3f} R@3 {np.mean(r<=3):.3f} R@5 {np.mean(r<=5):.3f} MRR {np.mean(np.where(r<99,1/r,0)):.3f} build {built:.0f}s query {(time.time()-t)/len(qs)*1000:.0f}ms children {len(children)}")
