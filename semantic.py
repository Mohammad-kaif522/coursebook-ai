"""Local sentence embeddings (ONNX Runtime, CPU) and the persistent vector index."""
import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
from tokenizers import Tokenizer

CACHE = Path(__file__).resolve().parent/'.cache'

# Every file is pinned to a commit and a SHA-256 digest, so a download cannot change silently.
MODELS = {
    'minilm': dict(
        repo='Xenova/all-MiniLM-L6-v2', revision='751bff37182d3f1213fa05d7196b954e230abad9', pooling='mean', prefix='',
        files={'tokenizer.json': 'da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0',
               'onnx/model_quantized.onnx': 'afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1'}),
}
MODEL = os.getenv('EMBEDDING_MODEL', 'minilm')
BATCH = 8                               # small batches keep first-run memory low
MAX_TOKENS, OVERLAP = 200, 40          # child window; MiniLM truncates beyond 256 word pieces


def asset(name, digest, spec, folder):
    path = folder/Path(name).name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError('Embedding file checksum mismatch')
        tmp = path.with_suffix('.part')
        tmp.write_bytes(response.content)
        tmp.replace(path)
    return str(path)


class Encoder:
    def __init__(self, name=MODEL):
        spec = MODELS[name]
        folder = CACHE/name
        folder.mkdir(exist_ok=True, parents=True)
        paths = {f: asset(f, d, spec, folder) for f, d in spec['files'].items()}
        self.name, self.spec = name, spec
        self.tok = Tokenizer.from_file(paths['tokenizer.json'])
        self.tok.no_padding()
        self.tok.no_truncation()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        opts.enable_cpu_mem_arena = False          # keeps peak memory flat while indexing
        model = next(p for f, p in paths.items() if f.endswith('.onnx'))
        self.session = ort.InferenceSession(model, opts, providers=['CPUExecutionProvider'])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self._queries, self._lock = OrderedDict(), threading.Lock()

    def embed(self, texts):
        """Unit-length vectors, so a dot product is the cosine similarity."""
        ids = [self.tok.encode(t).ids[:256] for t in texts]
        x = np.zeros((len(ids), max(map(len, ids))), np.int64)
        mask = np.zeros_like(x)
        for i, line in enumerate(ids):
            x[i, :len(line)] = line
            mask[i, :len(line)] = 1
        feed = dict(input_ids=x, attention_mask=mask, token_type_ids=np.zeros_like(x))
        states = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        if self.spec['pooling'] == 'cls':
            vectors = states[:, 0]
        else:
            weights = mask[:, :, None].astype(np.float32)
            vectors = (states*weights).sum(axis=1)/np.maximum(weights.sum(axis=1), 1)
        return vectors/np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)

    def query(self, text):
        with self._lock:
            if text in self._queries:
                self._queries.move_to_end(text)
                return self._queries[text]
        vector = self.embed([self.spec['prefix']+text])[0]
        with self._lock:
            self._queries[text] = vector
            while len(self._queries) > 512:
                self._queries.popitem(last=False)
        return vector

    def windows(self, text):
        """Child windows that end at an item or sentence boundary whenever one is available."""
        offsets = self.tok.encode(text, add_special_tokens=False).offsets
        if len(offsets) <= MAX_TOKENS:
            return [text]
        out, start = [], 0
        while start < len(offsets):
            end = min(len(offsets), start+MAX_TOKENS)
            if end < len(offsets):
                for j in range(end, start+MAX_TOKENS//2, -1):
                    before = text[max(0, offsets[j][0]-3):offsets[j][0]]
                    if '\n' in before or re.search(r'(?:[.;:]| [–-]{1,2}) $', before):
                        end = j
                        break
            out.append(text[offsets[start][0]:offsets[end-1][1]])
            if end == len(offsets):
                break
            start = max(end-OVERLAP, start+1)
        return out


def build(pdf, passages, encoder):
    """Embed child windows of every passage. The cache key covers PDF, passages, model and chunking."""
    children, parents = [], []
    for i, p in enumerate(passages):
        for w in encoder.windows(p['text']):
            children.append(f"{p['course']}. {p['section']}. {w}")
            parents.append(i)
    signature = json.dumps([encoder.spec, MAX_TOKENS, OVERLAP, children], ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256(Path(pdf).read_bytes()+signature.encode()).hexdigest()[:32]
    path = CACHE/f'index-{key}.npz'
    vectors = None
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                vectors = data['vectors']
            if vectors.shape[0] != len(children) or not np.isfinite(vectors).all():
                vectors = None
        except (OSError, ValueError, KeyError):
            vectors = None                          # a damaged cache file is simply rebuilt
    if vectors is None:
        print(f'Building the search index for {len(children)} passages (first run only)...', flush=True)
        order = sorted(range(len(children)), key=lambda i: len(children[i]))
        vectors = None
        for k in range(0, len(order), BATCH):
            batch = encoder.embed([children[i] for i in order[k:k+BATCH]]).astype(np.float32)
            if vectors is None:
                vectors = np.zeros((len(children), batch.shape[1]), np.float32)
            vectors[order[k:k+BATCH]] = batch
        CACHE.mkdir(exist_ok=True)
        tmp = path.with_suffix(f'.{os.getpid()}.npz')
        np.savez(tmp, vectors=vectors)
        tmp.replace(path)
        for old in CACHE.glob('index-*.npz'):
            if old != path and '.' not in old.stem:
                try:
                    old.unlink()
                except OSError:
                    pass
    return children, np.array(parents), vectors, key
