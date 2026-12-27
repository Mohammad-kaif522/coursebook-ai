"""Query understanding and hybrid retrieval over the parsed curriculum.

question -> normalise -> resolve named courses/semesters -> split comparisons ->
dense + BM25 per sub-query -> reciprocal rank fusion -> feature rerank -> evidence budget
"""
import difflib
import re
import threading
from collections import Counter, OrderedDict

import numpy as np
from rank_bm25 import BM25Okapi

from curriculum import ROMAN, SECTION_NAME, fact_line

STOP = set('''a an and are as at be been being but by can could did do does for from had has have how i if in into is it its may me
my of on or our shall should so some such than that the their them then there these they this those to up was we were what when
where which who whom whose why will with would you your about according per also any all please tell give explain describe
discuss list show say says said know want like need get us let using use used between compare comparison compared difference differences different
differ differs versus vs contrast distinguish syllabus curriculum document pdf anna university regulation regulations programme program
course courses subject subjects paper papers class classes topic topics cover covers covered covering teach teaches taught teaching
learn learning learns study studied studies student students contain contains included include includes mention mentioned
simple language words detail details briefly brief much many more most less one two both each every help good best suitable relevant role'''.split())
KEEP = {'learning'}      # content word inside titles such as "Machine Learning"

ACRONYMS = {
    'ml': 'machine learning', 'dl': 'deep learning', 'ai': 'artificial intelligence', 'nlp': 'natural language processing',
    'cnn': 'convolutional neural network', 'rnn': 'recurrent neural network', 'gan': 'generative adversarial network',
    'dnn': 'deep neural network', 'ann': 'artificial neural network', 'os': 'operating systems', 'dbms': 'database design and management',
    'cn': 'computer networks', 'iot': 'internet of things iot', 'daa': 'design and analysis of algorithms',
    'dsa': 'data structures design', 'ds': 'data structures design', 'cv': 'computer vision', 'hrm': 'human resource management',
    'tqm': 'total quality management', 'rpa': 'robotic process automation', 'sdn': 'software defined networks',
    'eda': 'exploratory data analysis', 'svm': 'support vector machine', 'pca': 'principal component analysis',
    'knn': 'k nearest neighbour knn', 'ar': 'augmented reality', 'vr': 'virtual reality', 'hve': 'human values and ethics',
    'bda': 'big data analytics', 'oops': 'object oriented programming', 'lab': 'laboratory', 'labs': 'laboratory',
    'maths': 'mathematics', 'stats': 'statistics', 'sem': 'semester', 'gis': 'geographical information system',
    'ds&a': 'data science and analytics', 'evs': 'environmental sciences and sustainability',
}
TITLE_ACRONYMS = {'ml', 'dl', 'ai', 'os', 'dbms', 'cn', 'daa', 'dsa', 'hrm', 'tqm', 'rpa', 'sdn', 'hve', 'bda', 'gis', 'evs', 'cv', 'lab', 'labs', 'sem'}

HINGLISH = {
    'kya': 'what', 'kaunsa': 'which', 'kaunse': 'which', 'kaunsi': 'which', 'konsa': 'which', 'konse': 'which', 'konsi': 'which', 'kaun': 'which', 'kon': 'which',
    'kitna': 'how many', 'kitne': 'how many', 'kitni': 'how many', 'kab': 'when', 'kahan': 'where', 'kaha': 'where', 'kaise': 'how',
    'kyun': 'why', 'kyu': 'why', 'mein': 'in', 'mai': 'in', 'hai': 'is', 'hain': 'are', 'hota': '', 'hoti': '', 'hote': '', 'hoga': 'will be', 'ka': 'of', 'ki': 'of', 'ke': 'of', 'ko': 'to',
    'se': 'from', 'aur': 'and', 'ya': 'or', 'padhaya': 'taught', 'padhai': 'taught', 'padhate': 'taught', 'padhna': 'study', 'padhu': 'study', 'padhun': 'study',
    'jata': '', 'jaata': '', 'jati': '', 'jate': '', 'sikhaya': 'taught', 'seekhna': 'learn', 'sikhna': 'learn', 'batao': 'explain', 'bataye': 'explain', 'bataiye': 'explain', 'samjhao': 'explain', 'samjhaiye': 'explain',
    'bare': 'about', 'baare': 'about', 'fark': 'difference', 'farak': 'difference', 'antar': 'difference', 'beech': 'between', 'dono': 'both',
    'iska': 'its', 'iske': 'its', 'iski': 'its', 'uska': 'its', 'uske': 'its', 'isme': 'in it', 'ismein': 'in it', 'usme': 'in it', 'ye': 'it', 'yeh': 'it', 'wo': 'it', 'woh': 'it',
    'zyada': 'more', 'jyada': 'more', 'kam': 'less', 'chahiye': 'should', 'liye': 'for', 'karna': 'do', 'mujhe': 'i', 'main': 'i', 'hu': 'am', 'hoon': 'am', 'nahi': 'not', 'vishay': 'subject',
    'banane': 'build', 'banana': 'build', 'wala': '', 'wale': '', 'sabhi': 'all', 'saare': 'all',
}
HINGLISH_STRONG = set('kya kaunsa kaunse kaunsi konsa konse konsi kitna kitne kitni mein hai hain batao bataye bataiye samjhao samjhaiye padhaya padhna iska iske iski uska uske isme ismein dono fark farak antar chahiye mujhe sikhna seekhna zyada jyada baare'.split())

ORDINALS = {w: i+1 for i, w in enumerate('first second third fourth fifth sixth seventh eighth'.split())}
ORDINALS.update({f'{i}{s}': i for i, s in zip(range(1, 9), ['st', 'nd', 'rd']+['th']*5)})


def plain(s):
    """Lower case, separators normalised, course codes joined (AD 3501 -> ad3501)."""
    s = s.lower().replace('&', ' and ').replace('’', "'")
    s = re.sub(r"'s\b", '', s)
    s = re.sub(r'\b([a-z]{2,3})[\s-]+(\d{4})\b', r'\1\2', s)
    s = re.sub(r'\b([a-z]{3})[\s-]+(\d{3})\b', lambda m: m[1]+m[2] if m[1] not in STOP else m[0], s)
    return ' '.join(re.sub(r"[^a-z0-9.+' ]+", ' ', s).replace("'", '').split())


def stem(w):
    if len(w) > 4 and not w.isdigit():
        for a, b in (('ies', 'y'), ('sses', 'ss'), ('ing', ''), ('ed', ''), ('s', '')):
            if w.endswith(a) and len(w)-len(a) >= 4 and not w.endswith(('ss', 'us', 'is')):
                return w[:-len(a)]+b
    return w


def tokens(s):
    s = plain(s)
    s = re.sub(r'\bback propagation\b', 'backpropagation', s)
    s = re.sub(r'\bmap reduce\b', 'mapreduce', s)
    words = re.findall(r'[a-z0-9]+', s)
    return [stem(w) for w in words if w not in STOP or w in KEEP]


# Fusion weights, chosen on evaluation/dataset/retrieval_dev.tsv (see docs/ARCHITECTURE.md).
WEIGHTS = dict(sparse=.4, rank=.30, dense=.50, cover=.10, course=.10)


class Retriever:
    def __init__(self, curriculum, passages, children, parents, vectors, encoder):
        self.cur, self.passages, self.parents, self.vectors, self.encoder = curriculum, passages, parents, vectors, encoder
        docs = [tokens(p['course']+' '+p['course']+' '+p['section']+' '+p['text']) for p in passages]
        self.bm25 = BM25Okapi(docs, k1=1.4, b=.6)
        self.vocab = [set(d) for d in docs]
        df = Counter(w for v in self.vocab for w in v)
        self.idf = {w: np.log(1+len(docs)/n) for w, n in df.items()}
        # One centroid per course says what the course as a whole is about.
        self.course_of, names = np.zeros(len(passages), int), {}
        for i, p in enumerate(passages):
            self.course_of[i] = names.setdefault(p['course'], len(names))
        centroid = np.zeros((len(names), vectors.shape[1]), np.float32)
        np.add.at(centroid, self.course_of[parents], vectors)
        self.centroid = centroid/np.maximum(np.linalg.norm(centroid, axis=1, keepdims=True), 1e-8)
        self.by_code = {}
        for i, p in enumerate(passages):
            if p['code']:
                self.by_code.setdefault(p['code'], []).append(i)
        self.groups = {p['course']: i for i, p in enumerate(passages) if p['kind'] in ('table', 'summary')}
        # Titles from both the tables and the detailed pages, normalised, longest first.
        titles = {}
        for code, rec in curriculum.by_code.items():
            names = {e['title'] for e in rec['entries']}
            if rec['detail']:
                names.add(rec['detail']['title'])
            for n in names:
                titles.setdefault(plain(n), set()).add(code)
        self.titles = sorted(titles.items(), key=lambda kv: -len(kv[0]))
        words = Counter()
        for p in passages:
            words.update(re.findall(r'[a-z]{3,}', plain(p['course']+' '+p['section']+' '+p['text'])))
        self.words = {w for w, n in words.items() if n >= 3}       # safe targets for spelling correction
        self.title_words = {w for t, _ in self.titles for w in t.split() if len(w) > 3}
        self.known = (set(words) | STOP | set(ACRONYMS) | set(HINGLISH) | set(ORDINALS) |
                      set('semester credits credit hello thanks fees salary password admission wifi'.split()))
        self._cache, self._lock = OrderedDict(), threading.Lock()

    # ---------------------------------------------------------------- understanding

    def normalise(self, question):
        """Spelling, Hinglish and spacing clean-up. Returns readable text, never invents content words."""
        q = ' '.join(question.split())
        words = re.findall(r"[A-Za-z']+", q.lower())
        if any(w in HINGLISH_STRONG for w in words):
            q = re.sub(r"[A-Za-z]+", lambda m: HINGLISH.get(m[0].lower(), m[0]), q)
            q = ' '.join(q.split())

        shouting = q.upper() == q

        def fix(m):
            w = m[0]
            low = w.lower()
            if len(low) < 4 or w.isupper() and not shouting or low in self.known or stem(low) in self.known or low.rstrip('s') in self.known:
                return w
            for pool, cutoff in ((self.title_words, .8), (STOP, .75), (self.words, .86)):
                hit = difflib.get_close_matches(low, [x for x in pool if abs(len(x)-len(low)) < 3], 1, cutoff)
                if hit:
                    return hit[0]
            return w
        return re.sub(r"\b[A-Za-z]{4,}\b(?!\d)", fix, q)

    def entities(self, question):
        """Courses named by code or full title, in order of appearance: [(position, end, code, mention)]."""
        q = plain(question)
        found, taken = [], [False]*len(q)
        expanded, offset = q, None
        for m in re.finditer(r'\b[a-z]{2,3}\d{3,4}\b', q):
            code = m[0].upper()
            if code in self.cur.by_code:
                found.append((m.start(), m.end(), code, m[0]))
                taken[m.start():m.end()] = [True]*len(m[0])
        # Expand title acronyms while keeping a map back to positions.
        parts, pos = [], []
        for m in re.finditer(r'\S+', q):
            w = m[0].strip('.')
            full = ACRONYMS[w] if w in TITLE_ACRONYMS else w
            for piece in full.split():
                parts.append(piece)
                pos.append((m.start(), m.start()+len(w)))
        for title, codes in self.titles:
            t = title.split()
            for i in range(len(parts)-len(t)+1):
                if parts[i:i+len(t)] == t or [x.rstrip('s') for x in parts[i:i+len(t)]] == [x.rstrip('s') for x in t]:
                    a, b = pos[i][0], pos[i+len(t)-1][1]
                    if any(taken[a:b]):
                        continue
                    for code in sorted(codes, key=lambda c: list(self.cur.by_code).index(c)):
                        found.append((a, b, code, q[a:b]))
                    taken[a:b] = [True]*(b-a)
        found.sort(key=lambda f: f[0])
        out, seen = [], set()
        for f in found:
            if f[2] not in seen:
                seen.add(f[2])
                out.append(f)
        return out

    def group_refs(self, question):
        """Semester / vertical / elective tables that the question names."""
        q = plain(question)
        q = re.sub(r'\bsem\b', 'semester', q)
        labels = []
        nums = []
        number = r'(viii|vii|vi|iv|iii|ii|i|v|[1-8]|'+'|'.join(ORDINALS)+r')'
        for m in re.finditer(r'\bsemesters?\s+((?:'+number+r'\b(?:\s+and\s+|\s+or\s+|\s+vs\.?\s+|\s+to\s+|\s*/\s*|\s+)?)+)', q+' '):
            nums += re.findall(r'\b'+number+r'\b', m[1])
        nums += [m[1] for m in re.finditer(r'\b('+'|'.join(ORDINALS)+r')\s+semester', q)]
        nums += [n for m in re.finditer(r'\b('+'|'.join(ORDINALS)+r')\s+and\s+('+'|'.join(ORDINALS)+r')\s+semester', q) for n in m.groups()]
        for m in re.finditer(r'\b(first|second|third|final|fourth|1st|2nd|3rd|4th)\s+year\b(?!\s+student)', q):
            y = 4 if m[1] == 'final' else ORDINALS[m[1]]
            nums += [str(2*y-1), str(2*y)]
        for n in nums:
            i = ORDINALS.get(n) or (int(n) if n.isdigit() else ROMAN.index(n.upper())+1)
            labels.append({7: 'Semester VII / VIII', 8: 'Semester VIII / VII'}.get(i, 'Semester '+ROMAN[i-1]))
        minor = 'minor' in q
        for m in re.finditer(r'\bvertical\s+([1-7]|iv|vii|vi|iii|ii|i|v)\b', q):
            n = int(m[1]) if m[1].isdigit() else ROMAN.index(m[1].upper())+1
            prefix = 'Minor Degree Vertical' if minor else 'Professional Elective Vertical'
            labels += [g for g in self.groups if g.startswith(f'{prefix} {n}:')]
        for m in re.finditer(r'\bopen electives?\s+(?:group\s+)?([1-4]|iv|iii|ii|i)\b', q):
            n = m[1].upper() if not m[1].isdigit() else ROMAN[int(m[1])-1]
            labels.append('Open Electives '+n)
        for g in self.groups:
            if ':' in g and plain(g.split(': ')[1]) in q and len(g.split(': ')[1]) > 12 and ('vertical' in q or 'elective' in q or 'minor' in q):
                labels.append(g)
        if re.search(r'\bmandatory\b', q):
            labels += ['Mandatory Courses I', 'Mandatory Courses II']
        if re.search(r'\bmanagement electives?\b|\belectives? management\b', q):
            labels.append('Elective - Management')
        return list(OrderedDict.fromkeys(l for l in labels if l in self.groups))

    def sides(self, question):
        """Split 'difference between A and B' into its sides when they are topics rather than courses."""
        q = plain(question)
        q = re.sub(r'\b(?:according to|as per|as taught in|as covered in|taught in|covered in|in terms of|based on|in the|in this|from the)\b.*$', '', q).strip()
        q = re.sub(r'^in [a-z ]+? compare', 'compare', q)
        m = (re.search(r'\b(?:between|compare|contrast|differentiate|distinguish)\s+(?:the\s+)?(.+)$', q) or
             re.search(r'^(.+?\s(?:vs\.?|versus)\s.+)$', q) or re.search(r'^how (?:does|do|is|are) (.+? differ(?:ent)? from .+)$', q))
        if not m:
            return []
        body = re.sub(r'\bdiffer(?:ent)? from\b|\bversus\b|\bvs\.?(?=\s|$)|\bwith\b|\band\b', '|', m[1])
        parts = [p.strip(' .,') for p in body.split('|')]
        parts = [p for p in parts if p and tokens(p)]
        if not 2 <= len(parts) <= 4:
            return []
        head = parts[-1].split()
        if len(head) > 1:                       # "supervised and unsupervised learning"
            parts = [p if len(p.split()) > 1 or p in ACRONYMS else p+' '+head[-1] for p in parts]
        return parts

    @staticmethod
    def is_comparison(question):
        return bool(re.search(r'(?i)\b(compar\w*|contrast|differ\w*|differentiate|distinguish|versus|vs\.?)\b', question))

    @staticmethod
    def core(question):
        """The need behind 'Which subjects should I take to ...', without the question scaffolding."""
        q = plain(question)
        q = re.sub(r'^(?:(?:please|can you|could you|i want to|i would like to|i d like to|help me|tell me|suggest|recommend|is there an?y?|are there any|do you have an?y?|in|for|to)\s+)+', '', q)
        q = re.sub(r'^(?:which|what|where|any)\s+(?:\w+\s+){0,2}?(?:courses?|subjects?|class(?:es)?|papers?|electives?|labs?)\s+(?:(?:are|is|will|would|should|can|could|do|does|i|we|one|that|which|must|have|to|take|study|learn|choose|pick|help|helps|me|suitable|relevant|useful|best|good|for|in|cover|covers|covering|teach|teaches|teaching|deal|deals|with|about|on|explain|explains|show|shows|becoming|students?)\s+)*', '', q)
        return q if len(q.split()) >= 2 else ''

    # ---------------------------------------------------------------- search

    def search(self, query, codes=None, limit=30):
        """Hybrid ranking of parent passages; scores are comparable within one call only."""
        key = (query, tuple(sorted(codes)) if codes else None)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key][:limit]
        text = plain(query)
        expanded = ' '.join(ACRONYMS.get(w, w) if w not in ('ar', 'os', 'cv', 'ds', 'cn') or w in query.split() or w.upper() in query.split() else w for w in text.split())
        variants = [v for v in OrderedDict.fromkeys([query, expanded, self.core(query)]) if v]
        dense = np.full(len(self.passages), -1.0)
        about = np.full(len(self.centroid), -1.0)
        for v in variants:
            vector = self.encoder.query(v)
            np.maximum.at(dense, self.parents, self.vectors @ vector)
            about = np.maximum(about, self.centroid @ vector)
        words = list(OrderedDict.fromkeys(tokens(text)+tokens(expanded)))
        sparse = self.bm25.get_scores(words) if words else np.zeros(len(self.passages))
        weights = np.array([self.idf.get(w, 6.0) for w in words]) if words else np.zeros(0)
        allowed = None
        if codes:
            allowed = np.zeros(len(self.passages), bool)
            for c in codes:
                allowed[self.by_code.get(c, [])] = True
            dense = np.where(allowed, dense, -1.0)
            sparse = np.where(allowed, sparse, 0.0)
        fused = np.zeros(len(self.passages))
        for scores, weight in ((dense, 1.0), (sparse, WEIGHTS['sparse'])):
            order = np.argsort(-scores, kind='stable')[:120]
            order = [i for i in order if scores[i] > (0 if scores is sparse else -.5)]
            for rank, i in enumerate(order):
                fused[i] += weight/(20+rank)
        fused /= fused.max() or 1
        cand = np.argsort(-fused)[:60]
        out = []
        for i in cand:
            if fused[i] <= 0:
                continue
            p = self.passages[i]
            cover = sum(w for w, t in zip(weights, words) if t in self.vocab[i])/(weights.sum() or 1)
            score = (WEIGHTS['rank']*fused[i]+WEIGHTS['dense']*max(0, dense[i])+WEIGHTS['cover']*cover +
                     WEIGHTS['course']*max(0, about[self.course_of[i]]))
            score += {'unit': .03, 'practicals': .02, 'references': -.12, 'textbooks': -.08, 'activities': -.06,
                      'requirements': -.05}.get(p['kind'], 0)
            out.append((float(score), int(i), float(dense[i]), float(cover)))
        out.sort(reverse=True)
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > 512:
                self._cache.popitem(last=False)
        return out[:limit]

    # ---------------------------------------------------------------- evidence planning

    def facts(self, codes):
        """Verified curriculum-table facts, one evidence item per course and table page."""
        out = []
        for code in codes:
            rec, pages = self.cur.by_code[code], OrderedDict()
            for e in rec['entries']:
                pages.setdefault(e['page'], []).append(fact_line(e))
            if not rec['entries'] and rec['detail']:
                d = rec['detail']
                pages.setdefault(d['page'], []).append(f"{code} {d['title']}: L-T-P-C {'-'.join(d['ltpc'] or '?')}.")
            if rec['detail'] is None:
                pages.setdefault(rec['entries'][0]['page'], []).append(
                    f"The document lists {code} {rec['title']} only in this table. It does not print a detailed syllabus (units, topics or books) for {code}.")
            for p, lines in pages.items():
                out.append(dict(page=p, pages=[p], code=code, course='Curriculum facts', section=f"{rec['title']} ({code})",
                                text='\n'.join(OrderedDict.fromkeys(lines)), kind='facts'))
        return out

    def overview(self, code, question, books=False):
        """A whole course: its units (or objectives and practicals for a laboratory), in document order."""
        wanted = {'unit'}
        idx = [i for i in self.by_code.get(code, [])]
        kinds = {self.passages[i]['kind'] for i in idx}
        if 'unit' not in kinds:
            wanted = {'objectives', 'practicals', 'description'}
        out = [self.passages[i] for i in idx if self.passages[i]['kind'] in wanted]
        out += [self.passages[i] for i in idx if self.passages[i]['kind'] == 'outcomes'][:1]
        if books:
            out += [self.passages[i] for i in idx if self.passages[i]['kind'] in ('textbooks', 'references')]
        return out[:9]

    def companions(self, code):
        """Theory/laboratory pairs share a title stem."""
        title = plain(self.cur.by_code[code]['title'])
        base = title.replace(' laboratory', '')
        want = base if 'laboratory' in title else base+' laboratory'
        return [c for t, cs in self.titles for c in cs if t == want]
