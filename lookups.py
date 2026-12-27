"""Exact answers for structured curriculum facts, computed from the verified tables.

Each function answers only when *every* meaningful word of the question is understood;
otherwise it returns None and the question goes through retrieval and the language model.
"""
import re

from curriculum import CATEGORY, ROMAN
from retrieval import ORDINALS, plain

FILLER = set('''a an the of for in is are was be do does did has have had it its what which how many much and or to from as per
there i my me tell give show state please exactly listed offered taught held come comes fall falls under belong belongs belonging part
course courses subject subjects paper class according syllabus curriculum document can you kindly number that this with by on at will would should
carry carries worth get value say about know find out taken studied placed run runs contain contains include includes'''.split())
ATTR = {
    'credits': 'credit credits', 'semester': 'semester semesters sem when term', 'category': 'category core elective compulsory optional mandatory professional open type',
    'ltp': 'ltp l-t-p l t p c lecture lectures tutorial tutorials practical practicals hours hour contact weekly week',
    'title': 'title name named called full', 'code': 'code codes', 'vertical': 'vertical verticals group', 'total_periods': 'periods period total overall altogether',
}
ATTR = {k: set(v.split()) for k, v in ATTR.items()}
COMBINE = set('total together combined sum add altogether plus up overall both separately'.split())
VERSUS = set('compare more less fewer higher lower greater difference between than versus vs same equal equally most least each two these carry respectively terms'.split())


def num(x):
    return f'{x:g}'


def source(**kw):
    kw.setdefault('pages', [kw['page']])
    kw.setdefault('kind', 'facts')
    kw.setdefault('code', None)
    return kw


def result(lines, sources):
    out, index = [], {}
    for s in sources:
        key = (s['page'], s['text'])
        if key not in index:
            index[key] = len(out)+1
            out.append(dict(s, id=index[key]))
    refs = [index[(s['page'], s['text'])] for s in sources]
    text = '\n'.join(lines)
    text = re.sub(r'\{(\d+)\}', lambda m: f'[{refs[int(m[1])]}]', text)
    return dict(answer=text, sources=out, kind='lookup')


def entry_source(e):
    from curriculum import fact_line
    return source(page=e['page'], course='Curriculum table', section=e['group'], text=fact_line(e))


def titles_of(cur, code):
    rec = cur.by_code[code]
    return [rec['title']]+[e['title'] for e in rec['entries']]+([rec['detail']['title']] if rec['detail'] else [])


def leftovers(question, *mentions):
    q = plain(question)
    mentions = set(mentions[0])|{plain(x) for c in mentions[1] for x in (c, *mentions[2](c))}
    for m in sorted(mentions, key=len, reverse=True):
        q = q.replace(m, ' ')
    return [w.strip('.') for w in re.findall(r"[a-z0-9.\-]+", q) if w.strip('.')]


def course_facts(cur, question, ents):
    """Credits, semester, category, weekly periods, title or code for one to four named courses."""
    if not ents or len({e[2] for e in ents}) > 4:
        return None
    # Two courses that share a title (for example Industrial Management) are reported together.
    words = leftovers(question, [e[3] for e in ents], [e[2] for e in ents], lambda c: titles_of(cur, c))
    everything = set().union(*ATTR.values()) | FILLER | COMBINE | VERSUS | {'laboratory', 'lab', 'theory'}
    if not words or any(w not in everything for w in words):
        return None
    ws = set(words)
    if ws & {'lab', 'laboratory'}:                 # "the lab of Machine Learning" is a different course
        swapped = []
        for e in ents:
            base = cur.by_code[e[2]]['title'].lower()
            lab = [c for c, r in cur.by_code.items() if r['title'].lower() == base+' laboratory']
            if 'laboratory' in base:
                swapped.append(e)
            elif lab:
                swapped.append((e[0], e[1], lab[0], e[3]))
            else:
                return None
        ents = swapped
    want = [k for k in ('title', 'code', 'credits', 'semester', 'category', 'ltp', 'vertical') if ws & ATTR[k]]
    by_code = any(re.fullmatch(r'[a-z]+\d+', e[3]) for e in ents)
    if {'period', 'periods'} & ws and not {'lecture', 'practical', 'tutorial', 'week', 'weekly', 'contact'} & ws:
        want.append('total_periods')
        want = [w for w in want if w != 'ltp']
    if 'title' in want and not by_code:
        want.remove('title')
    if not want:
        return None
    codes = list(dict.fromkeys(e[2] for e in ents))
    recs = [cur.by_code[c] for c in codes]
    if any(not r['entries'] for r in recs):
        return None
    lines, sources, credits = [], [], []
    for r in recs:
        e = r['entries'][0]
        name = f"**{r['title']}** ({r['code']})"
        bits = []
        k = len(sources)
        sources.append(entry_source(e))
        if e['credits'] is not None:
            credits.append((e['credits'], r))
        if want == ['title']:
            lines.append(f"{r['code']} is **{r['title']}** {{{k}}}.")
            continue
        if want == ['code']:
            lines.append(f"The course code of {r['title']} is **{r['code']}** {{{k}}}.")
            continue
        if 'credits' in want and e['credits'] is not None:
            bits.append(f"carries **{num(e['credits'])} credit{'' if e['credits'] == 1 else 's'}**")
        if 'semester' in want or 'vertical' in want:
            groups = list(dict.fromkeys(x['group'] for x in r['entries']))
            if e['semester']:
                bits.append(f"is in **{e['group']}**")
            else:
                bits.append('is listed under **'+'** and **'.join(groups)+'**'+(' rather than in a fixed semester' if 'semester' in want else ''))
                for x in r['entries'][1:]:
                    sources.append(entry_source(x))
                if len(r['entries']) > 1:
                    bits[-1] += ''.join(f' {{{k+1+n}}}' for n in range(len(r['entries'])-1))
        if 'category' in want and e['category']:
            bits.append(f"is {'an' if CATEGORY[e['category']][0] in 'EO' else 'a'} {CATEGORY[e['category']]} [{e['category']}]".replace('[', '(').replace(']', ')'))
        if 'ltp' in want and e['ltp'][0].isdigit():
            l, t, p = e['ltp']
            bits.append(f"has {l} lecture, {t} tutorial and {p} practical periods per week")
        if 'total_periods' in want:
            d = r['detail']
            if not d or not d['total']:
                return None
            sources.append(source(page=d['total_page'], course=f"{r['code']} {d['title']}", section='Total periods', text=f"{r['code']} {d['title']}. TOTAL: {d['total']} PERIODS."))
            bits.append(f"runs for **{d['total']} periods** in total {{{len(sources)-1}}}")
        if not bits:
            return None
        lines.append(f"{name} "+(', '.join(bits[:-1])+' and '+bits[-1] if len(bits) > 1 else bits[0])+f' {{{k}}}.')
    if 'credits' in want and len(credits) == len(recs) > 1:
        refs = ' '.join(f'{{{i}}}' for i in range(len(sources)))
        values = [c for c, _ in credits]
        if ws & COMBINE:
            lines.append(f"Together they carry **{num(sum(values))} credits** ({' + '.join(map(num, values))}) {refs}.")
        if ws & VERSUS or not ws & COMBINE:
            if len(set(values)) == 1:
                lines.append(f'They carry the **same** number of credits {refs}.')
            elif len(values) == 2:
                hi, lo = sorted(credits, key=lambda c: -c[0])
                lines.append(f"**{hi[1]['title']}** carries more, by {num(hi[0]-lo[0])} {refs}.")
    if len(lines) > 1:
        lines = ['- '+x for x in lines]
    return result(lines, sources)


def _summary_source(cur):
    s = cur.summary
    text = '; '.join(f'{a}: {b} credits' for a, b in zip(s['labels'], s['values']))+f". Programme total: {s['total']} credits."
    return source(page=s['page'], course='Programme summary', section='Credits per semester', text=text)


def semester_credits(cur, question, groups):
    """Semester totals, their sums and differences, optionally restricted to laboratory courses."""
    q = plain(question)
    ws = set(re.findall(r'[a-z0-9]+', q))
    if not ws & {'credit', 'credits'}:
        return None
    lab = bool(ws & {'lab', 'labs', 'laboratory', 'laboratories'})
    allowed = (FILLER | COMBINE | VERSUS | set(ORDINALS) | {r.lower() for r in ROMAN} | set('12345678') |
               set('credit credits semester semesters sem year years lab labs laboratory laboratories every all each whole entire programme program degree needed required earn complete finish btech b.tech tech b final semesterwise wise extra additional than'.split()))
    if ws-allowed:
        return None
    s = cur.summary
    table = dict(zip(s['labels'], s['values']))
    chosen = [g for g in groups if g in table]
    if len(chosen) != len(groups):
        return None
    if not chosen:
        if lab:
            return None
        if ws & {'every', 'each', 'semesters', 'semesterwise', 'wise'} or ('all' in ws and 'semester' in ws):
            rows = ['| Semester | Credits |', '|---|---|']+[f'| {a[9:]} | {b} |' for a, b in zip(s['labels'], s['values'])]
            rows.append(f"| **Total** | **{s['total']}** |")
            return result([f"The programme totals **{s['total']} credits** {{0}}.", '']+rows+['', 'The last two semesters are interchangeable: a student who takes the internship in Semester VII studies the Semester VII courses in Semester VIII {1}.'],
                          [_summary_source(cur), _swap_source(cur)])
        if ws & {'whole', 'entire', 'programme', 'program', 'degree', 'total', 'btech'}:
            return result([f"The whole programme carries **{s['total']} credits** {{0}}."], [_summary_source(cur)])
        return None
    values, sources, lines = [], [], []
    for g in chosen:
        page = cur.groups[g]['pages'][0]
        if lab:
            rows = [r for r in cur.groups[g]['rows'] if 'laboratory' in r['title'].lower()]
            if not rows:
                return None
            v = sum(r['credits'] for r in rows)
            detail = ', '.join(f"{r['title']} ({r['code']}) {num(r['credits'])}" for r in rows)
            text = f'{g} laboratory courses: {detail}.'
            lines.append(f'{g} has **{num(v)} laboratory credits**: {detail} {{{len(sources)}}}.')
        else:
            v = table[g]
            text = f'{g}: total {v} credits.'
            lines.append(f'{g} carries **{v} credits** {{{len(sources)}}}.')
        values.append(v)
        sources.append(source(page=page, course=g, section='Course list', text=text))
    if len(values) > 1:
        refs = ' '.join(f'{{{i}}}' for i in range(len(values)))
        unit = 'laboratory credits' if lab else 'credits'
        if ws & COMBINE-{'total', 'both', 'separately'} or 'year' in ws or 'total' in ws and not ws & VERSUS-{'carry', 'two', 'each'}:
            lines.append(f"Together that is **{num(sum(values))} {unit}** ({' + '.join(map(num, values))}) {refs}.")
        elif len(values) == 2:
            d = values[0]-values[1]
            if d:
                lines.append(f'{chosen[0] if d > 0 else chosen[1]} has **{num(abs(d))} more** {unit} {refs}.')
            else:
                lines.append(f'Both have the same number of {unit} {refs}.')
        lines = ['- '+x for x in lines]
    return result(lines, sources)


def _swap_source(cur):
    return source(page=8, course='Programme rules', section='Semester VII and VIII',
                  text='If students undergo internship in Semester VII, then the courses offered during semester VII will be offered during semester VIII.')


def group_list(cur, question, groups):
    """List every course of the named semester, vertical or elective group."""
    q = plain(question)
    ws = set(re.findall(r'[a-z0-9]+', q))
    if not groups or len(groups) > 2 or not ws & {'course', 'courses', 'subject', 'subjects', 'electives', 'papers', 'list', 'labs', 'laboratories'}:
        return None
    lab = bool(ws & {'lab', 'labs', 'laboratory', 'laboratories'})
    known = (FILLER | set(ORDINALS) | {r.lower() for r in ROMAN} | set('1234567 list all courses subjects electives elective open mandatory management vertical semester sem year professional minor degree lab labs laboratory laboratories available options papers'.split()))
    for g in groups:
        known |= set(re.findall(r'[a-z0-9]+', plain(g)))
    if ws-known:
        return None
    lines, sources = [], []
    for g in groups:
        rows = [r for r in cur.groups[g]['rows'] if not lab or 'laboratory' in r['title'].lower()]
        if not rows:
            return None
        k = len(sources)
        sources.append(source(page=cur.groups[g]['pages'][0], pages=cur.groups[g]['pages'], course=g, section='Course list', kind='table',
                              text='\n'.join(f"{r['code'] or ''} {r['title']}".strip() for r in rows)))
        lines += [f"**{g}** lists {len(rows)} {'laboratory course' if lab else 'course'}{'' if len(rows) == 1 else 's'} {{{k}}}:", '', '| Code | Course | Credits |', '|---|---|---|']
        lines += [f"| {r['code'] or '-'} | {r['title']} | {num(r['credits']) if r['credits'] is not None else 'non-credit'} |" for r in rows]+['']
    return result(lines[:-1], sources)


def unit_lookup(cur, question, ents):
    """Titles and period counts of numbered units, or the unit outline of one course."""
    if len({e[2] for e in ents}) != 1:
        return None
    code = ents[0][2]
    detail = cur.by_code[code]['detail']
    if not detail:
        return None
    words = leftovers(question, [e[3] for e in ents], [e[2] for e in ents], lambda c: titles_of(cur, c))
    ws = set(words)
    allowed = FILLER | set('unit units title titles name names named called period periods number numbers together total sum combined altogether take takes list all five each every and hours duration get gets'.split()) | {r.lower() for r in ROMAN} | set('12345678') | set(ORDINALS)
    if not ws & {'unit', 'units'} or ws-allowed:
        return None
    units = {s['number']: s for s in detail['sections'] if s['kind'] == 'unit'}
    if not units or any(not s['title'] for s in units.values()):
        return None
    q = plain(question)
    after = re.search(r'\bunits?\s+((?:(?:viii|vii|vi|iv|v|iii|ii|i|[1-8])\b[\s,]*(?:and\s+)?)+)', re.sub(r'(?<=\w),', ' ', q))
    nums = [ROMAN[int(n)-1] if n.isdigit() else n.upper() for n in re.findall(r'\b(viii|vii|vi|iv|v|iii|ii|i|[1-8])\b', after[1])] if after else []
    m = re.search(r'\b('+'|'.join(ORDINALS)+r')\s+unit\b', q)
    if m:
        nums.append(ROMAN[ORDINALS[m[1]]-1])
    if any(n not in units for n in nums):
        return None
    chosen = nums or list(units)
    label = f"{code} {detail['title']}"
    sources, lines = [], []
    for n in chosen:
        u = units[n]
        per = f"{u['periods']} periods" if u['periods'] else ''
        sources.append(source(page=u['pages'][0], pages=u['pages'], course=label, section=f'Unit {n}', kind='unit',
                              text=f"UNIT {n} {u['title']}"+(f' ({per})' if per else '')))
        lines.append(f"Unit {n}: **{u['title']}**"+(f' - {per}' if per else '')+f' {{{len(sources)-1}}}')
    if len(nums) > 1 and ws & {'period', 'periods', 'hours'} and ws & COMBINE | ws & {'take'}:
        values = [units[n]['periods'] for n in nums]
        if all(v and v.isdigit() for v in values):
            lines.append(f"Together: **{sum(map(int, values))} periods** ({' + '.join(values)}) "+' '.join(f'{{{i}}}' for i in range(len(nums))))
    if len(lines) == 1:
        u = units[chosen[0]]
        per = f" ({u['periods']} periods)" if u['periods'] else ''
        return result([f"Unit {chosen[0]} of {detail['title']} ({code}) is **{u['title']}**{per} {{0}}."], sources)
    head = f"{detail['title']} ({code})"+(f' has {len(units)} units:' if not nums else ':')
    return result([head, '']+['- '+x for x in lines], sources)


def lookup(cur, question, ents, groups):
    if groups or not ents:
        hit = semester_credits(cur, question, groups) if not ents else None
        return hit or (group_list(cur, question, groups) if not ents else None)
    return unit_lookup(cur, question, ents) or course_facts(cur, question, ents)
