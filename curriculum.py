"""Structure-aware parser for the Anna University R2021 B.Tech AI&DS curriculum PDF.

Produces three things, all carrying 1-based PDF page numbers:

* entries  - one record per row of the curriculum tables (code, title, L-T-P, credits, semester/group)
* courses  - one record per detailed syllabus (objectives, units, practicals, outcomes, books)
* passages - retrieval passages: one per syllabus section, plus tables and programme rules

Nothing here knows about any particular question.
"""
import hashlib
import json
import re
from pathlib import Path
from collections import OrderedDict

import pymupdf

ROMAN = 'I II III IV V VI VII VIII'.split()
CATEGORY = dict(HSMC='Humanities, Social Sciences and Management course', BSC='Basic Science course',
                ESC='Engineering Science course', PCC='Professional Core course, compulsory',
                PEC='Professional Elective course', OEC='Open Elective course',
                EEC='Employability Enhancement course', MC='Mandatory non-credit course')
SMALL = set('a an and as at by for from in into of on or the to with vs'.split())
UPPER = set('AIDS AI IT UI UX NCC IPR PLC VLSI I II III IV 3D NGOS'.split())


def squash(s):
    return ' '.join((s or '').split())


def nice_title(s):
    """Readable title case for headings that the PDF prints in capitals."""
    s = squash(s)
    if s.upper() != s:
        return s
    out = []
    for i, w in enumerate(s.split()):
        core = re.sub(r'\W', '', w)
        if core in UPPER:
            out.append(w)
        elif core.lower() in SMALL and i:
            out.append(w.lower())
        else:
            out.append(re.sub(r"[A-Za-z]+(['’][A-Za-z]+)?", lambda m: m[0].capitalize(), w))
    s = ' '.join(out)
    for a, b in (('Iot', 'IoT'), ('Devops', 'DevOps'), ('Ngos', 'NGOs'), ('Nosql', 'NoSQL'), ('No-Sql', 'No-SQL'),
                 ('Sql', 'SQL'), ('Cnn', 'CNN'), ('Csp', 'CSP'), ('Os', 'OS')):
        s = re.sub(r'\b'+a+r'\b', b, s)
    return s


# ---------------------------------------------------------------- curriculum tables (PDF pages 5-22)

GROUP = re.compile(
    r'SEMESTER\s+[IVX]+(?:\s*/\s*[IVX]+)?\*?(?=\s*$)|ELECTIVE\s*[–-]\s*MANAGEMENT COURSES|MANDATORY COURSES\s+I{1,2}\b|'
    r'VERTICAL\s+\d\s*:.*|OPEN ELECTIVES\s*[–-]\s*[IVX]+', re.M)


def group_label(raw, page):
    raw = squash(raw).rstrip('*')
    if raw.startswith('SEMESTER'):
        sems = re.findall(r'\b[IVX]+\b', raw)
        return 'Semester '+' / '.join(sems)
    if raw.startswith('ELECTIVE'):
        return 'Elective - Management'
    if raw.startswith('MANDATORY'):
        return 'Mandatory Courses '+raw.split()[-1]
    if raw.startswith('OPEN'):
        return 'Open Electives '+raw.split()[-1]
    number, name = re.match(r'VERTICAL\s+(\d)\s*:\s*(.*)', raw).groups()
    kind = 'Minor Degree Vertical' if page > 20 else 'Professional Elective Vertical'
    return f'{kind} {number}: {nice_title(name)}'


def parse_tables(doc):
    """Read every curriculum table by cell geometry, so L/T/P/contact/credit columns cannot be confused."""
    entries, groups = [], OrderedDict()
    label, last_page = None, 0
    for page in range(5, 23):
        if page in (10, 19, 20):
            continue
        p = doc[page-1]
        headings = []
        for block in p.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                text = squash(''.join(s['text'] for s in line['spans']))
                m = GROUP.match(text)
                if m:
                    headings.append((line['bbox'][1], m[0]))
        headings.sort()
        for table in p.find_tables().tables:
            top = table.bbox[1]
            above = [h for h in headings if h[0] < top+4]
            if above:
                label = group_label(above[-1][1], page)
            rows = table.extract()
            for row in rows:
                cells = [squash(c) for c in row]
                if len(cells) < 9 or label is None:
                    continue
                code, title, cat, l, t, pr, contact, credit = cells[1:9]
                g = groups.setdefault(label, dict(label=label, pages=[], rows=[], total=None))
                if cells[0].upper().startswith('TOTAL') or title.upper() == 'TOTAL':
                    if credit.isdigit():
                        g['total'] = [l, t, pr, contact, credit]
                    continue
                if not re.fullmatch(r'\d+\.', cells[0]) or not title:
                    continue
                if page not in g['pages']:
                    g['pages'].append(page)
                english = squash(re.sub(r'[^\x00-\x7f–’]+', ' ', title)).lstrip('/ .')
                m = re.match(r'(\d+(?:\.\d+)?)', credit)
                rec = dict(code=code.replace(' ', '') or None, title=squash(re.sub(r'[#$*&]+', '', english)),
                           category=cat if cat in CATEGORY else ('MC' if cat in ('AC',) else None),
                           ltp=(l, t, pr), contact=contact, credits=float(m[1]) if m else (0.0 if 'on-credit' in credit else None),
                           note='NCC grades are excluded from CGPA' if 'NCC' in title else '',
                           group=label, page=page)
                sem = re.match(r'Semester ([IVX]+)', label)
                rec['semester'] = label[9:] if sem else None
                g['rows'].append(rec)
                entries.append(rec)
        if headings:       # a heading at the foot of a page belongs to the table on the next page
            label = group_label(headings[-1][1], page)
    # The final two semesters may be swapped when an internship is taken in semester VII.
    return entries, groups


def semester_totals(doc, groups):
    """Programme credit summary (page 19), cross-checked against each semester table's own TOTAL row."""
    text = squash(doc[18].get_text())
    m = re.search(r'\bTotal ((?:\d+ ){8})(\d+)\b', text)
    values = [int(x) for x in m[1].split()]
    labels = ['Semester '+s for s in ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII / VIII', 'VIII / VII']]
    for lab, v in zip(labels, values):
        own = next((g['total'] for g in groups.values() if g['label'].replace(' ', '') == lab.replace(' ', '')), None)
        if own and int(own[4]) != v:
            raise ValueError(f'Credit totals disagree for {lab}: {own[4]} vs {v}')
    if sum(values) != int(m[2]):
        raise ValueError('Programme credit total does not add up')
    areas = {}
    for row in doc[18].find_tables().tables[0].extract():
        cells = [squash(c) for c in row if squash(c)]
        name = next((c for c in cells if c in CATEGORY), None)
        if name:
            areas[name] = int(cells[-1])
    if sum(areas.values()) != int(m[2]):
        raise ValueError('Subject-area credits do not add up')
    return dict(labels=labels, values=values, total=int(m[2]), areas=areas, page=19)


# ---------------------------------------------------------------- detailed syllabi (PDF pages 23-406)

CODE = re.compile(r'^(?:SEMESTER .*)?([A-Z]{2,3}\s?\d{4}|[A-Z]{3}\s?\d{3}|IP3151)\s+(.*)$')
LTPC = re.compile(r'\s*\bL\s*T\s*P\s*C\b\s*')
LTPC_VALUES = re.compile(r'^\s*(\d)\s*(\d)\s*(\d{1,2}?)\s*(10|\d(?:\.\d)?)\s*$')
MAPPING = re.compile(r"^\s*(?:CO\S{0,2}\s*s?\s*[-–/&]+\s*PO|PO\S{0,2}s?\s+PSO|CO\s+PO\s?1|PO,\s*PSO|COs?/\s*POs?|1\s*[-–]\s*low\b|Mapping of)", re.I)
UNIT = re.compile(r'^\s*(?:UNIT|UINT|Unit)\s*[-–:]?\s*([IVX]+|\d)\b[\s:.–-]*(.*)$')
BULLET = re.compile(r'^\s*[●•▪]\s*')

SECTION = [
    ('objectives', re.compile(r'^\s*(?:COO?URSE\s*OBJECTIVES?|LEARNING OBJECTIVES|OBJECTIVES?|COURSE DESCRIPTION|Course Description|Preamble)\b\s*:?\s*(.*)$')),
    ('outcomes', re.compile(r'^\s*(?:COURSE\s*OUT\s?COMES?|LEARNING OUTCOMES|OUTCOMES?|Course Outcomes?)\b\s*:?\s*(.*)$')),
    ('practicals', re.compile(r'^\s*(?:LIST OF EXPERIMENTS?|LIST OF EXERCISES?|PRACTICAL EXERCISES?|Practical Exercises|SUGGESTIVE EXPERIMENTS|SUGGESTED EXPERIMENTS|LABORATORY EXPERIMENTS|LAB EXPERIMENTS|LIST OF PROGRAMS|PRACTICALS|EXPERIMENTS)\b\s*:?\s*(.*)$')),
    ('requirements', re.compile(r'^\s*(?:SOFTWARE(?: REQUIREMENTS?)?|Software Requirements?|HARDWARE|List of Equipments?|LIST OF EQUIPMENTS?.*?)\s*:?\s*()$')),
    ('activities', re.compile(r'^\s*(?:Suggested (?:Activities|Evaluation Methods))\b\s*:?\s*(.*)$', re.I)),
    ('textbooks', re.compile(r'^\s*(?:TEXT\s?-?\s?BOOKS?|Text\s?books?)\b\s*:?\s*(.*)$')),
    ('references', re.compile(r'^\s*(?:RE?FERENCES?(?: BOOKS)?|References|SUGGESTED READING|REFERENCE BOOKS|WEB REFERENCES)\b\s*:?\s*(.*)$')),
]
TOTAL = re.compile(r'TOTAL\s*:?\s*(\d+)\s*:?\s*PERIODS', re.I)


def page_lines(page, number):
    """Visual lines, top to bottom, without the printed folio or non-Latin duplicates."""
    words = page.get_text('words')
    lines = []
    for w in sorted(words, key=lambda w: ((w[1]+w[3])/2, w[0])):
        mid = (w[1]+w[3])/2
        if lines and abs(lines[-1][0]-mid) < 4.2:
            lines[-1][1].append(w)
        else:
            lines.append([mid, [w]])
    out = []
    for mid, ws in lines:
        text = squash(' '.join(w[4] for w in sorted(ws, key=lambda w: w[0])))
        text = text.replace('\uf0b7', '•').replace('\uf0a7', '•').replace('\u25cf', '•').replace('ﬁ', 'fi').replace('ﬂ', 'fl')
        text = re.sub(r'[\u200b\ufeff\ue000-\uf8ff]', '', text).strip()
        if not text or (re.fullmatch(r'\d{1,3}', text) and int(text) == number-9):
            continue
        out.append(text)
    return out


def parse_courses(doc, entries):
    """Split pages 23-406 into courses and their sections, tracking the page of every line."""
    known = {}
    for e in entries:
        if e['code']:
            known.setdefault(e['code'], e)
    stream = []
    for number in range(23, len(doc)+1):
        for text in page_lines(doc[number-1], number):
            stream.append((number, text))
    courses, current, section = [], None, None

    def start_section(kind, page, title='', **extra):
        nonlocal section
        section = dict(kind=kind, title=title, pages=[page], lines=[], **extra)
        current['sections'].append(section)

    i = 0
    while i < len(stream):
        page, text = stream[i]
        m = CODE.match(text)
        code = m and m[1].replace(' ', '')
        ncc = re.match(r'^(?:(NX\d{4})\s*)?\((ARMY|NAVAL|AIR FORCE) WING\)', text)
        window = ' '.join(t for _, t in stream[i:i+4])
        is_header = m and (code in known or LTPC.search(window)) and not re.match(r'^[-–:,.]', m[2])
        if is_header or ncc:
            # Collect the title until the L T P C marker or the first body line.
            title, j = '', i
            ltpc = None
            body = m[2] if is_header else text
            while j < len(stream) and j < i+5:
                line = body if j == i else stream[j][1]
                has = LTPC.search(line)
                values = LTPC_VALUES.match(line)
                if values:
                    ltpc = values.groups()
                    j += 1
                    break
                if j > i and not has and (UNIT.match(line) or any(r.match(line) for _, r in SECTION) or
                                          line.upper() != line or re.search(r'\(\d+\)$', line) or line.startswith('•')):
                    if title:
                        break
                title += ' '+LTPC.sub(' ', line)
                j += 1
            title = squash(re.sub(r'[*$]', '', title))
            wing = re.search(r'\((ARMY|NAVAL|AIR FORCE) WING\)', title)
            if wing:
                roman = re.search(r'-\s*(I{1,3})\b', title)
                code = code or ncc[1]
                name = f'NCC Credit Course Level {roman[1]} ({wing[1].title()} Wing)'
            elif not re.search('[A-Za-z]{3}', title):
                name = known.get(code, {}).get('title', code)
            else:
                name = nice_title(title) if title else known.get(code, {}).get('title', code)
            current = dict(code=code, title=name, page=page, pages=[page], ltpc=ltpc, sections=[], total=None, total_page=None)
            courses.append(current)
            start_section('description', page)
            i = j
            continue
        i += 1
        if current is None:
            continue
        if page not in current['pages']:
            current['pages'].append(page)
        t = TOTAL.search(text)
        if t:
            if int(t[1]) > (current['total'] or 0):
                current['total'], current['total_page'] = int(t[1]), page
            text = squash(TOTAL.sub('', text))
            if not text:
                continue
        if re.fullmatch(r'\d+\s*PERIODS', text):
            continue
        if MAPPING.match(text):
            start_section('mapping', page)
            continue
        unit = UNIT.match(text)
        if unit and section['kind'] not in ('textbooks', 'references'):
            title = re.sub(r'(?i)\s*\bhours?\s*$', '', unit[2])
            periods = None
            # The unit title may wrap, with the period count on the last title line.
            for _ in range(2):
                tail = re.search(r'\(?\b0?(\d{1,2})(?:\s*\+\s*(\d{1,2}))?\s*\)?$', title)
                if tail:
                    periods = tail[0].strip('() ')
                    title = title[:tail.start()]
                    break
                nxt = stream[i][1] if i < len(stream) else ''
                if nxt and nxt.upper() == nxt and re.search('[A-Z]{3}', nxt) and not UNIT.match(nxt):
                    title += ' '+nxt
                    i += 1
                elif re.fullmatch(r'\(?\d{1,2}(\s*\+\s*\d{1,2})?\)?', nxt):
                    periods = nxt.strip('() ')
                    i += 1
                    break
                else:
                    break
            label = unit[1] if unit[1] in ROMAN else ROMAN[int(unit[1])-1] if unit[1].isdigit() and 0 < int(unit[1]) < 9 else unit[1]
            start_section('unit', page, nice_title(title.strip(' :-–()')), number=label, periods=periods)
            continue
        for kind, pattern in SECTION:
            hit = pattern.match(text)
            if hit:
                # "PRACTICAL EXERCISES" followed by "LABORATORY EXPERIMENTS" is one section.
                rest = re.sub(r'^\W*(?:\d+\s*PERIODS)?\W*', '', hit[1] or '') if kind != 'references' else hit[1] or ''
                if section['kind'] == kind and kind in ('practicals', 'requirements', 'activities'):
                    pass
                else:
                    start_section(kind, page)
                if rest:
                    section['lines'].append((page, rest))
                break
        else:
            if section['kind'] == 'mapping':
                continue
            section['lines'].append((page, text))
            if page not in section['pages']:
                section['pages'].append(page)
    for c in courses:
        c['sections'] = [s for s in c['sections'] if s['kind'] != 'mapping' and (s['lines'] or s['kind'] == 'unit')]
        if len(c['pages']) > 1 and not any(c['pages'][-1] in s['pages'] for s in c['sections']):
            c['pages'].pop()
    return courses


def join_lines(lines):
    """Re-flow wrapped PDF lines; keep list items on separate lines."""
    out = []
    for text in lines:
        item = re.match(r'^(?:•|\d{1,2}[.)]\s|CO\s?\d\b|\([ivx]+\)|[a-z]\)\s)', text)
        if out and not item:
            glue = '' if re.search(r'\w-$', out[-1]) and re.match('[a-z]', text) else ' '
            out[-1] += glue+text
        else:
            out.append(text)
    return '\n'.join(out)


def section_text(s):
    return join_lines([t for _, t in s['lines']])


SECTION_NAME = dict(description='Description', objectives='Course objectives', outcomes='Course outcomes',
                    practicals='Practical exercises', requirements='Software and equipment', activities='Suggested activities and evaluation',
                    textbooks='Text books', references='References')


def entry_line(e):
    l, t, p = e['ltp']
    bits = [f"{e['code'] or '(no code)'} {e['title']}"]
    if e['category']:
        bits.append(e['category'])
    bits.append(f'L-T-P {l}-{t}-{p}' if l.isdigit() else 'L-T-P not specified')
    if e['credits'] is not None:
        bits.append(f"{e['credits']:g} credits")
    return ' | '.join(bits)


def fact_line(e):
    """A self-contained sentence for one curriculum row."""
    where = ('is in '+e['group']) if e['semester'] else ('is listed under '+e['group'])
    s = f"{e['code'] or ''} {e['title']} {where}".strip()
    if e['category']:
        s += f"; category {e['category']} ({CATEGORY[e['category']]})"
    l, t, p = e['ltp']
    if l.isdigit():
        s += f'; {l} lecture, {t} tutorial and {p} practical periods per week ({e["contact"]} contact periods)'
    if e['credits'] is not None:
        s += f"; {e['credits']:g} credits"
    return s+'.'+(' '+e['note']+'.' if e['note'] else '')


class Curriculum:
    FIELDS = ('entries', 'groups', 'summary', 'courses', 'raw')

    def __init__(self, pdf, cache=None):
        """Parse the PDF, or reuse a parse made from exactly the same PDF bytes and parser code."""
        path = None
        if cache:
            key = hashlib.sha256(Path(pdf).read_bytes()+Path(__file__).read_bytes()).hexdigest()[:32]
            path = Path(cache)/f'parsed-{key}.json'
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                for f in self.FIELDS:
                    setattr(self, f, data[f])
                self.raw = {int(k): v for k, v in self.raw.items()}
                self._merge()
                return
            except (OSError, ValueError, KeyError):
                pass                                # missing or damaged cache: parse again
        self._parse(pdf)
        self._merge()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.part')
            tmp.write_text(json.dumps({f: getattr(self, f) for f in self.FIELDS}, ensure_ascii=False), encoding='utf-8')
            tmp.replace(path)
            for old in path.parent.glob('parsed-*.json'):
                if old != path:
                    try:
                        old.unlink()
                    except OSError:
                        pass

    def _parse(self, pdf):
        with pymupdf.open(pdf) as doc:
            if doc.is_repaired or len(doc) != 406:
                raise ValueError('Incomplete curriculum PDF')
            self.entries, self.groups = parse_tables(doc)
            self.summary = semester_totals(doc, self.groups)
            self.courses = parse_courses(doc, self.entries)
            self.raw = {n: '\n'.join(page_lines(doc[n-1], n)) for n in (1, 2, 5, 6, 7, 8, 10, 19, 20)}

    def _merge(self):
        """One searchable record per course code, combining table rows and the detailed syllabus."""
        self.by_code = OrderedDict()
        for e in self.entries:
            if e['code']:
                rec = self.by_code.setdefault(e['code'], dict(code=e['code'], title=e['title'], entries=[], detail=None))
                rec['entries'].append(e)
        self.mismatches = []
        for c in self.courses:
            if not c['code']:
                continue
            rec = self.by_code.setdefault(c['code'], dict(code=c['code'], title=c['title'], entries=[], detail=None))
            if rec['detail'] is None:
                rec['detail'] = c
            if c['ltpc'] and rec['entries'] and rec['entries'][0]['credits'] is not None:
                if float(c['ltpc'][3]) != rec['entries'][0]['credits']:
                    self.mismatches.append((c['code'], c['ltpc'], rec['entries'][0]['credits']))

    # ---- passages

    def passages(self):
        out = []

        def add(page, course, section, text, kind, pages=None, code=None):
            out.append(dict(page=page, pages=pages or [page], code=code, course=course, section=section, text=text, kind=kind))

        seen = set()
        for c in self.courses:
            label = f"{c['code']} {c['title']}" if c['code'] else c['title']
            unit_number = None
            for s in c['sections']:
                body = section_text(s)
                if len(re.findall('[A-Za-z]{3,}', body+' '+s['title'])) < 2 or len(re.findall('[\u0b80-\u0bff]', body)) > len(body)*.3:
                    continue       # noise, or the Tamil-language printing of a course that also appears in English
                if s['kind'] == 'unit':
                    name = f"Unit {s['number']}" + (f": {s['title']}" if s['title'] else '')
                    if s['periods']:
                        name += f" ({s['periods']} periods)"
                    unit_number = s['number']
                else:
                    name = SECTION_NAME[s['kind']]
                    if s['kind'] == 'activities' and unit_number:
                        name += f' (Unit {unit_number})'
                key = (c['code'], name, body)
                if key in seen:        # CCS334 is printed twice in the PDF
                    continue
                seen.add(key)
                add(s['pages'][0], label, name, body or s['title'], s['kind'], s['pages'], c['code'])
        for g in self.groups.values():
            text = '\n'.join(entry_line(r) for r in g['rows'])
            if g['total']:
                l, t, p, contact, credit = g['total']
                text += f'\nTotal credits: {credit}'
            add(g['pages'][0], g['label'], 'Course list', text, 'table', g['pages'])
        s = self.summary
        text = '; '.join(f'{lab}: {v} credits' for lab, v in zip(s['labels'], s['values']))
        text += f". Whole programme: {s['total']} credits.\nCredits by category: "
        text += '; '.join(f'{k} {CATEGORY[k]}s: {v}' for k, v in s['areas'].items())+'.'
        add(19, 'Programme summary', 'Credits per semester and category', text, 'summary')
        self._programme(add)
        for p in out:          # a passage may continue on the next page
            p['pages'] = sorted(set(p['pages']))
        return out

    def _programme(self, add):
        first = self.raw[1]+'\n'+self.raw[2]
        parts = re.split(r'\n(?=I\. PROGRAM|II\.\s?PROGRAM|III\.\s?PROGRAM)', first)
        for part, (page, pages) in zip(parts[1:], ((1, [1]), (1, [1, 2]), (2, [2]))):
            head, _, body = part.partition('\n')
            items = join_lines([re.sub(r'^(\d{1,2}) (?=[A-Z])', r'\1. ', l) for l in body.split('\n')])
            title = nice_title(re.sub(r'^[IVX]+\.\s*', '', head))
            lines = items.split('\n')
            for k in range(0, len(lines), 7):
                add(page if k == 0 else pages[-1], 'Programme overview', title, '\n'.join(lines[k:k+7]), 'programme', pages)
        notes = {
            5: ('NCC Credit Course level', 'NCC Credit Course rules'),
            8: ('*If students undergo', 'Semester VII and VIII internship rule'),
        }
        for page, (marker, name) in notes.items():
            lines = self.raw[page].split('\n')
            hit = next(i for i, l in enumerate(lines) if marker.lower() in l.lower())
            text = squash(' '.join(lines[hit:hit+2])).lstrip('*# ')
            if page == 8:
                a, b = self.groups_total('Semester VII / VIII'), self.groups_total('Semester VIII / VII')
                text += f' The Semester VII / VIII course table totals {a} credits and the Semester VIII / VII project or internship table totals {b} credits.'
            add(page, 'Programme rules', name, text, 'rule')
        page19 = self.raw[19]
        hon = page19[page19.index('ENROLLMENT'):]
        add(19, 'Programme rules', 'Honours and minor degree enrolment', squash(hon), 'rule')

    def groups_total(self, label):
        g = next(g for g in self.groups.values() if g['label'].replace(' ', '') == label.replace(' ', ''))
        return g['total'][4]
