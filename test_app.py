"""Regression tests. No API key, no quota and no network needed (after the first model download):

    python -m unittest -v test_app
"""
import http.server
import json
import os
import re
import threading
import time
import unittest
from unittest.mock import patch

os.environ['GROQ_API_KEY'] = ''
import app  # noqa: E402
import llm  # noqa: E402
import pymupdf  # noqa: E402
from answering import NOT_FOUND, Engine, TTLCache  # noqa: E402
from lookups import lookup  # noqa: E402

os.environ['GROQ_API_KEY'] = ''
E, CUR, RET = app.engine, app.engine.cur, app.engine.ret
client = app.app.test_client()


def ask(q, sid=None):
    return client.post('/ask', json={'question': q, 'session': sid} if sid else {'question': q}).get_json()


def reply(answer, status='answered'):
    return json.dumps(dict(status=status, answer=answer)), 100


def norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


class Parsing(unittest.TestCase):
    def test_every_course_parsed(self):
        self.assertEqual(len(CUR.entries), 273)
        self.assertEqual([c for c, r in CUR.by_code.items() if r['detail'] is None], ['CCS355'])  # listed, never detailed in the PDF
        self.assertEqual(CUR.mismatches, [], 'credits in the tables must equal credits on the course pages')

    def test_credit_arithmetic(self):
        self.assertEqual(CUR.summary['values'], [22, 26, 26, 24, 22, 19, 14, 10])
        self.assertEqual(sum(CUR.summary['areas'].values()), 163)
        for g in CUR.groups.values():
            if g['total'] and 'NCC' not in str(g['rows']):
                self.assertEqual(sum(r['credits'] or 0 for r in g['rows']), int(g['total'][4]), g['label'])

    def test_unit_boundaries(self):
        d = CUR.by_code['AD3501']['detail']
        units = {s['number']: s for s in d['sections'] if s['kind'] == 'unit'}
        self.assertEqual(units['III']['title'], 'Recurrent Neural Networks')
        self.assertEqual(units['III']['periods'], '10')
        self.assertEqual(len(d['pages']), 2)
        odd = [c['code'] for c in CUR.courses if [s for s in c['sections'] if s['kind'] == 'unit'] and len([s for s in c['sections'] if s['kind'] == 'unit']) != 5]
        self.assertEqual(odd, ['MX3086'])           # genuinely has six units

    def test_passages_really_come_from_their_pages(self):
        with pymupdf.open(app.PDF) as doc:
            text = {i+1: norm(p.get_text()) for i, p in enumerate(doc)}
        bad = 0
        sample = [p for p in RET.passages if p['kind'] in ('unit', 'practicals', 'outcomes', 'objectives')]
        for p in sample:
            words = re.findall(r'[a-z]{5,}', p['text'].lower())
            joined = ''.join(text[n] for n in p['pages'])
            if words and sum(w in joined for w in words) < .9*len(words):
                bad += 1
        self.assertGreater(len(sample), 1500)
        self.assertLessEqual(bad, 5)

    def test_cached_parse_is_identical(self):
        import tempfile
        from curriculum import Curriculum
        with tempfile.TemporaryDirectory() as t:
            fresh, cached = Curriculum(app.PDF, t), Curriculum(app.PDF, t)
        self.assertEqual(json.dumps(fresh.passages()), json.dumps(cached.passages()))

    def test_no_syllabus_page_lost(self):
        covered = {n for p in RET.passages for n in p['pages']}
        # 3-4 outcome matrices, 10/20 duplicate overview grids, 54 Tamil duplicate of 52, 210 mapping matrix
        self.assertEqual({n for n in range(1, 407)}-covered, {3, 4, 10, 20, 54, 210})


class Vectors(unittest.TestCase):
    def test_normalised_and_cosine(self):
        n = RET.vectors
        import numpy as np
        self.assertTrue(np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4))
        a, b, c = RET.encoder.embed(['deep neural networks', 'training neural nets with many layers', 'garment stitching'])
        self.assertGreater(a@b, a@c+.2)

    def test_index_key_tracks_content(self):
        import semantic
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t, patch.object(semantic, 'CACHE', Path(t)):
            small = RET.passages[:3]
            pdf = Path(t)/'a.pdf'
            pdf.write_bytes(b'one')
            k1 = semantic.build(pdf, small, RET.encoder)[3]
            self.assertEqual(k1, semantic.build(pdf, small, RET.encoder)[3])
            for f in Path(t).glob('index-*.npz'):
                f.write_bytes(b'damaged')
            self.assertEqual(semantic.build(pdf, small, RET.encoder)[2].shape[0], len(semantic.build(pdf, small, RET.encoder)[0]))
            pdf.write_bytes(b'two')
            k2 = semantic.build(pdf, small, RET.encoder)[3]
            with patch.object(semantic, 'MAX_TOKENS', 90):
                k3 = semantic.build(pdf, small, RET.encoder)[3]
            self.assertEqual(len({k1, k2, k3}), 3)


class Lookups(unittest.TestCase):
    def test_facts(self):
        for q, want, page in [
                ('What is the full name of AD3491?', 'Fundamentals of Data Science and Analytics', 6),
                ('How many credits does AD3311 carry?', '1.5 credits', 6),
                ('which semester has computer networks', 'Semester IV', 6),
                ('How many credits do AD3501 and AD3511 carry together?', '5 credits', 7),
                ('Compare the laboratory credits of Semester III and IV.', '1 more', 6),
                ('What is the course code of Human Values and Ethics?', 'GE3791', 8),
                ('Total credits of semester 6', '19 credits', 7)]:
            d = ask(q)
            self.assertEqual(d['kind'], 'lookup', q)
            self.assertIn(want, d['answer'], q)
            self.assertIn(page, [s['page'] for s in d['sources']], q)

    def test_unknown_words_are_not_guessed(self):
        for q in ['What are the total hostel credits for semester III?', 'How many credits does AD3501 give for attendance?', 'Compare ML and DL salaries', 'Who will teach AD3501 in 2028?']:
            self.assertIsNone(lookup(CUR, q, RET.entities(q), RET.group_refs(q)), q)

    def test_lab_is_not_confused_with_theory(self):
        self.assertIn('AD3461', ask('How many credits does the Machine Learning lab carry?')['answer'])


class Understanding(unittest.TestCase):
    def test_spelling_acronyms_hinglish(self):
        self.assertEqual([e[2] for e in RET.entities(RET.normalise('waht is machne lerning'))], ['AL3451'])
        self.assertEqual([e[2] for e in RET.entities('ML vs DL')], ['AL3451', 'AD3501'])
        self.assertIn('Semester V', ask('Deep Learning kaunse semester mein padhaya jata hai?')['answer'])
        self.assertIn('LSTM', RET.normalise('role of LSTM'))          # rare acronyms are not "corrected"
        self.assertEqual([e[2] for e in RET.entities('AD 3501')], ['AD3501'])

    def test_retrieval_finds_known_pages(self):
        for q, page in [('What algorithms are used for heap sort?', 67), ('Explain the role of LSTM', 97), ('honeypots', 172), ('which subject has nmap', 172),
                        ('Which subjects are suitable for learning NLP?', 111), ('Sharpe ratio and option pricing', 393)]:
            pages = {n for p in E.evidence(q)[0] for n in p['pages']}
            self.assertIn(page, pages, q)

    def test_facts_of_every_compared_course_reach_the_model(self):
        for q, want in [('Compare Machine Learning and Deep Learning', {'AL3451', 'AD3501'}), ('Tell me about ML and DL', {'AL3451', 'AD3501'}),
                        ('difference between Space Science and Space Vehicles', {'OAS351', 'OAS353'}), ('difference between AI, ML and DL', {'AL3391', 'AL3451', 'AD3501'})]:
            self.assertEqual({p['code'] for p in E.evidence(q)[0] if p['kind'] == 'facts'}, want, q)

    def test_comparison_gets_evidence_for_both_sides(self):
        for q, a, b in [('difference between Machine Learning and Deep Learning', 'AL3451', 'AD3501'), ('Compare Space Vehicles with Marine Propulsion', 'OAS353', 'MV3501')]:
            codes = [p['code'] for p in E.evidence(q)[0]]
            self.assertGreaterEqual(min(codes.count(a), codes.count(b)), 4, q)


class Conversation(unittest.TestCase):
    def test_five_turn_scenario(self):
        s = 'session-five-turns'
        with patch.dict(os.environ, GROQ_API_KEY='x'), patch('llm.chat', return_value=reply('Machine Learning (AL3451) covers supervised learning [2].')):
            ask('What is Machine Learning?', s)
            self.assertIn('Semester IV', ask('Which semester is it taught in?', s)['answer'])
            self.assertIn('Machine Learning (AL3451)', ask('What are its practical applications in the syllabus?', s)['interpreted'])
            self.assertIn('Machine Learning (AL3451) with Deep Learning', ask('Compare it with Deep Learning.', s)['interpreted'])
            d = ask('Which course has more credits?', s)
        self.assertIn('same', d['answer'])
        self.assertIn('AD3501', d['answer'])

    def test_sessions_do_not_leak(self):
        ask('How many credits does Quantum Computing carry?', 'session-aaaa')
        self.assertIn('CCS359', ask('which semester is it in?', 'session-aaaa')['answer'])
        self.assertEqual(ask('which semester is it in?', 'session-bbbb')['kind'], 'clarify')
        self.assertEqual(ask('which semester is it in?')['kind'], 'clarify')
        client.post('/clear', json={'session': 'session-aaaa'})
        self.assertEqual(ask('which semester is it in?', 'session-aaaa')['kind'], 'clarify')

    def test_same_words_different_context_do_not_share_cache(self):
        ask('How many credits does AD3501 carry?', 'session-cccc')
        ask('How many credits does AD3351 carry?', 'session-dddd')
        a, b = ask('What is its title?', 'session-cccc'), ask('which semester is it in?', 'session-dddd')
        self.assertIn('Semester III', b['answer'])
        self.assertNotIn('AD3351', a['answer'])

    def test_pronoun_after_a_named_course_stays(self):
        ask('How many credits does AD3501 carry?', 'session-eeee')
        q = 'What does Game Theory cover and is it hard?'
        self.assertEqual(E.contextualise(q, E.sessions.history('session-eeee'))[:2], (q, False))

    def test_history_is_bounded(self):
        for i in range(12):
            ask('How many credits does AD3501 carry?', 'session-long')
        self.assertLessEqual(len(E.sessions.history('session-long')), 6)


class Generation(unittest.TestCase):
    def setUp(self):
        E.answers.clear()
        self.env = patch.dict(os.environ, GROQ_API_KEY='x')
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_good_answer_is_cached_and_cited(self):
        with patch('llm.chat', return_value=reply('It covers convolution and pooling in Unit II [3].')) as m:
            d = ask('What does Deep Learning cover?')
            self.assertTrue(ask('what does deep learning cover')['cached'])
        self.assertEqual(m.call_count, 1)
        self.assertEqual((d['sources'][0]['page'], d['kind']), (91, 'answer'))

    def test_invented_terms_trigger_one_retry_then_are_removed(self):
        bad = 'Unit II covers convolution and pooling operations [3]. Students also build TensorFlow and ResNet models with XYZ9999 [3].'
        with patch('llm.chat', return_value=reply(bad)) as m:
            d = ask('What does Deep Learning cover?')
        self.assertEqual(m.call_count, 2)            # half of it was unsupported, so one rewrite was requested
        self.assertNotIn('TensorFlow', d['answer'])
        self.assertIn('convolution', d['answer'])
        self.assertFalse(ask('What does Deep Learning cover?')['cached'])        # low-confidence answers are not remembered

    def test_invented_number_is_rejected(self):
        with patch('llm.chat', side_effect=[reply('Deep Learning runs for 77 periods [1].'), reply('Deep Learning has units on convolution and pooling [3].')]):
            self.assertNotIn('77', ask('What does Deep Learning cover?')['answer'])

    def test_malformed_output_falls_back_to_evidence(self):
        with patch('llm.chat', return_value=('not json', 5)) as m:
            d = ask('What does Deep Learning cover?')
        self.assertEqual((m.call_count, d['kind']), (2, 'extract'))
        self.assertTrue(d['sources'])

    def test_outside_knowledge_is_removed(self):
        text = 'Bubble sort is taught with merge sort in Unit III of Data Structures Design (AD3251) [1].\n\nIt repeatedly swaps neighbouring elements, needs quadratic running time and is stable [1].'
        p = E.evidence('Explain sorting algorithms in Data Structures Design')[0]
        clean, dropped, total = E.prune(text, p, 'sorting')
        self.assertIn('Bubble sort is taught', clean)
        self.assertNotIn('quadratic', clean)
        self.assertEqual((len(dropped), total), (1, 2))

    def test_wrong_semester_and_credits_are_corrected(self):
        text = '**Deep Learning (AD3501)**\n- A Semester IV course with 4 credits [1].\n\n| Aspect | Machine Learning (AL3451) | Deep Learning (AD3501) |\n|---|---|---|\n| Semester | V [1] | IV [1] |\n| Credits | 2 credits [1] | 3 credits [1] |'
        fixed = E.fix_facts(text, RET.facts(['AL3451', 'AD3501']))
        self.assertIn('Semester V course with 3 credits', fixed)
        self.assertRegex(fixed, r'Semester \| IV \[1\] \| V \[2\]')
        self.assertIn('3 credits [1] | 3 credits [2]', fixed)

    def test_facts_shared_by_two_courses_must_fit_both(self):
        for bad in ['The Machine Learning Laboratory (AD3461) and the Deep Learning Laboratory (AD3511) are both offered in Semester IV [1].',
                    'Big Data Analytics (CCS334) has 3 lecture periods per week [1].', 'Space Engineering (OAS352) is in Open Elective I [1].']:
            self.assertFalse(E._facts_agree(bad), bad)
        for good in ['AD3461 is in Semester IV and AD3511 is in Semester V [1].', 'Deep Learning (AD3501) has 3 lecture periods per week [1].', 'Space Engineering (OAS352) is in Open Elective III [1].']:
            self.assertTrue(E._facts_agree(good), good)

    def test_very_short_correct_answer_is_kept(self):
        with patch('llm.chat', return_value=reply('It lasts 4 weeks [2].')):
            self.assertIn('4 weeks', ask('How long does the AD3512 training go on for in weeks?')['answer'])

    def test_correcting_a_wrong_assumption_is_left_alone(self):
        text = 'Machine Learning (AL3451) carries 3 credits in Semester IV, not 6 credits in Semester II [1]. It is a 3rd semester course.'
        fixed = E.fix_facts(text, [], 'Machine Learning is a 6 credit course in semester II')
        self.assertIn('not 6 credits in Semester II', fixed)
        self.assertIn('4th semester', fixed)

    def test_comparison_without_table_is_retried(self):
        table = 'They differ in focus [3].\n\n| Aspect | Machine Learning | Deep Learning |\n|---|---|---|\n| Topics | supervised learning [3] | convolution and pooling [5] |\n| Models | decision tree [3] | recurrent networks [7] |'
        with patch('llm.chat', side_effect=[reply('Machine learning has supervised learning and deep learning has convolution [3].'), reply(table)]) as m:
            d = ask('Compare Machine Learning and Deep Learning')
        self.assertEqual(m.call_count, 2)
        self.assertIn('| Topics |', d['answer'])

    def test_impossible_citation_never_reaches_the_user(self):
        with patch('llm.chat', return_value=reply('Convolution and pooling are covered in the convolutional neural networks unit [99].')):
            d = ask('What does Deep Learning cover?')
        self.assertNotIn('99', d['answer'])
        self.assertTrue(all(re.search(rf"\[{s['id']}\]", d['answer']) for s in d['sources']))

    def test_api_failure_is_not_reported_as_missing_information(self):
        for err in (llm.RateLimited(retry_after=30), llm.LLMError(), llm.BadKey()):
            with patch('llm.chat', side_effect=err):
                d = ask('Explain Compare CNN and RNN')
            self.assertEqual(d['kind'], 'degraded')
            self.assertNotIn(NOT_FOUND, d['answer'])
            self.assertTrue(d['sources'])
        with patch('llm.chat', return_value=reply('CNN uses convolution [1].')):
            self.assertFalse(ask('Explain Compare CNN and RNN')['cached'])

    def test_refusal_with_strong_evidence_is_not_cached(self):
        with patch('llm.chat', return_value=reply('', 'not_found')) as m:
            ask('What does Deep Learning cover?')
            ask('What does Deep Learning cover?')
        self.assertEqual(m.call_count, 4)     # two asks, each with one second look

    def test_nonsense_is_refused_without_an_api_call(self):
        with patch('llm.chat') as m:
            self.assertEqual(ask('zxqv blorp flimflam')['kind'], 'not_found')
        m.assert_not_called()

    def test_identical_simultaneous_questions_share_one_call(self):
        def slow(*a, **k):
            time.sleep(.3)
            return reply('Convolution and pooling are covered [3].')
        with patch('llm.chat', side_effect=slow) as m:
            ts = [threading.Thread(target=E.ask, args=('What does Deep Learning cover?',)) for _ in range(6)]
            [t.start() for t in ts]
            [t.join() for t in ts]
        self.assertEqual(m.call_count, 1)


class FakeGroq(http.server.BaseHTTPRequestHandler):
    script, seen = [], []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        FakeGroq.seen.append(body)
        status, headers, payload = FakeGroq.script.pop(0)
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *a):
        pass


OK = (200, {}, {'choices': [{'message': {'content': 'fine'}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}})


class GroqClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), FakeGroq)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def run_script(self, *script):
        FakeGroq.script, FakeGroq.seen, llm._blocked_until = list(script), [], 0.0
        with patch.object(llm, 'URL', f'http://127.0.0.1:{self.server.server_port}/'), patch.dict(os.environ, GROQ_API_KEY='secret', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1'):
            return llm.chat([dict(role='user', content='x')], dict(type='object'))

    def tearDown(self):
        llm._blocked_until = 0.0

    def test_short_rate_limit_is_waited_out(self):
        self.assertEqual(self.run_script((429, {'retry-after': '0.2'}, {}), OK), ('fine', 5))

    def test_long_rate_limit_fails_fast_and_pauses_calls(self):
        with self.assertRaises(llm.RateLimited) as c:
            self.run_script((429, {'retry-after': '600'}, {}))
        self.assertGreater(c.exception.retry_after, 500)
        with patch.dict(os.environ, GROQ_API_KEY='secret'), self.assertRaises(llm.RateLimited):
            llm.chat([])
        self.assertEqual(len(FakeGroq.seen), 1)

    def test_server_error_schema_error_and_truncation_recover(self):
        cut = (200, {}, {'choices': [{'message': {'content': 'par'}, 'finish_reason': 'length'}]})
        self.assertEqual(self.run_script((400, {}, {}), cut, OK)[0], 'fine')
        self.assertEqual(FakeGroq.seen[1]['response_format'], {'type': 'json_object'})
        self.assertGreater(FakeGroq.seen[2]['max_completion_tokens'], FakeGroq.seen[1]['max_completion_tokens'])

    def test_bad_key(self):
        with self.assertRaises(llm.BadKey) as c:
            self.run_script((401, {}, {}))
        self.assertNotIn('secret', str(c.exception))


class Endpoints(unittest.TestCase):
    def test_pages_and_errors(self):
        for path, code in [('/', 200), ('/pdf', 200), ('/page/91.png', 200), ('/page/407.png', 404), ('/page/0.png', 404), ('/model', 200), ('/stats', 200), ('/nope', 404), ('/ask', 405)]:
            r = client.get(path)
            self.assertEqual(r.status_code, code, path)
            r.close()
        for body in ({}, [], {'question': ''}, {'question': '  '}, {'question': None}, {'question': 'x'*601}, {'question': {}}):
            self.assertEqual(client.post('/ask', json=body).status_code, 400)
        self.assertEqual(client.post('/ask', data='{bad', content_type='application/json').status_code, 400)
        self.assertEqual(client.post('/ask', json={'question': 'x'*9000}).status_code, 413)

    def test_unexpected_crash_hides_details(self):
        with patch.object(Engine, 'ask', side_effect=RuntimeError('secret path')):
            r = client.post('/ask', json={'question': 'hello there'})
        self.assertEqual(r.status_code, 500)
        self.assertNotIn('secret', r.get_data(as_text=True))

    def test_foreign_host_is_blocked(self):
        self.assertEqual(client.get('/', headers={'Host': 'evil.example'}).status_code, 400)

    def test_cache_expiry_and_size(self):
        c = TTLCache(2, .05)
        for i in range(3):
            c.put(i, i)
        self.assertIsNone(c.get(0))
        self.assertEqual(c.get(2), 2)
        time.sleep(.06)
        self.assertIsNone(c.get(2))


if __name__ == '__main__':
    unittest.main()
