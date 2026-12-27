"""Coursebook: a cited question-answering app for one curriculum PDF. Run `python app.py`."""
import getpass
import os
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import pymupdf
from flask import Flask, Response, request, send_file
from werkzeug.exceptions import HTTPException

import llm

ROOT = Path(__file__).resolve().parent
PDF = ROOT/'curriculum.pdf'

llm.load_env()                                   # must come first: .env may set PORT
PORT = int(os.getenv('PORT', '8765'))

import answering  # noqa: E402  (the index is built after the environment is ready)

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=['localhost', '127.0.0.1'])
engine = answering.create(PDF)
_pages, _pages_lock = OrderedDict(), threading.Lock()


@app.after_request
def headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    if response.mimetype == 'text/html':
        response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'"
        response.headers['Cache-Control'] = 'no-cache'
    return response


@app.errorhandler(HTTPException)
def http_error(err):
    return dict(error=err.description), err.code


@app.errorhandler(Exception)
def crash(err):
    app.logger.exception('Unhandled error')         # details stay in the terminal
    return dict(error='Something went wrong while answering. Please try again.'), 500


@app.get('/')
def home():
    return send_file(ROOT/'index.html')


@app.get('/pdf')
def pdf():
    return send_file(PDF)


@app.get('/page/<int:number>.png')
def page_image(number):
    """One PDF page as an image, so citations open inside the app on every device."""
    if not 1 <= number <= 406:
        return dict(error='No such page.'), 404
    with _pages_lock:
        data = _pages.get(number)
        if data is None:
            with pymupdf.open(PDF) as doc:
                data = doc[number-1].get_pixmap(dpi=110).tobytes('png')
            _pages[number] = data
            while len(_pages) > 24:
                _pages.popitem(last=False)
    return Response(data, mimetype='image/png', headers={'Cache-Control': 'private, max-age=86400'})


@app.get('/model')
def info():
    return dict(model=llm.MODEL, ready=llm.ready())


@app.get('/stats')
def stats():
    a = engine.answers
    return dict(llm.stats.snapshot(), cache_hits=a.hits, cache_misses=a.misses)


def session_id(data):
    sid = data.get('session')
    return sid if isinstance(sid, str) and re.fullmatch(r'[A-Za-z0-9-]{8,64}', sid) else None


@app.post('/clear')
def clear():
    data = request.get_json(silent=True)
    if isinstance(data, dict) and session_id(data):
        engine.sessions.clear(session_id(data))
    return dict(ok=True)


@app.post('/ask')
def ask():
    data = request.get_json(silent=True)
    q = data.get('question') if isinstance(data, dict) else None
    if not isinstance(q, str) or not 0 < len(q.strip()) <= 600:
        return dict(error='Please enter a question of up to 600 characters.'), 400
    q = re.sub(r'[\x00-\x1f\x7f]+', ' ', q)
    return engine.ask(' '.join(q.split()), session_id(data))


if __name__ == '__main__':
    if not llm.ready() and sys.stdin.isatty():
        os.environ['GROQ_API_KEY'] = getpass.getpass('Groq API key (press Enter to run without generated answers): ').strip()
    print(f'Coursebook is ready at http://127.0.0.1:{PORT}', flush=True)
    app.run(host='127.0.0.1', port=PORT, threaded=True, load_dotenv=False)
