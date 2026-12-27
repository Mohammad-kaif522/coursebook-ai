"""Small Groq chat client: bounded retries, honest error types, token accounting."""
import json
import os
import re
import threading
import time
from pathlib import Path

import requests

URL = 'https://api.groq.com/openai/v1/chat/completions'
MODEL = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
MAX_WAIT = float(os.getenv('GROQ_MAX_WAIT', '25'))     # longest pause we make a user sit through


def load_env(path=Path(__file__).resolve().parent/'.env'):
    """Read KEY=value lines from .env without overriding the real environment."""
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            m = re.match(r'\s*(?:export\s+)?([A-Z_]+)\s*=\s*(.*?)\s*$', line)
            if m and m[2] and not os.getenv(m[1]):
                os.environ[m[1]] = m[2].strip('"\'')
    except OSError:
        pass


class LLMError(Exception):
    """The model could not be reached. This never means the syllabus lacks the information."""
    kind = 'unavailable'
    message = 'The language model is not reachable right now.'

    def __init__(self, detail='', retry_after=None):
        super().__init__(detail or self.message)
        self.retry_after = retry_after


class RateLimited(LLMError):
    kind = 'rate_limited'
    message = 'The free Groq quota is used up for the moment.'


class BadKey(LLMError):
    kind = 'bad_key'
    message = 'The Groq API key was rejected.'


class NoKey(LLMError):
    kind = 'no_key'
    message = 'No Groq API key is configured.'


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = self.failures = self.prompt_tokens = self.completion_tokens = 0

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k)+v)

    def snapshot(self):
        with self.lock:
            return dict(calls=self.calls, failures=self.failures, prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens)


stats = Stats()
_blocked_until = 0.0        # after a long rate limit, answer from evidence immediately instead of hammering the API


def ready():
    return bool(os.getenv('GROQ_API_KEY'))


def _wait_hint(response):
    value = response.headers.get('retry-after')
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    m = re.search(r'try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?', response.text)
    if m and any(m.groups()):
        h, mi, s = (float(x or 0) for x in m.groups())
        return h*3600+mi*60+s
    return 5.0


def chat(messages, schema=None, max_tokens=1300, attempts=3):
    """Return (text, tokens). Raises an LLMError subclass; never returns partial or error text as an answer."""
    global _blocked_until
    key = os.getenv('GROQ_API_KEY')
    if not key:
        raise NoKey()
    if time.time() < _blocked_until:
        raise RateLimited(retry_after=round(_blocked_until-time.time()))
    body = dict(model=MODEL, messages=messages, temperature=0, max_completion_tokens=max_tokens, stream=False)
    if 'gpt-oss' in MODEL:
        body['reasoning_effort'] = os.getenv('GROQ_REASONING', 'low')
    if schema:
        body['response_format'] = dict(type='json_schema', json_schema=dict(name='answer', strict=True, schema=schema))
    waited = 0.0
    last = LLMError()
    for attempt in range(attempts):
        try:
            r = requests.post(URL, json=body, timeout=(8, 45), headers={'Authorization': 'Bearer '+key, 'User-Agent': 'Coursebook/2.0'})
        except requests.RequestException as e:
            stats.add(failures=1)
            last = LLMError(type(e).__name__)
            pause = 1.5*(attempt+1)
        else:
            if r.status_code == 200:
                data = r.json()
                usage = data.get('usage') or {}
                stats.add(calls=1, prompt_tokens=usage.get('prompt_tokens', 0), completion_tokens=usage.get('completion_tokens', 0))
                choice = data['choices'][0]
                text = (choice['message'].get('content') or '').strip()
                if text and choice.get('finish_reason') != 'length':
                    return text, usage.get('total_tokens', 0)
                last = LLMError('truncated output')
                body['max_completion_tokens'] = min(4000, body['max_completion_tokens']*2)
                pause = 0
            else:
                stats.add(failures=1)
                if r.status_code in (401, 403):
                    raise BadKey()
                if r.status_code == 429:
                    pause = _wait_hint(r)+.3
                    last = RateLimited(retry_after=round(pause))
                    if waited+pause > MAX_WAIT:
                        _blocked_until = time.time()+min(pause, 60)
                        raise last
                elif r.status_code == 400 and 'response_format' in body:
                    # Structured output occasionally fails validation on the server: fall back to plain JSON mode.
                    body['response_format'] = dict(type='json_object')
                    last, pause = LLMError('schema rejected'), 0
                elif r.status_code >= 500:
                    last, pause = LLMError('HTTP %d' % r.status_code), 1.5*(attempt+1)
                else:
                    raise LLMError('HTTP %d' % r.status_code)
        if attempt+1 < attempts and pause:
            time.sleep(pause)
            waited += pause
    raise last
