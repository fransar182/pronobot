"""Gemini API client that stays inside the free quotas."""
import asyncio
import json
import re
import time

import httpx

BASE = 'https://generativelanguage.googleapis.com/v1beta'
# Best first. Each model has its own daily quota, so several models also mean more forecasts per day.
STRONG = ['gemini-4-hydrogen', 'gemini-3.8-flash', 'gemini-helium', 'gemini-3.7-flash', 'gemini-3.6-flash',
          'gemini-3.5-flash', 'gemini-3-flash-preview']
SCOUTS = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemma-4-31b-it', 'gemma-4-26b-a4b-it']


class NoQuota(Exception):
    pass


class Gemini:
    def __init__(self, key, client, gap=13.0, log=print):
        self.http, self.gap, self.log = client, gap, log
        self.headers = {'x-goog-api-key': key}
        self.off = {}
        self.plain = set()
        self.last, self.locks, self.used = {}, {}, {}
        self.known = None
        self.fails = {}

    def busy(self, model, slow=False):
        """After two failures in a row, or one very slow answer, the model rests for 10 minutes and another one takes its place."""
        self.fails[model] = self.fails.get(model, 0) + 1
        if slow or self.fails[model] >= 2:
            self.fails[model] = 0
            self.off[model] = time.time() + 600
            return True
        return False

    async def start(self):
        """Ask which models exist, because Google renames and retires them often."""
        names, token = set(), None
        while True:
            r = await self.http.get(f'{BASE}/models', headers=self.headers, timeout=60,
                                    params={'pageSize': 1000, **({'pageToken': token} if token else {})})
            if r.status_code != 200:
                raise RuntimeError(f'Gemini key problem: {r.status_code} {r.text[:200]}')
            data = r.json()
            names |= {m['name'].split('/')[-1] for m in data.get('models', [])
                      if 'generateContent' in m.get('supportedGenerationMethods', [])}
            token = data.get('nextPageToken')
            if not token:
                break
        self.known = names
        self.log(f'Strong models: {self.strong()} | scouts: {self.scouts()}')

    def ready(self, name):
        return (self.known is None or name in self.known) and self.off.get(name, 0) < time.time()

    def strong(self):
        return [m for m in STRONG if self.ready(m)]

    def scouts(self):
        return [m for m in SCOUTS if self.ready(m)]

    async def ask(self, model, prompt, temperature=None, think=True, timeout=240):
        lock = self.locks.setdefault(model, asyncio.Lock())
        for attempt in range(4):
            if not self.ready(model):
                raise NoQuota(model)
            config = {'maxOutputTokens': 40000}
            if temperature is not None:
                config['temperature'] = temperature
            if think and model not in self.plain:
                config['thinkingConfig'] = {'thinkingLevel': 'high'}
            async with lock:  # One request at a time and spaced, because of the limit per minute.
                wait = self.last.get(model, 0) + self.gap - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                self.last[model] = time.monotonic()
            try:
                r = await self.http.post(f'{BASE}/models/{model}:generateContent', headers=self.headers,
                                         timeout=timeout, json={
                                             'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
                                             'generationConfig': config})
            except httpx.TransportError as e:
                self.log(f'  {model}: {type(e).__name__}')
                if self.busy(model, slow=isinstance(e, httpx.ReadTimeout)):
                    raise RuntimeError(f'{model}: no connection')
                continue
            if r.status_code == 200:
                self.fails[model] = 0
                self.used[model] = self.used.get(model, 0) + 1
                first = (r.json().get('candidates') or [{}])[0]
                if first.get('finishReason') not in (None, 'STOP'):
                    self.log(f"  {model}: finished with {first['finishReason']}")
                parts = (first.get('content') or {}).get('parts') or []
                text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
                if text.strip():
                    return text
                self.log(f'  {model}: empty answer')
                continue
            if r.status_code == 400 and 'think' in r.text.lower() and model not in self.plain:
                self.plain.add(model)
                continue
            if r.status_code == 429:
                seconds = retry_seconds(r.text)
                if 'PerDay' in r.text or seconds > 120:
                    self.off[model] = time.time() + 3600
                    limit = re.findall(r'"quotaValue":\s*"(\d+)"', r.text)
                    self.log(f'  {model}: daily quota used, limit {limit or "unknown"}, {self.used.get(model, 0)} answers in this run')
                    raise NoQuota(model)
                await asyncio.sleep(seconds or self.gap)
                continue
            if r.status_code in (400, 403, 404):
                self.off[model] = time.time() + 6 * 3600
                self.log(f'{model}: not usable, {r.status_code} {r.text[:150]}')
                raise NoQuota(model)
            self.log(f'  {model}: {r.status_code} {" ".join(r.text.split())[:120]}')
            if self.busy(model):
                raise RuntimeError(f'{model}: overloaded, resting')
            await asyncio.sleep(self.gap)
        raise RuntimeError(f'{model}: no answer after several tries')

    async def scout(self, prompt):
        """Cheap work: try the small models in order until one answers."""
        for model in self.scouts():
            try:
                return await self.ask(model, prompt, think=False, timeout=180)
            except (NoQuota, RuntimeError):
                continue
        raise NoQuota('small models')


def retry_seconds(text):
    m = re.search(r'"retryDelay":\s*"([\d.]+)s"', text)
    return float(m.group(1)) + 1 if m else 0


def last_json(text):
    """The last valid JSON object in an answer, with or without a code block."""
    decoder, found = json.JSONDecoder(), None
    i = text.find('{')
    while i >= 0:
        try:
            value, end = decoder.raw_decode(text, i)
            if isinstance(value, dict):
                found = value
            i = text.find('{', max(end, i + 1))
        except ValueError:
            i = text.find('{', i + 1)
    if found is None:
        raise ValueError('no JSON in the answer')
    return found
