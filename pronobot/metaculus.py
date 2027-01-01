"""Small Metaculus API client."""
import asyncio
import datetime as dt

import httpx

BASE = 'https://www.metaculus.com/api'
TYPES = ('binary', 'multiple_choice', 'numeric', 'discrete')


def when(text):
    return dt.datetime.fromisoformat(text.replace('Z', '+00:00')) if text else None


class Metaculus:
    def __init__(self, token, client, pause=1.0):
        self.http, self.pause = client, pause
        self.headers = {'Authorization': f'Token {token}'}

    async def _call(self, method, path, **kw):
        for attempt in range(5):
            try:
                r = await self.http.request(method, BASE + path, headers=self.headers, timeout=60, **kw)
            except httpx.TransportError:
                # A forecast or comment may already have arrived, so only reads are repeated.
                if method != 'GET' or attempt == 4:
                    raise
                await asyncio.sleep(self.pause * 2 ** attempt)
                continue
            if r.status_code == 429 or (r.status_code >= 500 and method == 'GET'):
                wait = r.headers.get('retry-after', '')
                await asyncio.sleep(min(60, float(wait)) if wait.isdigit() else self.pause * 2 ** attempt)
                continue
            break
        if r.status_code >= 400:
            raise RuntimeError(f'Metaculus {method} {path}: {r.status_code} {r.text[:300]}')
        return r.json() if r.content else None

    async def open_questions(self, tournament):
        """Open questions of a tournament that this bot has not forecast yet."""
        out, offset = [], 0
        while True:
            data = await self._call('GET', '/posts/', params={
                'limit': 50, 'offset': offset, 'tournaments': [tournament], 'statuses': 'open',
                'forecast_type': ','.join(TYPES), 'include_description': 'true', 'with_cp': 'true',
                'order_by': 'scheduled_close_time'})
            rows = data.get('results', [])
            for post in rows:
                q = post.get('question')
                if not q or q.get('status') != 'open' or q.get('type') not in TYPES:
                    continue
                if already_done(q):
                    continue
                out.append(question(post, q, tournament))
            offset += len(rows)
            if not data.get('next') or not rows:
                return out

    async def still_needed(self, q):
        """Check again just before sending: open, and without a forecast from another run."""
        post = await self._call('GET', f"/posts/{q['post_id']}/")
        now = post.get('question') or {}
        return now.get('status') == 'open' and not already_done(now)

    async def send(self, q, payload, comment):
        body = {'probability_yes': None, 'probability_yes_per_category': None, 'continuous_cdf': None, **payload}
        await self._call('POST', '/questions/forecast/', json=[{'question': q['id'], 'source': 'api', **body}])
        await self._call('POST', '/comments/create/', json={
            'text': comment, 'parent': None, 'included_forecast': True, 'is_private': True, 'on_post': q['post_id']})


def already_done(q):
    latest = ((q.get('my_forecasts') or {}).get('latest') or {})
    return latest.get('forecast_values') is not None


def question(post, q, tournament):
    scale = q.get('scaling') or {}
    return {
        'id': q['id'], 'post_id': post['id'], 'tournament': tournament, 'type': q['type'],
        'title': q.get('title') or post.get('title') or '', 'background': q.get('description') or '',
        'criteria': q.get('resolution_criteria') or '', 'fine_print': q.get('fine_print') or '',
        'unit': q.get('unit') or '', 'options': q.get('options') or [],
        'opens': when(q.get('open_time')), 'closes': when(q.get('scheduled_close_time')),
        'resolves': when(q.get('scheduled_resolve_time')),
        'low': scale.get('range_min'), 'high': scale.get('range_max'), 'zero': scale.get('zero_point'),
        'bins': scale.get('inbound_outcome_count') or 200,
        'open_low': bool(q.get('open_lower_bound')), 'open_high': bool(q.get('open_upper_bound')),
    }
