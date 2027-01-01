"""Look for new questions, research them, forecast and send. Run with: python -m pronobot.main"""
import argparse
import asyncio
import datetime as dt
import os
import re
import sys
import time

import httpx

from . import forecast
from .llm import STRONG, Gemini, NoQuota
from .metaculus import Metaculus
from .research import Research

SAMPLES = 5        # Different strong models per question.
MIN_SAMPLES = 2    # With fewer, wait for quota. A question without forecast scores 0, a bad one scores less.
ENOUGH, SOFT, HARD = 3, 240, 600  # With 3 forecasts wait up to 4 minutes for the others, at most 10.
MARGIN = 240       # Seconds before the close when it is too late to start.


def say(text):
    print(f'{dt.datetime.now(dt.timezone.utc):%H:%M:%S} {text}', flush=True)


async def answer(q, api, llm, research, send=True, show=False):
    now = dt.datetime.now(dt.timezone.utc)
    left = (q['closes'] - now).total_seconds() if q['closes'] else 1e9
    if left < MARGIN:
        say(f"Too late: {q['title'][:80]}")
        return False
    if len(llm.strong()) < MIN_SAMPLES:
        say('Not enough daily quota for a good forecast. It will try again in the next round.')
        return False
    # The list of questions does not always say which ones are answered, so ask before spending quota.
    if send and not await api.still_needed(q):
        return None
    say(f"[{q['type']}] {q['title'][:110]}")
    evidence = await asyncio.wait_for(research.run(q, now), min(900, left * 0.5))
    failed = [s.split('\n')[0] for s in evidence.split('### ')[1:] if 'Not available (' in s[:400]]
    say(f"  research: {evidence.count('### ')} lookups, {len(evidence)} characters" + (f', failed: {failed}' if failed else ''))
    text = forecast.prompt(q, evidence, now)
    queue, models = llm.strong(), []

    async def one(model):
        for _ in range(2):
            try:
                reply = await llm.ask(model, text)
                return model, forecast.read(q, reply), reply
            except (ValueError, TypeError, AttributeError) as e:
                say(f'  {model}: unusable answer ({e})')
            except (NoQuota, RuntimeError) as e:
                say(f'  {model}: {e}')
                return None
        return None

    def launch():
        models.append(queue.pop(0))
        return asyncio.create_task(one(models[-1]))

    began = time.monotonic()
    limit = max(30, min(HARD, left * 0.9 - (dt.datetime.now(dt.timezone.utc) - now).total_seconds()))
    running, good = {launch() for _ in range(min(SAMPLES, len(queue)))}, []
    while running:
        spent = time.monotonic() - began
        stop = min(limit, SOFT) if len(good) >= ENOUGH else limit
        if spent >= stop:
            break
        done, running = await asyncio.wait(running, timeout=min(10, stop - spent), return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            if t.exception() is None and t.result():
                good.append(t.result())
            elif queue:  # Another model takes the place of the one that failed.
                running.add(launch())
    for t in running:
        t.cancel()
    await asyncio.gather(*running, return_exceptions=True)
    say(f'  {len(good)} forecasts in {time.monotonic() - began:.0f} s')
    if len(good) < MIN_SAMPLES:
        say(f'  only {len(good)} forecast(s), not sent')
        return False
    # The first models of the list are the newest and get a little more weight.
    weights = [1.5 if m in STRONG[:2] else 1.0 for m, _, _ in good]
    payload, summary = forecast.combine(q, [f for _, f, _ in good], weights)
    # The log of a public repository is public, so the forecast is shown only in the test area.
    say(f'  {summary if show else "ready"}  ({", ".join(m for m, _, _ in good)})')
    if send:
        if not await api.still_needed(q):
            say('  closed or already answered, not sent')
            return False
        await api.send(q, payload, comment(q, summary, good, evidence))
        say('  sent')
    return True


def comment(q, summary, good, evidence):
    parts = [f'Final forecast: {summary}', 'Weighted average of independent forecasts by several models over the same research.']
    for model, _, reply in good:
        parts.append(f'## {model}\n{reply.strip()[-1000:]}')
    sources = re.findall(r'^### (.+)$', evidence, re.M)
    parts.append('## Lookups\n' + '\n'.join(f'- {s[:120]}' for s in sources[:20]))
    return '\n\n'.join(parts)[:8000]


async def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--tournaments', default=os.getenv('TOURNAMENTS') or 'spring-futureeval-2027,minibench')
    p.add_argument('--minutes', type=float, default=0, help='keep looking for new questions during this time')
    p.add_argument('--every', type=float, default=8, help='minutes between searches')
    p.add_argument('--limit', type=int, default=0, help='maximum number of questions')
    p.add_argument('--dry', action='store_true', help='do everything except sending')
    a = p.parse_args(argv)
    token, key = os.getenv('METACULUS_TOKEN', '').strip(), os.getenv('GEMINI_API_KEY', '').strip()
    if not token or not key:
        say('Missing secret: METACULUS_TOKEN and GEMINI_API_KEY are required.')
        return 2
    start, sent, tries, errors = time.monotonic(), 0, {}, 0
    async with httpx.AsyncClient() as client:
        api, llm = Metaculus(token, client), Gemini(key, client, log=say)
        research = Research(client, llm, os.getenv('ASKNEWS_API_KEY', '').strip() or None,
                            os.getenv('TAVILY_API_KEY', '').strip() or None, say)
        await llm.start()
        while True:
            for name in [t.strip() for t in a.tournaments.split(',') if t.strip()]:
                try:
                    found = await api.open_questions(name)
                except (RuntimeError, httpx.HTTPError) as e:
                    say(f'{name}: {e}')
                    errors += 1
                    continue
                found = [q for q in found if tries.get(q['id'], 0) < 3]
                say(f'{name}: {len(found)} question(s) to answer')
                for q in found:
                    if a.limit and sent >= a.limit:
                        return 0
                    if len(llm.strong()) < MIN_SAMPLES:
                        say('Daily quota used. Waiting.')
                        break
                    tries[q['id']] = tries.get(q['id'], 0) + 1
                    try:
                        result = await answer(q, api, llm, research, not a.dry, a.dry or name == 'bot-testing-area')
                        sent += bool(result)
                        if result is None:
                            tries[q['id']] = 99
                            say(f"Already answered or closed: {q['title'][:80]}")
                    except Exception as e:  # One bad question must not stop the others.
                        errors += 1
                        say(f'  failed: {type(e).__name__}: {e}')
            if time.monotonic() - start + a.every * 60 > a.minutes * 60:
                break
            await asyncio.sleep(a.every * 60)
        say(f'End: {sent} forecast(s), {errors} error(s). Requests used: {llm.used}')
    return 1 if errors and not sent else 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
