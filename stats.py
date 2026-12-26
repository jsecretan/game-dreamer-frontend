#!/usr/bin/env python3
"""Who has been using Game Dreamer: python stats.py [--days 7] [--events 40] [--session ID]

Reads the events and ideas tables in data/app/dreamer.sqlite3 (see tracking.py)."""
import argparse
from collections import Counter
import datetime as dt
import json
from pathlib import Path
import sqlite3
import time

ROOT = Path(__file__).resolve().parent


def when(ts):
    return dt.datetime.fromtimestamp(ts).strftime('%m-%d %H:%M')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', default=str(ROOT / 'data' / 'app' / 'dreamer.sqlite3'))
    p.add_argument('--days', type=float, default=7)
    p.add_argument('--events', type=int, default=40, help='how many recent visitor actions to list')
    p.add_argument('--session', help='show one session: every event and idea')
    a = p.parse_args()
    db = sqlite3.connect(a.db)

    if a.session:
        for ts, kind, data in db.execute('SELECT ts, kind, data FROM events WHERE session_id=? ORDER BY ts', (a.session,)):
            print(f'{when(ts)}  {kind:14} {data or ""}')
        print()
        for rnd, slot, title, body in db.execute('SELECT round, slot, title, body FROM ideas WHERE session_id=? ORDER BY round, slot', (a.session,)):
            print(f'round {rnd} slot {slot}: {title}\n    {json.loads(body).get("pitch")}')
        return

    since = time.time() - a.days * 86400
    rows = db.execute('SELECT ts, kind, session_id, visitor, country, data FROM events WHERE ts>=? ORDER BY ts', (since,)).fetchall()
    kinds = Counter(r[1] for r in rows)
    visitors = {r[3] for r in rows if r[3]}
    makers = {r[3] for r in rows if r[3] and r[1] in ('session_start', 'branch', 'mutate', 'reroll')}
    print(f'Last {a.days:g} days: {len(visitors)} visitors, {len(makers)} of them generated something')
    print('  ' + ', '.join(f'{k} {n}' for k, n in kinds.most_common()))
    countries = Counter(r[4] for r in rows if r[4] and r[1] == 'page_view')
    if countries:
        print('  page views by country: ' + ', '.join(f'{c} {n}' for c, n in countries.most_common(10)))

    per_day = Counter(dt.datetime.fromtimestamp(r[0]).date() for r in rows if r[1] in ('session_start', 'branch', 'mutate', 'reroll'))
    if per_day:
        print('\nRounds started per day')
        for d in sorted(per_day):
            print(f'  {d}  {per_day[d]:4}  ' + '#' * min(per_day[d], 60))

    done = [json.loads(r[5]) for r in rows if r[1] == 'round_done' and r[5]]
    if done:
        secs = sorted(d['seconds'] for d in done)
        print(f'\nRound time (all six ideas): median {secs[len(secs)//2]} s, slowest {secs[-1]} s over {len(secs)} rounds')
    fails = [r for r in rows if r[1] in ('idea_failed', 'round_failed', 'image_failed')]
    if fails:
        print(f'{len(fails)} failures; latest: {fails[-1][1]} {fails[-1][5]}')

    starts = db.execute("SELECT ts, data FROM events WHERE kind='session_start' AND ts>=? ORDER BY ts DESC LIMIT 15", (since,)).fetchall()
    if starts:
        print('\nRecent briefs')
        for ts, data in starts:
            d = json.loads(data)
            print(f'  {when(ts)}  {" · ".join(v for v in (d.get("genre"), d.get("style")) if v)}')

    visitor_actions = [r for r in rows if r[1] not in ('idea', 'image', 'round_done')][-a.events:]
    if visitor_actions:
        print('\nRecent actions (visitor = salted IP hash)')
        for ts, kind, sid, vis, country, data in visitor_actions:
            d = json.loads(data) if data else {}
            d.pop('ua', None)
            print(f'  {when(ts)}  {(vis or "-")[:8]} {country or "--"}  {kind:14} {sid or "":12}  {json.dumps(d)[:90] if d else ""}')


if __name__ == '__main__':
    main()
