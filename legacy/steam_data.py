#!/usr/bin/env python3
"""Cache a broad, genre-varied sample of the Steam games dataset via the HF
datasets-server rows API (plain JSON, no `datasets`/`pyarrow` dependency).

Run once (or to refresh): `python3 steam_data.py`
"""
import html
import json
from pathlib import Path
import random
import re
import time
import requests

DATASET = 'FronkonGames/steam-games-dataset'
ROWS_URL = 'https://datasets-server.huggingface.co/rows'
CACHE = Path(__file__).resolve().parent.parent / 'data' / 'steam-cache.jsonl'
MANIFEST = Path(__file__).resolve().parent.parent / 'data' / 'steam-manifest.json'
PAGE = 100


def clean(value):
    return re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', str(value or '')))).strip()


def normalize(row):
    name = clean(row.get('name'))
    desc = clean(row.get('short_description') or row.get('detailed_description'))
    if not name or len(desc) < 60 or 'playtest' in name.lower():
        return None
    return dict(appid=str(row.get('appID', '')), name=name, description=desc[:1200],
                genres=[g for g in (row.get('genres') or []) if g],
                tags=[t for t in (row.get('tags') or []) if t][:12])


def fetch_page(offset, length=PAGE):
    for attempt in range(5):
        try:
            resp = requests.get(ROWS_URL, params=dict(dataset=DATASET, config='default',
                                 split='train', offset=offset, length=length), timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(20, 2 ** attempt * 2))
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError('datasets-server retry budget exhausted')


def build_cache(pages=60, seed=7):
    first = fetch_page(0, length=1)
    total = first['num_rows_total']
    rng = random.Random(seed)
    offsets = sorted(rng.sample(range(0, max(1, total - PAGE)), min(pages, max(1, total // PAGE))))
    records, seen = [], set()
    for i, offset in enumerate(offsets):
        try:
            page = fetch_page(offset)
        except (requests.RequestException, RuntimeError) as exc:
            print(f'  skipping offset {offset}: {exc}', flush=True)
            continue
        for entry in page['rows']:
            item = normalize(entry['row'])
            if item and item['appid'] not in seen:
                records.append(item)
                seen.add(item['appid'])
        print(f'  fetched offset {offset} ({i + 1}/{len(offsets)}), {len(records)} usable rows so far', flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(''.join(json.dumps(r) + '\n' for r in records))
    MANIFEST.write_text(json.dumps(dict(dataset=DATASET, total_rows_in_dataset=total,
                                         usable_rows=len(records), pages_fetched=len(offsets),
                                         fetched_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=2))
    print(f'Cached {len(records)} usable rows to {CACHE}')
    return records


def load_pool():
    if not CACHE.exists():
        build_cache()
    return [json.loads(line) for line in CACHE.read_text().splitlines() if line.strip()]


if __name__ == '__main__':
    build_cache()
