#!/usr/bin/env python3
"""Side-by-side: the retired Steam-grounded generator vs Wikipedia subjects, on the same briefs.

Runs founding rounds (six ideas each) with both generators for each brief, plus one mutation round
of the new generator per brief, and writes everything with timings to bench/compare-ideas.json.
Run on the box with the idea LLM (no images are made).

python bench/compare_ideas.py [--briefs 5]"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
llm.environment()
import ideas  # noqa: E402
ideas.KEEP_CANDIDATES = True

# (genre, style): the genre is only used by the legacy generator; the current one takes just the style
BRIEFS = [('Puzzle', '2D pixel art'), ('Horror', '3D first-person'), ('Racing', '3D low-poly'),
          ('Strategy', 'Top-down'), ('Platformer', 'Side-scroller'), ('Simulation', '2D flat/vector')]


def run_round(fn, *args):
    out, lock, t0 = [None] * 6, threading.Lock(), time.time()

    def on_ready(slot, idea, err):
        with lock:
            out[slot] = dict(idea or {}, error=err, seconds=round(time.time() - t0, 1))
    fn(*args, on_ready)
    return [o for o in out if o], round(time.time() - t0, 1)


def phrase_stats(rounds):
    pitches = [i.get('pitch', '') for r in rounds for i in r if i.get('pitch')]
    text = ' '.join(pitches).lower()
    markers = {k: len(re.findall(p, text)) for k, p in [
        ('"twist"', r'\btwist'), ('"every ..."', r'\bevery (?:miss|step|crash|item|action|move)'),
        ('"the one"', r'\bthe (?:one|single)\b'), ('"but"', r'\bbut\b')]}
    markers['opens "You are/play"'] = sum(bool(re.match(r'\s*you (?:are|play)\b', p.lower())) for p in pitches)
    kinds = [i.get('plays_like', '') for r in rounds for i in r if i.get('pitch')]
    markers['plays_like with a capital'] = sum(bool(re.search(r'(?<!^)\b(?!(?:2D|3D)\b)[A-Z]', k)) for k in kinds)
    words = re.findall(r"[a-z']+", text)
    trigrams = Counter(zip(words, words[1:], words[2:]))
    common = [(' '.join(t), n) for t, n in trigrams.most_common(40)
              if n > 2 and not set(t) <= {'the', 'a', 'to', 'and', 'of', 'you', 'your', 'in', 'it', 'is', 'as'}][:8]
    return dict(ideas=len(pitches), markers=markers, repeated_trigrams=common,
                mean_pitch_words=round(sum(len(p.split()) for p in pitches) / max(1, len(pitches)), 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--briefs', type=int, default=5)
    p.add_argument('--skip-old', action='store_true')
    p.add_argument('--out', default='compare-ideas.json')
    a = p.parse_args()
    global OUT
    OUT = a.out
    results = dict(briefs=[])
    if not a.skip_old:
        from legacy import ideas_steam
        from legacy.steam_data import load_pool
        steam_pool = load_pool()
    for genre, style in BRIEFS[:a.briefs]:
        entry = dict(genre=genre, style=style)
        if not a.skip_old:
            entry['old'], entry['old_seconds'] = run_round(ideas_steam.founding_round, genre, style, steam_pool, [], [])
            print(f'{genre}/{style}: old {entry["old_seconds"]} s', flush=True)
        entry['new'], entry['new_seconds'] = run_round(ideas.founding_round, style, [], [])
        print(f'{genre}/{style}: new {entry["new_seconds"]} s', flush=True)
        good = [i for i in entry['new'] if i.get('title')]
        if good:
            parent = good[0]
            pdict = dict(title=parent['title'], pitch=parent['pitch'], mechanics=parent['mechanics'],
                         trail=parent['inspiration']['trail'])
            archive = [dict(title=i['title'], pitch=i['pitch'], subject=i['inspiration']['subject']) for i in good]
            entry['mutation_parent'] = parent['title']
            entry['mutation'], entry['mutation_seconds'] = run_round(ideas.mutation_round, style, pdict, archive,
                                                                     [dict(title=parent['title'], pitch=parent['pitch'])])
            print(f'{genre}/{style}: mutation {entry["mutation_seconds"]} s', flush=True)
        results['briefs'].append(entry)
        Path(ROOT / 'bench' / OUT).write_text(json.dumps(results, indent=1))
    if not a.skip_old:
        results['old_stats'] = phrase_stats([b['old'] for b in results['briefs']])
    results['new_stats'] = phrase_stats([b['new'] + b.get('mutation', []) for b in results['briefs']])
    Path(ROOT / 'bench' / OUT).write_text(json.dumps(results, indent=1))
    print(json.dumps({k: v for k, v in results.items() if k.endswith('stats')}, indent=1))


if __name__ == '__main__':
    main()
