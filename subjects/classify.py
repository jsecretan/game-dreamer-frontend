"""Step 2: ask a local LLM which candidate articles make good, uncontroversial game subjects.

Sends batches of articles (title + start of the intro) and gets back a 0/1/2 rating; 2 goes in the pool.
--mode fast lists only the 2s (3-4x quicker, lenient); --mode careful rates 1 and 2 (use it on what
the fast pass kept).
Results are appended to a JSONL file and already-labelled titles are skipped, so it can be stopped
and resumed. Runs against any OpenAI-compatible server (default: Qwen4 on this machine).

python subjects/classify.py --titles subjects/data/sample-titles.txt --out subjects/data/labels-sample.jsonl"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import requests

HERE = Path(__file__).resolve().parent
KINDS = ['creature', 'plant', 'place', 'natural feature', 'structure', 'object', 'machine', 'vehicle', 'tool',
         'material', 'food', 'process', 'phenomenon', 'craft', 'activity', 'sport', 'job', 'concept', 'other']

RUBRIC = """You are choosing subjects for small, friendly video games. A subject is a Wikipedia article that a game
could be *about* - its setting, its stuff, or how it works.

KEEP an article when it is a concrete thing people can picture and that has something to do or play with:
creatures, plants, landscapes and natural features, remarkable places and landmarks, buildings and structures,
objects, machines, vehicles, tools, materials, foods and drinks, crafts and trades, processes (how something is
made or works), natural phenomena, sports and pastimes as activities, jobs, and well-known scientific ideas that
can be shown visually.

REJECT it when it is any of:
- a real person, family, group of people, or an individual named animal
- a company, brand, product line, organisation, institution, team, or club
- a film, show, book, song, album, game, artwork, character, or any other creative work or franchise
- a war, battle, attack, crime, disaster, accident, epidemic, or other event where people were hurt
- politics, government, law, elections, religion or religious figures, ethnic or national identity
- sexual content, drugs, weapons as their main subject, self-harm, or medical conditions
- administrative or reference trivia: towns and ordinary districts, time zones, phone numbers, visas,
  standards documents, statistics, lists, timelines, taxonomic families with no picture-able features
- too abstract or technical to picture (most mathematics, software internals, protocols)

Then rate each article you did not reject:
1 = acceptable but bland for a game: a particular airport, station, stadium, road or ordinary building; a
    specific locomotive class, car model or aircraft variant; a chemical compound; an obscure species or
    genus with nothing notable about it; a regional dish variant few people know.
2 = a great game subject: vivid and distinctive, with something a game could borrow - how it moves,
    behaves, works, changes or is made - and either widely recognisable or wonderful once explained
    (a lighthouse, a beaver dam, sourdough, a glacier, a pipe organ, an octopus, a hot-air balloon,
    a tide pool, a printing press, a volcano).
Be strict with 2: most acceptable articles are 1.

"""

ANSWER = {
    # fast first pass: lenient (lists some 1s as 2s) but in tests it missed no real 2
    'fast': 'List ONLY the articles you rate 2 - leave out everything rated 0 or 1 - each with its number.',
    # careful pass: full ratings, used to decide the pool
    'careful': 'List every article you rate 1 or 2 (leave rejected ones out), each with its number and rating.',
}


def _schema(mode):
    item = {'n': {'type': 'integer'}}
    if mode == 'careful':
        item['rating'] = {'type': 'integer', 'minimum': 1, 'maximum': 2}
    return {'type': 'object', 'properties': {'listed': {'type': 'array', 'items': {
        'type': 'object', 'properties': item, 'required': list(item)}}}, 'required': ['listed']}


def classify_batch(url, model, batch, mode='careful', timeout=600):
    listing = '\n\n'.join(f'[{i}] {r["title"]}: {" ".join(r["text"][:350].split())}' for i, r in enumerate(batch))
    body = dict(model=model, temperature=0.2, max_tokens=(8 if mode == 'fast' else 14) * len(batch) + 100,
                messages=[{'role': 'system', 'content': RUBRIC + '\n\n' + ANSWER[mode]}, {'role': 'user', 'content': listing}],
                chat_template_kwargs=dict(enable_thinking=False),
                response_format={'type': 'json_schema', 'json_schema': {'name': 'listed', 'schema': _schema(mode)}})
    r = requests.post(f'{url}/chat/completions', json=body, timeout=timeout)
    r.raise_for_status()
    listed = {v['n']: v.get('rating', 2) for v in json.loads(r.json()['choices'][0]['message']['content'])['listed']
              if 0 <= v['n'] < len(batch)}
    return [dict(title=row['title'], rating=listed.get(i, 0), keep=listed.get(i, 0) >= 2, mode=mode)
            for i, row in enumerate(batch)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', default=str(HERE / 'data' / 'candidates.jsonl'))
    p.add_argument('--titles', required=True, help='file with one title per line to label')
    p.add_argument('--out', required=True)
    p.add_argument('--url', default='http://127.0.0.1:8860/v1')
    p.add_argument('--model', default='qwen4-35b-a3b')
    p.add_argument('--batch', type=int, default=40)
    p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--mode', choices=['fast', 'careful'], default='careful')
    a = p.parse_args()

    wanted = [t.rstrip('\n') for t in open(a.titles) if t.strip()]
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)['title'] for l in open(a.out)}
    by_title = {}
    for line in open(a.candidates):
        r = json.loads(line)
        by_title[r['title']] = r
    todo = [by_title[t] for t in wanted if t in by_title and t not in done]
    if a.limit:
        todo = todo[:a.limit]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f'{len(todo)} to label in {len(batches)} batches ({len(done)} already done)', flush=True)
    t0, n = time.time(), 0
    with open(a.out, 'a') as out, ThreadPoolExecutor(a.parallel) as pool:
        for result in pool.map(lambda b: _safe(classify_batch, a.url, a.model, b, a.mode), batches):
            for v in result:
                out.write(json.dumps(v) + '\n')
            out.flush()
            n += 1
            if n % 20 == 0 or n == len(batches):
                rate = n * a.batch / (time.time() - t0)
                print(f'{n}/{len(batches)} batches, {rate:.1f} articles/s, eta {(len(batches) - n) * a.batch / rate / 60:.0f} min', flush=True)


def _safe(fn, *args):
    for attempt in range(3):
        try:
            return fn(*args)
        except Exception as exc:
            print(f'batch failed ({exc}); retry {attempt + 1}', flush=True)
            time.sleep(5)
    return []


if __name__ == '__main__':
    main()
