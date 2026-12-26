"""Game subjects drawn from Wikipedia, and walks between them.

The pool (built offline by subjects/build_pool.py) is a few tens of thousands of Wikipedia articles
that an LLM judged to be concrete, picture-able and uncontroversial: creatures, places, machines,
crafts, foods, phenomena. Each comes with its intro paragraph, its e5-base vector and its nearest
neighbours, so a walk is just a series of lookups.

- start_points(n): n far-apart subjects from the whole pool.
- step(trail, hops): walk on from the last subject of a trail, skipping near-duplicates.
"""
import json
from pathlib import Path
import random
import threading

import numpy as np

POOL_DIR = Path(__file__).resolve().parent / 'subjects' / 'data' / 'pool'
SKIP_NEAREST = 4      # the closest few neighbours are near-duplicates (a duck -> five kinds of teal)


class Pool:
    def __init__(self, pool_dir=POOL_DIR):
        self.subjects = [json.loads(l) for l in open(pool_dir / 'subjects.jsonl')]
        self.index = {s['title']: i for i, s in enumerate(self.subjects)}
        self.vectors = np.load(pool_dir / 'vectors.npy').astype(np.float32)
        self.neighbors = np.load(pool_dir / 'neighbors.npy')

    def __len__(self):
        return len(self.subjects)

    def get(self, title):
        i = self.index.get(title)
        return None if i is None else self.subjects[i]

    def start_points(self, n=6, rng=None, exclude=()):
        """n subjects spread far apart across the whole pool."""
        rng = rng or random.Random()
        weights = np.ones(len(self.subjects))
        for t in exclude:
            if t in self.index:
                weights[self.index[t]] = 0
        weights = weights / weights.sum()
        nprng = np.random.default_rng(rng.randrange(2**32))
        candidates = nprng.choice(len(self.subjects), size=min(60, len(self.subjects)), replace=False, p=weights)
        chosen = [int(candidates[0])]
        while len(chosen) < n:  # farthest-point: each next pick is the least like those already chosen
            closeness = (self.vectors[candidates] @ self.vectors[chosen].T).max(axis=1)
            closeness[np.isin(candidates, chosen)] = np.inf
            chosen.append(int(candidates[int(np.argmin(closeness))]))
        return [self.subjects[i]['title'] for i in chosen]

    def step(self, trail, hops=1, rng=None, avoid=()):
        """Walk `hops` steps on from trail[-1]; returns the extended trail."""
        rng = rng or random.Random()
        trail = list(trail)
        seen = set(trail) | set(avoid)
        for _ in range(hops):
            here = self.index.get(trail[-1])
            if here is None:
                break
            options = [int(j) for j in self.neighbors[here][SKIP_NEAREST:] if self.subjects[j]['title'] not in seen]
            if not options:
                options = [int(j) for j in self.neighbors[here] if self.subjects[j]['title'] not in seen]
            if not options:
                break
            # lean toward the nearer of the remaining neighbours so a step stays recognisably related
            pick = options[min(int(rng.expovariate(1 / 6)), len(options) - 1)]
            trail.append(self.subjects[pick]['title'])
            seen.add(trail[-1])
        return trail


_pool = None
_pool_lock = threading.Lock()


def load_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = Pool()
        return _pool


def wiki_url(title):
    return 'https://en.wikipedia.org/wiki/' + title.replace(' ', '_')
