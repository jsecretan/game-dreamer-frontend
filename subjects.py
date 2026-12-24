"""Game subjects drawn from Wikipedia, and walks between them.

The pool (built offline by subjects/build_pool.py) is a few tens of thousands of Wikipedia articles
that an LLM judged to be concrete, picture-able and uncontroversial: creatures, places, machines,
crafts, foods, phenomena. Each comes with its intro paragraph, its e5-base vector and its nearest
neighbours, so a walk is just a series of lookups.

- start_points(genre, n): n far-apart subjects, nudged (not dictated) toward the genre.
- step(trail, hops): walk on from the last subject of a trail, skipping near-duplicates.
"""
import json
from pathlib import Path
import random
import threading

import numpy as np

POOL_DIR = Path(__file__).resolve().parent / 'subjects' / 'data' / 'pool'
SKIP_NEAREST = 4      # the closest few neighbours are near-duplicates (a duck -> five kinds of teal)
GENRE_TEMPERATURE = 0.03  # lower = starting subjects lean harder toward the genre


class Pool:
    def __init__(self, pool_dir=POOL_DIR):
        self.subjects = [json.loads(l) for l in open(pool_dir / 'subjects.jsonl')]
        self.index = {s['title']: i for i, s in enumerate(self.subjects)}
        self.vectors = np.load(pool_dir / 'vectors.npy').astype(np.float32)
        self.neighbors = np.load(pool_dir / 'neighbors.npy')
        self._encoder = None
        self._encoder_lock = threading.Lock()
        self._genre_cache = {}

    def __len__(self):
        return len(self.subjects)

    def get(self, title):
        i = self.index.get(title)
        return None if i is None else self.subjects[i]

    # ---- genre nudge (e5-base query embedding, same space as the pool vectors) ----

    def _genre_vector(self, genre):
        key = genre.strip().lower()
        if key not in self._genre_cache:
            with self._encoder_lock:
                if self._encoder is None:
                    from transformers import AutoModel, AutoTokenizer
                    self._encoder = (AutoTokenizer.from_pretrained('intfloat/e5-base'),
                                     AutoModel.from_pretrained('intfloat/e5-base').eval())
                vec = _e5_encode(self._encoder, f'query: {genre}')
            self._genre_cache[key] = vec
        return self._genre_cache[key]

    def start_points(self, genre, n=6, rng=None, exclude=()):
        """n subjects spread far apart, drawn with a soft lean toward the genre."""
        rng = rng or random.Random()
        try:
            sims = self.vectors @ self._genre_vector(genre)
            logits = (sims - sims.max()) / GENRE_TEMPERATURE
            weights = np.exp(logits)
        except Exception as exc:  # no encoder available: no nudge
            print(f'genre nudge unavailable: {exc}', flush=True)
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


def _e5_encode(encoder, text):
    """e5: mean of the last hidden states over real tokens, unit length."""
    import torch
    tok, model = encoder
    batch = tok([text], return_tensors='pt', truncation=True, max_length=64)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    mask = batch['attention_mask'].unsqueeze(-1).float()
    vec = ((hidden * mask).sum(1) / mask.sum(1))[0].numpy().astype(np.float32)
    return vec / np.linalg.norm(vec)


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
