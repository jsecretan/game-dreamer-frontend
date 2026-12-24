"""Embeddings index over the cached Steam dataset, used by novelty.py to ground novelty
scoring: a candidate idea is only as novel as it is distinct from its nearest real neighbors, so
every cached Steam listing is embedded once (cached to disk), and at score time the candidate is
embedded and compared by plain cosine similarity against that cache - no vector DB needed at this
corpus size (~5k rows, a few MB of float32).

Backend: a local llama-server running Qwen3-Embedding-0.6B (EMBED_URL, default
http://127.0.0.1:8797/v1) unless EMBED_BACKEND=openai (text-embedding-3-small, needs
OPENAI_API_KEY). The cache records which model built it and is rebuilt when that changes. If the
backend is down, callers catch the error and degrade gracefully (see novelty._score_safe).
"""
import json
import os
from pathlib import Path

import numpy as np
import requests

from llm import environment

ROOT = Path(__file__).resolve().parent.parent
environment()
EMBED_BACKEND = os.environ.get('EMBED_BACKEND', 'local')
EMBED_MODEL = 'text-embedding-3-small' if EMBED_BACKEND == 'openai' else 'qwen3-embedding-0.6b'
_suffix = '' if EMBED_BACKEND == 'openai' else '-' + EMBED_MODEL
CACHE_PATH = ROOT / 'data' / f'steam-embeddings{_suffix}.npy'
CACHE_META_PATH = ROOT / 'data' / f'steam-embeddings{_suffix}-meta.json'
BATCH_SIZE = 500 if EMBED_BACKEND == 'openai' else 32

_corpus_embeddings = None
_corpus_appids = None


def _row_text(row):
    return f"{row['name']}: {row['description']}"


def _embed(texts):
    """texts -> an (n, dim) float32 array, L2-normalized so dot product gives cosine similarity."""
    if EMBED_BACKEND == 'openai':
        url = 'https://api.openai.com/v1/embeddings'
        headers = {'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}
    else:
        url = os.environ.get('EMBED_URL', 'http://127.0.0.1:8797/v1').rstrip('/') + '/embeddings'
        headers = {}
    out = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        resp = requests.post(url, headers=headers, json=dict(model=EMBED_MODEL, input=batch), timeout=300)
        if not resp.ok:
            raise RuntimeError(f'{EMBED_MODEL} embeddings returned HTTP {resp.status_code}: {resp.text[:300]}')
        data = sorted(resp.json()['data'], key=lambda d: d['index'])
        out.extend(d['embedding'] for d in data)
    arr = np.array(out, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def _load_or_build_corpus(pool):
    global _corpus_embeddings, _corpus_appids
    appids = [r['appid'] for r in pool]
    if _corpus_embeddings is not None and _corpus_appids == appids:
        return _corpus_embeddings
    if CACHE_PATH.exists() and CACHE_META_PATH.exists():
        meta = json.loads(CACHE_META_PATH.read_text())
        if meta.get('appids') == appids and meta.get('model') == EMBED_MODEL:
            _corpus_embeddings, _corpus_appids = np.load(CACHE_PATH), appids
            return _corpus_embeddings
    arr = _embed([_row_text(r) for r in pool])
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(CACHE_PATH, arr)
    CACHE_META_PATH.write_text(json.dumps(dict(model=EMBED_MODEL, appids=appids)))
    _corpus_embeddings, _corpus_appids = arr, appids
    return arr


def top_k_similar(pool, query_text, k=5):
    """[(row, cosine_similarity), ...] for the k Steam rows nearest query_text."""
    corpus = _load_or_build_corpus(pool)
    q = _embed([query_text])[0]
    sims = corpus @ q
    idx = np.argsort(-sims)[:k]
    return [(pool[i], float(sims[i])) for i in idx]


# Sampling temperature in similarity units; Qwen's nearest-neighbor similarities are ~0.73x as
# spread out as OpenAI's (std of the top 40 per query, 400 sampled games), so it scales down to match.
SAMPLE_TEMPERATURE = 0.15 if EMBED_BACKEND == 'openai' else 0.11


def weighted_sample(pool, query_text, k, pool_size=None, temperature=SAMPLE_TEMPERATURE, exclude_appids=None):
    """Weighted-random k rows near query_text, rather than the strict top k: narrows to the closest
    `pool_size` rows by cosine similarity (default max(k*4, 20)), then samples k of those without
    replacement with probability weighted toward the closer ones (softmax(similarity/temperature)).
    Used for Steam-grounded idea generation, where always handing the LLM the exact same nearest
    neighbors for a given genre/style would make every round converge on the same handful of games."""
    pool_size = pool_size or max(k * 4, 20)
    corpus = _load_or_build_corpus(pool)
    q = _embed([query_text])[0]
    sims = corpus @ q
    exclude = exclude_appids or set()
    order = [i for i in np.argsort(-sims) if pool[i]['appid'] not in exclude][:pool_size]
    if len(order) <= k:
        chosen = order
    else:
        cand_sims = np.array([sims[i] for i in order])
        weights = np.exp((cand_sims - cand_sims.max()) / temperature)
        weights /= weights.sum()
        chosen = np.random.choice(order, size=k, replace=False, p=weights).tolist()
    return [(pool[i], float(sims[i])) for i in chosen]
