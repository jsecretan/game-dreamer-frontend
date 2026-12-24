"""Step 3: cheap prefilter so the LLM only sees plausible subjects.

Pulls each candidate's stored e5-base vector out of the txtai faiss index, trains a logistic
regression on the LLM-labelled sample, and writes the titles that clear a high-recall threshold.
Needs faiss + scikit-learn (any venv that has them).

python subjects/prefilter.py --labels subjects/data/labels-sample.jsonl"""
import argparse
import glob
import json
from pathlib import Path
import sqlite3

import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = glob.glob('/mnt/ml/models/hf_hub/models--neuml--txtai-wikipedia/snapshots/*/')[0]


def candidate_vectors(titles, cache):
    if Path(cache).exists():
        return np.load(cache)
    import faiss  # imported here: loading it next to scikit-learn segfaults (OpenMP clash)
    db = sqlite3.connect(f'file:{SNAP}documents?mode=ro', uri=True)
    index_of = dict(db.execute('SELECT id, indexid FROM sections'))
    index = faiss.read_index(SNAP + 'embeddings')  # keep a reference: the IVF view dies with it
    ivf = faiss.extract_index_ivf(index)
    ivf.make_direct_map()
    vecs = np.zeros((len(titles), 768), dtype=np.float16)
    for i, t in enumerate(titles):
        vecs[i] = ivf.reconstruct(int(index_of[t]))
        if i % 50000 == 0:
            print(f'  vectors {i}/{len(titles)}', flush=True)
    np.save(cache, vecs)
    return vecs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', default=str(HERE / 'data' / 'labels-sample.jsonl'))
    p.add_argument('--top', type=float, default=0.30, help='fraction of candidates to pass, best-scored first')
    p.add_argument('--out', default=str(HERE / 'data' / 'prefiltered-titles.txt'))
    a = p.parse_args()
    data = HERE / 'data'
    titles = [json.loads(l)['title'] for l in open(data / 'candidates.jsonl')]
    vecs = candidate_vectors(titles, data / 'candidate-e5.npy').astype(np.float32)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    row = {t: i for i, t in enumerate(titles)}

    labels = [json.loads(l) for l in open(a.labels)]
    labels = [l for l in labels if l['title'] in row]
    X = vecs[[row[l['title']] for l in labels]]
    y = np.array([l['keep'] for l in labels])
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced')
    cv = cross_val_predict(clf, X, y, cv=5, method='predict_proba')[:, 1]
    order = np.argsort(-cv)
    found = np.cumsum(y[order]) / y.sum()
    print(f'sample: {len(y)} labelled, {y.mean():.1%} kept by the LLM; cross-validated share of keepers found in the top '
          + ', '.join(f'{int(f * 100)}%: {found[int(f * len(y)) - 1]:.0%}' for f in (0.1, 0.2, a.top)))
    clf.fit(X, y)
    scores = clf.predict_proba(vecs)[:, 1]
    labelled = {l['title'] for l in labels}
    best = np.argsort(-scores)[:int(a.top * len(titles))]
    out = [titles[i] for i in best if titles[i] not in labelled]  # best first, so a partial run gets most keepers
    Path(a.out).write_text('\n'.join(out) + '\n')
    np.save(data / 'prefilter-scores.npy', scores.astype(np.float32))
    print(f'{len(out)} titles written to {a.out}, best-scored first')


if __name__ == '__main__':
    main()
