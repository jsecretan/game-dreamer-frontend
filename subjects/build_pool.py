"""Step 4: assemble the subject pool used at runtime by subjects.py.

Reads every labels-*.jsonl, keeps what the LLM kept (minus titles in excluded.txt), and writes
subjects/data/pool/: subjects.jsonl (title, kind, intro), vectors.npy (e5-base, float16) and
neighbors.npy (the K nearest other subjects of each, nearest first).

python subjects/build_pool.py

Whole pipeline, from scratch:
  python subjects/extract.py                    # 435K candidates above the 97th percentile, by rule
  python subjects/classify.py --titles subjects/data/sample-titles.txt --out subjects/data/labels-sample.jsonl
  <venv with faiss+sklearn> subjects/prefilter.py   # classifier on e5 vectors -> plausible titles
  python subjects/classify.py --titles subjects/data/prefiltered-titles.txt --out subjects/data/labels-main.jsonl
  python subjects/build_pool.py"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--k', type=int, default=40)
    a = p.parse_args()
    labels = {}
    for f in sorted(glob.glob(str(DATA / 'labels-*.jsonl'))):
        for line in open(f):
            v = json.loads(line)
            labels[v['title']] = v
    excluded = set()
    if (HERE / 'excluded.txt').exists():
        excluded = {l.strip() for l in open(HERE / 'excluded.txt') if l.strip() and not l.startswith('#')}

    titles = []
    rows = {}
    for i, line in enumerate(open(DATA / 'candidates.jsonl')):
        r = json.loads(line)
        titles.append(r['title'])
        v = labels.get(r['title'])
        if v and v['keep'] and r['title'] not in excluded:
            rows[i] = dict(title=r['title'], kind=v.get('kind'), text=' '.join(r['text'].split())[:900])
    order = sorted(rows)
    vecs = np.load(DATA / 'candidate-e5.npy')[order].astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    neighbors = np.zeros((len(order), a.k), dtype=np.int32)
    for start in range(0, len(order), 4096):
        sims = vecs[start:start + 4096] @ vecs.T
        for r in range(sims.shape[0]):
            sims[r, start + r] = -1  # not its own neighbour
        top = np.argpartition(-sims, a.k, axis=1)[:, :a.k]
        part = np.take_along_axis(sims, top, axis=1)
        neighbors[start:start + 4096] = np.take_along_axis(top, np.argsort(-part, axis=1), axis=1)

    out = DATA / 'pool'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'subjects.jsonl', 'w') as f:
        for i in order:
            f.write(json.dumps(rows[i]) + '\n')
    np.save(out / 'vectors.npy', vecs.astype(np.float16))
    np.save(out / 'neighbors.npy', neighbors)
    kinds = {}
    for i in order:
        kinds[rows[i]['kind'] or '-'] = kinds.get(rows[i]['kind'] or '-', 0) + 1
    print(f'{len(order)} subjects from {len(labels)} labelled; {len(excluded)} excluded by hand')
    print(sorted(kinds.items(), key=lambda kv: -kv[1]))


if __name__ == '__main__':
    main()
