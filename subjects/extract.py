"""Step 1: candidate game subjects from the NeuML txtai-wikipedia index (April 2026 dump).

Keeps articles above a page-view percentile in topic domains that tend to hold things, places,
creatures, processes and phenomena, then drops by rule what is plainly a person, a creative work,
a team, a season or a dated event. What survives goes to classify.py.

python subjects/extract.py [--min-percentile 0.97] -> subjects/data/candidates.jsonl"""
import argparse
import glob
import json
from pathlib import Path
import re
import sqlite3

HERE = Path(__file__).resolve().parent
INDEX = '/mnt/ml/models/hf_hub/models--neuml--txtai-wikipedia/snapshots/*/documents'

SKIP_DOMAINS = {'celebrity', 'movie', 'entertainment', 'politics', 'religion', 'news', 'journalism_and_media_communication',
                'public_administration', 'law', 'relationship', 'finance', 'economics', 'statistics', 'topicality',
                'literature', 'game', 'health', 'medical', 'philosophy', 'painting', 'psychology', 'military'}
BAD_TITLE = re.compile(
    r'^(List|Lists|Outline|Index|Timeline|Glossary) of |^\d{3,4}(s)?\b|\bseason\b|\bdiscography\b|\belection\b|'
    r'\b(championships?|cup|league|tournament|olympics|grand prix|open)\b|\bF\.?C\.?$|national .* team|'
    r'\((film|album|song|band|tv series|video game|novel|book|magazine|newspaper|company|musician|singer|'
    r'actor|actress|politician|footballer|rapper|comics|manga|anime|franchise|soundtrack|ep|single|play|'
    r'musical|opera|painting|sculpture|poem|short story|character|wrestler|boxer|cricketer|racing driver)\)', re.I)
PERSON = re.compile(r'^[^.()]{0,90}\((born\b|née|c\. \d|died\b|\d{1,2} \w+ \d{3,4}|\w+ \d{1,2}, \d{3,4}|\d{3,4}\s*[–-]\s*\d{2,4})')
WORK = re.compile(r'^[^.]{0,120}\b(is|was) an? (\d{4} )?([\w-]+ ){0,4}(film|album|song|single|television series|TV series|'
                  r'video game|novel|band|rapper|singer|actor|actress|politician|footballer|soccer player|company|'
                  r'corporation|brand|record label|podcast|web series|sitcom|anime|manga|comic|musician|athlete|'
                  r'basketball player|baseball player|cricketer|wrestler|businessman|businesswoman|entrepreneur|'
                  r'YouTuber|streamer|influencer|politician|journalist|author|writer|poet|painter|composer|'
                  r'DJ|producer|director|screenwriter|model|boxer|racing driver|coach|serial killer|criminal)\b', re.I)
EVENT = re.compile(r'\b(massacre|genocide|assassination|bombing|shooting|attack|terror|war|invasion|riot|murder|'
                   r'execution|pornograph|sexual|rape|holocaust|slavery|lynching|crash|disaster|famine|pandemic)\b', re.I)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--min-percentile', type=float, default=0.97)
    p.add_argument('--out', default=str(HERE / 'data' / 'candidates.jsonl'))
    a = p.parse_args()
    db = sqlite3.connect(f'file:{glob.glob(INDEX)[0]}?mode=ro', uri=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kept, why = 0, {}
    with open(a.out, 'w') as out:
        for title, data, text in db.execute('SELECT d.id, d.data, s.text FROM documents d JOIN sections s ON s.id = d.id'):
            meta = json.loads(data)
            reason = None
            if (meta.get('percentile') or 0) < a.min_percentile:
                continue
            if meta.get('domain') in SKIP_DOMAINS:
                reason = 'domain'
            elif BAD_TITLE.search(title):
                reason = 'title'
            elif not text or len(text) < 150:
                reason = 'short'
            elif PERSON.search(text) or WORK.search(text[:300]):
                reason = 'person/work'
            elif EVENT.search(title):
                reason = 'event'
            if reason:
                why[reason] = why.get(reason, 0) + 1
                continue
            kept += 1
            out.write(json.dumps(dict(title=title, domain=meta.get('domain'), percentile=round(meta['percentile'], 4),
                                      text=text[:1200])) + '\n')
    print(f'kept {kept}; dropped {why}')


if __name__ == '__main__':
    main()
