"""Usage history in the same SQLite file as the sessions.

`events`: one row per thing a visitor or a round did (start, reroll, mutate, branch, round done,
image done, prompt copied, ...). Visitors are a salted hash of their IP, never the IP itself.
`ideas`: every idea ever generated, kept after its session moves on to the next round. Feeds the
home-page showcase and the "branch" button.

Look at it with `python stats.py` on the box."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import secrets
import sqlite3
import time

SCHEMA = '''
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    session_id TEXT,
    visitor TEXT,
    country TEXT,
    data TEXT
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS events_session ON events(session_id);
CREATE TABLE IF NOT EXISTS ideas (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    slot INTEGER NOT NULL,
    created_at REAL NOT NULL,
    genre TEXT NOT NULL,
    style TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    image_url TEXT,
    score REAL,
    hidden INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ideas_created ON ideas(created_at);
'''

# what the browser may report through /api/event
CLIENT_EVENTS = {'page_view', 'export_open', 'copy_prompt', 'copy_image_url', 'open_chatgpt', 'open_claude'}


def idea_id(sid, round_number, slot):
    return f'{sid}-{round_number}-{slot}'


class Tracker:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript(SCHEMA)
        salt_file = self.db_path.parent / 'visitor-salt'
        if not salt_file.exists():
            salt_file.write_text(secrets.token_hex(16))
            os.chmod(salt_file, 0o600)
        self.salt = salt_file.read_text().strip()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    def visitor(self, ip):
        return hashlib.sha256(f'{self.salt}:{ip}'.encode()).hexdigest()[:16] if ip else None

    def log(self, kind, session_id=None, meta=None, **data):
        meta = meta or {}
        try:
            with self.connect() as db:
                db.execute('INSERT INTO events (ts, kind, session_id, visitor, country, data) VALUES (?,?,?,?,?,?)',
                           (time.time(), kind, session_id, self.visitor(meta.get('ip')), meta.get('country'),
                            json.dumps(data) if data else None))
        except sqlite3.Error as exc:  # tracking must never break a round
            print(f'event log failed: {exc}', flush=True)

    def record_idea(self, sid, round_number, slot, genre, style, idea, created_at=None):
        insp = idea.get('inspiration') or {}
        score = sum(v for v in (insp.get('score'), insp.get('fun_score')) if v is not None) or None
        body = {k: idea.get(k) for k in ('title', 'plays_like', 'pitch', 'moment', 'mechanics', 'image_prompt')}
        body['inspiration'] = {k: v for k, v in insp.items() if k != 'neighbors'}
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO ideas (id, session_id, round, slot, created_at, genre, style, title, body, score) '
                       'VALUES (?,?,?,?,?,?,?,?,?,?)',
                       (idea_id(sid, round_number, slot), sid, round_number, slot, created_at or time.time(),
                        genre, style, idea.get('title') or 'Untitled', json.dumps(body), score))

    def set_image(self, sid, round_number, slot, url):
        with self.connect() as db:
            db.execute('UPDATE ideas SET image_url=? WHERE id=?', (url, idea_id(sid, round_number, slot)))

    def _row(self, row):
        iid, sid, rnd, slot, created_at, genre, style, title, body, image_url, score = row
        return dict(json.loads(body), id=iid, session_id=sid, round=rnd, slot=slot, created_at=created_at,
                    genre=genre, style=style, title=title, image_url=image_url, score=score)

    _COLS = 'id, session_id, round, slot, created_at, genre, style, title, body, image_url, score'

    def get_idea(self, iid):
        with self.connect() as db:
            row = db.execute(f'SELECT {self._COLS} FROM ideas WHERE id=? AND hidden=0', (iid,)).fetchone()
        if not row:
            raise ValueError('That idea is not available.')
        return self._row(row)

    def showcase(self, n=5):
        """The best-scored idea (with key art) from each of the n most recent rounds, newest first,
        so one busy visitor's six cards don't fill the whole shelf."""
        with self.connect() as db:
            rows = db.execute(f'''
                SELECT {self._COLS} FROM (
                    SELECT *, ROW_NUMBER() OVER (PARTITION BY session_id, round
                                                 ORDER BY score DESC, created_at) AS rk,
                              MAX(created_at) OVER (PARTITION BY session_id, round) AS round_at
                    FROM ideas WHERE hidden=0 AND image_url IS NOT NULL)
                WHERE rk=1 ORDER BY round_at DESC LIMIT ?''', (n,)).fetchall()
        return [self._row(r) for r in rows]
