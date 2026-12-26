#!/usr/bin/env python3
"""Game Dreamer Frontend: breed "Just Outside the Box" game concepts with FLUX.2-klein key art,
then export a ready-to-paste prompt + public key-art URL directly to ChatGPT, Claude, or any
coding agent — with zero server-side build execution."""
import argparse
import atexit
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import random
from pathlib import Path
import requests
import sqlite3
import subprocess
import threading
import time
import traceback
from urllib.parse import parse_qs, urlparse
import uuid

from io import BytesIO

import ideas
import llm
from s3_assets import S3AssetStore
import subjects
from tracking import CLIENT_EVENTS, Tracker

ROOT = Path(__file__).resolve().parent


WEBP_QUALITY = 85
IMAGE_SIZE = 512  # key art is 512x512 (~6 s per image; 1024 takes ~20 s and more VRAM)


def to_webp(png_bytes):
    """PNG from the image worker -> lossy WebP (about a tenth of the size at no visible cost)."""
    from PIL import Image
    out = BytesIO()
    Image.open(BytesIO(png_bytes)).convert('RGB').save(out, 'WEBP', quality=WEBP_QUALITY, method=6)
    return out.getvalue()


def uid():
    return uuid.uuid4().hex[:12]


def new_card(slot):
    return dict(slot=slot, status='pending', title=None, plays_like=None, pitch=None, moment=None, mechanics=[],
                image_prompt=None, source=None, error=None, inspiration=None,
                image_status='pending', image_url=None, image_path=None, image_error=None)


BLENDER_AGENT = ('- 3D assets: where appropriate, make the models in Blender, scripted through its Python API '
                 '(blender --background --python make_assets.py), export them as .glb, and load them with three.js. '
                 'Use simple procedural geometry only for things Blender would be overkill for.')
BLENDER_DEMO = ('- 3D assets: where appropriate, make the models in Blender (script them with its Python API), export them as .glb '
                'and embed them in the HTML as base64 data URIs so the file stays self-contained; three.js from a CDN is fine. '
                'If you cannot run Blender, build the models from three.js primitives instead.')


# Picked at random when the player leaves the style on "Surprise me" (Text/ASCII is opt-in only).
SURPRISE_STYLES = ['2D pixel art', '2D flat/vector', 'Side-scroller', 'Top-down', '3D low-poly', '3D first-person', 'Voxel']
SURPRISE = 'surprise me'


def is_3d(style):
    return '3d' in (style or '').lower()


def build_agent_prompt(card, genre, style, public_image_url=None, target='demo'):
    """Assemble a clean, self-contained game-building prompt for ChatGPT, Claude, or a coding agent."""
    title = card.get('title') or 'Untitled Game'
    pitch = card.get('pitch') or ''
    moment = card.get('moment') or ''
    mechanics = card.get('mechanics') or []
    image_prompt = card.get('image_prompt') or ''

    mech_lines = '\n'.join(f'- {m}' for m in mechanics) if mechanics else '- Keep it to one crisp, immediately readable core mechanic.'
    moment_block = f'\nSignature player moment to nail:\n"{moment}"\n' if moment else ''

    art_lines = []
    if public_image_url:
        art_lines.append(f'- Key art reference image (public URL): {public_image_url}')
    if image_prompt:
        art_lines.append(f'- Visual direction: {image_prompt}')
    if public_image_url:
        art_lines.append('- Match the mood, color palette, and visual style of that key art in your procedural art/UI (it is a mood & style reference, not a literal UI mockup).')
    art_block = ('\nVisual & Art Reference:\n' + '\n'.join(art_lines) + '\n') if art_lines else ''
    insp = card.get('inspiration') or {}
    subject_block = (f'\nInspired by: {insp["subject"]} ({insp["subject_url"]}). Borrow details from the real thing '
                     'where they help the game.\n') if insp.get('subject') and insp.get('subject_url') else ''

    if target == 'agent':
        scope_block = (
            'Build Instructions (Coding Agent / Local Project):\n'
            '- Create a clean, playable browser game project (plain HTML/CSS/JS or minimal setup with zero broken external dependencies) that opens and plays immediately.\n'
            '- Center the experience on the core idea above so a player grasps it within 5 seconds without reading a tutorial; keep the rules simple.\n'
            '- Include crisp procedural art matching the visual reference, responsive controls, juicy visual/audio feedback (Web Audio synth is great), escalating tension, a clear score or win/lose state, and instant one-key restart.\n'
            '- Verify there are no console or syntax errors before finishing.'
        )
    else:
        scope_block = (
            'Build Instructions (Single-File Playable Browser Demo):\n'
            '- Build ONE complete, self-contained HTML file (inline <style> and <script>, no external files, no CDN dependencies, no build step) that runs immediately when opened in a browser or preview canvas.\n'
            '- Focus on ONE screen and the core idea above so someone understands it in 5 seconds of playing — no bloated menus, lore walls, or multi-level filler.\n'
            '- Use crisp procedural 2D canvas/SVG/CSS art matching the visual reference, simple 1-2 input controls, clear on-screen objective, juicy feedback, score or win/lose state, and instant restart.'
        )

    if is_3d(style):
        scope_block += '\n' + (BLENDER_AGENT if target == 'agent' else BLENDER_DEMO)

    return (
        f'Build a playable browser game based on this concept:\n\n'
        f'Title: {title}\n'
        + (f'Genre: {genre}\n' if genre else '') +
        f'Visual Style: {style}\n'
        + (f'Plays like: {card["plays_like"]}\n' if card.get('plays_like') else '') +
        f'Pitch: {pitch}\n'
        f'{moment_block}{subject_block}\n'
        f'Core Mechanics:\n{mech_lines}\n'
        f'{art_block}\n'
        f'{scope_block}'
    )


class App:
    def __init__(self, data, image_host, image_port, public_url=None, s3_store=None):
        self.image_host = image_host
        self.image_port = image_port
        self.public_url = (public_url or '').strip().rstrip('/') or None
        self.s3_store = s3_store
        self.data = Path(data)
        self.data.mkdir(parents=True, exist_ok=True)
        self.images_dir = ROOT / 'data' / 'images'
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.round_worker = ThreadPoolExecutor(max_workers=1)
        # two in flight: the worker encodes the next prompt on the CPU while the current image is on the GPU
        self.image_dispatch = ThreadPoolExecutor(max_workers=2)
        threading.Thread(target=subjects.load_pool, daemon=True).start()  # warm the subject pool
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            for sid, body in db.execute('SELECT id, body FROM sessions').fetchall():
                s = json.loads(body)
                if s['status'] == 'working':
                    s.update(status='error', error='Server stopped mid-round. Earlier rounds are saved; pick again or reroll.')
                    db.execute('UPDATE sessions SET body=? WHERE id=?', (json.dumps(s), sid))
        self.tracker = Tracker(self.data / 'dreamer.sqlite3')
        self._backfill_ideas()
        self._resume_images()

    def _resume_images(self):
        """Re-queue key art that was still pending when the server last stopped."""
        if not self.image_port:
            return
        with self.connect() as db:
            rows = db.execute('SELECT body FROM sessions').fetchall()
        for (body,) in rows:
            s = json.loads(body)
            if s['status'] != 'ready':
                continue
            for c in s['cards']:
                if c['status'] == 'text-ready' and c.get('image_status') == 'pending':
                    print(f"Re-queueing image {s['id']} round {s['round_number']} slot {c['slot']}", flush=True)
                    self.image_dispatch.submit(self._generate_image, s['id'], c['slot'], s['round_number'])

    def _backfill_ideas(self):
        """Sessions only keep their latest round; copy those cards into the ideas table once."""
        with self.connect() as db:
            rows = db.execute('SELECT body FROM sessions').fetchall()
        for (body,) in rows:
            s = json.loads(body)
            for c in s['cards']:
                if c['status'] == 'text-ready':
                    self.tracker.record_idea(s['id'], s['round_number'], c['slot'], s['genre'], s['style'], c,
                                             created_at=s.get('updated_at'))
                    if c.get('image_status') == 'ready' and c.get('image_url'):
                        self.tracker.set_image(s['id'], s['round_number'], c['slot'], c['image_url'])

    @contextmanager
    def connect(self):
        """Commit on success, roll back on error, and always close (a bare sqlite3 `with` never closes)."""
        db = sqlite3.connect(self.data / 'dreamer.sqlite3', timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    def save_session(self, s):
        s['updated_at'] = time.time()
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?)', (s['id'], json.dumps(s)))

    def get_session(self, sid):
        with self.connect() as db:
            row = db.execute('SELECT body FROM sessions WHERE id=?', (sid,)).fetchone()
        if not row:
            raise ValueError('Session not found.')
        return json.loads(row[0])

    # ---- sessions / rounds ----

    def create_session(self, style, meta=None):
        """No genre (the subject suggests the kind of play); `genre` stays '' so older sessions still read."""
        style = (style or '').strip()
        if not style or style.lower() == SURPRISE:
            style = random.choice(SURPRISE_STYLES)
        if len(style) > 60:
            raise ValueError('Keep the style under 60 characters.')
        genre = ''
        s = dict(id=uid(), genre=genre, style=style, status='working', error=None,
                 progress='Dreaming up six concepts…', round_number=0,
                 cards=[new_card(i) for i in range(6)], parent=None, archive=[], selection_history=[],
                 created_at=time.time(), round_started_at=time.time())
        self.save_session(s)
        self.tracker.log('session_start', s['id'], meta, style=style)
        self.round_worker.submit(self._run_founding_round, s['id'])
        return s

    def branch(self, iid, meta=None):
        """Start a new session from someone's showcased idea: its first round mutates that idea."""
        idea = self.tracker.get_idea(iid)
        parent = dict(title=idea['title'], pitch=idea['pitch'], mechanics=idea.get('mechanics') or [],
                      trail=(idea.get('inspiration') or {}).get('trail'))
        s = dict(id=uid(), genre=idea['genre'], style=idea['style'], status='working', error=None,
                 progress=f'Branching "{idea["title"]}"…', round_number=0,
                 cards=[new_card(i) for i in range(6)], parent=parent,
                 archive=[dict(title=parent['title'], pitch=parent['pitch'])],
                 selection_history=[dict(title=parent['title'], pitch=parent['pitch'])],
                 created_at=time.time(), round_started_at=time.time(), branched_from=iid)
        self.save_session(s)
        self.tracker.log('branch', s['id'], meta, idea=iid, title=idea['title'], from_session=idea['session_id'])
        self.round_worker.submit(self._run_mutation_round, s['id'], parent)
        return s

    def reroll(self, sid, meta=None):
        with self.lock:
            s = self.get_session(sid)
            if s['status'] == 'working':
                raise ValueError('A round is already generating.')
            s.update(status='working', error=None, progress='Dreaming up a fresh set of six…',
                      round_number=s['round_number'] + 1, cards=[new_card(i) for i in range(6)], parent=None,
                      round_started_at=time.time())
            self.save_session(s)
        self.tracker.log('reroll', sid, meta, round=s['round_number'])
        self.round_worker.submit(self._run_founding_round, sid)
        return s

    def mutate(self, sid, slot, meta=None):
        with self.lock:
            s = self.get_session(sid)
            if s['status'] != 'ready':
                raise ValueError('Wait for the current round to finish before mutating.')
            card = next((c for c in s['cards'] if c['slot'] == slot and c['status'] == 'text-ready'), None)
            if not card:
                raise ValueError('That idea is not ready yet.')
            parent = dict(title=card['title'], pitch=card['pitch'], mechanics=card['mechanics'],
                          trail=(card.get('inspiration') or {}).get('trail'))
            s['selection_history'].append(dict(title=parent['title'], pitch=parent['pitch']))
            s['selection_history'] = s['selection_history'][-12:]
            s.update(status='working', error=None, progress=f'Mutating "{card["title"]}"…',
                      round_number=s['round_number'] + 1, cards=[new_card(i) for i in range(6)], parent=parent,
                      round_started_at=time.time())
            self.save_session(s)
        self.tracker.log('mutate', sid, meta, round=s['round_number'], slot=slot, title=parent['title'])
        self.round_worker.submit(self._run_mutation_round, sid, parent)
        return s

    def _run_founding_round(self, sid):
        try:
            with self.lock:
                s = self.get_session(sid)
                style, archive, history = s['style'], s['archive'], s['selection_history']

            def on_ready(slot, idea, err):
                self._card_ready(sid, slot, idea, err, source='seed')

            ideas.founding_round(style, archive, history, on_ready)
            self._finish_round(sid)
        except Exception as exc:
            traceback.print_exc()
            self._round_failed(sid, exc)

    def _run_mutation_round(self, sid, parent):
        try:
            with self.lock:
                s = self.get_session(sid)
                style, archive, history = s['style'], s['archive'], s['selection_history']

            def on_ready(slot, idea, err):
                self._card_ready(sid, slot, idea, err, source='mutation')

            ideas.mutation_round(style, parent, archive, history, on_ready)
            self._finish_round(sid)
        except Exception as exc:
            traceback.print_exc()
            self._round_failed(sid, exc)

    def _card_ready(self, sid, slot, idea, err, source):
        with self.lock:
            s = self.get_session(sid)
            card = s['cards'][slot]
            if err:
                card.update(status='error', error=err[:400])
            else:
                card.update(status='text-ready', source=source, image_status='pending' if self.image_port else 'disabled', **idea)
                s['archive'].append(dict(title=idea['title'], pitch=idea['pitch'],
                                         subject=(idea.get('inspiration') or {}).get('subject')))
                s['archive'] = s['archive'][-24:]
            ready = sum(1 for c in s['cards'] if c['status'] != 'pending')
            s['progress'] = f'{ready} of 6 ideas ready…'
            self.save_session(s)
        since = round(time.time() - s.get('round_started_at', time.time()), 1)
        if err:
            self.tracker.log('idea_failed', sid, round=s['round_number'], slot=slot, seconds=since, error=err[:300])
        else:
            self.tracker.record_idea(sid, s['round_number'], slot, s['genre'], s['style'], idea)
            self.tracker.log('idea', sid, round=s['round_number'], slot=slot, seconds=since, title=idea['title'])
        if not err and self.image_port:
            self.image_dispatch.submit(self._generate_image, sid, slot, s['round_number'])

    def _finish_round(self, sid):
        with self.lock:
            s = self.get_session(sid)
            ok = sum(1 for c in s['cards'] if c['status'] == 'text-ready')
            if ok == 0:
                s.update(status='error', error='All six ideas failed to generate. Try again.')
            else:
                s.update(status='ready', progress=f'{ok} of 6 ideas ready.' + ('' if ok == 6 else ' Some slots failed; reroll to retry them.'))
            self.save_session(s)
        self.tracker.log('round_done', sid, round=s['round_number'], ok=ok,
                         seconds=round(time.time() - s.get('round_started_at', time.time()), 1))

    def _round_failed(self, sid, exc):
        with self.lock:
            s = self.get_session(sid)
            s.update(status='error', error=f'Round failed: {exc}')
            self.save_session(s)
        self.tracker.log('round_failed', sid, round=s['round_number'], error=str(exc)[:300])

    def _generate_image(self, sid, slot, round_number):
        with self.lock:
            s = self.get_session(sid)
            if s['round_number'] != round_number:
                return
            image_prompt = s['cards'][slot].get('image_prompt')
            style = s['style']
        if not image_prompt:
            return
        prompt = f'{style} style. {image_prompt}'
        out_path = self.images_dir / sid / f'{round_number}-{slot}.webp'
        t0 = time.time()
        try:
            resp = requests.post(f'http://{self.image_host}:{self.image_port}/generate', timeout=600, json=dict(
                prompt=prompt, seed=abs(hash((sid, slot, round_number))) % (2**31),
                width=IMAGE_SIZE, height=IMAGE_SIZE))
            if not resp.ok:
                raise RuntimeError(resp.json().get('error', f'HTTP {resp.status_code}'))
            webp_bytes = to_webp(resp.content)
            if self.s3_store is not None:
                url = self.s3_store.upload_image(webp_bytes, sid, round_number, slot)
                saved_path = None
            else:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(webp_bytes)
                url = f'/data/images/{sid}/{round_number}-{slot}.webp'
                saved_path = str(out_path)
            with self.lock:
                s = self.get_session(sid)
                if s['round_number'] == round_number:
                    s['cards'][slot].update(image_status='ready', image_url=url, image_path=saved_path)
                    self.save_session(s)
            self.tracker.set_image(sid, round_number, slot, url)
            self.tracker.log('image', sid, round=round_number, slot=slot, seconds=round(time.time() - t0, 1))
        except Exception as exc:
            with self.lock:
                s = self.get_session(sid)
                if s['round_number'] == round_number:
                    s['cards'][slot].update(image_status='error', image_error=str(exc)[:300])
                    self.save_session(s)
            self.tracker.log('image_failed', sid, round=round_number, slot=slot, error=str(exc)[:300])

    def public_session(self, s, base_url=None):
        s = copy.deepcopy(s)
        resolved = (self.public_url or base_url or '').rstrip('/')
        s['public_base_url'] = resolved
        s['image_cdn'] = self.s3_store.cloudfront_url if self.s3_store else None
        for c in s['cards']:
            c.pop('image_path', None)
            img = c.get('image_url')
            if img and img.startswith(('http://', 'https://')):
                c['public_image_url'] = img
            elif img and resolved:
                c['public_image_url'] = f'{resolved}{img}'
            else:
                c['public_image_url'] = img
        return s

    def export_prompt(self, sid, slot, target='demo', base_url=None):
        s = self.public_session(self.get_session(sid), base_url=base_url)
        card = next((c for c in s['cards'] if c['slot'] == slot and c['status'] == 'text-ready'), None)
        if not card:
            raise ValueError('That idea is not ready yet.')
        pub_img = card.get('public_image_url') if card.get('image_status') == 'ready' else None
        prompt = build_agent_prompt(card, s['genre'], s['style'], public_image_url=pub_img, target=target)
        return dict(title=card['title'], target=target, public_image_url=pub_img, prompt=prompt)


# ---- HTTP layer ----

def safe_join(root, rel_path):
    root = root.resolve()
    target = (root / rel_path.lstrip('/')).resolve()
    if root not in target.parents and target != root:
        return None
    return target


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def request_base_url(self):
            proto = (self.headers.get('X-Forwarded-Proto') or 'http').split(',')[0].strip()
            host = (self.headers.get('X-Forwarded-Host') or self.headers.get('Host') or '').split(',')[0].strip()
            return f'{proto}://{host}' if host else ''

        def meta(self):
            ip = (self.headers.get('CF-Connecting-IP') or self.headers.get('X-Forwarded-For', '').split(',')[0].strip()
                  or self.client_address[0])
            return dict(ip=ip, country=self.headers.get('CF-IPCountry'))

        def send(self, code, body, mime='application/json', *, public_asset=False):
            data = json.dumps(body).encode() if mime == 'application/json' else body
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            if public_asset:
                self.send_header('Cache-Control', 'public, max-age=31536000, immutable')
                self.send_header('Access-Control-Allow-Origin', '*')
            else:
                self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def send_file(self, path, *, public_asset=False):
            if path is None or not path.is_file():
                return self.send(404, {'error': 'Not found'})
            mime = mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
            self.send(200, path.read_bytes(), mime, public_asset=public_asset)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            path = url.path
            base_url = self.request_base_url()
            try:
                if path == '/' or (path.startswith('/s/') and path.count('/') == 2):
                    self.send_file(ROOT / 'static' / 'index.html')
                elif path == '/health':
                    self.send(200, dict(ok=True, s3=bool(app.s3_store),
                                        cloudfront_url=app.s3_store.cloudfront_url if app.s3_store else None))
                elif path.startswith('/static/'):
                    self.send_file(safe_join(ROOT / 'static', path[len('/static/'):]))
                elif path.startswith('/data/images/'):
                    self.send_file(safe_join(ROOT / 'data' / 'images', path[len('/data/images/'):]), public_asset=True)
                elif path == '/api/showcase':
                    self.send(200, dict(ideas=app.tracker.showcase(5)))
                elif path.startswith('/api/session/'):
                    sid = path.rsplit('/', 1)[-1]
                    self.send(200, app.public_session(app.get_session(sid), base_url=base_url))
                elif path.startswith('/api/prompt/'):
                    parts = path[len('/api/prompt/'):].strip('/').split('/')
                    if len(parts) != 2:
                        raise ValueError('Use /api/prompt/<session_id>/<slot>')
                    target = parse_qs(url.query).get('target', ['demo'])[0]
                    self.send(200, app.export_prompt(parts[0], int(parts[1]), target=target, base_url=base_url))
                else:
                    self.send(404, {'error': 'Not found'})
            except (ValueError, IndexError) as exc:
                self.send(404, {'error': str(exc)})

        def do_POST(self):
            origin = self.headers.get('Origin')
            host = (self.headers.get('X-Forwarded-Host') or self.headers.get('Host') or '').split(',')[0].strip()
            if origin and host and urlparse(origin).netloc != host:
                return self.send(403, {'error': 'Cross-origin writes are disabled.'})
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                return self.send(415, {'error': 'Use application/json.'})
            base_url = self.request_base_url()
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16000:
                    raise ValueError('Invalid request size.')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('Expected a JSON object.')
                if self.path == '/api/session':
                    result = app.public_session(app.create_session(body.get('style'), self.meta()), base_url=base_url)
                elif self.path == '/api/reroll':
                    result = app.public_session(app.reroll(body['session_id'], self.meta()), base_url=base_url)
                elif self.path == '/api/mutate':
                    result = app.public_session(app.mutate(body['session_id'], int(body['slot']), self.meta()), base_url=base_url)
                elif self.path == '/api/branch':
                    result = app.public_session(app.branch(str(body['idea_id']), self.meta()), base_url=base_url)
                elif self.path == '/api/event':
                    kind = body.get('kind')
                    if kind not in CLIENT_EVENTS:
                        raise ValueError('Unknown event.')
                    sid = body.get('session_id')
                    extra = dict(slot=body['slot']) if isinstance(body.get('slot'), int) else {}
                    if kind == 'page_view':
                        extra.update(ua=(self.headers.get('User-Agent') or '')[:160],
                                     ref=(self.headers.get('Referer') or '')[:200])
                    app.tracker.log(kind, sid if isinstance(sid, str) and len(sid) <= 32 else None, self.meta(), **extra)
                    result = dict(ok=True)
                else:
                    return self.send(404, {'error': 'Not found'})
                self.send(200, result)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self.send(400, {'error': str(exc)})

        def log_message(self, fmt, *args):
            pass
    return Handler


def wait_for_image_worker(host, port, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f'http://{host}:{port}/health', timeout=5).json().get('ready'):
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def main():
    llm.environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8792)
    p.add_argument('--public-url', default=os.environ.get('PUBLIC_URL', ''),
                    help='Fallback public base URL if hosting images locally without S3/CloudFront.')
    p.add_argument('--s3-bucket', default=os.environ.get('S3_BUCKET', ''),
                    help='S3 bucket for generated key art (e.g. game-breeder-assets). Requires --cloudfront-url.')
    p.add_argument('--s3-prefix', default=os.environ.get('S3_PREFIX', 'game-dreamer/images'),
                    help='Key prefix inside --s3-bucket (default: game-dreamer/images).')
    p.add_argument('--s3-region', default=os.environ.get('S3_REGION', ''),
                    help='Optional AWS region override for S3 uploads.')
    p.add_argument('--aws-profile', default=os.environ.get('AWS_PROFILE', ''),
                    help='Optional AWS CLI / boto3 profile name.')
    p.add_argument('--cloudfront-url', default=os.environ.get('CLOUDFRONT_URL', ''),
                    help='CloudFront base URL backing --s3-bucket (e.g. https://assets.yourdomain.com).')
    p.add_argument('--image-host', default='127.0.0.1',
                    help='only meaningful with --images remote: host already running image_worker_flux3.py')
    p.add_argument('--image-port', type=int, default=8791)
    p.add_argument('--images', choices=['auto', 'remote', 'off'], default='auto',
                    help='auto: spawn FLUX.2-klein locally (needs a local GPU). '
                         'remote: use an already-running image worker at --image-host:--image-port. '
                         'off: skip image generation entirely.')
    p.add_argument('--image-model', default='black-forest-labs/FLUX.2-klein-4B',
                    help='--images auto only; pass black-forest-labs/FLUX.2-klein-9B for the larger checkpoint')
    p.add_argument('--data', default=str(ROOT / 'data' / 'app'))
    args = p.parse_args()

    image_host, image_port = None, None
    if args.images == 'auto':
        venv_python = ROOT / '.venv' / 'bin' / 'python'
        if not venv_python.exists():
            p.error('game-dreamer-frontend/.venv is not set up yet (see requirements.txt), or pass --images remote / --images off.')
        proc = subprocess.Popen([str(venv_python), str(ROOT / 'image_worker.py'), '--port', str(args.image_port),
                                  '--model', args.image_model])
        atexit.register(proc.terminate)
        print(f'Starting FLUX.2-klein image worker (pid {proc.pid}), loading model…', flush=True)
        image_host, image_port = '127.0.0.1', args.image_port
        threading.Thread(target=lambda: print('Image worker ready.' if wait_for_image_worker(image_host, image_port)
                                                else 'Image worker did not become ready in time.', flush=True), daemon=True).start()
    elif args.images == 'remote':
        image_host, image_port = args.image_host, args.image_port
        print(f'Using remote image worker at {image_host}:{image_port} (not spawning anything locally)…', flush=True)
        threading.Thread(target=lambda: print('Remote image worker ready.' if wait_for_image_worker(image_host, image_port)
                                                else 'Remote image worker did not become ready in time.', flush=True), daemon=True).start()
    else:
        print('Running without image generation (--images off).', flush=True)

    s3_store = None
    if args.s3_bucket:
        s3_store = S3AssetStore(
            bucket=args.s3_bucket,
            cloudfront_url=args.cloudfront_url,
            prefix=args.s3_prefix,
            region=args.s3_region or None,
            profile=args.aws_profile or None,
        )
        print(f'Image storage: S3 s3://{s3_store.bucket}/{s3_store.prefix}/ via {s3_store.backend} → {s3_store.cloudfront_url}', flush=True)

    app = App(args.data, image_host, image_port, public_url=args.public_url, s3_store=s3_store)
    pub_note = f' (public URL: {app.public_url})' if app.public_url else ''
    print(f'Game Dreamer Frontend → http://{args.host}:{args.port}{pub_note}', flush=True)
    server = ThreadingHTTPServer((args.host, args.port), handler(app))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        app.round_worker.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    main()
