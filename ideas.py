"""Round planning: small browser-game ideas inspired by Wikipedia subjects.

Each idea starts from one subject in the pool (subjects.py): a creature, place, machine, craft,
phenomenon. The subject is inspiration, not a brief: the game may borrow how it moves, works, looks
or feels without simulating it. The game is mostly familiar, simple play with a smaller fresh part.

Every slot runs three steps:
  1. brainstorm: ten short concepts (title, plays_like, one-sentence idea) for the subject;
  2. pick: judge.py chooses the most interesting one that is not a known game, a toy or too complex;
  3. write-up: the chosen concept becomes the full card (pitch, mechanics, image prompt).

Founding round: six far-apart subjects, nudged toward the genre, one brainstorm each.
Mutation round (Mutate, or Branch from the showcase), six slots:
  - 3 'variation' slots share one brainstorm on the parent's subject (with the SSoT random-string
    trick); the picker takes three that play differently from each other;
  - 2 'step' slots walk one step to a related subject;
  - 1 'wander' slot walks three steps out.

Each idea is JSON: {title, plays_like, pitch, mechanics: [str], image_prompt}, plus `inspiration` with the
subject trail and the picker's reason.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import re
import sys

import judge
from llm import generate_text as chat_text
import subjects

N_CONCEPTS = 10
KEEP_CANDIDATES = False  # bench only: keep the brainstormed list in inspiration
FORMS_PER_BRAINSTORM = 5

# Familiar kinds of play (the mostly-familiar part). Each brainstorm is offered a different handful so
# a round doesn't collapse onto one form; the model may use any other familiar kind that suits the subject.
FORMS = ['lane-dodging runner', 'endless climber', 'one-button timing game', 'rhythm tapper', 'match-three',
         'sliding-block puzzle', 'pipe or path connecting puzzle', 'sorting or packing puzzle', 'spot-the-difference',
         'memory pairs', 'top-down chase', 'stealth past patrols', 'tower defense', 'wave survival arena',
         'catch the falling things', 'aim-and-launch physics', 'stacking and balancing', 'herding into a pen',
         'whack-a-mole reaction game', 'racing against the clock', 'steering through a scrolling course',
         'side-scrolling platformer', 'grid-based turn puzzle', 'territory capture', 'gravity flip', 'tilt maze',
         'conveyor sorting', 'hide and seek', 'fishing and reeling', 'drawing a line for something to follow',
         'escort or protect a moving thing', 'build-a-path before it arrives']

SSOT = ('First write a random string of letters and digits into random_string, then use different parts '
        'of it to make each of your creative choices, so you do not settle on the first ideas that come '
        'to mind.')

SYSTEM = ('You design small, simple browser games that people get within seconds. You favour one '
          'satisfying action over clever systems, and plain words over hype. Write in English only.')

INSPIRED = ('The subject is a starting point, not a brief. A game can borrow one thing from it (how it '
            'moves, works, is made, looks, sounds or behaves, where it is found, what it is up against) '
            'and does not have to be a faithful simulation of it, or even star it.')

PRINCIPLES = (
    'How to design them:\n'
    '- Each must be a real {genre} game: a clear goal, something that can go wrong, and a score, a win or '
    'a loss. Not a toy or a relaxing simulation.\n'
    '- Most of each game should be familiar: build on a kind of play people already know, so they get it at '
    'a glance. For example: {forms}, or any other familiar kind that suits. Use several different kinds '
    'across the list. Name the kind in plays_like in plain lowercase words, never a game title.\n'
    '- A smaller part should be fresh, and it should come from something true and specific about the '
    'subject.\n'
    '- Keep each one simple: one core action, one or two inputs (arrow keys, mouse or spacebar), rules that '
    'fit in two sentences. No resource meters, upgrade trees, multiple modes or stacked systems.\n'
    '- Do not copy a well-known game, and never feature a real, named person.')


def _concepts_schema(ssot):
    concept = {'type': 'object', 'properties': {
        'title': {'type': 'string'}, 'plays_like': {'type': 'string'}, 'idea': {'type': 'string'}},
        'required': ['title', 'plays_like', 'idea']}
    props = {'concepts': {'type': 'array', 'items': concept, 'minItems': N_CONCEPTS, 'maxItems': N_CONCEPTS}}
    if ssot:
        props = {'random_string': {'type': 'string', 'maxLength': 60}, **props}
    return {'type': 'object', 'properties': props, 'required': list(props)}


CARD_SCHEMA = {'type': 'object', 'properties': {
    'title': {'type': 'string'}, 'plays_like': {'type': 'string'}, 'pitch': {'type': 'string'},
    'mechanics': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 2, 'maxItems': 4},
    'image_prompt': {'type': 'string'}},
    'required': ['title', 'plays_like', 'pitch', 'mechanics', 'image_prompt']}


def _principles(genre, rng):
    return PRINCIPLES.format(genre=genre, forms=', '.join(rng.sample(FORMS, k=FORMS_PER_BRAINSTORM)))


LIST_FIELDS = (f'Answer with JSON: concepts, a list of {N_CONCEPTS}, each with title (short and catchy), plays_like '
               '(one familiar kind of game in two to five lowercase words) and idea (one sentence of at most 25 '
               'words: what you do, and what makes it tricky). Make the ten genuinely different from each other.')


def _subject_block(title, label='Subject'):
    s = subjects.load_pool().get(title) or {'title': title, 'text': ''}
    return f'{label}: {s["title"]} (from Wikipedia)\n{s["text"]}'


def _context(archive, history):
    out = ''
    if history:
        out += '\n\nAcross this session the player has been choosing: ' + ' → '.join(h['title'] for h in history[-6:]) + '.'
    if archive:
        out += '\n\nAlready made this session, so do something different from: ' + '; '.join(f'"{a["title"]}"' for a in archive[-18:]) + '.'
    return out


def _parent_text(parent):
    return f'"{parent["title"]}": {parent["pitch"]} How it plays: {"; ".join(parent.get("mechanics") or [])}'


def _founding_messages(genre, style, subject, rng, archive, history):
    return [dict(role='system', content=SYSTEM),
            dict(role='user', content=(
                f'Brainstorm small browser games. Genre: {genre}. Visual style: {style}.\n\n'
                f'{_subject_block(subject)}\n\n{INSPIRED}\n\n{_principles(genre, rng)}\n\n{LIST_FIELDS}' +
                _context(archive, history)))]


VARIATION_AXES = ('Spread the ten across three kinds of change: a different main action (what the player '
                  'physically does), a different goal and danger (what you are after and what stops you), and '
                  'a different role or point of view (play as another part of the subject).')


def _variation_messages(genre, style, parent, subject, rng, archive, history):
    return [dict(role='system', content=SYSTEM + ' ' + SSOT),
            dict(role='user', content=(
                f'Here is a small browser game a player liked. Genre: {genre}. Visual style: {style}.\n'
                f'{_parent_text(parent)}\n\n{_subject_block(subject)}\n\n'
                f'Brainstorm variations on it, drawing on the same subject. {VARIATION_AXES} Keep whatever made '
                f'the original appealing otherwise. {INSPIRED}\n\n{_principles(genre, rng)}\n\n{LIST_FIELDS}' +
                _context(archive, history)))]


def _walk_messages(genre, style, parent, trail, rng, archive, history):
    return [dict(role='system', content=SYSTEM),
            dict(role='user', content=(
                f'Here is a small browser game a player liked. Genre: {genre}. Visual style: {style}.\n'
                f'{_parent_text(parent)}\n\n'
                f'Wandering from its subject through related Wikipedia articles ({" → ".join(trail)}) led to '
                f'a new subject.\n\n{_subject_block(trail[-1], "New subject")}\n\n'
                'Brainstorm new games inspired by the new subject. Carry over whatever made the first game '
                f'appealing where it fits. {INSPIRED}\n\n{_principles(genre, rng)}\n\n{LIST_FIELDS}' +
                _context(archive, history)))]


def _card_messages(genre, style, subject, concept):
    return [dict(role='system', content=SYSTEM),
            dict(role='user', content=(
                f'Write up this small {genre} browser game for a card that players browse. Visual style: {style}.\n\n'
                f'"{concept["title"]}" ({concept["plays_like"]}): {concept["idea"]}\n\n'
                f'It was inspired by this subject; use true details from it where they help.\n{_subject_block(subject)}\n\n'
                'Keep the game as it is: simple, one core action, no added systems. Answer with JSON:\n'
                '- title: keep it or sharpen it;\n'
                '- plays_like: one familiar kind of game in two to five plain lowercase words, never a game title;\n'
                '- pitch: two or three plain sentences on what you do and what makes it tricky. Open on the '
                'action or the situation, not on "You are" or "You play". Do not call it fun, satisfying, '
                'relaxing or calm; show it. No "twist" or "hook" labels, no quotes;\n'
                '- mechanics: 2 to 4 short phrases, each under 15 words;\n'
                f'- image_prompt: sent to an image model on its own, so it must begin with the style in plain '
                f'words ("A {style} scene of ...") and describe one lively scene from the game: no text, logos '
                'or interface.'))]


def _json(text, key):
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            result, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and result.get(key):
            return result
    raise ValueError(f'No JSON object with {key} in the response.')


def _brainstorm(messages, ssot=False):
    text = chat_text(messages, max_tokens=2000, schema=_concepts_schema(ssot))
    concepts = [dict(title=str(c.get('title') or '').strip()[:80], plays_like=str(c.get('plays_like') or '').strip()[:80],
                     idea=str(c.get('idea') or '').strip()[:400])
                for c in _json(text, 'concepts')['concepts'] if isinstance(c, dict)]
    concepts = [c for c in concepts if c['title'] and c['idea']]
    if not concepts:
        raise ValueError('The brainstorm returned no usable concepts.')
    return concepts


def _choose(concepts, n=1, note=''):
    try:
        return judge.pick(concepts, n=n, note=note)
    except Exception as exc:  # noqa: BLE001 - picker unavailable: take the brainstorm's own order
        print(f'picker failed, using brainstorm order: {exc}', file=sys.stderr, flush=True)
        return [(i, '') for i in range(min(n, len(concepts)))]


# A game title in plays_like
# ("Sokoban-style pusher", "runner like Temple Run"): a capitalised word after the first, apart from
# 2D/3D, or a capitalised first word followed by -style / -like / clone.
_TITLE_IN_KIND = re.compile(r'(?<!^)\b(?!(?:2D|3D)\b)[A-Z][A-Za-z]+|^[A-Z][\w ]*?[- ](?:style|like|clone)\b')


def _write_up(genre, style, subject, concept):
    card = _json(chat_text(_card_messages(genre, style, subject, concept), max_tokens=1200, schema=CARD_SCHEMA), 'pitch')
    plays_like = re.split(r'[,;/]', str(card.get('plays_like') or concept['plays_like']))[0].strip()[:80]
    if _TITLE_IN_KIND.search(plays_like):
        plays_like = concept['plays_like'] if not _TITLE_IN_KIND.search(concept['plays_like']) else ''
    return dict(title=str(card.get('title') or concept['title']).strip()[:80], plays_like=plays_like,
                pitch=str(card['pitch']).strip()[:600],
                mechanics=[str(m)[:160] for m in (card.get('mechanics') or [])][:4],
                image_prompt=str(card.get('image_prompt') or '')[:400])


def _inspiration(kind, trail, concept, why, parent=None):
    insp = dict(kind=kind, trail=trail, subject=trail[-1], subject_url=subjects.wiki_url(trail[-1]),
                concept=concept['idea'], reason=why)
    if parent:
        insp.update(title=parent['title'], pitch=parent['pitch'])
    return insp


def _keep(idea, concepts, picked):
    if KEEP_CANDIDATES:
        idea['inspiration'].update(candidates=concepts, picked=picked)
    return idea


def _single(genre, style, kind, trail, messages, parent=None, ssot=False):
    concepts = _brainstorm(messages, ssot=ssot)
    (i, why), = _choose(concepts)
    idea = _write_up(genre, style, trail[-1], concepts[i])
    idea['inspiration'] = _inspiration(kind, trail, concepts[i], why, parent)
    return _keep(idea, concepts, [i])


def founding_round(genre, style, archive, selection_history, on_ready, n=6):
    pool = subjects.load_pool()
    rng = random.Random()
    used = {a.get('subject') for a in archive if a.get('subject')}
    starts = pool.start_points(genre, n=n, rng=rng, exclude=used)

    def make_group(slot, subject):
        def group(emit):
            msgs = _founding_messages(genre, style, subject, random.Random(rng.random()), archive, selection_history)
            emit(slot, lambda: _single(genre, style, 'subject', [subject], msgs))
        return group
    _run_groups([make_group(slot, s) for slot, s in enumerate(starts)], on_ready)


def mutation_round(genre, style, parent, archive, selection_history, on_ready):
    pool = subjects.load_pool()
    trail = list(parent.get('trail') or [])
    rng = random.Random()
    used = {a.get('subject') for a in archive if a.get('subject')}
    if not trail or pool.get(trail[-1]) is None:
        # a parent from before Wikipedia subjects: start a fresh trail near the genre
        trail = pool.start_points(genre, n=1, rng=rng, exclude=used)

    def variations(emit):
        msgs = _variation_messages(genre, style, parent, trail[-1], random.Random(rng.random()), archive, selection_history)
        try:
            concepts = _brainstorm(msgs, ssot=True)
            chosen = _choose(concepts, n=3, note='They are variations on one game, so pick three that differ '
                             'in what the player does, not just in theme.')
        except Exception as exc:  # noqa: BLE001
            for slot in range(3):
                emit(slot, None, exc)
            return

        def one(i, why):
            idea = _write_up(genre, style, trail[-1], concepts[i])
            idea['inspiration'] = _inspiration('variation', trail[-8:], concepts[i], why, parent)
            return _keep(idea, concepts, [c for c, _ in chosen])
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = {ex.submit(one, i, why): slot for slot, (i, why) in enumerate(chosen)}
            for f in as_completed(futures):
                emit(futures[f], f.result)

    groups = [variations]
    taken = set(used)
    for slot, hops in zip((3, 4, 5), (1, 1, 3)):
        walked = pool.step(trail, hops=hops, rng=rng, avoid=taken)
        taken.add(walked[-1])

        def walk(emit, slot=slot, walked=walked):
            msgs = _walk_messages(genre, style, parent, walked, random.Random(rng.random()), archive, selection_history)
            emit(slot, lambda: _single(genre, style, 'walk', walked[-8:], msgs, parent))
        groups.append(walk)
    _run_groups(groups, on_ready)


def _run_groups(groups, on_ready):
    """Each group fills one or more slots through emit(slot, fn) (fn makes the idea) or emit(slot, None, exc)."""
    def emit(slot, fn, exc=None):
        if fn is None:
            on_ready(slot, None, str(exc))
            return
        try:
            idea = fn()
        except Exception as e:  # noqa: BLE001 - surface any LLM/parsing failure per-slot
            on_ready(slot, None, str(e))
            return
        on_ready(slot, idea, None)

    with ThreadPoolExecutor(max_workers=len(groups)) as ex:
        for f in [ex.submit(g, emit) for g in groups]:
            f.result()
