"""Picks the most interesting game concepts out of a brainstormed list.

No reference corpus: the picker model's own knowledge of games is what rules out a near-copy of
something famous. It sees the whole list at once, so it compares rather than scores in isolation,
and when asked for several it picks ones that play differently from each other."""
import json
import random

from llm import generate_text

SYSTEM = (
    'You choose which tiny browser-game concepts get built. Judge as a player and as a busy developer, '
    'and answer with one JSON object.\n\n'
    'Skip a concept if any of these is true:\n'
    '- it is essentially an existing well-known game with new paint (Tetris, Snake, Flappy Bird, Frogger, '
    'Pac-Man, Angry Birds, Fruit Ninja, Wordle, Candy Crush, Vampire Survivors, Stardew Valley, Overcooked, '
    'Among Us, or any similarly famous title). Building on a familiar KIND of game (a runner, a match-three, '
    'a sliding-block puzzle, a tower defense) or a folk or classic game (tag, hide and seek, memory pairs, '
    'chess) is fine; skip only copies of one specific title\'s signature structure, characters or rules;\n'
    '- it is a toy or a simulation with no goal or nothing that can go wrong;\n'
    '- it needs stacked systems, meters, resources, upgrades or several modes, or rules that do not fit in '
    'two sentences;\n'
    '- one developer could not build it as one small HTML page in an afternoon;\n'
    '- it features a real, named person.\n\n'
    'Among the rest, pick the most interesting: a player would get it within seconds of watching and want '
    'a go, its kind of play suits its subject, and it plays unlike the usual game of its kind because of '
    'something particular to its subject.'
)


def _schema(n):
    choice = {'type': 'object', 'properties': {
        'number': {'type': 'integer', 'minimum': 1, 'maximum': 10},
        'why': {'type': 'string', 'maxLength': 200}}, 'required': ['number', 'why']}
    return {'type': 'object', 'properties': {
        'choices': {'type': 'array', 'items': choice, 'minItems': n, 'maxItems': n}}, 'required': ['choices']}


def pick(concepts, n=1, note=''):
    """Indices (0-based) of the n best concepts, best first, with a one-line reason for each."""
    # shown in a shuffled order: unshuffled, the picker takes the first concept almost every time
    order = random.sample(range(len(concepts)), k=len(concepts))
    listing = '\n'.join(f'{k + 1}. "{concepts[i]["title"]}" ({concepts[i]["plays_like"]}): {concepts[i]["idea"]}'
                        for k, i in enumerate(order))
    ask = ('Pick the single best concept.' if n == 1 else
           f'Pick the {n} best concepts, and make them play clearly differently from each other.')
    messages = [dict(role='system', content=SYSTEM),
                dict(role='user', content=f'{listing}\n\n{ask} {note}'.strip() +
                     '\nAnswer with JSON: choices, a list of {number, why}, best first; why is one blunt sentence.')]
    text = generate_text(messages, max_tokens=120 * n, schema=_schema(n))
    # the outer object; llm.generate_json would return the last (innermost) one here
    r = json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
    out, seen = [], set()
    for c in r.get('choices') or []:
        k = int(c.get('number') or 0) - 1
        i = order[k] if 0 <= k < len(order) else -1
        if i >= 0 and i not in seen:
            seen.add(i)
            out.append((i, str(c.get('why') or '')[:200]))
    for i in range(len(concepts)):  # the picker returned too few valid numbers: fill in list order
        if len(out) >= n:
            break
        if i not in seen:
            seen.add(i)
            out.append((i, ''))
    return out[:n]
