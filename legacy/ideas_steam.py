"""Round planning: generate "Just Outside the Box" (MAYA / Uzzi) browser-game concepts grounded in
real Steam games, score them for sweet-spot novelty + human fun + feasibility, and refine any slot
that falls inside the box (reskin) or too far out (overwrought math homework).

Each concept is JSON: {title, pitch, moment, mechanics: [str, ...], image_prompt}.

Founding-round grounding (90% familiar core + 10% one bold twist):
  - Sample 6 distinct real Steam games relevant to the genre/style (`embeddings.weighted_sample`),
    plus 6 distinct concrete everyday settings (`THEMES`) and 6 distinct human-tension twist engines
    (`EMOTIONAL_HOOKS`) without replacement so the 6 slots never collapse onto the same LLM trope.
  - For each slot, pull ~10 real Steam neighbors around that seed. The seed supplies the proven,
    instantly-fun ~90% core feel; the 10 neighbors define "the box" of expected clichés; the LLM
    keeps the simple, legible core and injects ONE bold ~10% twist + one concrete player anecdote
    (`moment`) a friend would tell afterwards.

Mutation-round recombination (Uzzi-style):
  - 3 `close` slots keep the parent's ~90% core & setting intact and swap ONLY the 10% twist using
    3 distinct `EMOTIONAL_HOOKS`.
  - 3 `remix` slots preserve the parent's signature 10% twist and transplant it into 3 fresh
    concrete settings (`THEMES`) + classic arcade verbs (`VERBS`).

Just-Outside-the-Box Gate (`novelty.score`):
  - Independently embeds each candidate against the ~5k Steam corpus, finds its 5 nearest real
    neighbors + embedding shell band, and checks three bars: sweet-spot novelty (>= 6, not a
    reskin), human fun / 5-second grasp (>= 6, not dry LLM math homework), and browser-demo
    feasibility. Rejected attempts get targeted feedback and retry up to MAX_ATTEMPTS times; if
    none clear all bars, `novelty.maya_rank()` picks the closest sweet-spot attempt.
"""
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm import generate_text as chat_text
from legacy import embeddings
from legacy import novelty_steam as novelty

MAX_ATTEMPTS = 3
NOVELTY_THRESHOLD = 6  # out of 10 (sweet spot: 7-9, not reskin <=4)
FUN_THRESHOLD = 6      # out of 10 (5-second grasp + genuine human fun, not math homework)

# Classic, immediately legible arcade/puzzle shapes (the 90% familiar muscle memory).
VERBS = ['dodge projectiles while chasing a moving target', 'match colors or shapes before time runs out',
         'stack or arrange pieces without toppling them', 'herd scattered objects into a goal area',
         'time a jump or swing to cross a gap', 'grow or shrink to fit through obstacles',
         'collect items while avoiding patrolling enemies', 'push or pull objects to solve a spatial puzzle',
         'defend a point from waves of approaching threats', 'chain matching tiles together before they run out',
         'balance on a shifting or tilting surface', 'race the clock to reach a goal before it expires',
         'catch and fling objects at moving targets', 'steer through tight gaps while picking up loot']

# Distinct human-tension twist engines (the 10% bold twist) — sampled without replacement across
# slots so a round never collapses onto 6 copies of "blindfolded" or "suspicion meter".
EMOTIONAL_HOOKS = [
    'push-your-luck greed: you can always cash out safely now, or stay one second longer for double loot while everything gets riskier',
    'comic panic and plate-spinning: fixing one small mess immediately triggers a funny chain reaction somewhere else on screen',
    'weaponized mistakes: every miss, spill, or crash stays on screen and becomes either a hazard or a tool you can exploit',
    'rule-breaking combo snowball: one tiny familiar rule can be bent or stacked until scores and chaos explode wildly',
    'risk-reversal chicken: the dangerous threat is also your fastest shortcut or scoring multiplier if you graze it closely',
    'slapstick physics recoil: every action kicks you backward or tilts the whole scene, turning movement itself into a juggling act',
    'sly bluffing or hiding evidence: you are getting away with something cheeky while a patrolling watcher sweeps the screen',
    'shrinking safe zone / creeping clutter: your own past actions or trophies physically fill the room until you have to weave around them',
    'shared one-button coupling: one simple input controls two things at once that want opposite outcomes',
    'sabotaging your future self: the easy move right now leaves an obstacle or debt you have to survive ten seconds later',
    'mischievous rival stealing your goal: a cheeky AI pest keeps grabbing, nudging, or swapping the very thing you are aiming for',
    'fragile high-value cargo: the better your haul gets, the heavier, wobblier, or noisier you become on the way back',
]

# Concrete, instantly recognizable everyday settings (zero abstract/surreal mood fluff).
THEMES = ['a chaotic late-night diner kitchen', 'a cozy neighborhood bakery', 'a shady back-alley pawn shop',
          'a retro neon arcade', 'a creaky Victorian diving bell', 'a haunted hotel front desk',
          'a busy harbor control tower', 'a bustling subway platform', 'a desert roadside gas station',
          'a candy factory conveyor floor', 'a pirate deck in a storm', 'a backyard greenhouse',
          'a chaotic movie stunt set', 'a carnival midway booth', 'a snowed-in mountain cabin',
          'a cluttered robot repair shop', 'a midnight antique auction', 'a corner dive-bar card table']

SSOT = ('First generate a complex random string between <random_string> and </random_string> tags. '
        'Manipulate different segments of that string to make each creative choice below - do not '
        'just default to the first idea that comes to mind. Keep the concept concrete, lively, and '
        'instantly legible: ordinary recognizable objects and human stakes, zero abstract mood prose. '
        'Then respond with <answer> and a single JSON object with exactly these keys: title, pitch, '
        'moment, mechanics (array of 3-5 short phrases), image_prompt. End with </answer>.')

_IDEA_PROPS = {
    'title': {'type': 'string'}, 'pitch': {'type': 'string'}, 'moment': {'type': 'string'},
    'mechanics': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 3, 'maxItems': 5},
    'image_prompt': {'type': 'string'},
}


def _idea_schema(messages):
    """JSON schema for a schema-constrained local model. Prompts that use the SSOT random-string
    trick get a leading random_string field, since a constrained answer can't hold the tags."""
    props = dict(_IDEA_PROPS)
    if SSOT in messages[0]['content']:
        props = {'random_string': {'type': 'string', 'maxLength': 80}, **props}
    return {'type': 'object', 'properties': props, 'required': list(props)}


BRIEF = ('Design a tiny, self-contained browser game: {genre} in genre, {style} in visual style.\n'
         'Follow the "Just Outside the Box" (90% familiar + 10% bold twist) principle:\n'
         '- 90% FAMILIAR CORE: Build on a classic, immediately legible arcade/puzzle/strategy loop '
         'someone understands silently in 5 seconds of watching, controlled with 1-2 simple inputs '
         '(arrow keys, mouse/click, or spacebar) with crisp visual feedback.\n'
         '- 10% ONE BOLD TWIST: Add EXACTLY ONE memorable twist that creates real human feeling '
         '(greed, panic, bluffing, slapstick chaos, risk-reward tension, or cheeky rule-breaking).\n'
         '- ANTI-HOMEWORK BAN: NEVER invent overwrought LLM math/physics-homework mechanics '
         '(banned: stability vectors, graph diffusion variance, resonance codes, entropy meters, '
         'hidden inverse grids, conserved speed multipliers, abstract mood/memory metaphors).\n'
         '- Write in plain, punchy language a ten-year-old gets on first read. Include a vivid '
         '1-sentence `moment`: a specific funny or tense story a player would tell a friend after '
         'playing (this proves the game actually feels fun, not like a spreadsheet).')


def _schema_note(style):
    # image_prompt is sent to the image model standalone, with no other context - if the style
    # isn't spelled out inside the sentence itself, the image model has no way to know it.
    return (f'JSON keys required: title (short punchy name), pitch (2 crisp sentences: the 90% '
            f'familiar setup + the single 10% twist), moment (1 vivid funny/tense player anecdote), '
            f'mechanics (array of 3-5 short plain phrases), image_prompt. '
            f'image_prompt must explicitly state the visual style in plain words as "{style}" near '
            f'the start of the sentence (e.g. "A {style} scene of ...") so it renders correctly with '
            'no other context (no text/logos/UI in the image, just a lively concrete scene).')


def _avoid_note(archive):
    if not archive:
        return ''
    recent = archive[-24:]
    titles = '; '.join(f'"{a["title"]}" ({a["pitch"][:100]})' for a in recent)
    return f'\n\nAlready explored this session - invent something distinct from all of these: {titles}'


def _history_note(selection_history):
    if not selection_history:
        return ''
    chain = ' → '.join(h['title'] for h in selection_history[-6:])
    return f'\n\nAcross this session the user has been steering toward: {chain}. Keep that throughline in mind.'


def _rejection_note(rejection):
    if not rejection:
        return ''
    band = rejection.get('shell_band', '')
    steer = ''
    if band == 'inside_box':
        steer = ' Your twist was too close to an existing Steam game — keep the familiar core, but make the 10% twist noticeably bolder and more unmistakable.'
    elif band == 'outer_space':
        steer = ' Your concept drifted too abstract/alien — anchor it firmly in a familiar, instantly recognizable arcade loop and concrete setting.'
    return (f'\n\nYour previous attempt - "{rejection["title"]}": {rejection["pitch"]} - was rejected: '
            f'{rejection["reason"]}{steer} Try a sharper, simpler, more immediately fun angle.')


def _neighbors_of(seed, pool, k=10):
    """~k real games close to `seed`, picked by weighted-random sampling (not the strict top k) so
    repeated calls don't keep grounding on the identical handful of games."""
    return embeddings.weighted_sample(pool, f"{seed['name']}: {seed['description']}",
                                       k=k, exclude_appids={seed['appid']})


def _founding_prompt(genre, style, seed, neighbors, theme, hook, archive, selection_history, rejection):
    neighbor_lines = '\n'.join(f'- "{row["name"]}": {row["description"][:180]}' for row, _sim in neighbors)
    return [
        dict(role='system', content='You are a veteran indie game director (think Lucas Pope, LocalThunk, Valve) designing tiny, instantly-fun browser games using the "90% familiar + 10% one bold twist" rule.'),
        dict(role='user', content=(
            f'{BRIEF.format(genre=genre, style=style)}\n\n'
            f'Tried-and-true Steam seed to draw familiar core feel from - "{seed["name"]}": '
            f'{seed["description"][:280]}\n\n'
            f'Here are {len(neighbors)} closely related real Steam games that define "the box" of '
            f'expected clichés here (do NOT clone or lightly reskin any of these):\n{neighbor_lines}\n\n'
            f'Your concrete creative assignment for this slot:\n'
            f'- Everyday setting (90% instant visual grasp): {theme}\n'
            f'- Human tension twist lens (your single 10% twist): {hook}\n\n'
            'Keep the simple, proven fun of this genre, step JUST OUTSIDE the 10-game box above with '
            'ONE bold twist inspired by that tension lens, and set it cleanly in that everyday world.\n\n'
            f'{_schema_note(style)}' + _history_note(selection_history) + _avoid_note(archive) +
            _rejection_note(rejection))),
    ]


def _mutation_prompt(genre, style, parent, spread, theme, hook, verb, archive, selection_history, rejection):
    if spread == 'close':
        instruction = (
            'CLOSE TWIST SWAP (Uzzi 90/10 refinement): Keep the parent concept\'s familiar 90% core '
            'loop and recognizable feel intact, and swap ONLY its 10% bold twist so it feels fresh '
            f'and sharper. Drive the new single twist with this human tension lens: {hook}.'
        )
    else:
        instruction = (
            'BOLD REMIX (Uzzi transplant): Keep the single signature 10% twist or emotional hook '
            'that made the parent fun, and transplant it into a brand-new concrete world and classic '
            f'arcade shape:\n- New everyday setting: {theme}\n- Familiar core verb: {verb}\n'
            f'- Extra tension flavor: {hook}'
        )
    parent_moment = f' Player moment: {parent["moment"]}' if parent.get('moment') else ''
    return [
        dict(role='system', content='You are a veteran indie game director designing tiny, instantly-fun browser games. ' + SSOT),
        dict(role='user', content=(
            f'{BRIEF.format(genre=genre, style=style)}\n\n{instruction}\n\n'
            f'Parent concept - "{parent["title"]}": {parent["pitch"]}{parent_moment} '
            f'Mechanics: {", ".join(parent["mechanics"])}\n\n{_schema_note(style)}' +
            _history_note(selection_history) + _avoid_note(archive) + _rejection_note(rejection))),
    ]


def _parse_answer(text):
    """Accept a complete JSON object despite missing XML tags or Markdown fences; never invent
    missing fields. Mirrors game-breeder/core.py's parse_idea()."""
    keys = ('title', 'pitch', 'moment', 'mechanics', 'image_prompt')
    answers = re.findall(r'<answer>\s*(.*?)(?:</answer>|$)', text, re.S)
    candidates = answers or [text]
    decoder = json.JSONDecoder()
    errors = []
    for candidate in reversed(candidates):
        for match in re.finditer(r'\{', candidate):
            try:
                result, _ = decoder.raw_decode(candidate[match.start():])
            except json.JSONDecodeError:
                continue
            if not isinstance(result, dict) or not any(k in result for k in keys):
                continue
            if not isinstance(result.get('title'), str) or not result['title'].strip():
                errors.append('Missing or empty title'); continue
            if not isinstance(result.get('pitch'), str) or not result['pitch'].strip():
                errors.append('Missing or empty pitch'); continue
            return result
    raise ValueError(errors[-1] if errors else 'No complete game-idea JSON object in the response.')


def _normalize_idea(result):
    moment = result.get('moment')
    return dict(
        title=str(result.get('title', 'Untitled'))[:80],
        pitch=str(result.get('pitch', ''))[:400],
        moment=str(moment).strip()[:280] if isinstance(moment, str) and moment.strip() else '',
        mechanics=[str(m)[:80] for m in (result.get('mechanics') or [])][:5],
        image_prompt=str(result.get('image_prompt', ''))[:400],
    )


def _score_safe(idea, pool):
    # If the novelty check is unavailable (no API key, transient hiccup, etc.) degrade to
    # accepting the first attempt outright rather than blocking idea generation on it.
    try:
        return novelty.score(idea, pool)
    except Exception as exc:  # noqa: BLE001
        return dict(
            novelty_score=None, fun_score=None, feasible=True,
            shell_band='unknown', top1_sim=None,
            reason=f'novelty check unavailable: {exc}', neighbors=[],
        )


def _clears_bar(judged):
    if not judged['feasible']:
        return False
    nov_ok = judged['novelty_score'] is None or judged['novelty_score'] >= NOVELTY_THRESHOLD
    fun_ok = judged.get('fun_score') is None or judged['fun_score'] >= FUN_THRESHOLD
    return nov_ok and fun_ok


def _refine(build_messages, pool):
    """Runs up to MAX_ATTEMPTS generate+score passes, feeding back why the previous attempt missed
    the Just-Outside-the-Box bar (too close to Steam, too homework-y, or not feasible). Returns
    (idea, judged): the first attempt to clear all bars, or else the highest `novelty.maya_rank()`
    attempt seen so a slot never blocks the round."""
    attempts = []
    rejection = None
    parse_error = None
    for _ in range(MAX_ATTEMPTS):
        messages = build_messages(rejection)
        text = chat_text(messages, max_tokens=2500, schema=_idea_schema(messages))
        try:
            idea = _normalize_idea(_parse_answer(text))
        except ValueError as exc:
            # A malformed answer (more likely from a small local model) costs one attempt, not the slot.
            parse_error = exc
            continue
        judged = _score_safe(idea, pool)
        idea['novelty_score'] = judged['novelty_score']
        idea['fun_score'] = judged.get('fun_score')
        idea['novelty_reason'] = judged['reason']
        attempts.append((idea, judged))
        if _clears_bar(judged):
            return idea, judged
        rejection = dict(
            title=idea['title'], pitch=idea['pitch'],
            reason=judged['reason'], shell_band=judged.get('shell_band', ''),
        )
    if not attempts:
        raise parse_error
    return max(attempts, key=lambda pair: novelty.maya_rank(pair[1]))


def founding_round(genre, style, pool, archive, selection_history, on_ready):
    """6 independently seeded-and-refined concepts, each grounded in its own real Steam game plus
    ~10 related neighbors, and paired with a unique everyday setting + emotional twist lens sampled
    without replacement so all 6 slots diverge in human flavor."""
    seeds = embeddings.weighted_sample(pool, f'{genre} game, {style} visual style', k=6)
    rng = random.Random()
    slot_themes = rng.sample(THEMES, k=len(seeds))
    slot_hooks = rng.sample(EMOTIONAL_HOOKS, k=len(seeds))

    def make_job(seed, theme, hook):
        def job():
            neighbors = _neighbors_of(seed, pool)

            def build_messages(rejection):
                return _founding_prompt(genre, style, seed, neighbors, theme, hook, archive, selection_history, rejection)
            idea, judged = _refine(build_messages, pool)
            idea['inspiration'] = dict(
                kind='novelty',
                score=judged['novelty_score'],
                fun_score=judged.get('fun_score'),
                shell_band=judged.get('shell_band'),
                reason=judged.get('reason'),
                neighbors=judged['neighbors'],
            )
            return idea
        return job

    jobs = [make_job(seed, theme, hook) for (seed, _sim), theme, hook in zip(seeds, slot_themes, slot_hooks)]
    _run_concurrent(jobs, on_ready)


def mutation_round(genre, style, parent, pool, archive, selection_history, on_ready):
    """6 Uzzi-recombination variations on `parent`: 3 close twist-swaps (keep 90% core, swap 10%
    twist) + 3 bold transplants (keep 10% signature twist, move into fresh setting + classic verb)."""
    rng = random.Random()
    spreads = ['close', 'close', 'close', 'remix', 'remix', 'remix']
    slot_themes = rng.sample(THEMES, k=len(spreads))
    slot_hooks = rng.sample(EMOTIONAL_HOOKS, k=len(spreads))
    slot_verbs = rng.sample(VERBS, k=len(spreads))

    def make_job(spread, theme, hook, verb):
        def job():
            def build_messages(rejection):
                return _mutation_prompt(genre, style, parent, spread, theme, hook, verb, archive, selection_history, rejection)
            idea, judged = _refine(build_messages, pool)
            idea['inspiration'] = dict(
                kind='mutation',
                title=parent['title'],
                pitch=parent['pitch'],
                score=judged['novelty_score'],
                fun_score=judged.get('fun_score'),
            )
            return idea
        return job

    jobs = [make_job(sp, th, hk, vb) for sp, th, hk, vb in zip(spreads, slot_themes, slot_hooks, slot_verbs)]
    _run_concurrent(jobs, on_ready)


def _run_concurrent(job_fns, on_ready):
    with ThreadPoolExecutor(max_workers=len(job_fns)) as pool_exec:
        futures = {pool_exec.submit(fn): slot for slot, fn in enumerate(job_fns)}
        for future in as_completed(futures):
            slot = futures[future]
            try:
                on_ready(slot, future.result(), None)
            except Exception as exc:  # noqa: BLE001 - surface any LLM/parsing/scoring failure per-slot
                on_ready(slot, None, str(exc))
