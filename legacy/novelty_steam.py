"""Just-Outside-the-Box (MAYA / Uzzi) novelty, human-fun, and feasibility gate grounded in the
real Steam dataset via embeddings.top_k_similar.

Used by ideas.py's seed-and-refine loop. Rather than rewarding maximal strangeness monotonically
(which pushes LLMs toward alien, overwrought math-homework concepts), this scores three independent
axes and peaks when an idea sits *just outside the box*: ~90% instantly recognizable, proven-fun
core loop + ~10% one bold, unmistakable twist that separates it from its 5 nearest Steam neighbors.
"""
import math

from llm import generate_json as chat
from legacy import embeddings

# Top-1 cosine similarity to the ~5k Steam catalog, per embedding model.
# text-embedding-3-small: direct reskins cluster >= 0.72, recognizable-but-fresh concepts sit in
# ~0.38..0.72, disconnected abstract/alien pitches fall below.
# qwen3-embedding-0.6b (recalibrated Dec 2026 against 78 past ideas re-embedded with both models,
# the corpus's own nearest-neighbor distribution, and hand-written reskins): reskins of Tetris /
# Overcooked / Vampire Survivors score 0.75-0.84, one-twist concepts 0.55-0.65, and past ideas
# span 0.49-0.81 (median 0.61). Qwen is weaker at the abstract end (an entropy-vector mood piece
# still scored 0.59), so the outer band only catches the far tail; the judge's fun score does the rest.
_BANDS = {'text-embedding-3-small': (0.72, 0.36), 'qwen3-embedding-0.6b': (0.75, 0.50)}
SIM_INSIDE_BOX, SIM_OUTER_SPACE = _BANDS[embeddings.EMBED_MODEL]

SCORE_SYSTEM = (
    'You evaluate a small browser-game concept for a Picbreeder-style idea generator using the '
    '"Just Outside the Box" (MAYA) principle: great small games are ~90% familiar, instantly '
    'recognizable fun + ~10% ONE bold twist. Maximal weirdness is NOT the goal.\n\n'
    'Judge three independent things and respond with a single JSON object:\n'
    '{"novelty_score": <1-10 int>, "fun_score": <1-10 int>, "feasible": <bool>, "reason": "<one blunt sentence>"}\n\n'
    '1. novelty_score (1-10): how cleanly this steps JUST OUTSIDE the five nearest real Steam '
    'games listed below (found by semantic search).\n'
    '   - 1-4 (Inside the box): reskin, light theme swap, or obvious clone of one of the neighbors.\n'
    '   - 7-9 (Just outside the box — PEAK): keeps a clear, proven genre/arcade feel while '
    'landing ONE unmistakable, memorable twist none of those five neighbors do.\n'
    '   - 5-6 (Borderline): mild twist OR weirdly convoluted without a sharp single hook.\n\n'
    '2. fun_score (1-10): judge strictly as a HUMAN PLAYER, not an academic.\n'
    '   - 7-10: a friend pictures playing it in 5 seconds flat and wants to try it right now '
    'because it sparks real human feeling (greed, panic, bluffing, slapstick, tension, cleverness).\n'
    '   - 1-4: feels like overwrought LLM math/physics homework (e.g., stability vectors, graph '
    'diffusion variance, resonance codes, entropy meters, hidden inverse grids, abstract mood '
    'pieces) or needs a tutorial to understand why it would be fun.\n\n'
    '3. feasible (true/false): can this realistically be built as a tiny, single-mechanic, '
    'self-contained HTML/CSS/JS browser demo — a few hundred lines, no external assets, playable '
    'within seconds of loading, explainable in one sentence? Say false if it requires multiple '
    'interacting systems, heavy content/writing, or subtle rules that collapse in a tiny demo.'
)


JUDGE_SCHEMA = {'type': 'object', 'properties': {
    'novelty_score': {'type': 'integer', 'minimum': 1, 'maximum': 10},
    'fun_score': {'type': 'integer', 'minimum': 1, 'maximum': 10},
    'feasible': {'type': 'boolean'}, 'reason': {'type': 'string'}},
    'required': ['novelty_score', 'fun_score', 'feasible', 'reason']}


def _idea_text(idea):
    parts = [f"{idea['title']}: {idea['pitch']}"]
    if idea.get('moment'):
        parts.append(f"Player moment: {idea['moment']}")
    if idea.get('mechanics'):
        parts.append(f"Mechanics: {', '.join(idea['mechanics'])}")
    return ' '.join(parts)


def _classify_shell(neighbors):
    if not neighbors:
        return 'unknown', 0.0
    top1 = float(neighbors[0][1])
    if top1 >= SIM_INSIDE_BOX:
        return 'inside_box', top1
    if top1 < SIM_OUTER_SPACE:
        return 'outer_space', top1
    return 'just_outside', top1


def maya_rank(judged):
    """Peaked selection score for fallback ranking: rewards feasible, high-fun concepts sitting
    just outside the box (novelty ~7.5-8.5) rather than blindly chasing novelty=10 weirdness."""
    nov = judged.get('novelty_score')
    fun = judged.get('fun_score')
    if nov is None:
        nov = 6.0
    if fun is None:
        fun = 6.0
    # Gaussian peak centered at novelty=8.0 (penalizes both <=4 clones and overly alien 10s slightly)
    nov_peak = 10.0 * math.exp(-0.5 * ((float(nov) - 8.0) / 2.2) ** 2)
    shell_bonus = 1.0 if judged.get('shell_band') == 'just_outside' else (-1.2 if judged.get('shell_band') == 'inside_box' else -0.5)
    feas_bonus = 10.0 if judged.get('feasible') else 0.0
    return feas_bonus + 0.55 * float(fun) + 0.45 * nov_peak + shell_bonus


def score(idea, pool, k=5):
    neighbors = embeddings.top_k_similar(pool, _idea_text(idea), k=k)
    shell_band, top1_sim = _classify_shell(neighbors)
    neighbor_text = '\n'.join(
        f'- "{row["name"]}" ({sim:.2f} sim): {row["description"][:220]}'
        for row, sim in neighbors
    )
    shell_hint = (
        f'Embedding distance check: top-1 Steam similarity is {top1_sim:.2f} ({shell_band}).'
    )
    moment_line = f'\nPlayer moment: {idea["moment"]}' if idea.get('moment') else ''
    messages = [
        dict(role='system', content=SCORE_SYSTEM),
        dict(role='user', content=(
            f'Concept to judge - "{idea["title"]}": {idea["pitch"]}{moment_line}\n'
            f'Mechanics: {", ".join(idea.get("mechanics") or [])}\n\n'
            f'{shell_hint}\n'
            f'Five nearest real Steam games by semantic similarity:\n{neighbor_text}')),
    ]
    result = chat(messages, max_tokens=360, schema=JUDGE_SCHEMA)
    raw_nov = result.get('novelty_score')
    raw_fun = result.get('fun_score')
    nov = int(raw_nov) if isinstance(raw_nov, (int, float)) else 0
    fun = int(raw_fun) if isinstance(raw_fun, (int, float)) else 0
    return dict(
        novelty_score=nov,
        fun_score=fun,
        feasible=bool(result.get('feasible', False)),
        shell_band=shell_band,
        top1_sim=round(top1_sim, 3),
        reason=str(result.get('reason', ''))[:320],
        neighbors=[dict(name=row['name'], similarity=round(sim, 3)) for row, sim in neighbors],
    )
