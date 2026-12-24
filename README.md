# Game Dreamer Frontend

A lightweight, Picbreeder-inspired game-ideation frontend that breeds small, mostly familiar browser-game
concepts inspired by real-world subjects from Wikipedia, generates **FLUX.3 klein** key art, stores images in
**S3 + CloudFront**, and hands the winning concept straight off to **ChatGPT**, **Claude**, or **any coding
agent** via a ready-to-paste prompt + public CloudFront image URL — with **no server-side build execution**.

## What It Does

1. **Brief & Founding Round**: Pick a genre and visual style. Six slots each get a different subject (a
   creature, place, machine, craft or phenomenon) from a pool of 4,700 Wikipedia articles, chosen far apart
   and nudged toward the genre. The subject is inspiration, not a brief: a game may borrow how it moves,
   works or looks without simulating it.
2. **Brainstorm, pick, write up**: Each slot brainstorms ten one-line ideas (mostly a familiar kind of play,
   plus a smaller fresh part from the subject, kept simple), `judge.py` picks the most interesting one that
   is not a copy of a famous game, a toy or too complex, and the winner is written up as the card.
3. **Art (S3 + CloudFront) & Mutations**: Each card gets key art uploaded to S3 (`game-breeder-assets`) and
   served from CloudFront. **Mutate this ↻** makes three variations on the same subject (one shared
   brainstorm, three picks that play differently) and three ideas from a walk to related subjects (one,
   one and three steps away through nearest-neighbour articles).
4. **Hand Off to Your Agent**: Click **Build Prompt ↗** on any card to get:
   - The **public CloudFront key-art URL** + one-click **Copy URL** and **Open/Download image**.
   - A clean, editable game-building prompt with a toggle between **Single-File Browser Demo** (ideal for ChatGPT Canvas / Claude Artifacts) and **Full Coding Agent Project** (ideal for Claude Code / Cursor / Codex).
   - One-click **Copy Prompt**, **Open in ChatGPT ↗**, and **Open in Claude ↗** buttons (which also copy the prompt to your clipboard as a backup).

The earlier Steam-grounded generator (Steam games + settings + "twist", with an embedding novelty gate) is
retired but kept in `legacy/`; `server.py` no longer uses it.

## Deploying on one 16 GB GPU box (current setup: RTX 5060 Ti) behind a Cloudflare Tunnel + S3/CloudFront

Everything runs locally on the box; no hosted LLM or embedding API is needed. Four systemd user
units (in `deploy/systemd/`, installed to `~/.config/systemd/user/`, with `loginctl enable-linger`):

| Unit | Port | What |
|---|---|---|
| `gd-llm` | 8796 | MiniCPM5-15B-A2.5B Q4_K_M in Unsloth's llama.cpp build, on the GPU except 6 layers' experts (`--n-cpu-moe 6`), `--parallel 6` serves a whole round at once, thinking off, JSON-schema-constrained answers. `gd-llm-inkling.service` is the slower, low-VRAM alternative (Inkling 2 Mini, experts in RAM) |
| `gd-embed` | 8797 | Qwen3-Embedding-0.6B (Q8_0) on CPU; only used by the retired Steam generator in `legacy/` |
| `gd-image` | 8791 | `image_worker_flux3.py`: FLUX.3 klein, torchao FP8 transformer on GPU, Qwen3-VL text encoder on CPU; starts after `gd-llm` |
| `gd-frontend` | 8792 | `server.py --images remote`; the tunnel points at `http://localhost:8792` |

VRAM: ~14.3 GB idle with everything loaded; ~15 GB peak with six ideas generating during a 512² render
(images are fixed at 512², which adds only ~0.3 GB). A founding round shows its first idea after ~19 s and all six by ~24 s;
the six images follow in ~23 s (the worker encodes the next prompt on the CPU while the GPU renders the current one). (With Inkling, ideas took ~4-5 min: its experts run from system RAM.)

`.env` (chmod 600, gitignored):
```env
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
S3_REGION=us-east-1
S3_BUCKET=game-breeder-assets
CLOUDFRONT_URL=https://d2ctct16sxzbnd.cloudfront.net
PUBLIC_URL=https://gamedreamer.interminuslabs.com
# MiniCPM5 needs nothing more (thinking off + schema-constrained JSON are the code defaults).
# For Inkling: LOCAL_THINKING=budget, LOCAL_TEMPERATURE=1.0, LOCAL_TOP_P=1.0, LOCAL_TOP_K=0,
# LOCAL_PRESENCE_PENALTY=0, and optionally LOCAL_THINKING_BUDGET / LOCAL_JUDGE_THINKING_BUDGET.
```
Optional: `IDEA_LLM=openai` (+ `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`) or `EMBED_BACKEND=openai` switch back to
the hosted models; `LOCAL_LLM_URL` / `EMBED_URL` move the local endpoints.

Images: the worker returns PNG, `server.py` converts it to WebP (quality 85, ~50-80 KB at 512²) and
uploads it to `s3://game-breeder-assets/game-dreamer/images/<session>/<round>-<slot>.webp` with a one-year
immutable Cache-Control; the page and the agent hand-off load it straight from CloudFront. The keys need
`s3:PutObject` on that prefix.

### Subject pool

`subjects/data/pool/` (gitignored: `subjects.jsonl`, `vectors.npy`, `neighbors.npy`) is built offline from
the NeuML `txtai-wikipedia` dataset (articles above the 97th percentile of popularity, with e5-base vectors)
by the pipeline in `subjects/` — see the docstring of `subjects/build_pool.py`; the LLM sorting runs on a
bigger machine — and copied to the box. `server.py` loads it at startup, with `intfloat/e5-base` (via
transformers) to nudge start points toward the genre. To drop a subject for good, add its title to
`subjects/excluded.txt` and rebuild the pool.

### Other Run Modes
- **Local FLUX worker (auto-spawned from `.venv`)**: `python3 server.py --images auto --port 8792`
- **Text-only (no GPU)**: `python3 server.py --images off --port 8792`
- **Local images without S3**: omit `S3_BUCKET` and optionally set `--public-url https://your-tunnel-domain.com` (images are served from `/data/images/*` with `Access-Control-Allow-Origin: *`).

## Usage history, showcase, session links

Everything lives in one SQLite file, `data/app/dreamer.sqlite3`:
- `sessions`: each session's current round (overwritten every round).
- `ideas`: every idea ever generated, with its key-art URL. Feeds the home-page showcase (the first idea
  to finish in each of the five most recent rounds) and the **Branch this** button, which starts a new
  session whose first round mutates that idea. To pull an idea off the showcase:
  `UPDATE ideas SET hidden=1 WHERE id='<session>-<round>-<slot>'`.
- `events`: starts, rerolls, mutations, branches, round and image timings and failures, and page views,
  copy-prompt and open-in-ChatGPT/Claude clicks. Visitors are a salted SHA-256 of the IP (salt in
  `data/app/visitor-salt`); raw IPs are not stored. Country comes from Cloudflare's `CF-IPCountry`.

`python stats.py` prints visitors, rounds per day, round timings, failures and recent actions;
`python stats.py --session <id>` shows one session's full history.

Every session has a permanent address, `/s/<session id>`. The **Copy link** button copies it. Anyone with
the link can view the session and continue it.

## Files

```text
server.py              http.server app: sessions, rounds, S3/CloudFront or local image hosting, /health, /api/prompt
s3_assets.py           S3 image uploader (boto3 with automatic aws-cli fallback) -> CloudFront HTTPS URLs
ideas.py               founding and mutation rounds: brainstorm ten, pick, write up
judge.py               picker: chooses the most interesting of the brainstormed ideas
subjects.py            Wikipedia subject pool: genre-nudged start points and walks to related subjects
subjects/              offline pipeline that builds the subject pool
legacy/                retired Steam-grounded generator (not used by server.py)
bench/compare_ideas.py runs sample rounds (optionally against the legacy generator) for comparison
tracking.py            events + ideas tables (usage history, showcase, branching)
stats.py               command-line usage report
llm.py                 Local llama-server (MiniCPM5 / Inkling) + optional OpenAI/DeepSeek chat helpers (.env loader)
image_worker.py        Optional local FLUX.2-klein worker
image_worker_flux3.py  FLUX.3 klein worker (FP8, text encoder on CPU)
deploy/systemd/        User units for the one-box deployment
static/                Plain HTML/CSS/vanilla JS UI with ChatGPT / Claude / Copy handoff modal
```
