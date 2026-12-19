# Game Dreamer Frontend

A lightweight, Picbreeder-inspired game-ideation frontend that breeds **"Just Outside the Box" (90% familiar fun + 10% one bold twist)** game concepts grounded in real Steam games, generates **FLUX.2-klein** key art, stores images in **S3 + CloudFront**, and hands the winning concept straight off to **ChatGPT**, **Claude**, or **any coding agent** via a ready-to-paste prompt + public CloudFront image URL — with **no server-side build execution**.

## What It Does

1. **Brief & Founding Round**: Pick a genre and visual style. Six slots independently sample distinct real Steam games + their 10 nearest Steam neighbors ("the box"), paired with 6 unique concrete everyday settings and human-tension twist engines (push-your-luck greed, slapstick recoil, sly bluffing, weaponized mistakes, etc.).
2. **Just-Outside-the-Box Gate**: Every concept is embedded against the ~5k Steam catalog and scored for sweet-spot novelty (not a reskin, not alien math homework), 5-second human fun, and single-mechanic browser-demo feasibility.
3. **Art (S3 + CloudFront) & Mutations**: Each card gets FLUX.2-klein key art uploaded directly to S3 (`game-breeder-assets`) and served from CloudFront (`https://...`), keeping image traffic off your tunnel and giving ChatGPT/Claude permanent public HTTPS links. Click **Mutate this ↻** for 3 close twist-swaps (keep 90% core, swap the 10% twist) + 3 bold transplants (keep the 10% twist, move to a fresh world).
4. **Hand Off to Your Agent**: Click **Build Prompt ↗** on any card to get:
   - The **public CloudFront key-art URL** + one-click **Copy URL** and **Open/Download image**.
   - A clean, editable game-building prompt with a toggle between **Single-File Browser Demo** (ideal for ChatGPT Canvas / Claude Artifacts) and **Full Coding Agent Project** (ideal for Claude Code / Cursor / Codex).
   - One-click **Copy Prompt**, **Open in ChatGPT ↗**, and **Open in Claude ↗** buttons (which also copy the prompt to your clipboard as a backup).

## Deploying on one 16 GB GPU box (current setup: RTX 5060 Ti) behind a Cloudflare Tunnel + S3/CloudFront

Everything runs locally on the box; no hosted LLM or embedding API is needed. Four systemd user
units (in `deploy/systemd/`, installed to `~/.config/systemd/user/`, with `loginctl enable-linger`):

| Unit | Port | What |
|---|---|---|
| `gd-llm` | 8796 | MiniCPM5-15B-A2.5B Q4_K_M in Unsloth's llama.cpp build, on the GPU except 6 layers' experts (`--n-cpu-moe 6`), `--parallel 6` serves a whole round at once, thinking off, JSON-schema-constrained answers. `gd-llm-inkling.service` is the slower, low-VRAM alternative (Inkling 2 Mini, experts in RAM) |
| `gd-embed` | 8797 | Qwen3-Embedding-0.6B (Q8_0) on CPU, `--pooling last`, for the Steam novelty index |
| `gd-image` | 8791 | `image_worker_flux3.py`: FLUX.3 klein, torchao FP8 transformer on GPU, Qwen3-VL text encoder on CPU; starts after `gd-llm` |
| `gd-frontend` | 8792 | `server.py --images remote`; the tunnel points at `http://localhost:8792` |

VRAM: ~14.3 GB idle with everything loaded; ~15 GB peak with six ideas generating during a 512² render
(images are fixed at 512², which adds only ~0.3 GB). A founding round shows all six ideas after ~15 s;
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

The Steam embedding cache (`data/steam-embeddings-qwen3-embedding-0.6b.npy`) is built on first use (~30 s
with the embedding server on the GPU, longer on CPU). The novelty thresholds in `novelty.py` are
calibrated per embedding model.

### Other Run Modes
- **Local FLUX worker (auto-spawned from `.venv`)**: `python3 server.py --images auto --port 8792`
- **Text-only (no GPU)**: `python3 server.py --images off --port 8792`
- **Local images without S3**: omit `S3_BUCKET` and optionally set `--public-url https://your-tunnel-domain.com` (images are served from `/data/images/*` with `Access-Control-Allow-Origin: *`).

## Usage history, showcase, session links

Everything lives in one SQLite file, `data/app/dreamer.sqlite3`:
- `sessions`: each session's current round (overwritten every round).
- `ideas`: every idea ever generated, with its key-art URL. Feeds the home-page showcase (the best-scored
  idea from each of the five most recent rounds) and the **Branch this** button, which starts a new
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
ideas.py               "Just Outside the Box" 90/10 founding & Uzzi mutation prompts
novelty.py             Steam-embedding shell + peaked novelty/fun/feasibility gate
embeddings.py          Local Qwen3-Embedding (or OpenAI) cache over Steam dataset
steam_data.py          Steam dataset cache loader
tracking.py            events + ideas tables (usage history, showcase, branching)
stats.py               command-line usage report
llm.py                 Local llama-server (MiniCPM5 / Inkling) + optional OpenAI/DeepSeek chat helpers (.env loader)
image_worker.py        Optional local FLUX.2-klein worker
image_worker_flux3.py  FLUX.3 klein worker (FP8, text encoder on CPU)
deploy/systemd/        User units for the one-box deployment
static/                Plain HTML/CSS/vanilla JS UI with ChatGPT / Claude / Copy handoff modal
```
