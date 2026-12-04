# Game Dreamer Frontend

A lightweight, Picbreeder-inspired game-ideation frontend that breeds **"Just Outside the Box" (90% familiar fun + 10% one bold twist)** game concepts grounded in real Steam games, generates **FLUX.2-klein** key art, and hands the winning concept straight off to **ChatGPT**, **Claude**, or **any coding agent** via a ready-to-paste prompt + public key-art URL — with **no server-side build execution**.

## What It Does

1. **Brief & Founding Round**: Pick a genre and visual style. Six slots independently sample distinct real Steam games + their 10 nearest Steam neighbors ("the box"), paired with 6 unique concrete everyday settings and human-tension twist engines (push-your-luck greed, slapstick recoil, sly bluffing, weaponized mistakes, etc.).
2. **Just-Outside-the-Box Gate**: Every concept is embedded against the ~5k Steam catalog and scored for sweet-spot novelty (not a reskin, not alien math homework), 5-second human fun, and single-mechanic browser-demo feasibility.
3. **Art & Mutations**: Each card gets FLUX.2-klein key art (local or remote worker, or `--images off`). Click **Mutate this ↻** for 3 close twist-swaps (keep 90% core, swap the 10% twist) + 3 bold transplants (keep the 10% twist, move to a fresh world).
4. **Hand Off to Your Agent**: Click **Build Prompt ↗** on any card to get:
   - The **public key-art URL** (with CORS enabled on `/data/images/*` so external agents/web LLMs can fetch it directly) + one-click **Copy URL** and **Download PNG**.
   - A clean, editable game-building prompt with a toggle between **Single-File Browser Demo** (great for ChatGPT Canvas / Claude Artifacts) and **Full Coding Agent Project** (great for Claude Code / Cursor / Codex).
   - One-click **Copy Prompt**, **Open in ChatGPT ↗**, and **Open in Claude ↗** buttons (which also copy the prompt to your clipboard as a backup).

## Quick Start

Create a `.env` file with `OPENAI_API_KEY` (for concept generation + Steam embeddings) and `DEEPSEEK_API_KEY` (for the fast novelty/fun gate):

```bash
# One-time: fetch the Steam seed dataset (if data/steam-cache.jsonl isn't present yet)
python3 steam_data.py

# Option A: Remote FLUX image worker (e.g. running on a GPU box) + public URL for cloud agents
python3 server.py \
  --host 0.0.0.0 --port 8792 \
  --images remote --image-host 192.168.68.102 --image-port 8791 \
  --public-url https://your-public-domain.example.com

# Option B: Local FLUX image worker (requires local GPU + .venv from requirements.txt)
python3 -m venv .venv && .venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch
.venv/bin/pip install -r requirements.txt
python3 server.py --host 0.0.0.0 --port 8792 --public-url https://your-public-domain.example.com

# Option C: Text-only (no GPU needed)
python3 server.py --images off --port 8792
```

Open `http://127.0.0.1:8792` (or your `--public-url`).

> **Public Image Links for ChatGPT / Claude**: Set `--public-url https://...` (or `PUBLIC_URL=...` in `.env`, or serve behind a reverse proxy/tunnel like Cloudflare Tunnel, Tailscale Funnel, or Caddy that sets `X-Forwarded-Proto` and `Host`). `/data/images/*` serves PNGs with `Access-Control-Allow-Origin: *` and immutable caching so cloud agents can fetch key art directly. When running on a local/LAN address, the UI flags it and gives a one-click **Download PNG** button so you can attach the art manually.

## Files

```text
server.py              http.server app: sessions, rounds, public CORS image hosting, /api/prompt export
ideas.py               "Just Outside the Box" 90/10 founding & Uzzi mutation prompts
novelty.py             Steam-embedding shell + peaked novelty/fun/feasibility gate
embeddings.py          OpenAI text-embedding-3-small cache over Steam dataset
steam_data.py          Steam dataset cache loader
llm.py                 OpenAI + DeepSeek chat helpers (.env loader)
image_worker.py        Optional local FLUX.2-klein worker
image_worker_flux3.py  Optional remote FLUX worker
static/                Plain HTML/CSS/vanilla JS UI with ChatGPT / Claude / Copy handoff modal
```
