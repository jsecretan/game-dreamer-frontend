# Game Dreamer Frontend

A lightweight, Picbreeder-inspired game-ideation frontend that breeds **"Just Outside the Box" (90% familiar fun + 10% one bold twist)** game concepts grounded in real Steam games, generates **FLUX.2-klein** key art, stores images in **S3 + CloudFront**, and hands the winning concept straight off to **ChatGPT**, **Claude**, or **any coding agent** via a ready-to-paste prompt + public CloudFront image URL — with **no server-side build execution**.

## What It Does

1. **Brief & Founding Round**: Pick a genre and visual style. Six slots independently sample distinct real Steam games + their 10 nearest Steam neighbors ("the box"), paired with 6 unique concrete everyday settings and human-tension twist engines (push-your-luck greed, slapstick recoil, sly bluffing, weaponized mistakes, etc.).
2. **Just-Outside-the-Box Gate**: Every concept is embedded against the ~5k Steam catalog and scored for sweet-spot novelty (not a reskin, not alien math homework), 5-second human fun, and single-mechanic browser-demo feasibility.
3. **Art (S3 + CloudFront) & Mutations**: Each card gets FLUX.2-klein key art uploaded directly to S3 (`game-breeder-assets`) and served from CloudFront (`https://...`), keeping image traffic off your tunnel and giving ChatGPT/Claude permanent public HTTPS links. Click **Mutate this ↻** for 3 close twist-swaps (keep 90% core, swap the 10% twist) + 3 bold transplants (keep the 10% twist, move to a fresh world).
4. **Hand Off to Your Agent**: Click **Build Prompt ↗** on any card to get:
   - The **public CloudFront key-art URL** + one-click **Copy URL** and **Open/Download PNG**.
   - A clean, editable game-building prompt with a toggle between **Single-File Browser Demo** (ideal for ChatGPT Canvas / Claude Artifacts) and **Full Coding Agent Project** (ideal for Claude Code / Cursor / Codex).
   - One-click **Copy Prompt**, **Open in ChatGPT ↗**, and **Open in Claude ↗** buttons (which also copy the prompt to your clipboard as a backup).

## Deploying on the Image Host Behind a Cloudflare Tunnel + S3/CloudFront

1. **Copy `.env.example` → `.env`** and fill in your keys + S3/CloudFront settings:
   ```bash
   cp .env.example .env
   ```
   ```env
   OPENAI_API_KEY=sk-...
   DEEPSEEK_API_KEY=sk-...
   S3_BUCKET=game-breeder-assets
   S3_PREFIX=game-dreamer/images
   CLOUDFRONT_URL=https://assets.yourdomain.com
   ```
   Ensure the host has AWS credentials (`~/.aws/credentials` or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`) with `s3:PutObject` on `arn:aws:s3:::game-breeder-assets/game-dreamer/*`. `s3_assets.py` uses `boto3` if installed and automatically falls back to the `aws` CLI — no extra Python packages required, and no object ACLs are sent (compatible with CloudFront Origin Access Control / Bucket Owner Enforced).

2. **One-time Steam dataset cache** (if `data/steam-cache.jsonl` isn't already copied over):
   ```bash
   python3 steam_data.py
   ```

3. **Run on the image host** (pointing at the already-running local FLUX worker on `127.0.0.1:8791`):
   ```bash
   python3 server.py \
     --host 127.0.0.1 --port 8792 \
     --images remote --image-host 127.0.0.1 --image-port 8791 \
     --s3-bucket game-breeder-assets \
     --s3-prefix game-dreamer/images \
     --cloudfront-url https://assets.yourdomain.com
   ```
   *(All `--s3-*` and `--cloudfront-url` flags can also just live in `.env`.)*

4. **Point your Cloudflare Tunnel ingress** at `http://127.0.0.1:8792` (with optional health check on `GET /health`). `server.py` honors `X-Forwarded-Proto` and `X-Forwarded-Host` automatically for same-origin write checks.

### Other Run Modes
- **Local FLUX worker (auto-spawned from `.venv`)**: `python3 server.py --images auto --port 8792`
- **Text-only (no GPU)**: `python3 server.py --images off --port 8792`
- **Local images without S3**: omit `S3_BUCKET` and optionally set `--public-url https://your-tunnel-domain.com` (images are served from `/data/images/*` with `Access-Control-Allow-Origin: *`).

## Files

```text
server.py              http.server app: sessions, rounds, S3/CloudFront or local image hosting, /health, /api/prompt
s3_assets.py           S3 PNG uploader (boto3 with automatic aws-cli fallback) -> CloudFront HTTPS URLs
ideas.py               "Just Outside the Box" 90/10 founding & Uzzi mutation prompts
novelty.py             Steam-embedding shell + peaked novelty/fun/feasibility gate
embeddings.py          OpenAI text-embedding-3-small cache over Steam dataset
steam_data.py          Steam dataset cache loader
llm.py                 OpenAI + DeepSeek chat helpers (.env loader)
image_worker.py        Optional local FLUX.2-klein worker
image_worker_flux3.py  Optional remote FLUX worker
static/                Plain HTML/CSS/vanilla JS UI with ChatGPT / Claude / Copy handoff modal
```
