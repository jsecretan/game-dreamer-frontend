"""LLM helpers with .env loading from either repo root or parent dir.

Idea generation and judging go through `generate_text` / `generate_json`, which use the local
llama-server (Inkling 2 Mini, OpenAI-compatible, LOCAL_LLM_URL) unless IDEA_LLM=openai. The hosted
OpenAI / DeepSeek helpers below are kept as optional fallbacks."""
import json
import os
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parent


def environment():
    for path in (ROOT / '.env', ROOT.parent / '.env'):
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip() and not line.lstrip().startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip().strip('"\''))


def request(url, *, body=None, headers=None, timeout=120):
    for attempt in range(6):
        try:
            result = requests.post(url, json=body, headers=headers, timeout=timeout)
            if result.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2 ** attempt * 2))
                continue
            if not result.ok:
                raise RuntimeError(f'{url} returned HTTP {result.status_code}: {result.text[:300]}')
            return result.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 5:
                raise RuntimeError(f'{url} connection failed after retries') from None
            time.sleep(2 ** attempt)
    raise RuntimeError(f'{url} retry budget exhausted')


def chat(messages, model='deepseek-flash', max_tokens=1200):
    environment()
    body = dict(model=model, messages=messages, max_tokens=max_tokens,
                thinking={'type': 'disabled'}, response_format={'type': 'json_object'})
    result = request('https://api.deepseek.com/chat/completions', body=body,
                      headers={'Authorization': 'Bearer ' + os.environ['DEEPSEEK_API_KEY']})
    return json.loads(result['choices'][0]['message']['content'])


def chat_text(messages, model='deepseek-flash', max_tokens=6000):
    """Plain-text completion (no JSON mode)."""
    environment()
    body = dict(model=model, messages=messages, max_tokens=max_tokens, thinking={'type': 'disabled'})
    result = request('https://api.deepseek.com/chat/completions', body=body,
                      headers={'Authorization': 'Bearer ' + os.environ['DEEPSEEK_API_KEY']})
    return result['choices'][0]['message']['content']


def chat_text_openai(messages, model='gpt-6-luna', max_tokens=6000, reasoning_effort='low'):
    """Plain-text completion via OpenAI's Chat Completions API."""
    environment()
    body = dict(model=model, messages=messages, max_completion_tokens=max_tokens,
                reasoning_effort=reasoning_effort)
    result = request('https://api.openai.com/v1/chat/completions', body=body,
                      headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']})
    return result['choices'][0]['message']['content']


# ---- local llama-server (Inkling 2 Mini) ----

def local_url():
    environment()
    return os.environ.get('LOCAL_LLM_URL', 'http://127.0.0.1:8796/v1').rstrip('/')


def chat_text_local(messages, max_tokens=6000, thinking_budget=None):
    """Plain-text completion from the local llama-server. Inkling always reasons before answering
    (its chat template ignores enable_thinking, and reasoning_effort barely changes the length:
    500-800 tokens at both 0 and 0.3), so the reasoning is capped per request with llama.cpp's
    thinking_budget_tokens instead (default LOCAL_THINKING_BUDGET). At ~5 tok/s per slot with six
    slots busy, that cap is most of a round's speed. max_tokens covers reasoning + answer. The
    reasoning arrives separately in reasoning_content and is dropped."""
    environment()
    budget = int(thinking_budget if thinking_budget is not None
                 else os.environ.get('LOCAL_THINKING_BUDGET', '300'))
    body = dict(messages=messages, max_tokens=max_tokens,
                temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
                thinking_budget_tokens=budget)
    result = request(local_url() + '/chat/completions', body=body, timeout=900)
    choice = result['choices'][0]
    content = (choice['message'].get('content') or '').strip()
    if not content:
        raise RuntimeError(f'local LLM returned no answer (finish_reason={choice.get("finish_reason")})')
    return content


def extract_json(text):
    """The last complete JSON object in `text` (tolerates Markdown fences and stray prose)."""
    decoder = json.JSONDecoder()
    found = None
    for i, ch in enumerate(text):
        if ch == '{':
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                found = obj
    if found is None:
        raise ValueError('No JSON object in the model response.')
    return found


def generate_text(messages, max_tokens=6000):
    environment()
    if os.environ.get('IDEA_LLM', 'local') == 'openai':
        return chat_text_openai(messages, max_tokens=max_tokens)
    return chat_text_local(messages, max_tokens=max_tokens)


def generate_json(messages, max_tokens=1200):
    """JSON-object completion. Local: no grammar-constrained decoding (it would also constrain the
    reasoning), just a 'reply with JSON' instruction already in the prompt plus robust extraction,
    with a smaller thinking budget since judging is a quick call."""
    environment()
    if os.environ.get('IDEA_LLM', 'local') == 'openai':
        return chat(messages, max_tokens=max_tokens)
    budget = int(os.environ.get('LOCAL_JUDGE_THINKING_BUDGET', '150'))
    return extract_json(chat_text_local(messages, max_tokens=max_tokens + budget + 200, thinking_budget=budget))
