"""LLM API helpers (OpenAI + DeepSeek) with .env loading from either repo root or parent dir."""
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


def request(url, *, body=None, headers=None):
    for attempt in range(6):
        try:
            result = requests.post(url, json=body, headers=headers, timeout=120)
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
