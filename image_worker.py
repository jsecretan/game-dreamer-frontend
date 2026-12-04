#!/usr/bin/env python
"""Resident FLUX.2-klein image server. Runs under game-dreamer/.venv (the only place in this repo
with torch/diffusers/torchao installed). Loads the model once at startup and serves /generate over
loopback HTTP so server.py (plain system python3) can request images without the heavy ML deps.

Same two-GPU split as flux2-klein-hosted/generate.py: transformer+vae on cuda:0, text_encoder on
cuda:1, quantized to FP8 on load so both fit on 16GB cards.
"""
import argparse
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import torch
from diffusers import Flux2KleinPipeline, PipelineQuantizationConfig, TorchAoConfig
from transformers import TorchAoConfig as TFTorchAoConfig
from torchao.quantization import Float8WeightOnlyConfig

TRANSFORMER_DEVICE = 'cuda:0'
TEXT_ENCODER_DEVICE = 'cuda:1'

ready = threading.Event()
gpu_lock = threading.Lock()
pipe = None


def build_pipeline(model_id):
    quant_config = PipelineQuantizationConfig(
        quant_mapping={
            'transformer': TorchAoConfig(Float8WeightOnlyConfig()),
            'text_encoder': TFTorchAoConfig(Float8WeightOnlyConfig()),
        },
    )
    p = Flux2KleinPipeline.from_pretrained(model_id, dtype=torch.bfloat16, quantization_config=quant_config)
    p.vae.to(TRANSFORMER_DEVICE)
    p.transformer.to(TRANSFORMER_DEVICE)
    p.text_encoder.to(TEXT_ENCODER_DEVICE)
    # See flux2-klein-hosted/generate.py: component order in model_index.json would otherwise
    # make the pipeline pick the text encoder's device as the "execution device".
    type(p)._execution_device = property(lambda self: torch.device(TRANSFORMER_DEVICE))
    return p


def load_model(model_id):
    global pipe
    print(f'Loading {model_id} (first call will be slow; resident afterwards)...', flush=True)
    pipe = build_pipeline(model_id)
    ready.set()
    print('Model loaded, ready to generate.', flush=True)


def generate(prompt, seed, steps, width, height):
    with gpu_lock:
        with torch.no_grad():
            prompt_embeds, _ = pipe.encode_prompt(prompt=prompt, device=TEXT_ENCODER_DEVICE)
        prompt_embeds = prompt_embeds.to(TRANSFORMER_DEVICE)
        generator = torch.Generator(device=TRANSFORMER_DEVICE).manual_seed(seed)
        image = pipe(prompt_embeds=prompt_embeds, height=height, width=width, guidance_scale=1.0,
                      num_inference_steps=steps, generator=generator).images[0]
    buf = BytesIO()
    image.save(buf, format='PNG')
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            self._json(200, dict(ready=ready.is_set()))
        else:
            self._json(404, dict(error='not found'))

    def do_POST(self):
        if self.path != '/generate':
            return self._json(404, dict(error='not found'))
        length = int(self.headers.get('Content-Length', 0))
        try:
            body = json.loads(self.rfile.read(length))
            if not ready.wait(timeout=1800):
                return self._json(503, dict(error='model still loading'))
            png = generate(body['prompt'], body.get('seed', 0), body.get('steps', 4),
                            body.get('width', 1024), body.get('height', 1024))
            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            self.send_header('Content-Length', str(len(png)))
            self.end_headers()
            self.wfile.write(png)
        except Exception as exc:
            traceback.print_exc()
            self._json(500, dict(error=str(exc)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--model', default='black-forest-labs/FLUX.2-klein-4B',
                         help='4B (default) leaves far more GPU headroom than 9B for the same pipeline class.')
    args = parser.parse_args()
    threading.Thread(target=load_model, args=(args.model,), daemon=True).start()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Image worker listening on 127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
