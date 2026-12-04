#!/usr/bin/env python
"""Resident FLUX.3 [klein] (distilled) image server for a single-GPU host, meant to run on a
*different machine* from game-dreamer's server.py. GET /health as usual; POST /generate takes
{prompt, seed, steps, width, height} (no out_path - there's no shared filesystem) and returns the
PNG bytes directly in the response body, which the caller writes to disk itself.

FLUX.3 ships only as a "Modular Diffusers" pipeline (Flux3DistilledAutoBlocks), not a classic
DiffusionPipeline subclass, so components are loaded and quantized individually, then wired
together with update_components() - see black-forest-labs/flux-3-image-klein's demo Space
(app.py) for the reference loading code this follows.

One GPU has to hold everything (text encoder + transformer + VAE), unlike flux2-klein-hosted's
two-GPU split, so both the ~8.9GB Qwen3-VL text encoder and the ~11GB distilled transformer are
FP8-quantized on load. The transformer uses *dynamic* FP8 (weight+activation, real FP8 matmul on
this Blackwell card's native tensor cores via torch._scaled_mm) since it runs every sampling step;
the text encoder stays weight-only (same approach as image_worker.py) since it only runs once per
image and dynamic quant isn't worth the accuracy risk there.

Looked at BFL's pre-quantized NVFP4 transformer variant (would be the biggest win on this
hardware - Blackwell has native 4-bit tensor cores) but it's blocked for now: BFL ships it as a
custom-packed format (manifest.json/hf_quant_config.json, not something diffusers knows how to
load) and torchao's own prototype NVFP4 tensor support needs compiled CUDA extensions that are
currently broken in this venv (built for cpython-310, installed under Python 3.14 - ABI
mismatch). Revisit by rebuilding the venv on a Python version torchao ships matching wheels for.
"""
import argparse
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import torch
from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel, TorchAoConfig
from diffusers.modular_pipelines import Flux3DistilledAutoBlocks
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers import TorchAoConfig as TFTorchAoConfig
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Float8WeightOnlyConfig

MODEL_ID = 'black-forest-labs/flux-3-image-klein'
DEVICE = 'cuda:0'

ready = threading.Event()
gpu_lock = threading.Lock()
pipe = None


def build_pipeline():
    # Dynamic (weight+activation) FP8 for the transformer: this GPU is Blackwell (RTX 5060 Ti,
    # sm120) with native FP8 tensor cores, and dynamic quant runs the matmul itself in FP8 via
    # torch._scaled_mm instead of upcasting weights back to bf16 first - a real compute win, not
    # just a memory one. The transformer is the part that runs every one of the 16 sampling steps,
    # so it's the one worth the extra activation-quant overhead. The text encoder only runs once
    # per image, so it stays weight-only (cheaper to quantize, no accuracy risk from activation
    # quant on a model we haven't calibrated).
    quant = TorchAoConfig(Float8DynamicActivationFloat8WeightConfig())
    text_quant = TFTorchAoConfig(Float8WeightOnlyConfig())
    transformer = Flux3Transformer2DModel.from_pretrained(
        MODEL_ID, subfolder='transformer', torch_dtype=torch.bfloat16, quantization_config=quant)
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, subfolder='text_encoder', dtype=torch.bfloat16, quantization_config=text_quant)
    processor = AutoProcessor.from_pretrained(MODEL_ID, subfolder='text_encoder')
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_ID, subfolder='vae', torch_dtype=torch.float32)

    # Skip BFL's prompt-upsampling block (it calls out to a separate small LLM to expand short
    # prompts) - our prompts already come fully written from DeepSeek, and there's no toggle for
    # it at call time, only by removing it from the block tree before building the pipeline.
    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop('prompt_upsampler', None)
    p = blocks.init_pipeline()
    p.update_components(text_encoder=text_encoder, tokenizer=processor, vae=vae, transformer=transformer)
    p.to(DEVICE)
    return p


def load_model():
    global pipe
    print(f'Loading {MODEL_ID} (distilled, FP8) on {DEVICE}...', flush=True)
    pipe = build_pipeline()
    ready.set()
    print('Model loaded, ready to generate.', flush=True)


def generate(prompt, seed, steps, width, height):
    with gpu_lock:
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        image = pipe(prompt=prompt, height=height, width=width, num_inference_steps=steps,
                      generator=generator, output='images')[0]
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
            png = generate(body['prompt'], body.get('seed', 0), body.get('steps', 16),
                            body.get('width', 512), body.get('height', 512))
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
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8791)
    args = parser.parse_args()
    threading.Thread(target=load_model, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'FLUX.3 image worker listening on {args.host}:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
