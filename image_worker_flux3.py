#!/usr/bin/env python
"""Resident FLUX.3 [klein] (distilled) image server for a single-GPU host, meant to run on a
*different machine* from game-dreamer's server.py. GET /health as usual; POST /generate takes
{prompt, seed, steps, width, height} (no out_path - there's no shared filesystem) and returns the
PNG bytes directly in the response body, which the caller writes to disk itself.

FLUX.3 ships only as a "Modular Diffusers" pipeline (Flux3DistilledAutoBlocks), not a classic
DiffusionPipeline subclass, so components are loaded and quantized individually, then wired
together with update_components() - see black-forest-labs/flux-3-image-klein's demo Space
(app.py) for the reference loading code this follows.

Memory (RTX 5060 Ti 16GB, 1024x1024, 16 steps; measured 2026-12-18, bench/bench_flux.py):
  text encoder on GPU (FP8): 10.1 GiB resident, 13.8 GiB peak, 17.4 s/image
  text encoder on CPU (bf16, default): 5.5 GiB resident, 9.3 GiB peak, 19.5 s/image (2.3 s of it encoding)
Running the text encoder on the CPU leaves room on the card for the idea LLM. BFL's pre-quantized fp8r
and nvfp4 transformers (diffusers BFLQuantizationConfig) gave the same images but were no smaller
here, and nvfp4 was slower (25 s) without flashinfer's FP4 kernels. Pass --te-device cuda for the old
all-on-GPU layout.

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

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # give freed memory back between images

import torch
from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel, TorchAoConfig
from diffusers.modular_pipelines import Flux3DistilledAutoBlocks
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers import TorchAoConfig as TFTorchAoConfig
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Float8WeightOnlyConfig

MODEL_ID = 'black-forest-labs/flux-3-image-klein'
DEVICE = 'cuda:0'

ready = threading.Event()
gpu_lock = threading.Lock()
te_lock = threading.Lock()  # one CPU text-encoder pass at a time
pipe = None
text_encoder = None  # set when the text encoder runs on the CPU
processor = None
TE_DEVICE = 'cpu'


def build_pipeline():
    global text_encoder, processor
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
    if TE_DEVICE == 'cpu':
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, subfolder='text_encoder', dtype=torch.bfloat16).eval()
    else:
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, subfolder='text_encoder', dtype=torch.bfloat16, quantization_config=text_quant)
    processor = AutoProcessor.from_pretrained(MODEL_ID, subfolder='text_encoder')
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_ID, subfolder='vae', torch_dtype=torch.float32)

    # Skip BFL's prompt-upsampling block (it calls out to a separate small LLM to expand short
    # prompts) - our prompts already come fully written from DeepSeek, and there's no toggle for
    # it at call time, only by removing it from the block tree before building the pipeline.
    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop('prompt_upsampler', None)
    if TE_DEVICE == 'cpu':
        blocks.sub_blocks.pop('text_encoder')  # generate() encodes on the CPU and passes prompt_embeds
        p = blocks.init_pipeline()
        p.update_components(tokenizer=processor, vae=vae, transformer=transformer)
    else:
        p = blocks.init_pipeline()
        p.update_components(text_encoder=text_encoder, tokenizer=processor, vae=vae, transformer=transformer)
    p.to(DEVICE)
    return p


def load_model():
    global pipe
    print(f'Loading {MODEL_ID} (distilled, FP8) on {DEVICE}, text encoder on {TE_DEVICE}...', flush=True)
    pipe = build_pipeline()
    ready.set()
    print('Model loaded, ready to generate.', flush=True)


def generate(prompt, seed, steps, width, height):
    # Two stages on different hardware, each behind its own lock: the CPU text encoder (~2.3 s)
    # and the GPU denoise + VAE decode (~4 s at 512px). With two requests in flight, the next
    # prompt is encoded while the current image is on the GPU, so back-to-back images cost ~4 s
    # each instead of ~6.4 s, with no extra VRAM and no two images sharing the GPU.
    if TE_DEVICE == 'cpu':
        with te_lock, torch.no_grad():
            embeds = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(text_encoder, processor, prompt, device='cpu')
        text = dict(prompt_embeds=embeds)
    else:
        text = dict(prompt=prompt)
    with gpu_lock:
        if 'prompt_embeds' in text:
            text['prompt_embeds'] = text['prompt_embeds'].to(DEVICE, torch.bfloat16)
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        image = pipe(height=height, width=width, num_inference_steps=steps,
                      generator=generator, output='images', **text)[0]
        del text
        torch.cuda.empty_cache()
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
    parser.add_argument('--te-device', choices=['cpu', 'cuda'], default='cpu',
                        help='where the Qwen3-VL text encoder runs (cpu frees ~4.5 GiB of GPU memory)')
    args = parser.parse_args()
    global TE_DEVICE
    TE_DEVICE = args.te_device
    threading.Thread(target=load_model, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'FLUX.3 image worker listening on {args.host}:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
