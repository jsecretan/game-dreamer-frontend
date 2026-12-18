"""Benchmark FLUX.3 klein configurations on one GPU: transformer quantization x text-encoder placement.

    python bench_flux.py --transformer {torchao-fp8,fp8r,nvfp4} --te {gpu-fp8,cpu} --out DIR

torchao-fp8 + gpu-fp8 reproduces image_worker_flux3.py as deployed. fp8r / nvfp4 load BFL's
pre-quantized transformers through diffusers' BFLQuantizationConfig. --te cpu keeps the Qwen3-VL text
encoder in RAM (bf16) and hands the pipeline ready-made prompt_embeds.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel, TorchAoConfig
from diffusers.modular_pipelines import Flux3DistilledAutoBlocks
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers import TorchAoConfig as TFTorchAoConfig
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Float8WeightOnlyConfig

MODEL_ID = 'black-forest-labs/flux-3-image-klein'
DEV = 'cuda:0'
PROMPTS = [
    '3D low-poly style. A lighthouse keeper rowing a tiny boat through a sea of clouds at dusk, lantern glowing, '
    'warm orange light against deep blue sky, game key art.',
    '2D pixel art style. A crowded night market of robot vendors selling glowing noodles, neon signs, rain puddles '
    'reflecting pink and teal light, side view, game key art.',
    'Top-down style. A cat burglar sneaking across a museum floor of checkered marble between laser beams, '
    'guards with flashlights, clean readable shapes, game key art.',
]


def gib(x):
    return round(x / 2**30, 2)


def load_transformer(kind):
    if kind == 'torchao-fp8':
        return Flux3Transformer2DModel.from_pretrained(
            MODEL_ID, subfolder='transformer', torch_dtype=torch.bfloat16,
            quantization_config=TorchAoConfig(Float8DynamicActivationFloat8WeightConfig()))
    from diffusers import BFLQuantizationConfig
    path = hf_hub_download(MODEL_ID, f'variants/{kind}/model.safetensors')
    return Flux3Transformer2DModel.from_single_file(
        path, config=MODEL_ID, subfolder='transformer', torch_dtype=torch.bfloat16,
        quantization_config=BFLQuantizationConfig(compute_dtype=torch.bfloat16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--transformer', required=True, choices=['torchao-fp8', 'fp8r', 'nvfp4'])
    ap.add_argument('--te', required=True, choices=['gpu-fp8', 'cpu'])
    ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    transformer = load_transformer(a.transformer)
    if a.te == 'gpu-fp8':
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, subfolder='text_encoder', dtype=torch.bfloat16,
            quantization_config=TFTorchAoConfig(Float8WeightOnlyConfig()))
    else:
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, subfolder='text_encoder', dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(MODEL_ID, subfolder='text_encoder')
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_ID, subfolder='vae', torch_dtype=torch.float32)

    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop('prompt_upsampler', None)
    if a.te == 'cpu':
        blocks.sub_blocks.pop('text_encoder')
    pipe = blocks.init_pipeline()
    if a.te == 'cpu':
        pipe.update_components(tokenizer=processor, vae=vae, transformer=transformer)
        pipe.to(DEV)
        text_encoder.eval()
    else:
        pipe.update_components(text_encoder=text_encoder, tokenizer=processor, vae=vae, transformer=transformer)
        pipe.to(DEV)
    torch.cuda.synchronize()
    load_s = time.time() - t0
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    def run(prompt, seed):
        te_s = 0.0
        kw = {}
        if a.te == 'cpu':
            t = time.time()
            with torch.no_grad():
                emb = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(text_encoder, processor, prompt, device='cpu')
            te_s = time.time() - t
            kw['prompt_embeds'] = emb.to(DEV, torch.bfloat16)
        else:
            kw['prompt'] = prompt
        torch.cuda.synchronize()
        t = time.time()
        img = pipe(height=a.size, width=a.size, num_inference_steps=16,
                   generator=torch.Generator(device=DEV).manual_seed(seed), output='images', **kw)[0]
        torch.cuda.synchronize()
        return img, te_s, time.time() - t

    run(PROMPTS[0], 0)  # warm-up (kernel selection, allocator)
    rows = []
    for i, p in enumerate(PROMPTS):
        img, te_s, gen_s = run(p, 1000 + i)
        img.save(out / f'{i}.png')
        rows.append(dict(te_s=round(te_s, 2), gen_s=round(gen_s, 2)))
    res = dict(transformer=a.transformer, te=a.te, size=a.size, load_s=round(load_s, 1),
               resident_gib=gib(resident), peak_gib=gib(torch.cuda.max_memory_allocated()),
               reserved_peak_gib=gib(torch.cuda.max_memory_reserved()), per_image=rows,
               mean_total_s=round(sum(r['te_s'] + r['gen_s'] for r in rows) / len(rows), 2))
    print('RESULT ' + json.dumps(res), flush=True)
    (out / 'result.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
