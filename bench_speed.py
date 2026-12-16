"""Inference cost per configuration: TTFT (vision + prefill), KV-cache size, decode speed.

LoRA does not change speed once merged, so only resolution and projector matter; the base
checkpoint with the configured projector is benchmarked.

    python bench_speed.py configs/a_224.yaml configs/b_448.yaml configs/c_ldpv2.yaml
"""
import argparse
import json
import statistics
import time

import torch
from PIL import Image

from mobilevlm.config import load_config
from mobilevlm.model import build_model


def cache_bytes(cache):
    total = 0
    for layer in cache.layers:
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if isinstance(t, torch.Tensor):
                total += t.numel() * t.element_size()
    return total


def timed(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return statistics.median(times), out


@torch.no_grad()
def bench(cfg, dtype, warmup, runs, decode_tokens, batch_size=1, model=None, processor=None):
    """batch_size identical requests at once: shows KV-cache / attention memory that batch 1 hides behind weights."""
    if model is None:
        model, processor = build_model(cfg, dtype=dtype)
        model.to("cuda").eval()
    image = Image.new("RGB", (640, 480), (128, 128, 128))
    inputs = processor(text=["<image>answer en what is written on the sign?"] * batch_size,
                       images=[image] * batch_size, return_tensors="pt").to("cuda", dtype)
    inputs["input_ids"] = inputs["input_ids"].long()
    inputs.pop("labels", None)  # inference only: no loss
    seq_len = inputs["input_ids"].shape[1]
    row = {"config": cfg["output_dir"], "batch_size": batch_size, "visual_tokens": processor.image_seq_length,
           "prefill_len": seq_len}
    try:
        torch.cuda.empty_cache()
        # logits_to_keep=1 like generate(): full-sequence logits ([B, T, 257k]) would dominate memory and OOM.
        ttft, out = timed(lambda: model(**inputs, use_cache=True, logits_to_keep=1), warmup, runs)
        kv = cache_bytes(out.cache)
        del out
        gen = lambda: model.generate(**inputs, max_new_tokens=decode_tokens, min_new_tokens=decode_tokens,
                                     do_sample=False)
        total, _ = timed(gen, 1, max(3, runs // 4))
        torch.cuda.reset_peak_memory_stats()
        gen()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {**row, "oom": True}
    decode_s = max(total - ttft, 1e-9)
    return {
        **row, "ttft_ms": 1000 * ttft, "kv_cache_MB": kv / 2**20,
        "decode_tok_per_s": (decode_tokens - 1) / decode_s,  # per request
        "throughput_tok_per_s": batch_size * decode_tokens / total,  # all requests, prefill included
        "peak_mem_GB": torch.cuda.max_memory_allocated() / 2**30,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--decode_tokens", type=int, default=32)
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1])
    ap.add_argument("--out", default="outputs/bench_speed.json")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    rows = []
    for path in args.configs:
        cfg = load_config(path)
        model, processor = build_model(cfg, dtype=dtype)
        model.to("cuda").eval()
        for bs in args.batch_sizes:
            rows.append(bench(cfg, dtype, args.warmup, args.runs, args.decode_tokens, bs, model, processor))
            print(json.dumps(rows[-1]), flush=True)
        del model
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
