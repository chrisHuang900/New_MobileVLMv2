"""Greedy-decode a model on TextVQA val / DocVQA val / COCO Karpathy test and score it.

    # trained model
    accelerate launch --num_processes 2 evaluate.py configs/d2_ldpv2_fullkd.yaml --ckpt outputs/d2_ldpv2_fullkd/final
    # zero-shot sanity check of the untouched pt checkpoint
    accelerate launch --num_processes 2 evaluate.py configs/b_448.yaml --zero_shot --limit 500

Writes <out>/eval/<task>.json (score + every prediction) and appends to <out>/eval/summary.json.
"""
import argparse
import json
import os
import time

import torch
from accelerate import PartialState
from accelerate.utils import gather_object
from torch.utils.data import DataLoader

from mobilevlm.config import load_config
from mobilevlm.data import VLDataset, build_eval_items, make_eval_collate
from mobilevlm.metrics import (anls, cer, chartqa_relaxed, cider, corpus_bleu, gqa_match, ocr_clip, pope_metrics, pope_yes,
                               rouge_l, vqa_accuracy)
from mobilevlm.model import build_model, load_trained

MAX_NEW_TOKENS = {"textvqa": 16, "docvqa": 32, "coco": 48, "pope": 4, "chartqa": 16, "gqa": 8, "okvqa": 10, "dococr": 72}


def pope_details(preds):
    """POPE metrics per category (adversarial / popular / random) and averaged over them."""
    out = {}
    for cat in sorted({p["refs"][1] for p in preds}):
        sub = [p for p in preds if p["refs"][1] == cat]
        out[cat] = pope_metrics([pope_yes(p["pred"]) for p in sub], [p["refs"][0] == "yes" for p in sub])
    out["average"] = {k: sum(out[c][k] for c in list(out)) / len(out) for k in next(iter(out.values()))}
    return out


def dococr_details(preds):
    clipped = [ocr_clip(p["pred"], p["refs"][0]) for p in preds]
    golds = [p["refs"][0] for p in preds]
    return {"rouge_l": 100 * sum(map(rouge_l, clipped, golds)) / len(preds),
            "bleu4": corpus_bleu(clipped, golds),
            "cer": 100 * sum(map(cer, clipped, golds)) / len(preds)}


def score(task, preds):
    if task == "dococr":
        return dococr_details(preds)["rouge_l"]
    if task == "pope":
        return pope_details(preds)["average"]["f1"]
    if task in ("textvqa", "okvqa"):
        return 100 * sum(vqa_accuracy(p["pred"], p["refs"]) for p in preds) / len(preds)
    if task == "docvqa":
        return 100 * sum(anls(p["pred"], p["refs"]) for p in preds) / len(preds)
    if task == "chartqa":
        return 100 * sum(chartqa_relaxed(p["pred"], p["refs"][0]) for p in preds) / len(preds)
    if task == "gqa":
        return 100 * sum(gqa_match(p["pred"], p["refs"][0]) for p in preds) / len(preds)
    return cider({p["uid"]: p["pred"] for p in preds}, {p["uid"]: p["refs"] for p in preds})


@torch.no_grad()
def predict(model, processor, items, task, batch_size, device, num_workers=4):
    dl = DataLoader(VLDataset(items), batch_size=batch_size, num_workers=num_workers,
                    collate_fn=make_eval_collate(processor))
    preds = []
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    gen_time, gen_tokens = 0.0, 0
    for i, batch in enumerate(dl):
        meta = batch.pop("meta")
        batch = {k: v.to(device) for k, v in batch.items()}
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS[task], do_sample=False)
        if cuda:
            torch.cuda.synchronize(device)
        gen_time += time.perf_counter() - t0
        new_tokens = out[:, batch["input_ids"].shape[1]:]
        gen_tokens += int((new_tokens != processor.tokenizer.pad_token_id).sum())  # eos counts, padding after it not
        texts = processor.batch_decode(new_tokens, skip_special_tokens=True)
        preds += [dict(m, pred=t.strip()) for m, t in zip(meta, texts)]
        if i % 20 == 0:
            print(f"[{task}] batch {i}/{len(dl)}: {texts[0]!r}", flush=True)
    # Per GPU (each rank generates its own shard at batch_size): comparable between models, not a deployment benchmark.
    stats = {"samples": len(preds), "gen_time_s": gen_time, "gen_tokens": gen_tokens,
             "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.0}
    return preds, stats


def efficiency(stats, wall_s, batch_size):
    """Averages the per-rank stats from predict()."""
    n = sum(s["samples"] for s in stats)
    toks = sum(s["gen_tokens"] for s in stats)
    return {"wall_time_s": wall_s, "batch_size_per_gpu": batch_size,
            "peak_vram_gb": max(s["peak_vram_gb"] for s in stats),
            "latency_ms_per_sample": 1000 * sum(s["gen_time_s"] for s in stats) / n,
            "tokens_per_s_per_gpu": sum(s["gen_tokens"] / s["gen_time_s"] for s in stats) / len(stats),
            "avg_output_tokens": toks / n}


def even_subset(items, n):
    """n items spread evenly over the list (POPE etc. are ordered by category, so the first n would be one category)."""
    return items if not n or n >= len(items) else [items[i * len(items) // n] for i in range(n)]


def main(cfg, ckpt, tasks, limit, batch_size, out_dir, items_by_task=None, subset=None):
    state = PartialState()
    model, processor = build_model(cfg) if ckpt is None else load_trained(cfg, ckpt, merge=True)
    model.to(state.device).eval()
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    summary_path = os.path.join(out_dir, "eval", "summary.json")
    for task in tasks:
        items = (items_by_task or {}).get(task) or build_eval_items(task, cfg["data"].get("coco_root"), limit)
        items = even_subset(items, subset)
        t0 = time.perf_counter()
        preds, stats = predict(model, processor, items[state.process_index::state.num_processes], task, batch_size,
                               state.device)
        preds, stats = gather_object(preds), gather_object([stats])
        if state.is_main_process:
            s = score(task, preds)
            eff = efficiency(stats, time.perf_counter() - t0, batch_size)
            print(f"== {task}: {s:.2f} on {len(preds)} samples")
            details = {"pope": pope_details, "dococr": dococr_details}.get(task)
            extra = {"details": details(preds)} if details else {}
            if extra:
                print(json.dumps(extra["details"].get("average", extra["details"])))
            print("   efficiency:", json.dumps({k: round(v, 2) for k, v in eff.items()}))
            with open(os.path.join(out_dir, "eval", f"{task}.json"), "w") as f:
                json.dump({"score": s, "n": len(preds), "ckpt": ckpt, **extra, "efficiency": eff,
                           "predictions": preds}, f, indent=1)
            summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
            summary[task] = {"score": s, "n": len(preds), "ckpt": ckpt, "efficiency": eff}
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
        state.wait_for_everyone()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ckpt", help="trained adapter dir, e.g. outputs/b_448/final")
    ap.add_argument("--zero_shot", action="store_true", help="evaluate the base checkpoint without an adapter")
    ap.add_argument("--tasks", nargs="+", default=["textvqa", "docvqa", "coco"], help="also: pope chartqa gqa okvqa dococr")
    ap.add_argument("--limit", type=int, help="first N samples per task (quick checks)")
    ap.add_argument("--subset", type=int, help="N samples spread evenly over each task (faster, same items for every model)")
    ap.add_argument("--batch_size", type=int, default=4)  # 16 OOMs at 448 on 24GB
    ap.add_argument("--out", help="default: the config's output_dir (or <output_dir>_zeroshot)")
    args = ap.parse_args()
    if not args.ckpt and not args.zero_shot:
        ap.error("pass --ckpt or --zero_shot")
    cfg = load_config(args.config)
    out = args.out or (cfg["output_dir"] + ("_zeroshot" if args.zero_shot else ""))
    main(cfg, args.ckpt, args.tasks, args.limit, args.batch_size, out, subset=args.subset)
