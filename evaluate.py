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

import torch
from accelerate import PartialState
from accelerate.utils import gather_object
from torch.utils.data import DataLoader

from mobilevlm.config import load_config
from mobilevlm.data import VLDataset, build_eval_items, make_eval_collate
from mobilevlm.metrics import anls, chartqa_relaxed, cider, gqa_match, pope_metrics, pope_yes, vqa_accuracy
from mobilevlm.model import build_model, load_trained

MAX_NEW_TOKENS = {"textvqa": 16, "docvqa": 32, "coco": 48, "pope": 4, "chartqa": 16, "gqa": 8, "okvqa": 10}


def pope_details(preds):
    """POPE metrics per category (adversarial / popular / random) and averaged over them."""
    out = {}
    for cat in sorted({p["refs"][1] for p in preds}):
        sub = [p for p in preds if p["refs"][1] == cat]
        out[cat] = pope_metrics([pope_yes(p["pred"]) for p in sub], [p["refs"][0] == "yes" for p in sub])
    out["average"] = {k: sum(out[c][k] for c in list(out)) / len(out) for k in next(iter(out.values()))}
    return out


def score(task, preds):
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
    for i, batch in enumerate(dl):
        meta = batch.pop("meta")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS[task], do_sample=False)
        texts = processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        preds += [dict(m, pred=t.strip()) for m, t in zip(meta, texts)]
        if i % 20 == 0:
            print(f"[{task}] batch {i}/{len(dl)}: {texts[0]!r}", flush=True)
    return preds


def main(cfg, ckpt, tasks, limit, batch_size, out_dir, items_by_task=None):
    state = PartialState()
    model, processor = build_model(cfg) if ckpt is None else load_trained(cfg, ckpt, merge=True)
    model.to(state.device).eval()
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    summary_path = os.path.join(out_dir, "eval", "summary.json")
    for task in tasks:
        items = (items_by_task or {}).get(task) or build_eval_items(task, cfg["data"].get("coco_root"), limit)
        preds = predict(model, processor, items[state.process_index::state.num_processes], task, batch_size,
                        state.device)
        preds = gather_object(preds)
        if state.is_main_process:
            s = score(task, preds)
            print(f"== {task}: {s:.2f} on {len(preds)} samples")
            extra = {"details": pope_details(preds)} if task == "pope" else {}
            if extra:
                print(json.dumps(extra["details"]["average"]))
            with open(os.path.join(out_dir, "eval", f"{task}.json"), "w") as f:
                json.dump({"score": s, "n": len(preds), "ckpt": ckpt, **extra, "predictions": preds}, f, indent=1)
            summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
            summary[task] = {"score": s, "n": len(preds), "ckpt": ckpt}
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
        state.wait_for_everyone()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ckpt", help="trained adapter dir, e.g. outputs/b_448/final")
    ap.add_argument("--zero_shot", action="store_true", help="evaluate the base checkpoint without an adapter")
    ap.add_argument("--tasks", nargs="+", default=["textvqa", "docvqa", "coco"], help="also: pope chartqa gqa okvqa")
    ap.add_argument("--limit", type=int, help="first N samples per task (quick checks)")
    ap.add_argument("--batch_size", type=int, default=4)  # 16 OOMs at 448 on 24GB
    ap.add_argument("--out", help="default: the config's output_dir (or <output_dir>_zeroshot)")
    args = ap.parse_args()
    if not args.ckpt and not args.zero_shot:
        ap.error("pass --ckpt or --zero_shot")
    cfg = load_config(args.config)
    out = args.out or (cfg["output_dir"] + ("_zeroshot" if args.zero_shot else ""))
    main(cfg, args.ckpt, args.tasks, args.limit, args.batch_size, out)
