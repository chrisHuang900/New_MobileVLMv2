"""Paired bootstrap test between experiments, from the per-sample predictions evaluate.py saved.

    python significance.py                       # default comparisons below
    python significance.py c_ldpv2:d2_ldpv2_fullkd a_224:c_ldpv2

For each pair "x:y" and task: diff = score(y) - score(x) on the shared samples, a 95% bootstrap CI
(resampling the same samples for both models) and a two-sided p-value. TextVQA uses per-question VQA
accuracy, DocVQA per-question ANLS, COCO per-image CIDEr (its mean is the corpus CIDEr), POPE per-question
accuracy.
"""
import argparse
import json
import os

import numpy as np

from mobilevlm.metrics import anls, chartqa_relaxed, cider, gqa_match, ocr_clip, pope_yes, rouge_l, vqa_accuracy

DEFAULT_PAIRS = [
    "a_224:c_ldpv2",                    # LDP-v2 vs low resolution, same 256 tokens
    "c_ldpv2:d2_ldpv2_fullkd",          # KD, warm start
    "f_ldpv2_unshuffle:g_unshuffle_fullkd",  # KD, pixel unshuffle
    "c_ldpv2_randinit:d2_randinit_fullkd",   # KD, random init
    "a_224:a_224_fullkd",               # KD, 224 student
    "a_224_fullkd:d2_ldpv2_fullkd",     # LDP-v2 vs low resolution, both distilled
    "c_ldpv2_randinit:c_ldpv2",         # warm start
    "c_ldpv2:f_ldpv2_unshuffle",        # pixel unshuffle vs avgpool
    "c_ldpv2:c_ldpv2_576",              # 256 -> 576 tokens
    "c_ldpv2:e2_c_then_ce",             # one more epoch of training
    "b_448:b_448_selfkd",               # KD without compression (self-distillation)
    "c_ldpv2:c_ldpv2_vislora",          # SigLIP LoRA, LDP-v2
    "a_224:a_224_vislora",              # SigLIP LoRA, 224
    "a_224_vislora:c_ldpv2_vislora",    # LDP-v2 vs 224, both with SigLIP LoRA
    "c_ldpv2_vislora:d2_vislora_fullkd",  # KD with SigLIP LoRA
    "c_ldpv2_randinit:h2_randinit_twostage",  # two-stage vs one-stage, random init (paper setting)
    "c_ldpv2:i2_warm_twostage",  # two-stage vs one-stage, warm start
    "a_224:h2_randinit_twostage",
    "c_ldpv2:d3_ldpv2_mixkd",           # strong (mix) teacher KD, LDP-v2
    "d2_ldpv2_fullkd:d3_ldpv2_mixkd",   # mix teacher vs B teacher
    "a_224:a_224_mixkd",                # strong teacher KD, 224
    "a_224_mixkd:d3_ldpv2_mixkd",       # LDP-v2 vs 224, both with the mix teacher
    "c10_ldpv2:d2_10_fullkd",           # 10% data: B-teacher KD
    "c10_ldpv2:d3_10_mixkd",            # 10% data: mix-teacher KD
    "c10_ldpv2:c_ldpv2",                # 10% -> 100% data, no KD
    "pt448_zeroshot:c_ldpv2",           # held-out: what fine-tuning without KD costs (forgetting)
    "pt448_zeroshot:d3_ldpv2_mixkd",
    "pt224_zeroshot:a_224",
    "pt224_zeroshot:a_224_mixkd",
]


def per_sample(root, name, task, keep=None):
    path = os.path.join(root, name, "eval", f"{task}.json")
    if not os.path.exists(path):
        return None
    preds = json.load(open(path))["predictions"]
    if keep is not None:
        preds = [p for p in preds if p["uid"] in keep]
    if task in ("textvqa", "okvqa"):
        return {p["uid"]: vqa_accuracy(p["pred"], p["refs"]) * 100 for p in preds}
    if task == "docvqa":
        return {p["uid"]: anls(p["pred"], p["refs"]) * 100 for p in preds}
    if task == "dococr":
        return {p["uid"]: rouge_l(ocr_clip(p["pred"], p["refs"][0]), p["refs"][0]) * 100 for p in preds}
    if task == "chartqa":
        return {p["uid"]: chartqa_relaxed(p["pred"], p["refs"][0]) * 100 for p in preds}
    if task == "gqa":
        return {p["uid"]: gqa_match(p["pred"], p["refs"][0]) * 100 for p in preds}
    if task == "pope":  # per-question accuracy (F1 is not a per-sample quantity)
        return {p["uid"]: 100.0 * (pope_yes(p["pred"]) == (p["refs"][0] == "yes")) for p in preds}
    return cider({p["uid"]: p["pred"] for p in preds}, {p["uid"]: p["refs"] for p in preds}, per_image=True)


def paired_bootstrap(a, b, n_boot, rng):
    d = b - a
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided p: how often the resampled difference lands on the other side of zero.
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return d.mean(), lo, hi, p


def main(pairs, tasks, root, n_boot, seed):
    rng = np.random.default_rng(seed)
    cache, rows = {}, []
    for pair in pairs:
        x, y = pair.split(":")
        for task in tasks:
            for name in (x, y):
                if (name, task) not in cache:
                    cache[name, task] = per_sample(root, name, task)
            sx, sy = cache[x, task], cache[y, task]
            if sx is None or sy is None:
                print(f"skip {y} - {x} [{task}]: eval file missing")
                continue
            uids = sorted(set(sx) & set(sy))
            if task == "coco" and len(uids) < max(len(sx), len(sy)):
                # CIDEr's IDF comes from the scored image set: rescore both models on the shared images only
                sx, sy = (per_sample(root, n, task, set(uids)) for n in (x, y))
            diff, lo, hi, p = paired_bootstrap(np.array([sx[u] for u in uids]), np.array([sy[u] for u in uids]),
                                               n_boot, rng)
            rows.append(dict(pair=f"{y} - {x}", task=task, n=len(uids), diff=diff, ci_low=lo, ci_high=hi, p=p))
            sig = "*" if p < 0.05 else " "
            print(f"{y:>22} - {x:<22} {task:8} n={len(uids):5d}  diff={diff:+6.2f}  "
                  f"95%CI=[{lo:+6.2f}, {hi:+6.2f}]  p={p:.3f} {sig}", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="*", default=DEFAULT_PAIRS, help="baseline:experiment names under --root")
    ap.add_argument("--tasks", nargs="+", default=["textvqa", "docvqa", "coco"])
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/significance.json")
    args = ap.parse_args()
    rows = main(args.pairs, args.tasks, args.root, args.n_boot, args.seed)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
