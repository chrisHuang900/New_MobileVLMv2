"""Scores of several models on the SAME items, recomputed from saved predictions (CPU only).

Lets a subset-evaluated model (evaluate.py --subset) be compared with older full-set runs: every task is scored on
the items all listed models have.

    python score_table.py a_224 a_224_mixkd m_ldpv2_mlp m_ldpv2_mlp_mixkd --tasks textvqa docvqa coco pope dococr
"""
import argparse
import json
import os

from evaluate import dococr_details, score


def load(root, name, task):
    path = os.path.join(root, name, "eval", f"{task}.json")
    return json.load(open(path)) if os.path.exists(path) else None


def main(names, tasks, root):
    runs = {(n, t): load(root, n, t) for n in names for t in tasks}
    print("model".ljust(22), *[t.rjust(9) for t in tasks])
    common = {}
    for t in tasks:
        have = [runs[n, t] for n in names if runs[n, t]]
        common[t] = set.intersection(*({p["uid"] for p in r["predictions"]} for r in have)) if have else set()
    for n in names:
        row = []
        for t in tasks:
            r = runs[n, t]
            sub = [p for p in r["predictions"] if p["uid"] in common[t]] if r else []
            row.append(f"{score(t, sub):9.2f}" if sub else "        -")
        print(n.ljust(22), *row)
    print("n".ljust(22), *[f"{len(common[t]):9d}" for t in tasks])

    if "dococr" in tasks:
        print("\nlong-output OCR (DocVQA val pages): ROUGE-L / BLEU-4 / CER (lower is better)")
        for n in names:
            r = runs[n, "dococr"]
            if r:
                d = dococr_details([p for p in r["predictions"] if p["uid"] in common["dococr"]])
                print(f"  {n:22} {d['rouge_l']:7.2f} {d['bleu4']:7.2f} {d['cer']:7.2f}")

    print("\nefficiency per GPU: peak VRAM GB / latency ms per sample / tokens per s / avg output tokens  [task, batch]")
    for n in names:
        for t in tasks:
            e = (runs[n, t] or {}).get("efficiency")
            if e:
                print(f"  {n:22} {t:8} {e['peak_vram_gb']:6.2f} {e['latency_ms_per_sample']:8.1f} "
                      f"{e['tokens_per_s_per_gpu']:8.1f} {e['avg_output_tokens']:6.1f}  [bs {e['batch_size_per_gpu']}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--tasks", nargs="+", default=["textvqa", "docvqa", "chartqa", "gqa"])
    ap.add_argument("--root", default="outputs")
    args = ap.parse_args()
    main(args.names, args.tasks, args.root)
