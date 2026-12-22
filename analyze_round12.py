"""Two checks on round 12 (CPU only, reads saved predictions):

1. Long-output OCR: is the KD drop from reading worse, or from stopping early?
   ROUGE-L precision (how much of what the model wrote is right) vs recall (how much of the page it covered).
2. GQA / OK-VQA: how much of KD's gain on the MLP model is fewer "can't answer" refusals.

    python analyze_round12.py
"""
import json
import os

from compare_preds import is_refusal
from mobilevlm.metrics import _words, ocr_clip
from significance import per_sample

ROOT = "outputs"
MODELS = ["a_224", "a_224_mixkd", "c_ldpv2", "d3_ldpv2_mixkd", "m_ldpv2_mlp", "m_ldpv2_mlp_mixkd", "b_448"]


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def preds(name, task):
    path = os.path.join(ROOT, name, "eval", f"{task}.json")
    return json.load(open(path))["predictions"] if os.path.exists(path) else None


print("1. long-output OCR: words written / gold words, ROUGE-L precision, recall, early-stop rate")
for m in MODELS:
    ps = preds(m, "dococr")
    if not ps:
        continue
    prec = rec = written = gold_n = short = 0
    for p in ps:
        g = _words(p["refs"][0])
        w = _words(ocr_clip(p["pred"], p["refs"][0]))
        k = lcs(w, g)
        prec += k / len(w) if w else 0
        rec += k / len(g)
        written += len(_words(p["pred"]))
        gold_n += len(g)
        short += len(_words(p["pred"])) < 0.5 * len(g)
    n = len(ps)
    print(f"  {m:20} written/gold {written / gold_n:5.2f}  precision {100 * prec / n:5.1f}  recall {100 * rec / n:5.1f}"
          f"  stops before half the gold text {100 * short / n:5.1f}%")

print("\n2. refusals and score on items no model refused")
for task in ("gqa", "okvqa"):
    names = ["c_ldpv2", "m_ldpv2_mlp", "d3_ldpv2_mixkd", "m_ldpv2_mlp_mixkd"]
    loaded = {n: {p["uid"]: p for p in preds(n, task) or []} for n in names}
    names = [n for n in names if loaded[n]]
    if not names:
        continue
    uids = set.intersection(*(set(loaded[n]) for n in names))
    scores = {n: per_sample(ROOT, n, task) for n in names}
    clean = [u for u in uids if not any(is_refusal(loaded[n][u]["pred"]) for n in names)]
    print(f"  {task}: {len(uids)} items, {len(clean)} with no refusal")
    for n in names:
        r = sum(is_refusal(loaded[n][u]["pred"]) for u in uids) / len(uids)
        print(f"    {n:20} refusals {100 * r:5.1f}%  all {sum(scores[n][u] for u in uids) / len(uids):6.2f}"
              f"  no-refusal items {sum(scores[n][u] for u in clean) / len(clean):6.2f}")
